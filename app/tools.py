"""LangChain tools exposed to the crypto research agent.

Two tools are registered:

* ``web_search`` – queries the configured search provider (Tavily by default,
  with a DuckDuckGo fallback) and returns a compact JSON payload of results.
* ``data_parser`` – takes an arbitrary text / HTML / JSON blob and extracts
  structured fields (urls, dates, headline-like lines) so the agent can feed
  clean data back to the LLM without dumping raw noise into the context.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Dict, List
from urllib.parse import urlparse

from langchain_core.tools import tool

from app.config import get_settings


# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------


def _tavily_search(query: str, max_results: int) -> List[Dict[str, Any]]:
    from langchain_community.tools.tavily_search import TavilySearchResults

    search = TavilySearchResults(
        max_results=max_results,
        search_depth="advanced",
        include_answer=False,
        include_raw_content=False,
    )
    raw = search.invoke({"query": query})
    if isinstance(raw, str):
        # Older versions return a JSON string.
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return [{"title": "Tavily result", "content": raw, "url": ""}]
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "published_date": item.get("published_date"),
            "score": item.get("score"),
        }
        for item in raw or []
    ]


def _duckduckgo_search(query: str, max_results: int) -> List[Dict[str, Any]]:
    # Imported lazily so the dependency is optional at runtime.
    from duckduckgo_search import DDGS

    results: List[Dict[str, Any]] = []
    with DDGS() as ddgs:
        for item in ddgs.news(query, max_results=max_results) or []:
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("body", ""),
                    "published_date": item.get("date"),
                    "source": item.get("source"),
                }
            )
        if not results:
            for item in ddgs.text(query, max_results=max_results) or []:
                results.append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("href", ""),
                        "content": item.get("body", ""),
                    }
                )
    return results


@tool("web_search", return_direct=False)
def web_search(query: str, max_results: int = 6) -> str:
    """Search the web for recent news and articles related to a crypto project.

    Args:
        query: A concise search query. Include the project name/ticker plus
            any qualifiers like "testnet", "airdrop", "roadmap", "news".
        max_results: Maximum number of results to return (1-10).

    Returns:
        A JSON string with a list of ``{title, url, content, published_date}``
        entries. Use the ``data_parser`` tool if a specific result's content
        needs further cleanup before reasoning over it.
    """
    settings = get_settings()
    max_results = max(1, min(int(max_results or 6), 10))
    provider = (settings.search_provider or "tavily").lower()

    errors: List[str] = []
    results: List[Dict[str, Any]] = []

    providers = [provider] + [p for p in ("tavily", "duckduckgo") if p != provider]
    for name in providers:
        try:
            if name == "tavily":
                if not settings.tavily_api_key:
                    errors.append("tavily: TAVILY_API_KEY not set")
                    continue
                results = _tavily_search(query, max_results)
            elif name == "duckduckgo":
                results = _duckduckgo_search(query, max_results)
            else:
                errors.append(f"{name}: unknown provider")
                continue
            if results:
                return json.dumps(
                    {"provider": name, "query": query, "results": results},
                    ensure_ascii=False,
                )
        except Exception as exc:  # pragma: no cover - network/runtime failures
            errors.append(f"{name}: {exc!s}")

    return json.dumps(
        {"provider": None, "query": query, "results": [], "errors": errors},
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# Data parser
# ---------------------------------------------------------------------------


_URL_RE = re.compile(r"https?://[^\s\"'<>()\]]+", re.IGNORECASE)
_DATE_RE = re.compile(
    r"\b("
    r"\d{4}-\d{2}-\d{2}"  # 2024-05-01
    r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}"
    r")\b",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")
_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def _try_json(text: str) -> Any | None:
    text = text.strip()
    if not text:
        return None
    if text[0] not in "[{":
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _headlines(text: str, limit: int = 10) -> List[str]:
    lines = [_WHITESPACE_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    headlines: List[str] = []
    for line in lines:
        if not line:
            continue
        if 20 <= len(line) <= 200 and line[0].isalnum():
            headlines.append(line)
        if len(headlines) >= limit:
            break
    return headlines


@tool("data_parser", return_direct=False)
def data_parser(raw_text: str, max_items: int = 20) -> str:
    """Extract structured fields from noisy text, HTML, or JSON.

    The agent should use this tool whenever a web_search result's ``content``
    field contains HTML, long prose, or concatenated snippets. It returns a
    JSON object with cleaned text, extracted URLs (deduped, with their host),
    any dates it could detect, and candidate headlines.

    Args:
        raw_text: The blob of text to parse.
        max_items: Upper bound on how many URLs / headlines to return.

    Returns:
        A JSON string with fields: ``clean_text``, ``urls``, ``dates``,
        ``headlines``, and ``json`` (present only if the blob parsed as JSON).
    """
    max_items = max(1, min(int(max_items or 20), 50))
    raw_text = raw_text or ""

    clean = _strip_html(raw_text)

    urls: List[Dict[str, str]] = []
    seen_urls: set[str] = set()
    for match in _URL_RE.findall(raw_text):
        url = match.rstrip(".,);]")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        try:
            host = urlparse(url).netloc
        except ValueError:
            host = ""
        urls.append({"url": url, "host": host})
        if len(urls) >= max_items:
            break

    dates: List[str] = []
    seen_dates: set[str] = set()
    for match in _DATE_RE.findall(raw_text):
        if match in seen_dates:
            continue
        seen_dates.add(match)
        dates.append(match)

    payload: Dict[str, Any] = {
        "clean_text": clean[:4000],
        "clean_text_length": len(clean),
        "urls": urls,
        "dates": dates,
        "headlines": _headlines(clean, limit=max_items),
        "parsed_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }

    parsed_json = _try_json(raw_text)
    if parsed_json is not None:
        payload["json"] = parsed_json

    return json.dumps(payload, ensure_ascii=False)


TOOLS = [web_search, data_parser]
