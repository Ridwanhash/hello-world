"""LangChain/LangGraph agent that researches a crypto project and returns a
structured :class:`~app.schemas.CryptoReport`.

The agent runs in two phases:

1. **Research loop** – a ReAct-style LangGraph agent with two tools
   (``web_search`` and ``data_parser``) investigates the query and produces a
   free-form analytical summary.
2. **Formatting pass** – the same LLM is re-invoked with structured output
   bound to :class:`CryptoReport` so the final HTTP response is strict JSON.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Tuple

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from app.config import get_settings
from app.schemas import CryptoReport
from app.tools import TOOLS


RESEARCH_SYSTEM_PROMPT = """\
You are a crypto research analyst. For the given project (name or ticker) you must:

1. Use the `web_search` tool to gather RECENT news (prefer the last 3 months).
   Issue multiple focused queries, for example:
     - "<project> news"
     - "<project> testnet"
     - "<project> airdrop"
     - "<project> roadmap funding"
   Stop searching once you have enough high-quality sources (usually 4-8).
2. If a search result's `content` field is noisy HTML or a long blob, pass it
   through the `data_parser` tool to extract clean text, URLs, and dates.
3. Reason over the collected evidence. Never invent facts, URLs, or dates; if
   the evidence does not support a claim, say so explicitly.
4. Produce a concise final answer (plain text is fine at this step) that
   covers:
     - what the project is,
     - the most important recent developments with source URLs,
     - whether it has a testnet or airdrop potential and WHY,
     - the overall market sentiment and WHY,
     - any caveats or uncertainty.
   Another model will convert your final answer into strict JSON, so make sure
   every factual claim is grounded in a URL you actually retrieved.
"""


FORMAT_SYSTEM_PROMPT = """\
You convert a research analyst's notes into a strict JSON `CryptoReport`.

Rules:
- Only use information present in the analyst notes and the tool transcript.
- Do not invent URLs, tickers, or dates. If unknown, leave optional fields null.
- `sources` must be the deduplicated list of URLs that appear in the notes.
- `sentiment.score` must be in [-1.0, 1.0] and must agree with `sentiment.overall`.
- `airdrop.confidence` must reflect how strongly the evidence supports the
  `has_testnet` and `has_airdrop_potential` booleans.
- Be concise; summaries should be 2-4 sentences.
"""


def _build_llm() -> ChatOpenAI:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured. Set it in the environment or .env file."
        )
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=0,
        api_key=settings.openai_api_key,
    )


def _serialize_message(msg: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {"type": msg.__class__.__name__}
    content = getattr(msg, "content", None)
    if content is not None:
        data["content"] = content
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        data["tool_calls"] = [
            {
                "name": tc.get("name"),
                "args": tc.get("args"),
                "id": tc.get("id"),
            }
            for tc in tool_calls
        ]
    if isinstance(msg, ToolMessage):
        data["tool_name"] = getattr(msg, "name", None)
        data["tool_call_id"] = getattr(msg, "tool_call_id", None)
    return data


def _collect_sources(messages: List[Any]) -> List[str]:
    """Pull unique http(s) URLs out of the tool transcript."""
    import re

    url_re = re.compile(r"https?://[^\s\"'<>()\]]+", re.IGNORECASE)
    seen: List[str] = []
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        for match in url_re.findall(str(msg.content or "")):
            url = match.rstrip(".,);]")
            if url not in seen:
                seen.append(url)
    return seen


def run_research(query: str) -> Tuple[CryptoReport, List[Dict[str, Any]]]:
    """Run the full research + formatting pipeline for ``query``.

    Returns the structured report and a serialized trace of the agent messages.
    """
    settings = get_settings()
    llm = _build_llm()

    agent = create_react_agent(llm, tools=TOOLS)

    research_messages = [
        SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Research the crypto project: {query!r}.\n"
                "Today's date is "
                f"{datetime.utcnow().strftime('%Y-%m-%d')} (UTC).\n"
                "Produce your grounded analyst notes when done."
            )
        ),
    ]

    result = agent.invoke(
        {"messages": research_messages},
        config={"recursion_limit": max(4, settings.agent_max_iterations * 2)},
    )
    messages: List[Any] = result.get("messages", [])

    final_notes = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            final_notes = msg.content if isinstance(msg.content, str) else str(msg.content)
            break

    sources = _collect_sources(messages)

    format_llm = llm.with_structured_output(CryptoReport)
    report: CryptoReport = format_llm.invoke(
        [
            SystemMessage(content=FORMAT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Original user query: {query!r}\n\n"
                    "Analyst notes (ground truth for this report):\n"
                    "----- BEGIN NOTES -----\n"
                    f"{final_notes}\n"
                    "----- END NOTES -----\n\n"
                    "URLs observed during research (use as `sources`):\n"
                    + ("\n".join(f"- {u}" for u in sources) if sources else "(none)")
                )
            ),
        ]
    )

    # Ensure required bookkeeping fields are populated even if the LLM omitted them.
    if not report.sources:
        report = report.model_copy(update={"sources": sources})
    if not report.generated_at:
        report = report.model_copy(
            update={"generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z"}
        )

    trace = [_serialize_message(m) for m in messages]
    return report, trace
