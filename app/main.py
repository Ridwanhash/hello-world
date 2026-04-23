"""FastAPI entrypoint for the crypto research agent."""
from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.agent import run_research
from app.config import get_settings
from app.schemas import ResearchRequest, ResearchResponse

logger = logging.getLogger("crypto_agent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(
    title="Crypto Research Agent",
    description=(
        "LangChain + FastAPI agent that researches a crypto project, scans for "
        "testnet / airdrop potential, and returns a structured JSON report."
    ),
    version="0.1.0",
)


@app.get("/health", tags=["meta"])
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "model": settings.openai_model,
        "search_provider": settings.search_provider,
        "openai_configured": bool(settings.openai_api_key),
        "tavily_configured": bool(settings.tavily_api_key),
    }


@app.post("/research", response_model=ResearchResponse, tags=["agent"])
def research(payload: ResearchRequest) -> ResearchResponse:
    try:
        report, trace = run_research(payload.query)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - surface agent failures as 502
        logger.exception("Agent run failed")
        raise HTTPException(status_code=502, detail=f"Agent run failed: {exc!s}") from exc

    return ResearchResponse(
        report=report,
        trace=trace if payload.include_raw_trace else None,
    )


@app.exception_handler(ValueError)
async def value_error_handler(_, exc: ValueError) -> JSONResponse:  # pragma: no cover
    return JSONResponse(status_code=400, content={"detail": str(exc)})
