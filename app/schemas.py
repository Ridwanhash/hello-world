"""Pydantic schemas for the crypto research agent."""
from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class NewsItem(BaseModel):
    title: str = Field(..., description="Headline of the article or post.")
    url: str = Field(..., description="Canonical URL of the source article.")
    source: Optional[str] = Field(
        None, description="Publication or domain that hosted the article."
    )
    published: Optional[str] = Field(
        None, description="Publication date in ISO-8601 form if known."
    )
    summary: str = Field(
        ..., description="One to three sentence summary of the article's content."
    )


class AirdropAssessment(BaseModel):
    has_testnet: bool = Field(
        ..., description="True if the project currently runs or has announced a testnet."
    )
    has_airdrop_potential: bool = Field(
        ...,
        description=(
            "True if there is credible evidence of a past, ongoing, or likely future "
            "airdrop tied to this project."
        ),
    )
    confidence: Literal["low", "medium", "high"] = Field(
        ..., description="Confidence in the above two booleans given the evidence."
    )
    evidence: List[str] = Field(
        default_factory=list,
        description="Short bullet statements citing specific signals from the news.",
    )
    how_to_participate: Optional[str] = Field(
        None,
        description=(
            "If participation instructions are publicly documented, a brief summary "
            "of the steps a user can take to qualify. None otherwise."
        ),
    )


class SentimentAnalysis(BaseModel):
    overall: Literal["bullish", "neutral", "bearish", "mixed"] = Field(
        ..., description="Overall market sentiment expressed in recent coverage."
    )
    score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Numeric sentiment score from -1 (very bearish) to 1 (very bullish).",
    )
    rationale: str = Field(
        ..., description="Short explanation of what is driving the sentiment label."
    )


class CryptoReport(BaseModel):
    project: str = Field(..., description="Canonical project name.")
    ticker: Optional[str] = Field(
        None, description="Ticker symbol if the project has issued a token."
    )
    summary: str = Field(
        ...,
        description=(
            "2-4 sentence executive summary of the project's recent state, covering "
            "product, traction, and any notable risks."
        ),
    )
    news: List[NewsItem] = Field(
        default_factory=list,
        description="Recent news items relied on for the report (most relevant first).",
    )
    airdrop: AirdropAssessment
    sentiment: SentimentAnalysis
    sources: List[str] = Field(
        default_factory=list,
        description="Deduplicated list of URLs consulted while producing the report.",
    )
    generated_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds") + "Z",
        description="UTC timestamp when this report was generated.",
    )


class ResearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Project name or ticker to research, e.g. 'Monad' or 'TIA'.",
    )
    include_raw_trace: bool = Field(
        False,
        description="If true, include the raw agent message trace for debugging.",
    )


class ResearchResponse(BaseModel):
    report: CryptoReport
    trace: Optional[List[dict]] = None
