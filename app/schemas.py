"""Pydantic schemas for ResearchIQ API requests and responses."""
from typing import List, Optional
from pydantic import BaseModel, Field


class PaperMetadata(BaseModel):
    paper_id: str
    title: str
    authors: str
    year: int
    source: str
    identifier: str
    url: str
    local_filename: str
    has_visuals: bool = True
    paper_type: str = "original_research"


class Citation(BaseModel):
    paper_id: str
    paper_title: str
    page: int
    section: str = "Body"
    figure_or_table: Optional[str] = None
    excerpt: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1500)
    paper_ids: Optional[List[str]] = None
    top_k: int = Field(default=6, ge=1, le=15)


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    insufficient_evidence: bool = False
    injection_detected: bool = False
    citations: List[Citation] = []
    warnings: List[str] = []


class CompareRequest(BaseModel):
    paper_ids: List[str] = Field(..., min_length=2, max_length=10)
    focus: str = Field(
        default="objectives, methodology, architecture, datasets, evaluation metrics, and limitations",
        max_length=500,
    )


class CompareResponse(BaseModel):
    comparison_markdown: str
    papers_compared: List[str]
    citations: List[Citation] = []
    ai_generated_note: str = (
        "Cross-paper trade-offs and suggested research gaps are AI-generated syntheses grounded in the retrieved excerpts."
    )


class VisualAnalyzeRequest(BaseModel):
    paper_id: str
    page: int = Field(..., ge=1)
    question: str = Field(
        default="Explain the architecture diagram, chart, or table on this page, including axes, labels, and key trends.",
        min_length=3,
        max_length=1000,
    )


class VisualAnalyzeResponse(BaseModel):
    paper_id: str
    page: int
    figure_refs: List[str] = []
    interpretation: str
    visual_image_path: Optional[str] = None
    unreadable_warning: Optional[str] = None
    ai_generated_note: str = "Visual interpretation is AI-generated from the extracted page/figure image and nearby caption."
