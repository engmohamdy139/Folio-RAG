"""Typed request and response models for the API."""
from typing import Literal

from pydantic import BaseModel, Field


class Health(BaseModel):
    ok: bool
    checks: dict[str, dict]


class IndexInfo(BaseModel):
    name: str
    source: str
    parser: str
    chunking: str
    sections: int
    ocr_pages: list[int]
    seconds: float


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=700)
    index: str = Field(default='bundled', description='Index name from GET /indexes')
    rerank: bool = True


class Citation(BaseModel):
    breadcrumb: list[str]
    quote: str
    quote_page: int
    pages: list[int]
    ocr_pages: list[int] = []
    source: str


class Candidate(BaseModel):
    breadcrumb: list[str]
    pages: list[int]


class AskResponse(BaseModel):
    status: Literal['answered', 'insufficient_evidence', 'model_unavailable', 'invalid_question']
    answer: str
    citations: list[Citation]
    candidates: list[Candidate]
    timings: dict[str, int]
    attempts: int = 0
