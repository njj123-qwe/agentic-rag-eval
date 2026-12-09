"""LangGraph State definition for Corrective RAG + Self-RAG."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from app.schemas import RetrievalMode


class AgenticRAGState(TypedDict):
    """Shared state for the Enterprise Agentic RAG state machine."""

    question: str
    current_query: str
    retrieval_mode: RetrievalMode
    top_k: int

    retrieved_docs: list[dict[str, Any]]
    relevant_docs: list[dict[str, Any]]
    irrelevant_count: int

    rewrite_count: int
    max_rewrites: int
    rewrite_history: list[str]

    answer: str
    citations: list[str]
    is_grounded: bool
    faithfulness_score: float
    hallucination_issue: str
    generation_retries: int
    max_gen_retries: int

    trace_steps: Annotated[list[str], operator.add]
