"""Pydantic schemas for RAG documents, LangGraph Structured Output, and Evaluation."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A structured knowledge base chunk with rich metadata."""

    doc_id: str
    source: str
    section: str
    content: str
    score: float = 0.0
    retrieval_channel: str = "hybrid_rerank"


class RelevanceGrade(BaseModel):
    """Structured output for Corrective RAG document relevance grading."""

    is_relevant: bool = Field(description="该文档片段是否与用户问题直接相关")
    score: float = Field(ge=0.0, le=1.0, description="相关性评分 0~1")
    reason: str = Field(description="简短判断理由")


class QueryRewrite(BaseModel):
    """Structured output for Query Rewriting when retrieval quality is insufficient."""

    rewritten_query: str = Field(description="改写后的更精准检索查询词")
    strategy: str = Field(description="改写策略说明（如补全同义词/拆解术语）")


class GroundedAnswer(BaseModel):
    """Structured output for citation-grounded answer generation."""

    answer: str = Field(description="基于检索文档生成的回答，关键结论需附带 [doc_id] 引用")
    citations: list[str] = Field(default_factory=list, description="引用的 doc_id 列表")


class HallucinationGrade(BaseModel):
    """Structured output for Self-RAG hallucination / faithfulness verification."""

    is_grounded: bool = Field(description="回答中的事实是否全部有据可查、无编造幻觉")
    faithfulness_score: float = Field(ge=0.0, le=1.0, description="忠实度评分 0~1")
    issue: str = Field(default="", description="如存在幻觉，指出具体未支撑的陈述")


RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
