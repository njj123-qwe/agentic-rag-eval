"""LangGraph builder for Enterprise Corrective RAG + Self-RAG."""

from __future__ import annotations

import sqlite3
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.graph.nodes import make_rag_nodes
from app.graph.state import AgenticRAGState
from app.rag.retriever import HybridKnowledgeIndex
from app.schemas import RetrievalMode


def route_after_grade(state: AgenticRAGState) -> Literal["rewrite_query", "generate_answer"]:
    """Corrective RAG routing: rewrite query if no relevant docs and rewrite budget remains."""
    if not state.get("relevant_docs") and state.get("rewrite_count", 0) < state.get("max_rewrites", 2):
        return "rewrite_query"
    return "generate_answer"


def route_after_hallucination(state: AgenticRAGState) -> Literal["generate_answer", "__end__"]:
    """Self-RAG routing: regenerate if hallucination detected and retry budget remains."""
    if not state.get("is_grounded", True) and state.get("generation_retries", 0) < state.get("max_gen_retries", 2):
        return "generate_answer"
    return END


def create_sqlite_checkpointer(db_path: str | None = None) -> SqliteSaver:
    path = db_path or get_settings().checkpoint_db_path
    conn = sqlite3.connect(path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def make_initial_rag_state(
    question: str,
    *,
    retrieval_mode: RetrievalMode = "hybrid_rerank",
    top_k: int = 4,
    max_rewrites: int = 2,
    max_gen_retries: int = 2,
) -> AgenticRAGState:
    return {
        "question": question,
        "current_query": question,
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "retrieved_docs": [],
        "relevant_docs": [],
        "irrelevant_count": 0,
        "rewrite_count": 0,
        "max_rewrites": max_rewrites,
        "rewrite_history": [],
        "answer": "",
        "citations": [],
        "is_grounded": True,
        "faithfulness_score": 0.0,
        "hallucination_issue": "",
        "generation_retries": 0,
        "max_gen_retries": max_gen_retries,
        "trace_steps": [],
    }


def build_agentic_rag_graph(
    index: HybridKnowledgeIndex,
    *,
    checkpointer: Any | None = None,
):
    """Construct and compile the Corrective RAG + Self-RAG StateGraph."""
    nodes = make_rag_nodes(index)
    builder = StateGraph(AgenticRAGState)

    builder.add_node("retrieve", nodes["retrieve"])
    builder.add_node("grade_documents", nodes["grade_documents"])
    builder.add_node("rewrite_query", nodes["rewrite_query"])
    builder.add_node("generate_answer", nodes["generate_answer"])
    builder.add_node("check_hallucination", nodes["check_hallucination"])

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_documents")

    builder.add_conditional_edges(
        "grade_documents",
        route_after_grade,
        {"rewrite_query": "rewrite_query", "generate_answer": "generate_answer"},
    )
    builder.add_edge("rewrite_query", "retrieve")

    builder.add_edge("generate_answer", "check_hallucination")
    builder.add_conditional_edges(
        "check_hallucination",
        route_after_hallucination,
        {"generate_answer": "generate_answer", END: END},
    )

    active_cp = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=active_cp)
