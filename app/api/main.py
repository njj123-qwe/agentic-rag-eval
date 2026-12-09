"""FastAPI backend with SSE streaming, dynamic document ingestion, and evaluation endpoints."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import get_settings
from app.graph.builder import (
    build_agentic_rag_graph,
    create_sqlite_checkpointer,
    make_initial_rag_state,
)
from app.rag.retriever import HybridKnowledgeIndex
from app.schemas import RetrievalMode
from eval.evaluator import run_ablation_benchmark

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
KB_DIR = ROOT_DIR / "data" / "knowledge_base"
DATASET_PATH = ROOT_DIR / "eval" / "golden_dataset.json"

app = FastAPI(
    title="Enterprise Agentic RAG & Eval API",
    description="企业级混合检索（BM25 + Dense + RRF + Rerank）、Corrective/Self-RAG 与自动化评测平台",
    version="1.0.0",
)

_index = HybridKnowledgeIndex.from_directory(KB_DIR)
_checkpointer = create_sqlite_checkpointer()
_graph = build_agentic_rag_graph(_index, checkpointer=_checkpointer)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户提问")
    retrieval_mode: RetrievalMode = Field(default="hybrid_rerank", description="检索策略")
    top_k: int = Field(default=4, ge=1, le=10, description="候选召回数量")
    thread_id: str | None = Field(default=None, description="可选会话 ID")


class IngestRequest(BaseModel):
    source: str = Field(..., min_length=1, description="文档名称（如 policy.md）")
    content: str = Field(..., min_length=1, description="Markdown 文档内容")


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def generate_rag_sse_events(
    question: str,
    *,
    retrieval_mode: RetrievalMode = "hybrid_rerank",
    top_k: int = 4,
    thread_id: str | None = None,
) -> Iterator[str]:
    """Yield SSE events for each node transition in the Agentic RAG graph."""
    tid = thread_id or f"rag-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": tid}}
    yield _sse_event("started", {"thread_id": tid, "question": question, "mode": retrieval_mode})

    for chunk in _graph.stream(
        make_initial_rag_state(question, retrieval_mode=retrieval_mode, top_k=top_k),
        config=config,
        stream_mode="updates",
    ):
        for node_name, update in chunk.items():
            yield _sse_event(
                "node_update",
                {
                    "thread_id": tid,
                    "node": node_name,
                    "trace": update.get("trace_steps", []) if isinstance(update, dict) else [],
                },
            )

    snapshot = _graph.get_state(config)
    values = dict(snapshot.values) if snapshot.values else {}
    yield _sse_event(
        "done",
        {
            "thread_id": tid,
            "answer": values.get("answer", ""),
            "citations": values.get("citations", []),
            "is_grounded": values.get("is_grounded", True),
            "faithfulness_score": values.get("faithfulness_score", 0.0),
            "rewrite_count": values.get("rewrite_count", 0),
            "rewrite_history": values.get("rewrite_history", []),
            "relevant_docs": values.get("relevant_docs", []),
            "trace_steps": values.get("trace_steps", []),
        },
    )


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "llm_mode": "live_llm" if settings.has_live_llm else "mock",
        "embedding_mode": "live_embedding" if settings.has_live_embedding else "local_dense_numpy",
        "indexed_chunks": len(_index.chunks),
    }


@app.get("/graph/mermaid")
def get_mermaid() -> dict[str, str]:
    return {"mermaid": _graph.get_graph().draw_mermaid()}


@app.post("/rag/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    return StreamingResponse(
        generate_rag_sse_events(
            req.question,
            retrieval_mode=req.retrieval_mode,
            top_k=req.top_k,
            thread_id=req.thread_id,
        ),
        media_type="text/event-stream",
    )


@app.post("/knowledge/ingest")
def ingest_document(req: IngestRequest) -> dict[str, Any]:
    new_chunks = _index.add_markdown(req.content, source=req.source)
    return {
        "status": "indexed",
        "source": req.source,
        "added_chunks": len(new_chunks),
        "total_chunks": len(_index.chunks),
    }


@app.post("/eval/benchmark")
def trigger_benchmark() -> dict[str, Any]:
    results = run_ablation_benchmark(kb_dir=KB_DIR, dataset_path=DATASET_PATH)
    return {"results": results}
