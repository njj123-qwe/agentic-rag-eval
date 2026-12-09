"""Unit tests for Enterprise Agentic RAG & Evaluation System."""

from __future__ import annotations

from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.api import main as api_main
from app.graph.builder import build_agentic_rag_graph, make_initial_rag_state
from app.rag.retriever import HybridKnowledgeIndex
from eval.evaluator import run_ablation_benchmark

ROOT_DIR = Path(__file__).resolve().parent.parent
KB_DIR = ROOT_DIR / "data" / "knowledge_base"
DATASET_PATH = ROOT_DIR / "eval" / "golden_dataset.json"


@pytest.fixture(autouse=True)
def force_local_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests deterministic and zero-cost without requiring live API keys."""
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_API_KEY", "")


def test_hybrid_retriever_modes_and_dynamic_ingest() -> None:
    index = HybridKnowledgeIndex.from_directory(KB_DIR)
    assert len(index.chunks) >= 12

    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        res = index.search("一线城市出差酒店报销上限是多少？", mode=mode, top_k=3)
        assert len(res) == 3
        assert any(c.doc_id == "hr_benefits#2" for c in res)

    # Dynamic ingestion of a new policy
    added = index.add_markdown("## 宠物日制度\n每月最后一个周五允许员工携带宠物猫狗进入办公区。", source="pet_day.md")
    assert len(added) == 1
    pet_res = index.search("什么时候可以带宠物猫狗上班？", mode="hybrid_rerank", top_k=2)
    assert pet_res[0].source == "pet_day.md"


def test_corrective_rag_rewrite_and_safe_refusal() -> None:
    index = HybridKnowledgeIndex.from_directory(KB_DIR)
    graph = build_agentic_rag_graph(index, checkpointer=MemorySaver())

    # Answerable question -> grounded with citations
    res_ok = graph.invoke(
        make_initial_rag_state("P0 级事故的 MTTA 和 MTTR 要求是多久？"),
        config={"configurable": {"thread_id": "test-ok"}},
    )
    assert res_ok["is_grounded"] is True
    assert res_ok["faithfulness_score"] >= 0.7
    assert "engineering_handbook#3" in res_ok["citations"]

    # Out-of-domain question -> triggers max rewrites and safe refusal (no hallucination)
    res_ood = graph.invoke(
        make_initial_rag_state("木星轨道空间站的停车费怎么算？", max_rewrites=2),
        config={"configurable": {"thread_id": "test-ood"}},
    )
    assert res_ood["rewrite_count"] == 2
    assert res_ood["citations"] == []
    assert "未检索到" in res_ood["answer"]
    assert res_ood["is_grounded"] is True


def test_ablation_benchmark_metrics() -> None:
    results = run_ablation_benchmark(kb_dir=KB_DIR, dataset_path=DATASET_PATH)
    assert len(results) == 4
    agentic = results[-1]
    naive_dense = results[1]

    assert agentic["recall_at_3"] >= naive_dense["recall_at_3"]
    assert agentic["mrr"] >= naive_dense["mrr"]
    assert agentic["refusal_accuracy"] == 1.0
    assert agentic["faithfulness"] > naive_dense["faithfulness"]


def test_fastapi_handlers_and_sse(monkeypatch: pytest.MonkeyPatch) -> None:
    test_index = HybridKnowledgeIndex.from_directory(KB_DIR)
    test_graph = build_agentic_rag_graph(test_index, checkpointer=MemorySaver())
    monkeypatch.setattr(api_main, "_index", test_index)
    monkeypatch.setattr(api_main, "_graph", test_graph)

    assert api_main.health()["status"] == "ok"
    assert "check_hallucination" in api_main.get_mermaid()["mermaid"]

    sse_text = "".join(
        api_main.generate_rag_sse_events("研发员工每年有多少技术学习津贴？", thread_id="api-rag-1")
    )
    assert "event: started" in sse_text
    assert "event: node_update" in sse_text
    assert "event: done" in sse_text
    assert "hr_benefits#3" in sse_text

    ingest_res = api_main.ingest_document(
        api_main.IngestRequest(source="wfh.md", content="## 远程办公\n每周三全员远程办公。")
    )
    assert ingest_res["status"] == "indexed"
    assert ingest_res["added_chunks"] == 1
