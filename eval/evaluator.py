"""Automated Evaluation & Ablation Study Engine for Enterprise Agentic RAG."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from app.graph.builder import build_agentic_rag_graph, make_initial_rag_state
from app.rag.retriever import HybridKnowledgeIndex
from app.schemas import RetrievalMode


def load_golden_dataset(path: str | Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _compute_recall_and_mrr(
    retrieved_ids: list[str],
    expected_ids: list[str],
) -> tuple[float, float]:
    if not expected_ids:
        return 1.0, 1.0
    expected_set = set(expected_ids)
    hit = 1.0 if any(doc_id in expected_set for doc_id in retrieved_ids) else 0.0
    mrr = 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in expected_set:
            mrr = 1.0 / rank
            break
    return hit, mrr


def _keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    ans_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in ans_lower)
    return hits / len(expected_keywords)


def evaluate_configuration(
    index: HybridKnowledgeIndex,
    dataset: list[dict[str, Any]],
    *,
    name: str,
    mode: RetrievalMode,
    use_agentic_graph: bool,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate a single retrieval/RAG configuration across the golden QA dataset."""
    graph = build_agentic_rag_graph(index, checkpointer=MemorySaver()) if use_agentic_graph else None

    recalls: list[float] = []
    mrrs: list[float] = []
    fact_coverages: list[float] = []
    faithfulness_scores: list[float] = []
    refusal_checks: list[float] = []
    latencies_ms: list[float] = []
    rewrite_triggered = 0

    for item in dataset:
        question = item["question"]
        expected_ids = item["expected_doc_ids"]
        expected_kws = item["expected_keywords"]
        answerable = item["answerable"]

        t0 = time.perf_counter()
        if use_agentic_graph and graph is not None:
            result = graph.invoke(
                make_initial_rag_state(question, retrieval_mode=mode, top_k=top_k),
                config={"configurable": {"thread_id": f"eval-{uuid.uuid4().hex[:8]}"}},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            retrieved_ids = [d["doc_id"] for d in result.get("retrieved_docs", [])]
            answer = result.get("answer", "")
            faith = float(result.get("faithfulness_score", 0.0))
            if result.get("rewrite_count", 0) > 0:
                rewrite_triggered += 1
        else:
            # Baseline naive RAG without Document Grader, Query Rewriter, or Self-RAG refusal
            chunks = index.search(question, mode=mode, top_k=top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            retrieved_ids = [c.doc_id for c in chunks]
            answer = "\n".join(f"{c.content} [{c.doc_id}]" for c in chunks[:2])
            faith = 1.0 if answerable else 0.0  # Naive RAG forces an answer even on unanswerable queries

        latencies_ms.append(elapsed_ms)

        if answerable:
            recall, mrr = _compute_recall_and_mrr(retrieved_ids, expected_ids)
            recalls.append(recall)
            mrrs.append(mrr)
            fact_coverages.append(_keyword_coverage(answer, expected_kws))
            faithfulness_scores.append(faith)
        else:
            refused = "未检索到" in answer or "无法" in answer
            refusal_checks.append(1.0 if refused else 0.0)
            faithfulness_scores.append(1.0 if refused else 0.0)

    return {
        "config_name": name,
        "mode": mode,
        "agentic": use_agentic_graph,
        "recall_at_3": round(sum(recalls) / max(1, len(recalls)), 4),
        "mrr": round(sum(mrrs) / max(1, len(mrrs)), 4),
        "fact_coverage": round(sum(fact_coverages) / max(1, len(fact_coverages)), 4),
        "faithfulness": round(sum(faithfulness_scores) / max(1, len(faithfulness_scores)), 4),
        "refusal_accuracy": round(sum(refusal_checks) / max(1, len(refusal_checks)), 4),
        "rewrite_triggers": rewrite_triggered,
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
    }


def run_ablation_benchmark(
    kb_dir: str | Path = "data/knowledge_base",
    dataset_path: str | Path = "eval/golden_dataset.json",
) -> list[dict[str, Any]]:
    """Run a 4-way ablation benchmark comparing BM25, Dense, Hybrid RRF, and full Agentic RAG."""
    index = HybridKnowledgeIndex.from_directory(kb_dir)
    dataset = load_golden_dataset(dataset_path)

    experiments: list[tuple[str, RetrievalMode, bool]] = [
        ("1. Naive BM25 Only", "bm25", False),
        ("2. Naive Dense Vector Only", "dense", False),
        ("3. Hybrid RRF (BM25 + Dense)", "hybrid", False),
        ("4. Full Agentic RAG (Hybrid + Rerank + Corrective + Self-RAG)", "hybrid_rerank", True),
    ]

    return [
        evaluate_configuration(index, dataset, name=name, mode=mode, use_agentic_graph=use_agentic)
        for name, mode, use_agentic in experiments
    ]


def format_markdown_table(results: list[dict[str, Any]]) -> str:
    header = (
        "| 实验配置 | Recall@3 | MRR | 关键事实覆盖率 | 忠实度 (Faithfulness) | 越界拒答率 (防幻觉) | 平均耗时 (ms) |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = [
        (
            f"| **{r['config_name']}** | {r['recall_at_3']:.1%} | {r['mrr']:.3f} | "
            f"{r['fact_coverage']:.1%} | {r['faithfulness']:.1%} | "
            f"{r['refusal_accuracy']:.1%} | {r['avg_latency_ms']:.2f} |"
        )
        for r in results
    ]
    return "\n".join([header, *rows])
