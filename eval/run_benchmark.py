"""CLI entrypoint to run the 4-way RAG ablation benchmark and persist JSON results."""

from __future__ import annotations

import json
from pathlib import Path

from eval.evaluator import format_markdown_table, run_ablation_benchmark


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    results = run_ablation_benchmark(
        kb_dir=root / "data" / "knowledge_base",
        dataset_path=root / "eval" / "golden_dataset.json",
    )

    out_path = root / "eval" / "benchmark_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Enterprise Agentic RAG 消融实验评测结果 ===\n")
    print(format_markdown_table(results))
    print(f"\n结果已保存至: {out_path}")


if __name__ == "__main__":
    main()
