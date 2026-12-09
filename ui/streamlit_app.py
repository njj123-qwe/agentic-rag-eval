"""Streamlit Interactive Workbench for Enterprise Agentic RAG & Evaluation."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from app.config import get_settings
from app.graph.builder import (
    build_agentic_rag_graph,
    create_sqlite_checkpointer,
    make_initial_rag_state,
)
from app.rag.retriever import HybridKnowledgeIndex
from eval.evaluator import run_ablation_benchmark

st.set_page_config(page_title="Enterprise Agentic RAG & Eval", layout="wide")


@st.cache_resource
def get_rag_resources():
    index = HybridKnowledgeIndex.from_directory(ROOT_DIR / "data" / "knowledge_base")
    graph = build_agentic_rag_graph(index, checkpointer=create_sqlite_checkpointer())
    return index, graph


def main() -> None:
    index, graph = get_rag_resources()
    settings = get_settings()

    st.title("Enterprise Agentic RAG & 自动化评测平台")
    st.caption(
        "BM25 + Dense Vector + RRF 融合 + Rerank 精排 · LangGraph Corrective & Self-RAG · 4 路消融评测看板"
    )

    with st.sidebar:
        st.header("系统状态与参数")
        if settings.has_live_llm:
            st.success(f"在线 LLM：`{settings.llm_model}`")
        else:
            st.info("本地零成本演示模式（在 `.env` 配置 `LLM_API_KEY` 可切换 DeepSeek / 通义千问）")

        st.metric("已索引知识切片数", len(index.chunks))
        retrieval_mode = st.selectbox(
            "检索策略（支持实时对比）",
            options=["hybrid_rerank", "hybrid", "bm25", "dense"],
            index=0,
        )
        top_k = st.slider("Top-K 召回数量", min_value=1, max_value=6, value=4)

        with st.expander("查看 LangGraph 状态机（Mermaid）"):
            st.code(graph.get_graph().draw_mermaid(), language="mermaid")

    tab_qa, tab_kb, tab_eval = st.tabs([
        "1. Agentic RAG 智能问答",
        "2. 知识库动态入库",
        "3. 自动化评测与消融实验看板",
    ])

    with tab_qa:
        sample_questions = [
            "一线城市出差酒店报销上限是多少？每天餐补多少？",
            "AI 网关主模型挂了会降级到什么模型？语义缓存阈值是多少？",
            "周五下午五点能随便发版上线吗？",
            "公司火星分部的食堂午饭提供龙虾吗？（测试防幻觉拒答）",
        ]
        chosen = st.selectbox("快捷示例问题", options=["（自定义输入）", *sample_questions])
        default_q = "" if chosen == "（自定义输入）" else chosen.replace("（测试防幻觉拒答）", "")
        question = st.text_input("输入你的企业知识库问题", value=default_q)

        if st.button("运行 Agentic RAG", type="primary"):
            if not question.strip():
                st.warning("请输入问题。")
            else:
                thread_id = f"ui-{uuid.uuid4().hex[:8]}"
                config = {"configurable": {"thread_id": thread_id}}

                with st.status("正在执行 LangGraph Corrective & Self-RAG...", expanded=True) as status:
                    for chunk in graph.stream(
                        make_initial_rag_state(question, retrieval_mode=retrieval_mode, top_k=top_k),
                        config=config,
                        stream_mode="updates",
                    ):
                        for node_name, update in chunk.items():
                            steps = update.get("trace_steps", []) if isinstance(update, dict) else []
                            for step in steps:
                                st.write(f"✅ `{node_name}` → {step}")
                    status.update(label="推理与幻觉校验完成", state="complete")

                final_state = graph.get_state(config).values
                c1, c2, c3 = st.columns(3)
                c1.metric("忠实度（Faithfulness）", f"{final_state.get('faithfulness_score', 0.0):.0%}")
                c2.metric("Query 改写次数", final_state.get("rewrite_count", 0))
                c3.metric("有效引用证据数", len(final_state.get("citations", [])))

                st.subheader("最终回答（带引用溯源）")
                st.markdown(final_state.get("answer", ""))

                with st.expander("查看通过相关性评分的证据片段"):
                    for doc in final_state.get("relevant_docs", []):
                        st.markdown(
                            f"**[{doc['doc_id']}]** `{doc['source']}` · `{doc['section']}` "
                            f"（检索分: `{doc.get('score', 0)}` | 相关性分: `{doc.get('relevance_score', 0)}`）"
                        )
                        st.caption(doc["content"])

    with tab_kb:
        st.subheader("动态导入新的企业 Markdown 文档")
        doc_name = st.text_input("文档文件名", value="custom_policy.md")
        doc_content = st.text_area(
            "Markdown 内容（支持 `#` / `##` 标题自动分块）",
            value="## 远程办公规范\n研发团队每周三支持全员远程办公（WFH），需提前 1 天在飞书日历标注并保持 IM 在线响应。",
            height=180,
        )
        if st.button("切片并写入混合索引"):
            added = index.add_markdown(doc_content, source=doc_name)
            st.success(f"成功入库 `{doc_name}`，新增 {len(added)} 个切片，当前总切片数：{len(index.chunks)}")

    with tab_eval:
        st.subheader("4 路消融实验 Benchmark（BM25 vs Dense vs Hybrid RRF vs Agentic RAG）")
        bench_file = ROOT_DIR / "eval" / "benchmark_results.json"

        if st.button("重新运行完整 Golden 数据集评测", type="primary"):
            with st.spinner("正在执行 4 组消融实验..."):
                results = run_ablation_benchmark(
                    kb_dir=ROOT_DIR / "data" / "knowledge_base",
                    dataset_path=ROOT_DIR / "eval" / "golden_dataset.json",
                )
                bench_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            st.success("评测完成并已更新！")

        if bench_file.exists():
            data = json.loads(bench_file.read_text(encoding="utf-8"))
            df = pd.DataFrame(data)
            st.dataframe(
                df[
                    [
                        "config_name",
                        "recall_at_3",
                        "mrr",
                        "fact_coverage",
                        "faithfulness",
                        "refusal_accuracy",
                        "avg_latency_ms",
                    ]
                ],
                use_container_width=True,
            )
            chart_df = df.set_index("config_name")[["mrr", "faithfulness", "refusal_accuracy"]]
            st.bar_chart(chart_df)
        else:
            st.info("点击上方按钮运行消融评测，生成量化对比图表。")


if __name__ == "__main__":
    main()
