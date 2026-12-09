"""Market-Standard Commercial AI Workspace UI (ChatGPT / Perplexity / Claude Enterprise Style)."""

from __future__ import annotations

import html
import json
import re
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import altair as alt
import pandas as pd
import streamlit as st

from app.graph.builder import (
    build_agentic_rag_graph,
    create_sqlite_checkpointer,
    make_initial_rag_state,
)
from app.rag.retriever import HybridKnowledgeIndex
from eval.evaluator import run_ablation_benchmark

st.set_page_config(
    page_title="Lumina AI · 企业知识助手",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

MARKET_UI_CSS = """
<style>
:root {
    --bg: #FFFFFF;
    --sidebar-bg: #F9F9FB;
    --surface: #FFFFFF;
    --subtle: #F4F5F7;
    --ink: #111827;
    --secondary: #6B7280;
    --muted: #9CA3AF;
    --accent: #0071E3;
    --accent-soft: rgba(0, 113, 227, 0.08);
    --green: #15803D;
    --border: #E5E7EB;
}

html, body, [class*="css"], .stApp {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC",
                 "Hiragino Sans GB", "Microsoft YaHei", sans-serif !important;
    color: var(--ink) !important;
    background-color: var(--bg) !important;
    -webkit-font-smoothing: antialiased;
}

/* Hide Streamlit developer chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.85) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid #F3F4F6;
}

/* Main content centered like ChatGPT / Claude / Kimi */
.block-container {
    max-width: 820px !important;
    padding-top: 2rem !important;
    padding-bottom: 6.5rem !important;
}

/* ===== Left Sidebar (ChatGPT / Kimi Style) ===== */
section[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border) !important;
    width: 268px !important;
}
section[data-testid="stSidebar"] .block-container {
    padding: 1.25rem 1rem !important;
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 6px 16px 6px;
}
.sb-logo {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: linear-gradient(135deg, #0071E3 0%, #4F46E5 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.sb-title {
    font-size: 16px;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.02em;
}
.sb-section-label {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted);
    letter-spacing: 0.04em;
    padding: 14px 8px 6px 8px;
}

/* Sidebar buttons */
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left !important;
    justify-content: flex-start !important;
    border-radius: 10px !important;
    padding: 0.5rem 0.85rem !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    background: transparent !important;
    color: #374151 !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
    transition: all 0.15s ease !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #EFEFF4 !important;
    color: var(--ink) !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: #FFFFFF !important;
    color: var(--ink) !important;
    border: 1px solid var(--border) !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
    justify-content: center !important;
    font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
    border-color: #D1D5DB !important;
    background: #F9FAFB !important;
}

.sb-footer {
    margin-top: 24px;
    padding: 12px;
    border-radius: 12px;
    background: #FFFFFF;
    border: 1px solid var(--border);
    font-size: 12px;
    color: var(--secondary);
}

/* ===== Welcome Empty State (Claude / Kimi Style) ===== */
.welcome-wrap {
    text-align: center;
    padding: 48px 0 32px 0;
}
.welcome-icon {
    width: 48px;
    height: 48px;
    margin: 0 auto 18px auto;
    border-radius: 14px;
    background: linear-gradient(135deg, #0071E3 0%, #4F46E5 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 8px 24px rgba(0, 113, 227, 0.22);
}
.welcome-h1 {
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--ink);
    margin: 0 0 8px 0;
}
.welcome-sub {
    font-size: 15px;
    color: var(--secondary);
    margin: 0;
}

/* Prompt Suggestion Cards */
.stButton > button {
    border-radius: 14px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    padding: 0.72rem 1rem !important;
    background: #FFFFFF !important;
    color: #1F2937 !important;
    border: 1px solid var(--border) !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02) !important;
    transition: all 0.18s ease !important;
}
.stButton > button:hover {
    border-color: #0071E3 !important;
    background: #F8FBFF !important;
    color: #0071E3 !important;
}
button[data-testid="stBaseButton-primary"] {
    background: #0071E3 !important;
    color: #FFFFFF !important;
    border: none !important;
}
button[data-testid="stBaseButton-primary"]:hover {
    background: #0066CC !important;
    color: #FFFFFF !important;
}

/* ===== Chat Bubbles (ChatGPT / Perplexity Style) ===== */
.msg-user-row {
    display: flex;
    justify-content: flex-end;
    margin: 18px 0 14px 0;
}
.msg-user-bubble {
    background: #F3F4F6;
    color: var(--ink);
    padding: 12px 18px;
    border-radius: 20px 20px 6px 20px;
    max-width: 78%;
    font-size: 15px;
    line-height: 1.6;
}

.msg-ai-row {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    margin: 10px 0 24px 0;
}
.msg-ai-avatar {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: linear-gradient(135deg, #0071E3 0%, #4F46E5 100%);
    color: #FFFFFF;
    font-size: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 2px;
}
.msg-ai-body {
    flex: 1;
    min-width: 0;
}
.msg-ai-meta {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
}
.msg-ai-name {
    font-size: 13.5px;
    font-weight: 600;
    color: var(--ink);
}
.msg-verified {
    font-size: 11.5px;
    font-weight: 500;
    color: var(--green);
    background: #ECFDF5;
    padding: 2px 8px;
    border-radius: 999px;
}
.msg-ai-text {
    font-size: 15.2px;
    line-height: 1.78;
    color: #1F2937;
}

/* Perplexity-style horizontal source cards */
.src-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 10px;
    margin-top: 14px;
}
.src-card {
    background: #F9FAFB;
    border: 1px solid #ECEEF2;
    border-radius: 12px;
    padding: 10px 12px;
    transition: border-color 0.15s ease;
}
.src-card:hover {
    border-color: #CBD5E1;
}
.src-card-top {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--accent);
    margin-bottom: 3px;
}
.src-card-sec {
    font-size: 12.5px;
    font-weight: 500;
    color: #374151;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Bottom Chat Input Polish */
div[data-testid="stChatInput"] {
    max-width: 820px !important;
    margin: 0 auto !important;
}
div[data-testid="stChatInput"] > div {
    border-radius: 16px !important;
    border: 1px solid #D1D5DB !important;
    background: #FFFFFF !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06) !important;
}
div[data-testid="stChatInput"] textarea {
    color: #111827 !important;
    font-size: 15px !important;
}

/* Knowledge & Quality Cards */
.doc-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin: 16px 0 22px 0;
}
.doc-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
}
.doc-card-title {
    font-size: 15px;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 4px;
}
.doc-card-sub {
    font-size: 12.5px;
    color: var(--secondary);
    line-height: 1.5;
}
.kpi-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin: 16px 0 22px 0;
}
.kpi-card {
    background: #F9FAFB;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
}
.kpi-num {
    font-size: 28px;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.02em;
}
.kpi-label {
    font-size: 12.5px;
    color: var(--secondary);
    margin-top: 4px;
}
</style>
"""

DOC_TITLES = {
    "engineering_handbook.md": "研发工程与发布规范手册",
    "security_policy.md": "企业信息安全与合规策略",
    "api_architecture.md": "微服务与 AI 网关架构说明",
    "hr_benefits.md": "员工休假与差旅报销制度",
}


@st.cache_resource
def get_rag_resources():
    index = HybridKnowledgeIndex.from_directory(ROOT_DIR / "data" / "knowledge_base")
    graph = build_agentic_rag_graph(index, checkpointer=create_sqlite_checkpointer())
    return index, graph


def _friendly_title(source: str) -> str:
    return DOC_TITLES.get(source, source)


def _format_clean_answer(raw_answer: str, relevant_docs: list[dict]) -> str:
    if not relevant_docs:
        return "抱歉，当前企业知识库中暂未收录与该问题直接相关的制度条款。建议联系相关业务负责人确认，或在左侧「知识库管理」中补充文档。"
    if raw_answer.startswith("针对您的问题"):
        parts = []
        for idx, doc in enumerate(relevant_docs[:2], start=1):
            body = doc["content"].split("\n", 1)[-1].strip()
            parts.append(f"**{doc['section']}** [{idx}]：{body}")
        return "\n\n".join(parts)
    return raw_answer


def _init_session_state() -> None:
    if "page" not in st.session_state:
        st.session_state.page = "chat"
    if "conversations" not in st.session_state:
        cid = f"c-{uuid.uuid4().hex[:6]}"
        st.session_state.conversations = {cid: {"title": "新对话", "messages": []}}
        st.session_state.active_cid = cid


def _ask_and_append(graph, prompt: str) -> None:
    cid = st.session_state.active_cid
    conv = st.session_state.conversations[cid]
    if not conv["messages"]:
        conv["title"] = prompt[:16] + ("..." if len(prompt) > 16 else "")

    conv["messages"].append({"role": "user", "content": prompt})
    result = graph.invoke(
        make_initial_rag_state(prompt, retrieval_mode="hybrid_rerank", top_k=4),
        config={"configurable": {"thread_id": f"{cid}-{len(conv['messages'])}"}},
    )
    rel_docs = result.get("relevant_docs", [])
    clean_answer = _format_clean_answer(result.get("answer", ""), rel_docs)
    conv["messages"].append({
        "role": "assistant",
        "content": clean_answer,
        "verified": bool(rel_docs and result.get("is_grounded")),
        "sources": rel_docs[:3],
    })


def render_sidebar(index: HybridKnowledgeIndex) -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <div class="sb-logo">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2">
                        <path d="M12 2L14.8 9.2L22 12L14.8 14.8L12 22L9.2 14.8L2 12L9.2 9.2L12 2Z"/>
                    </svg>
                </div>
                <span class="sb-title">Lumina AI</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("＋  新建对话", type="primary", use_container_width=True):
            cid = f"c-{uuid.uuid4().hex[:6]}"
            st.session_state.conversations[cid] = {"title": "新对话", "messages": []}
            st.session_state.active_cid = cid
            st.session_state.page = "chat"
            st.rerun()

        st.markdown("<div class='sb-section-label'>工作台</div>", unsafe_allow_html=True)
        if st.button("💬  智能问答", use_container_width=True):
            st.session_state.page = "chat"
            st.rerun()
        if st.button("📚  知识库管理", use_container_width=True):
            st.session_state.page = "kb"
            st.rerun()
        if st.button("📊  质量报告", use_container_width=True):
            st.session_state.page = "quality"
            st.rerun()

        st.markdown("<div class='sb-section-label'>最近对话</div>", unsafe_allow_html=True)
        for cid, conv in reversed(list(st.session_state.conversations.items())):
            prefix = "● " if cid == st.session_state.active_cid and st.session_state.page == "chat" else ""
            if st.button(f"{prefix}{conv['title']}", key=f"conv_{cid}", use_container_width=True):
                st.session_state.active_cid = cid
                st.session_state.page = "chat"
                st.rerun()

        doc_count = len({c.source for c in index.chunks})
        st.markdown(
            f"""
            <div class="sb-footer">
                <div style="font-weight:600;color:#111827;margin-bottom:2px;">企业知识空间</div>
                <div>已同步 {doc_count} 份制度文档 · 内网加密</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_chat_page(graph) -> None:
    conv = st.session_state.conversations[st.session_state.active_cid]
    messages = conv["messages"]

    if not messages:
        st.markdown(
            """
            <div class="welcome-wrap">
                <div class="welcome-icon">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2">
                        <path d="M12 2L14.8 9.2L22 12L14.8 14.8L12 22L9.2 14.8L2 12L9.2 9.2L12 2Z"/>
                    </svg>
                </div>
                <h1 class="welcome-h1">你好，有什么可以帮你？</h1>
                <p class="welcome-sub">基于企业内部制度与技术文档实时检索，回答均附带原文溯源</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        suggestions = [
            ("差旅住宿与餐补标准是多少？", "一线城市出差酒店报销上限是多少？每天餐补多少？"),
            ("周五下午可以发版上线吗？", "周五下午五点能随便发版上线吗？"),
            ("P0 级事故响应 SLA 要求？", "P0 级事故的 MTTA 和 MTTR 要求分别是多久？"),
            ("AI 网关故障降级与缓存策略？", "AI 网关主模型挂了会降级到什么模型？语义缓存阈值是多少？"),
        ]
        c1, c2 = st.columns(2)
        for i, (label, prompt) in enumerate(suggestions):
            target_col = c1 if i % 2 == 0 else c2
            with target_col:
                if st.button(label, key=f"sug_{i}", use_container_width=True):
                    _ask_and_append(graph, prompt)
                    st.rerun()
    else:
        for idx, msg in enumerate(messages):
            if msg["role"] == "user":
                st.markdown(
                    f"""
                    <div class="msg-user-row">
                        <div class="msg-user-bubble">{html.escape(msg['content'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                ans_html = html.escape(msg["content"]).replace("\n\n", "<br><br>").replace("\n", "<br>")
                ans_html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", ans_html)
                verified_html = "<span class='msg-verified'>✓ 来源已核验</span>" if msg.get("verified") else ""

                sources = msg.get("sources", [])
                src_html = ""
                if sources:
                    cards = []
                    for s_idx, s in enumerate(sources, start=1):
                        cards.append(
                            f"""
                            <div class="src-card">
                                <div class="src-card-top">[{s_idx}] {html.escape(_friendly_title(s['source']))}</div>
                                <div class="src-card-sec">{html.escape(s['section'])}</div>
                            </div>
                            """
                        )
                    src_html = f"<div class='src-grid'>{''.join(cards)}</div>"

                st.markdown(
                    f"""
                    <div class="msg-ai-row">
                        <div class="msg-ai-avatar">✦</div>
                        <div class="msg-ai-body">
                            <div class="msg-ai-meta">
                                <span class="msg-ai-name">Lumina 助手</span>
                                {verified_html}
                            </div>
                            <div class="msg-ai-text">{ans_html}</div>
                            {src_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if sources:
                    with st.expander("查看原文摘录"):
                        for s_idx, s in enumerate(sources, start=1):
                            body = s["content"].split("\n", 1)[-1].strip()
                            st.markdown(f"**[{s_idx}] {_friendly_title(s['source'])} · {s['section']}**\n\n{body}")

    # Native ChatGPT / Kimi style bottom-docked input
    user_input = st.chat_input("给 Lumina 发消息，询问公司制度、研发规范或安全政策...")
    if user_input and user_input.strip():
        _ask_and_append(graph, user_input.strip())
        st.rerun()


def render_kb_page(index: HybridKnowledgeIndex) -> None:
    st.markdown("### 企业知识库")
    st.caption("管理当前已授权检索的企业制度与技术文档，新上传文档即时生效。")

    sources_map: dict[str, list[str]] = {}
    for c in index.chunks:
        sources_map.setdefault(c.source, []).append(c.section)

    cards = []
    for src, secs in sources_map.items():
        sec_str = " · ".join(dict.fromkeys(secs))
        cards.append(
            f"""
            <div class="doc-card">
                <div class="doc-card-title">{html.escape(_friendly_title(src))}</div>
                <div class="doc-card-sub">{html.escape(sec_str)}</div>
            </div>
            """
        )
    st.markdown(f"<div class='doc-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)

    st.markdown("#### 导入新文档")
    uploaded = st.file_uploader("拖拽或选择 Markdown / TXT 文件", type=["md", "txt"])
    if uploaded is not None:
        text = uploaded.read().decode("utf-8", errors="ignore")
        if st.button(f"确认导入「{uploaded.name}」", type="primary"):
            index.add_markdown(text, source=uploaded.name)
            st.success(f"「{uploaded.name}」已成功同步至知识库。")
            st.rerun()

    with st.expander("在线新建文本制度"):
        doc_name = st.text_input("文档名称", value="远程办公规范.md")
        doc_body = st.text_area(
            "正文内容",
            value="## 远程办公规范\n研发团队每周三支持全员远程办公（WFH），需提前 1 天在日历标注并保持在线响应。",
            height=130,
        )
        if st.button("保存并生效", type="primary"):
            index.add_markdown(doc_body, source=doc_name)
            st.success(f"「{doc_name}」已保存。")
            st.rerun()


def render_quality_page() -> None:
    st.markdown("### 服务质量报告")
    st.caption("定期基于企业标准问答集评估检索准确度与防幻觉拦截能力。")

    bench_file = ROOT_DIR / "eval" / "benchmark_results.json"
    if not bench_file.exists():
        results = run_ablation_benchmark(
            kb_dir=ROOT_DIR / "data" / "knowledge_base",
            dataset_path=ROOT_DIR / "eval" / "golden_dataset.json",
        )
        bench_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    data = json.loads(bench_file.read_text(encoding="utf-8"))
    df = pd.DataFrame(data)
    prod = df.iloc[-1]

    st.markdown(
        f"""
        <div class="kpi-row">
            <div class="kpi-card">
                <div class="kpi-num">{prod['recall_at_3']:.0%}</div>
                <div class="kpi-label">核心制度召回率</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-num">{prod['faithfulness']:.1%}</div>
                <div class="kpi-label">答案事实忠实度</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-num">{prod['refusal_accuracy']:.0%}</div>
                <div class="kpi-label">越界问题防幻觉拦截</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    short_labels = {
        "1. Naive BM25 Only": "关键词检索",
        "2. Naive Dense Vector Only": "语义向量",
        "3. Hybrid RRF (BM25 + Dense)": "混合检索",
        "4. Full Agentic RAG (Hybrid + Rerank + Corrective + Self-RAG)": "Lumina 引擎",
    }
    plot_df = df.copy()
    plot_df["方案"] = plot_df["config_name"].map(lambda x: short_labels.get(x, x))
    melted = plot_df.melt(
        id_vars=["方案"],
        value_vars=["mrr", "faithfulness", "refusal_accuracy"],
        var_name="指标",
        value_name="得分",
    )
    melted["指标"] = melted["指标"].map({
        "mrr": "排序精度",
        "faithfulness": "事实忠实度",
        "refusal_accuracy": "防幻觉拦截",
    })

    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=24)
        .encode(
            x=alt.X("方案:N", sort=["关键词检索", "语义向量", "混合检索", "Lumina 引擎"], axis=alt.Axis(labelAngle=0, title=None)),
            xOffset="指标:N",
            y=alt.Y("得分:Q", scale=alt.Scale(domain=[0, 1.05]), axis=alt.Axis(format="%", title=None)),
            color=alt.Color(
                "指标:N",
                scale=alt.Scale(range=["#0071E3", "#16A34A", "#7C3AED"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["方案", "指标", alt.Tooltip("得分:Q", format=".1%")],
        )
        .properties(height=300)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#F3F4F6", domainColor="#E5E7EB", labelColor="#374151")
    )
    st.altair_chart(chart, use_container_width=True)

    if st.button("重新运行评测"):
        results = run_ablation_benchmark(
            kb_dir=ROOT_DIR / "data" / "knowledge_base",
            dataset_path=ROOT_DIR / "eval" / "golden_dataset.json",
        )
        bench_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        st.rerun()


def main() -> None:
    st.markdown(MARKET_UI_CSS, unsafe_allow_html=True)
    _init_session_state()
    index, graph = get_rag_resources()

    render_sidebar(index)

    page = st.session_state.page
    if page == "kb":
        render_kb_page(index)
    elif page == "quality":
        render_quality_page()
    else:
        render_chat_page(graph)


if __name__ == "__main__":
    main()
