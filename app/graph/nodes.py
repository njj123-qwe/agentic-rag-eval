"""LangGraph Nodes for Corrective RAG (Document Grader + Query Rewriter) and Self-RAG (Hallucination Grader)."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_llm
from app.graph.state import AgenticRAGState
from app.rag.retriever import HybridKnowledgeIndex, tokenize_mixed
from app.schemas import GroundedAnswer, HallucinationGrade, QueryRewrite, RelevanceGrade

CITATION_RE = re.compile(r"\[([A-Za-z0-9_#-]+)\]")

# Domain synonym/expansion hints for deterministic offline query rewriting
QUERY_EXPANSION_MAP: list[tuple[tuple[str, ...], str]] = [
    (("发版", "上线", "发布", "灰度"), "代码发布与灰度策略 Canary 流量 周五 生产发布"),
    (("密码", "密钥", "token", "凭证", "换一次"), "密钥管理与轮换周期 HashiCorp Vault 90天"),
    (("脱敏", "隐私", "手机号", "敏感"), "数据分级与脱敏要求 L4 AES-256-GCM 掩码"),
    (("故障", "宕机", "事故", "值班", "响应"), "On-Call 值班与事故响应 SLA P0 MTTA MTTR Postmortem"),
    (("限流", "熔断", "qps", "429"), "API 限流与熔断策略 令牌桶 免费版 企业版 Circuit Breaker"),
    (("缓存", "降级", "网关", "ttft", "deepseek"), "大模型推理网关与语义缓存 DeepSeek Qwen Redis 0.95"),
    (("住宿", "酒店", "差旅", "出差", "餐补", "机票"), "差旅住宿与餐补标准 一线城市 650 450 120"),
    (("年假", "休假", "加班", "调休"), "年假与调休规则 带薪年假 10天 15天 300%"),
    (("学习", "津贴", "买书", "报销额度"), "技术成长与学习津贴 4000元 发票"),
    (("锁表", "ddl", "分库", "慢sql", "索引"), "数据库变更规范 gh-ost 2000万行 全表扫描"),
    (("ssh", "堡垒机", "权限", "只读"), "零信任访问与权限最小化 堡垒机 MFA 4小时"),
    (("混合检索", "bm25", "rrf", "rerank"), "向量检索与 RAG 索引架构 Hybrid Search BM25 Dense RRF Reranker"),
]


def _deterministic_relevance_score(query: str, doc_content: str, doc_section: str) -> float:
    q_tokens = {t for t in tokenize_mixed(query) if len(t) >= 2} or set(tokenize_mixed(query))
    if not q_tokens:
        return 0.0
    doc_tokens = set(tokenize_mixed(doc_content))
    sec_tokens = set(tokenize_mixed(doc_section))
    overlap = len(q_tokens & doc_tokens) / len(q_tokens)
    sec_overlap = len(q_tokens & sec_tokens) / len(q_tokens)
    return min(1.0, 0.7 * overlap + 0.5 * sec_overlap)


def make_rag_nodes(index: HybridKnowledgeIndex) -> dict[str, Any]:
    """Bind RAG LangGraph nodes to a specific HybridKnowledgeIndex instance."""

    def retrieve_node(state: AgenticRAGState) -> dict:
        query = state["current_query"]
        mode = state.get("retrieval_mode", "hybrid_rerank")
        top_k = state.get("top_k", 4)
        chunks = index.search(query, mode=mode, top_k=top_k)
        docs = [c.model_dump() for c in chunks]
        return {
            "retrieved_docs": docs,
            "trace_steps": [f"retrieve({mode}): 检索到 {len(docs)} 条候选片段"],
        }

    def grade_documents_node(state: AgenticRAGState) -> dict:
        """Corrective RAG Grader: filter out irrelevant documents before generation."""
        query = state["current_query"]
        docs = state.get("retrieved_docs", [])
        llm = get_llm()

        relevant: list[dict[str, Any]] = []
        irrelevant_count = 0

        if llm is None:
            for doc in docs:
                rel_score = _deterministic_relevance_score(query, doc["content"], doc["section"])
                if rel_score >= 0.25 or doc.get("score", 0.0) >= 0.32:
                    doc_copy = dict(doc)
                    doc_copy["relevance_score"] = round(max(rel_score, doc.get("score", 0.0)), 4)
                    relevant.append(doc_copy)
                else:
                    irrelevant_count += 1
        else:
            grader_llm = llm.with_structured_output(RelevanceGrade)
            for doc in docs:
                grade: RelevanceGrade = grader_llm.invoke([
                    SystemMessage(content="你是严谨的检索相关性评估专家，判断文档片段是否能帮助回答用户问题。"),
                    HumanMessage(content=f"用户问题：{query}\n\n候选文档（{doc['doc_id']}）：\n{doc['content']}"),
                ])
                if grade.is_relevant and grade.score >= 0.45:
                    doc_copy = dict(doc)
                    doc_copy["relevance_score"] = round(grade.score, 4)
                    relevant.append(doc_copy)
                else:
                    irrelevant_count += 1

        return {
            "relevant_docs": relevant,
            "irrelevant_count": irrelevant_count,
            "trace_steps": [
                f"grade_documents: 通过 {len(relevant)} 条，过滤无关噪声 {irrelevant_count} 条"
            ],
        }

    def rewrite_query_node(state: AgenticRAGState) -> dict:
        """Corrective RAG Query Rewriter: reformulate low-recall queries with domain terminology."""
        original = state["question"]
        prev_query = state["current_query"]
        rewrite_count = state.get("rewrite_count", 0) + 1
        history = list(state.get("rewrite_history", []))
        llm = get_llm()

        if llm is None:
            q_lower = prev_query.lower()
            rewritten = prev_query
            strategy = "关键词语义扩展"
            for triggers, expansion in QUERY_EXPANSION_MAP:
                if any(t in q_lower for t in triggers):
                    rewritten = f"{original} {expansion}"
                    strategy = "命中领域同义词库扩展"
                    break
            if rewritten == prev_query:
                rewritten = f"{original} 规范 政策 标准 阈值"
        else:
            rewriter_llm = llm.with_structured_output(QueryRewrite)
            result: QueryRewrite = rewriter_llm.invoke([
                SystemMessage(
                    content="你是检索查询优化专家。原查询未能召回足够相关的企业文档，请将其改写为更清晰、包含专业术语的检索词。"
                ),
                HumanMessage(content=f"原始问题：{original}\n上一轮检索词：{prev_query}"),
            ])
            rewritten = result.rewritten_query
            strategy = result.strategy

        history.append(rewritten)
        return {
            "current_query": rewritten,
            "rewrite_count": rewrite_count,
            "rewrite_history": history,
            "trace_steps": [f"rewrite_query(#{rewrite_count}): {strategy} -> '{rewritten}'"],
        }

    def generate_answer_node(state: AgenticRAGState) -> dict:
        """Generate citation-grounded answer strictly from relevant retrieved chunks."""
        question = state["question"]
        docs = state.get("relevant_docs", [])
        prev_issue = state.get("hallucination_issue", "")
        llm = get_llm()

        if not docs:
            return {
                "answer": "知识库中未检索到与该问题直接相关的依据，为避免编造幻觉，暂无法给出确切回答。",
                "citations": [],
                "trace_steps": ["generate_answer: 无有效相关文档，触发安全拒答（防幻觉）"],
            }

        if llm is None:
            top_docs = docs[:2]
            citations = [d["doc_id"] for d in top_docs]
            summary_lines = []
            for d in top_docs:
                clean_body = d["content"].replace("\n", " ").strip()
                summary_lines.append(f"- 根据 {clean_body} [{d['doc_id']}]")
            answer = f"针对您的问题「{question}」，基于企业知识库检索结果：\n" + "\n".join(summary_lines)
            return {
                "answer": answer,
                "citations": citations,
                "trace_steps": [f"generate_answer: 基于 {len(top_docs)} 条证据生成带引用回答 {citations}"],
            }

        context_str = "\n\n".join(
            f"[{d['doc_id']}] ({d['source']} - {d['section']})\n{d['content']}" for d in docs
        )
        feedback_prompt = f"\n上一版回答存在幻觉问题，请务必修正：{prev_issue}" if prev_issue else ""
        gen_llm = llm.with_structured_output(GroundedAnswer)
        res: GroundedAnswer = gen_llm.invoke([
            SystemMessage(
                content=(
                    "你是严谨的企业知识问答助手。请**严格依据**提供的参考文档回答问题，"
                    "关键事实后必须附带 `[doc_id]` 引用标注；若文档未提及，请如实说明，严禁编造。"
                )
            ),
            HumanMessage(content=f"参考文档：\n{context_str}\n\n用户问题：{question}{feedback_prompt}"),
        ])
        return {
            "answer": res.answer,
            "citations": res.citations,
            "trace_steps": [f"generate_answer: 生成带引用回答 {res.citations}"],
        }

    def check_hallucination_node(state: AgenticRAGState) -> dict:
        """Self-RAG Groundedness / Hallucination Grader."""
        docs = state.get("relevant_docs", [])
        answer = state.get("answer", "")
        retries = state.get("generation_retries", 0)
        llm = get_llm()

        if not docs:
            # Safe refusal is always grounded (no hallucinated facts)
            return {
                "is_grounded": True,
                "faithfulness_score": 1.0,
                "hallucination_issue": "",
                "trace_steps": ["check_hallucination: 安全拒答通过忠实度校验 (1.00)"],
            }

        valid_ids = {d["doc_id"] for d in docs}
        cited_ids = set(CITATION_RE.findall(answer)) | set(state.get("citations", []))

        if llm is None:
            invalid_citations = cited_ids - valid_ids
            context_tokens = set()
            for d in docs:
                context_tokens.update(t for t in tokenize_mixed(d["content"]) if len(t) >= 2)
            answer_tokens = {t for t in tokenize_mixed(answer) if len(t) >= 2}
            overlap = len(answer_tokens & context_tokens) / max(1, len(answer_tokens))

            if invalid_citations:
                return {
                    "is_grounded": False,
                    "faithfulness_score": 0.2,
                    "hallucination_issue": f"引用了不存在的文档 ID: {sorted(invalid_citations)}",
                    "generation_retries": retries + 1,
                    "trace_steps": [f"check_hallucination: 未通过（非法引用 {sorted(invalid_citations)}）"],
                }

            score = round(min(1.0, 0.4 + 0.8 * overlap), 4)
            is_grounded = bool(cited_ids & valid_ids) and score >= 0.65
            issue = "" if is_grounded else "回答缺少有效引用或与检索证据重合度不足。"
            return {
                "is_grounded": is_grounded,
                "faithfulness_score": score,
                "hallucination_issue": issue,
                "generation_retries": retries if is_grounded else retries + 1,
                "trace_steps": [f"check_hallucination: {'通过' if is_grounded else '未通过'} (faithfulness={score})"],
            }

        context_str = "\n\n".join(f"[{d['doc_id']}]\n{d['content']}" for d in docs)
        checker_llm = llm.with_structured_output(HallucinationGrade)
        grade: HallucinationGrade = checker_llm.invoke([
            SystemMessage(content="你是幻觉检测专家，请核查回答中的每一项事实是否完全由参考文档支撑。"),
            HumanMessage(content=f"参考文档：\n{context_str}\n\n待核查回答：\n{answer}"),
        ])
        return {
            "is_grounded": grade.is_grounded,
            "faithfulness_score": round(grade.faithfulness_score, 4),
            "hallucination_issue": grade.issue,
            "generation_retries": retries if grade.is_grounded else retries + 1,
            "trace_steps": [
                f"check_hallucination: {'通过' if grade.is_grounded else '未通过'} (faithfulness={grade.faithfulness_score:.2f})"
            ],
        }

    return {
        "retrieve": retrieve_node,
        "grade_documents": grade_documents_node,
        "rewrite_query": rewrite_query_node,
        "generate_answer": generate_answer_node,
        "check_hallucination": check_hallucination_node,
    }
