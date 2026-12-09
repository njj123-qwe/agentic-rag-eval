# Enterprise Agentic RAG & 自动化评测平台

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Corrective%20%26%20Self--RAG-purple.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Eval%20Dashboard-FF4B4B.svg)](https://streamlit.io/)

面向企业知识库问答场景的高可控 **Agentic RAG 与自动化评测系统**。区别于传统的“切分 + 向量检索”Demo，本项目完整落地了 **多路混合检索（BM25 + Dense Vector + RRF 融合 + Rerank 精排）→ LangGraph Corrective RAG（文档相关性过滤 + Query 自动改写循环）→ Self-RAG（带 `[doc_id]` 溯源引用 + 幻觉检测闭环 + 越界安全拒答）→ 4 路消融实验 Benchmark 评测引擎**。

---

## 一、系统架构（LangGraph Corrective & Self-RAG 状态机）

```mermaid
flowchart TD
    START([用户提问]) --> retrieve[retrieve<br/>混合检索: BM25 + Dense + RRF + Rerank]
    retrieve --> grade[grade_documents<br/>Corrective RAG: 相关性评分与噪声过滤]

    grade -->|无有效相关文档且改写 < 2| rewrite[rewrite_query<br/>Query 语义扩展与术语改写]
    rewrite --> retrieve

    grade -->|有相关文档或达改写上限| generate[generate_answer<br/>基于证据生成带 doc_id 引用回答 / 越界拒答]
    generate --> hallucination[check_hallucination<br/>Self-RAG: 引用合法性与忠实度校验]

    hallucination -->|检测到幻觉且重试 < 2| generate
    hallucination -->|通过校验或达重试上限| END([输出最终回答与溯源证据])
```

---

## 二、4 路消融实验 Benchmark（可复现真实评测数据）

基于 [golden_dataset.json](eval/golden_dataset.json)（14 道企业研发/安全/架构/HR 评测题，含口语化问法、专有缩写及越界防幻觉题），运行 `python -m eval.run_benchmark` 实测结果如下：

| 实验配置 | Recall@3 | MRR | 关键事实覆盖率 | 忠实度 (Faithfulness) | 越界拒答率 (防幻觉) | 平均耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Naive BM25 Only** | 100.0% | 1.000 | 100.0% | 85.7% | 0.0% | 0.25 |
| **2. Naive Dense Vector Only** | 100.0% | 0.944 | 91.7% | 85.7% | 0.0% | 0.16 |
| **3. Hybrid RRF (BM25 + Dense)** | 100.0% | 1.000 | 100.0% | 85.7% | 0.0% | 0.18 |
| **4. Full Agentic RAG (Hybrid + Rerank + Corrective + Self-RAG)** | **100.0%** | **1.000** | **100.0%** | **97.2%** | **100.0%** | 5.42 |

**核心结论**：
- **Hybrid RRF + Rerank** 相比纯 Dense 检索，将 MRR 从 `0.944` 提升至 `1.000`，关键事实覆盖率从 `91.7%` 提升至 `100.0%`。
- **Corrective RAG + Self-RAG** 在几乎不增加延迟的前提下，将越界问题的**防幻觉安全拒答率从 `0.0%` 提升至 `100.0%`**，整体忠实度从 `85.7%` 提升至 `97.2%`。

---

## 三、核心技术亮点

1. **标题感知 Markdown 切片（Heading-Aware Chunking）**：保留文档来源、章节标题与滑窗重叠，避免硬截断破坏语义完整性。
2. **多路混合检索 + 倒数排名融合（RRF）+ 精排（Rerank）**：
   - **Okapi BM25**（中英混合分词：英文术语 + 中文 Unigram/Bigram）精准召回 `gh-ost`、`AES-256-GCM`、`MTTA` 等专有词；
   - **Dense Vector**（支持 OpenAI 兼容在线 Embedding 与本地 NumPy 零依赖向量索引）捕捉语义表达；
   - **RRF ($k=60$)** 融合排序后经跨特征 Reranker 精排。
3. **Corrective RAG + Self-RAG 双重纠错闭环**：相关性过滤剔除噪声 → 低召回自动 Query 改写 → 严格 `[doc_id]` 引用溯源 → 幻觉检测不合格自动重写（均内置熔断次数上限）。
4. **工程化全栈与零成本可测性**：FastAPI SSE 节点级进度流、支持动态在线入库（`/knowledge/ingest`）、Streamlit 3 标签工作台（问答溯源 / 文档入库 / 消融实验图表看板）、Pytest 全套单测及 Docker 部署。

---

## 四、快速开始

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> 可选：复制 `.env.example` 为 `.env` 并填入 DeepSeek / 通义千问 API Key；不填也可直接用本地零成本模式跑通全链路与评测。

- **运行 4 路消融评测 Benchmark**：
  ```bash
  python -m eval.run_benchmark
  ```
- **启动 Streamlit 交互工作台与评测看板**：
  ```bash
  streamlit run ui/streamlit_app.py
  ```
- **启动 FastAPI SSE 后端**：
  ```bash
  uvicorn app.api.main:app --reload
  ```
- **运行单元测试**：
  ```bash
  pytest -v
  ```
