"""Configuration and OpenAI-compatible LLM / Embedding factories."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.1
    embedding_api_key: str = ""
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_model: str = "text-embedding-v3"
    checkpoint_db_path: str = "rag_checkpoints.db"

    @property
    def has_live_llm(self) -> bool:
        return bool(self.llm_api_key)

    @property
    def has_live_embedding(self) -> bool:
        return bool(self.embedding_api_key)


def get_settings() -> Settings:
    return Settings(
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").strip(),
        llm_model=os.getenv("LLM_MODEL", "deepseek-chat").strip(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
        embedding_base_url=os.getenv(
            "EMBEDDING_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-v3").strip(),
        checkpoint_db_path=os.getenv("CHECKPOINT_DB_PATH", "rag_checkpoints.db").strip(),
    )


def get_llm() -> ChatOpenAI | None:
    """Return an OpenAI-compatible ChatOpenAI client, or None for local mock mode."""
    settings = get_settings()
    if not settings.has_live_llm:
        return None
    return ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
    )


def get_embeddings() -> OpenAIEmbeddings | None:
    """Return an OpenAI-compatible Embeddings client, or None for local dense vector fallback."""
    settings = get_settings()
    if not settings.has_live_embedding:
        return None
    return OpenAIEmbeddings(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
    )
