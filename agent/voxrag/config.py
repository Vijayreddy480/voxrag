"""All settings come from environment variables; see .env.example."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    asr_url: str
    asr_language: str | None
    llm_base_url: str
    llm_model: str
    tts_base_url: str
    tts_model: str
    tts_voice: str
    docs_dir: Path
    index_dir: Path
    embed_model: str
    rerank_model: str | None
    top_k: int
    guard_base_url: str | None
    guard_model: str

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            asr_url=_env("ASR_URL", "http://localhost:8000"),
            asr_language=_env("ASR_LANGUAGE") or None,
            llm_base_url=_env("LLM_BASE_URL", "http://localhost:11434/v1"),
            llm_model=_env("LLM_MODEL", "qwen3:8b"),
            tts_base_url=_env("TTS_BASE_URL", "http://localhost:8880/v1"),
            tts_model=_env("TTS_MODEL", "kokoro"),
            tts_voice=_env("TTS_VOICE", "af_heart"),
            docs_dir=Path(_env("DOCS_DIR", "data/docs")),
            index_dir=Path(_env("INDEX_DIR", "data/index")),
            embed_model=_env("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
            rerank_model=_env("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2") or None,
            top_k=int(_env("TOP_K", "4")),
            guard_base_url=_env("GUARD_BASE_URL") or None,
            guard_model=_env("GUARD_MODEL", "Qwen/Qwen3Guard-Gen-0.6B"),
        )
