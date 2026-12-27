"""Typed configuration loaded from ``config.yaml``."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def _load_env_file(path: Path = Path.home() / "pravenc.env") -> None:
    """Load ``KEY=VALUE`` lines from ``~/pravenc.env`` into the environment.

    Keeps secrets like ``OPENROUTER_API_KEY`` out of the repo and out of shell
    history. A real exported variable always wins over the file (``setdefault``),
    and a missing file is silently fine — the file is optional, not required.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


# Run at import time: every entry point (ask.py, generate.py, app.py) imports
# this module first, so the environment is populated before anything reads
# os.environ.get(cfg.llm.api_key_env, ...).
_load_env_file()

# Sensible starting candidates. OpenRouter's catalog changes weekly, so treat
# these as a starting point and verify with `pravenc-ask models` (which lists
# what's actually live for your key). Qwen leads for Russian; Gemma and
# DeepSeek are strong alternates.
DEFAULT_MODELS = [
    "qwen/qwen3.6-27b",
    "qwen/qwen3-next-80b-a3b-instruct",
    "google/gemma-4-31b-it",
    "deepseek/deepseek-v3",
    "meta-llama/llama-3.3-70b-instruct",
]


@dataclass
class RetrievalConfig:
    hybrid_limit: int = 40          # candidates pulled from Qdrant (fast)
    rerank_candidates: int = 20     # how many of those the cross-encoder scores (slow on CPU)
    top_n: int = 5                  # sections finally handed to the LLM
    use_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    exclude_section_types: list[str] = field(default_factory=lambda: ["sources", "literature"])
    search_books: bool = True       # also search the books, if they are indexed


@dataclass
class LLMConfig:
    provider: str = "openrouter"          # "openrouter" (any OpenAI-compatible host) | "ollama"
    model: str = "qwen/qwen3.6-27b"       # active model; a slug from `pravenc-ask models`
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))  # picker/compare set
    # OpenAI-compatible host (OpenRouter by default; swap api_base for DeepInfra/Together/etc.)
    api_base: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    # Local Ollama (used only when provider == "ollama")
    ollama_url: str = "http://localhost:11434"
    num_ctx: int = 16384            # context hint; for Ollama it also prevents silent truncation
    temperature: float = 0.2
    request_timeout: float = 900.0
    citation_chunk_size: int = 1024


@dataclass
class Config:
    corpus_dir: Path
    qdrant_url: str
    collection: str
    embed_model: str
    dense_dim: int
    batch_size: int
    max_tokens: int
    overlap_tokens: int
    qdrant_timeout: float = 30.0    # httpx default (5s) is too short for on-disk-payload hybrid queries
    section_types: dict[str, str] = field(default_factory=dict)
    books_dir: Path | None = None   # optional second corpus (books.py)
    books_collection: str = "azbuka"
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "Config":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        chunking = data.get("chunking", {})
        r = data.get("retrieval", {})
        l = data.get("llm", {})
        b = data.get("books") or {}
        return cls(
            corpus_dir=Path(data["corpus_dir"]).expanduser(),
            qdrant_url=data.get("qdrant_url", "http://localhost:6333"),
            collection=data.get("collection", "pravenc"),
            embed_model=data.get("embed_model", "BAAI/bge-m3"),
            dense_dim=int(data.get("dense_dim", 1024)),
            batch_size=int(data.get("batch_size", 16)),
            max_tokens=int(chunking.get("max_tokens", 512)),
            overlap_tokens=int(chunking.get("overlap_tokens", 64)),
            qdrant_timeout=float(data.get("qdrant_timeout", 30.0)),
            section_types=data.get("section_types") or {},
            books_dir=Path(b["dir"]).expanduser() if b.get("dir") else None,
            books_collection=b.get("collection", "azbuka"),
            retrieval=RetrievalConfig(
                hybrid_limit=int(r.get("hybrid_limit", 40)),
                rerank_candidates=int(r.get("rerank_candidates", 20)),
                top_n=int(r.get("top_n", 5)),
                use_reranker=bool(r.get("use_reranker", True)),
                reranker_model=r.get("reranker_model", "BAAI/bge-reranker-v2-m3"),
                exclude_section_types=list(
                    r.get("exclude_section_types", ["sources", "literature"])
                ),
                search_books=bool(r.get("search_books", True)),
            ),
            llm=LLMConfig(
                provider=l.get("provider", "openrouter"),
                model=l.get("model", "qwen/qwen3.6-27b"),
                models=list(l.get("models") or DEFAULT_MODELS),
                api_base=l.get("api_base", "https://openrouter.ai/api/v1"),
                api_key_env=l.get("api_key_env", "OPENROUTER_API_KEY"),
                ollama_url=l.get("ollama_url", "http://localhost:11434"),
                num_ctx=int(l.get("num_ctx", 16384)),
                temperature=float(l.get("temperature", 0.2)),
                request_timeout=float(l.get("request_timeout", 900.0)),
                citation_chunk_size=int(l.get("citation_chunk_size", 1024)),
            ),
        )
