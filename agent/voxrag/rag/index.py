"""Hybrid retrieval: BM25 keywords + dense vectors, fused with reciprocal rank
fusion (RRF), then reordered by a cross-encoder.

Why both: BM25 finds exact terms (form numbers, names, amounts) that embeddings
blur; embeddings find paraphrases ("when can I get my room" vs "check-in") that
keywords miss. RRF combines the two rankings without having to calibrate their
very different score scales.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunker import Chunk
from .models import Embedder, Reranker

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it me my of on or the to what when where which who why"
    " will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridIndex:
    VERSION = 1

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder, reranker: Reranker | None = None):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker
        self._bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks]) if chunks else None

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder, reranker: Reranker | None = None) -> HybridIndex:
        vectors = embedder.embed_documents([c.search_text for c in chunks]) if chunks else np.zeros((0, 1), np.float32)
        return cls(chunks, vectors, embedder, reranker)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"version": self.VERSION, "embedder": self.embedder.name, "chunks": [asdict(c) for c in self.chunks]}
        (folder / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        np.save(folder / "vectors.npy", self.vectors)

    @classmethod
    def load(cls, folder: Path, embedder: Embedder, reranker: Reranker | None = None) -> HybridIndex:
        meta = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        if meta.get("version") != cls.VERSION:
            raise ValueError("index format changed; rebuild it with `python -m voxrag.ingest`")
        if meta["embedder"] != embedder.name:
            # Vectors from one model are meaningless to another; refuse instead of returning noise.
            raise ValueError(f"index was built with {meta['embedder']!r} but {embedder.name!r} is loaded; rebuild it")
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, np.load(folder / "vectors.npy"), embedder, reranker)

    def search(self, query: str, k: int = 4, candidates: int = 20, rerank_top: int = 10, rrf_k: int = 60) -> list[Hit]:
        if not self.chunks or not query.strip():
            return []
        n = len(self.chunks)

        tokens = tokenize(query)
        bm25_scores = self._bm25.get_scores(tokens) if tokens else np.zeros(n)
        bm25_order = [int(i) for i in np.argsort(-bm25_scores, kind="stable") if bm25_scores[i] > 0][:candidates]

        dense_scores = self.vectors @ self.embedder.embed_query(query)
        dense_order = [int(i) for i in np.argsort(-dense_scores, kind="stable")[:candidates]]

        fused: dict[int, float] = {}
        for order in (bm25_order, dense_order):
            for rank, i in enumerate(order):
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
        pool = sorted(fused, key=lambda i: fused[i], reverse=True)[:candidates]

        if self.reranker is not None and pool:
            # The cross-encoder is the slowest step (about 0.3 s on a laptop CPU for 10
            # passages), so only the best of the fused list is rescored.
            pool = pool[:rerank_top]
            scores = self.reranker.score(query, [self.chunks[i].search_text for i in pool])
            ranked = sorted(zip(pool, scores, strict=True), key=lambda p: p[1], reverse=True)
        else:
            ranked = [(i, fused[i]) for i in pool]

        bm25_rank = {i: r + 1 for r, i in enumerate(bm25_order)}
        dense_rank = {i: r + 1 for r, i in enumerate(dense_order)}
        return [Hit(self.chunks[i], float(s), bm25_rank.get(i), dense_rank.get(i)) for i, s in ranked[:k]]


def format_hits(hits: list[Hit], max_chars: int = 900) -> str:
    """Tool output for the LLM: numbered passages, each with where it came from."""
    if not hits:
        return "No passages in the documents match this question."
    parts = []
    for n, hit in enumerate(hits, start=1):
        text = hit.chunk.text if len(hit.chunk.text) <= max_chars else hit.chunk.text[:max_chars] + " ..."
        parts.append(f"[{n}] Source: {hit.chunk.citation}\n{text}")
    return "\n\n".join(parts)
