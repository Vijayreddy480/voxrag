"""Build the search index from the documents folder.

python -m voxrag.ingest                       # uses DOCS_DIR and INDEX_DIR
python -m voxrag.ingest --docs my_pdfs --index data/index
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from .config import Settings
from .rag import FastEmbedEmbedder, FastEmbedReranker, HybridIndex, chunk_pages, load_documents

log = logging.getLogger("voxrag.ingest")


def build_index(docs_dir: Path, index_dir: Path, embed_model: str) -> HybridIndex:
    started = time.perf_counter()
    pages = load_documents(docs_dir)
    chunks = chunk_pages(pages)
    index = HybridIndex.build(chunks, FastEmbedEmbedder(embed_model))
    index.save(index_dir)
    log.info(
        "indexed %d chunks from %d pages in %.1fs -> %s",
        len(chunks),
        len(pages),
        time.perf_counter() - started,
        index_dir,
    )
    return index


def load_or_build(settings: Settings) -> HybridIndex:
    """Load the saved index; build it when missing or built with another embedder."""
    embedder = FastEmbedEmbedder(settings.embed_model)
    reranker = FastEmbedReranker(settings.rerank_model) if settings.rerank_model else None
    if (settings.index_dir / "chunks.json").exists():
        try:
            return HybridIndex.load(settings.index_dir, embedder, reranker)
        except ValueError as e:
            log.warning("%s; rebuilding", e)
    pages = load_documents(settings.docs_dir)
    index = HybridIndex.build(chunk_pages(pages), embedder, reranker)
    index.save(settings.index_dir)
    log.info("built index with %d chunks", len(index.chunks))
    return index


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = Settings.from_env()
    p = argparse.ArgumentParser(description="Build the VoxRAG search index")
    p.add_argument("--docs", type=Path, default=s.docs_dir)
    p.add_argument("--index", type=Path, default=s.index_dir)
    p.add_argument("--embed-model", default=s.embed_model)
    args = p.parse_args()
    build_index(args.docs, args.index, args.embed_model)


if __name__ == "__main__":
    main()
