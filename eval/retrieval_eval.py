"""Score the retriever on questions with known answers.

A question counts as found at rank r when the r-th passage comes from the
expected file and contains the expected phrase. Reports hit@1, hit@k and MRR
for three set-ups, so the effect of each stage is visible:

    bm25+dense        RRF fusion only
    bm25+dense+rerank fusion, then the cross-encoder

Run from the repository root:
    python eval/retrieval_eval.py
    python eval/retrieval_eval.py --docs data/docs --questions eval/retrieval_questions.jsonl --k 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

from voxrag.rag import FastEmbedEmbedder, FastEmbedReranker, HybridIndex, chunk_pages, load_documents  # noqa: E402


def rank_of_answer(index: HybridIndex, q: dict, k: int) -> int | None:
    for rank, hit in enumerate(index.search(q["question"], k=k), start=1):
        if hit.chunk.source == q["source"] and q["expect"].lower() in hit.chunk.text.lower():
            return rank
    return None


def score(index: HybridIndex, questions: list[dict], k: int) -> dict:
    ranks, misses = [], []
    started = time.perf_counter()
    for q in questions:
        r = rank_of_answer(index, q, k)
        ranks.append(r)
        if r is None:
            misses.append(q["question"])
    ms = (time.perf_counter() - started) * 1000 / max(1, len(questions))
    n = len(questions)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{k}": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "ms_per_query": ms,
        "misses": misses,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--docs", type=Path, default=root / "data" / "docs")
    p.add_argument("--questions", type=Path, default=root / "eval" / "retrieval_questions.jsonl")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--rerank-model", default="Xenova/ms-marco-MiniLM-L-6-v2")
    args = p.parse_args()

    questions = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = chunk_pages(load_documents(args.docs))
    base = HybridIndex.build(chunks, FastEmbedEmbedder(args.embed_model))
    reranked = HybridIndex(chunks, base.vectors, base.embedder, FastEmbedReranker(args.rerank_model))

    print(f"{len(questions)} questions, {len(chunks)} chunks, k={args.k}\n")
    print(f"{'setup':<20}{'hit@1':>8}{f'hit@{args.k}':>8}{'MRR':>8}{'ms/query':>10}")
    for name, index in (("bm25+dense", base), ("bm25+dense+rerank", reranked)):
        s = score(index, questions, args.k)
        print(f"{name:<20}{s['hit@1']:>8.2f}{s[f'hit@{args.k}']:>8.2f}{s['mrr']:>8.2f}{s['ms_per_query']:>10.1f}")
        for miss in s["misses"]:
            print(f"    missed: {miss}")


if __name__ == "__main__":
    main()
