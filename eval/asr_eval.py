"""Measure word error rate (WER) and latency of the running ASR service.

Put pairs of files in one folder: `clip1.wav` + `clip1.txt` (the exact words
spoken). Public test sets work well, for example a few hundred clips from
Google FLEURS or Mozilla Common Voice in your language.

    python eval/asr_eval.py --data path/to/clips --url http://localhost:8000 --language en
"""

from __future__ import annotations

import argparse
import re
import statistics
import time
from pathlib import Path

import httpx


def normalize(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--language", default=None)
    args = p.parse_args()

    pairs = [(w, w.with_suffix(".txt")) for w in sorted(args.data.glob("*.wav")) if w.with_suffix(".txt").exists()]
    if not pairs:
        raise SystemExit(f"no .wav + .txt pairs in {args.data}")

    errors = words = 0
    latencies = []
    with httpx.Client(timeout=120) as client:
        for wav, txt in pairs:
            data = {"language": args.language} if args.language else {}
            started = time.perf_counter()
            resp = client.post(
                f"{args.url}/v1/audio/transcriptions",
                files={"file": (wav.name, wav.read_bytes(), "audio/wav")},
                data=data,
            )
            latencies.append((time.perf_counter() - started) * 1000)
            resp.raise_for_status()
            ref = normalize(txt.read_text(encoding="utf-8"))
            hyp = normalize(resp.json()["text"])
            errors += edit_distance(ref, hyp)
            words += len(ref)

    latencies.sort()
    p90 = latencies[min(len(latencies) - 1, int(0.9 * len(latencies)))]
    print(f"clips: {len(pairs)}")
    print(f"WER:   {errors / max(1, words):.3f}  ({errors} errors / {words} words)")
    print(f"latency p50 {statistics.median(latencies):.0f} ms, p90 {p90:.0f} ms (includes upload)")


if __name__ == "__main__":
    main()
