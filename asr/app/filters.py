"""Guards against the two classic ASR failure modes on real microphones.

1. Before the model: clips that are too short or too quiet are not sent at all.
   Speech models asked to transcribe near-silence tend to invent text.
2. After the model: repetition loops are collapsed and known filler phrases that
   models emit on noise are dropped when the clip was short.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .audio import duration_s, rms_dbfs

# Phrases that speech models commonly produce on silence or background noise,
# learned from subtitles in their training data.
FILLER_PHRASES = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "thank you for watching",
    "thank you for watching.",
    "please subscribe",
    "subscribe to my channel",
    "you",
    "bye",
    "bye.",
}


@dataclass(frozen=True)
class GateConfig:
    min_duration_s: float = 0.3
    min_level_dbfs: float = -50.0
    filler_max_duration_s: float = 2.0
    max_repeats: int = 3


def should_transcribe(samples, sr: int, cfg: GateConfig = GateConfig()) -> tuple[bool, str]:
    """Decide whether a clip is worth sending to the model. Returns (ok, reason)."""
    if duration_s(samples, sr) < cfg.min_duration_s:
        return False, "too_short"
    if rms_dbfs(samples) < cfg.min_level_dbfs:
        return False, "too_quiet"
    return True, "ok"


_WORD = re.compile(r"\S+")


def collapse_repeats(text: str, max_repeats: int = 3, max_ngram: int = 6) -> str:
    """Collapse runs of a repeated word or phrase, e.g. 'go go go go go' -> 'go go go'.

    Checks n-grams from long to short so a looping sentence is caught as a unit.
    """
    words = _WORD.findall(text)
    for n in range(max_ngram, 0, -1):
        keys = [w.lower().strip(".,!?;:") for w in words]
        out: list[str] = []
        i = 0
        while i < len(words):
            gram = keys[i : i + n]
            run = 1
            if len(gram) == n:
                while keys[i + run * n : i + (run + 1) * n] == gram:
                    run += 1
            if run > 1:
                for r in range(min(run, max_repeats)):
                    out.extend(words[i + r * n : i + (r + 1) * n])
                i += run * n
            else:
                out.append(words[i])
                i += 1
        words = out
    return " ".join(words)


def clean_transcript(text: str, clip_seconds: float, cfg: GateConfig = GateConfig()) -> str:
    """Post-process model output. Returns an empty string when the text should be dropped."""
    text = " ".join(text.split())
    if not text:
        return ""
    if clip_seconds <= cfg.filler_max_duration_s and text.lower() in FILLER_PHRASES:
        return ""
    return collapse_repeats(text, max_repeats=cfg.max_repeats)
