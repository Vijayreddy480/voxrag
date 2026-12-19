"""Speech recognition engines.

QwenASREngine runs Qwen3-ASR (Apache-2.0) through the official `qwen-asr` package.
EchoEngine needs no model and is used by tests and by `ASR_ENGINE=echo` for
wiring checks on machines without the model.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .audio import TARGET_SR, duration_s
from .languages import to_code, to_model_language

log = logging.getLogger("voxrag.asr.engine")


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str  # ISO code, "und" when unknown


class ASREngine(Protocol):
    name: str

    def transcribe(self, samples: np.ndarray, language: str | None = None) -> Transcript:
        """samples: mono float32 at 16 kHz."""
        ...


class QwenASREngine:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-ASR-0.6B",
        device: str = "cpu",
        dtype: str = "float32",
        max_new_tokens: int = 256,
    ) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        log.info("loading %s on %s (%s)", model_id, device, dtype)
        self._model = Qwen3ASRModel.from_pretrained(
            model_id,
            dtype=torch_dtype,
            device_map=device,
            max_inference_batch_size=8,
            max_new_tokens=max_new_tokens,
        )
        # One generate() at a time per model instance; requests queue on this lock.
        self._lock = threading.Lock()
        self.name = model_id

    def transcribe(self, samples: np.ndarray, language: str | None = None) -> Transcript:
        with self._lock:
            result = self._model.transcribe(audio=(samples, TARGET_SR), language=to_model_language(language))[0]
        return Transcript(text=result.text.strip(), language=to_code(result.language))


class EchoEngine:
    """Returns a fixed description of the audio instead of a transcript."""

    name = "echo"

    def transcribe(self, samples: np.ndarray, language: str | None = None) -> Transcript:
        return Transcript(text=f"audio of {duration_s(samples):.1f} seconds", language=language or "en")


def build_engine(kind: str, model_id: str, device: str, dtype: str) -> ASREngine:
    if kind == "echo":
        return EchoEngine()
    if kind == "qwen":
        return QwenASREngine(model_id=model_id, device=device, dtype=dtype)
    raise ValueError(f"unknown ASR_ENGINE {kind!r}, expected 'qwen' or 'echo'")
