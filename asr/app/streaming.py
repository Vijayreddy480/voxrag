"""Cut a live 16 kHz audio stream into utterances with a voice activity detector.

The segmenter is pure logic: it takes any `vad(frame) -> probability` callable,
so it is tested with a simple energy detector and runs with Silero VAD in the
service.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .audio import TARGET_SR

FRAME = 512  # samples per VAD window at 16 kHz (32 ms), what Silero VAD expects


@dataclass
class Partial:
    audio: np.ndarray


@dataclass
class Final:
    audio: np.ndarray
    start_s: float
    end_s: float


@dataclass(frozen=True)
class SegmenterConfig:
    threshold: float = 0.5
    min_silence_ms: int = 500  # silence that ends an utterance
    pre_roll_ms: int = 200  # audio kept from before speech started
    min_speech_ms: int = 250  # shorter bursts are treated as noise
    max_utterance_s: float = 20.0  # force a cut on very long speech
    partial_every_s: float = 1.0  # how often to re-transcribe the open utterance


class UtteranceSegmenter:
    def __init__(self, vad: Callable[[np.ndarray], float], cfg: SegmenterConfig = SegmenterConfig()):
        self._vad = vad
        self._cfg = cfg
        ms = TARGET_SR // 1000
        self._silence_frames_needed = max(1, cfg.min_silence_ms * ms // FRAME)
        self._min_speech_frames = max(1, cfg.min_speech_ms * ms // FRAME)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, cfg.pre_roll_ms * ms // FRAME))
        self._pending = np.zeros(0, dtype=np.float32)
        self._frames: list[np.ndarray] = []
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._frames_since_partial = 0
        self._samples_seen = 0
        self._utt_start = 0

    def push(self, samples: np.ndarray) -> list[Partial | Final]:
        events: list[Partial | Final] = []
        buf = np.concatenate([self._pending, samples.astype(np.float32, copy=False)])
        n_full = buf.size // FRAME
        for k in range(n_full):
            frame = buf[k * FRAME : (k + 1) * FRAME]
            event = self._step(frame)
            if event is not None:
                events.append(event)
        self._pending = buf[n_full * FRAME :]
        return events

    def flush(self) -> Final | None:
        """End of stream: close the open utterance, if any."""
        if self._in_speech and self._speech_frames >= self._min_speech_frames:
            return self._close()
        self._reset()
        return None

    def _step(self, frame: np.ndarray) -> Partial | Final | None:
        cfg = self._cfg
        self._samples_seen += FRAME
        is_speech = self._vad(frame) >= cfg.threshold

        if not self._in_speech:
            if is_speech:
                self._in_speech = True
                self._frames = list(self._pre_roll)
                self._utt_start = self._samples_seen - FRAME * (len(self._frames) + 1)
                self._frames.append(frame)
                self._speech_frames = 1
                self._silence_frames = 0
                self._frames_since_partial = 1
            else:
                self._pre_roll.append(frame)
            return None

        self._frames.append(frame)
        self._frames_since_partial += 1
        if is_speech:
            self._speech_frames += 1
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        if self._silence_frames >= self._silence_frames_needed:
            if self._speech_frames < self._min_speech_frames:
                self._reset()
                return None
            # Keep a little of the trailing silence so the last word is not clipped.
            keep = len(self._frames) - self._silence_frames + min(self._silence_frames, 3)
            self._frames = self._frames[:keep]
            return self._close()

        if len(self._frames) * FRAME >= cfg.max_utterance_s * TARGET_SR:
            return self._close()

        if self._frames_since_partial * FRAME >= cfg.partial_every_s * TARGET_SR:
            self._frames_since_partial = 0
            return Partial(audio=np.concatenate(self._frames))
        return None

    def _close(self) -> Final:
        audio = np.concatenate(self._frames)
        start = max(0, self._utt_start) / TARGET_SR
        final = Final(audio=audio, start_s=start, end_s=start + audio.size / TARGET_SR)
        self._reset()
        return final

    def _reset(self) -> None:
        self._in_speech = False
        self._frames = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._frames_since_partial = 0
        self._pre_roll.clear()


def energy_vad(threshold_dbfs: float = -40.0) -> Callable[[np.ndarray], float]:
    """A crude detector for tests and for running without torch: loud frame = speech."""

    def vad(frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        level = 20 * np.log10(rms) if rms > 0 else -120.0
        return 1.0 if level >= threshold_dbfs else 0.0

    return vad


def silero_vad() -> Callable[[np.ndarray], float]:
    """A fresh Silero VAD per stream: the model keeps internal state between frames."""
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad()

    def vad(frame: np.ndarray) -> float:
        with torch.no_grad():
            return float(model(torch.from_numpy(frame), TARGET_SR).item())

    return vad
