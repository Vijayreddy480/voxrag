"""Audio helpers: decoding uploaded files, raw PCM conversion, resampling, loudness."""

from __future__ import annotations

import io
from math import gcd

import numpy as np

TARGET_SR = 16_000

PCM_FORMATS = ("s16le", "f32le")


def decode_audio_file(data: bytes) -> tuple[np.ndarray, int]:
    """Decode an audio file (wav, flac, ogg) to mono float32 in [-1, 1]."""
    import soundfile as sf

    samples, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return samples.mean(axis=1).astype(np.float32), int(sr)


def pcm_to_float(data: bytes, fmt: str) -> np.ndarray:
    """Convert raw little-endian PCM bytes to float32 samples.

    The client declares the format in its start message; nothing is guessed here.
    """
    if fmt == "s16le":
        usable = len(data) - (len(data) % 2)
        return np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0
    if fmt == "f32le":
        usable = len(data) - (len(data) % 4)
        return np.frombuffer(data[:usable], dtype="<f4").astype(np.float32)
    raise ValueError(f"unsupported PCM format {fmt!r}, expected one of {PCM_FORMATS}")


def resample(samples: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Polyphase resampling with an anti-aliasing filter (scipy.signal.resample_poly)."""
    if sr == target_sr or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    from scipy.signal import resample_poly

    g = gcd(sr, target_sr)
    return resample_poly(samples, target_sr // g, sr // g).astype(np.float32)


def rms_dbfs(samples: np.ndarray) -> float:
    """Loudness of a clip in dBFS. Digital silence returns -inf."""
    if samples.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return 20.0 * np.log10(rms) if rms > 0 else float("-inf")


def duration_s(samples: np.ndarray, sr: int = TARGET_SR) -> float:
    return samples.size / float(sr)
