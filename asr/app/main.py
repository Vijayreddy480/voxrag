"""HTTP and WebSocket API of the ASR service.

POST /v1/audio/transcriptions   OpenAI-compatible file transcription (used by the agent)
WS   /v1/stream                 live captions: partial and final text while you speak
GET  /health                    readiness probe
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool

from .audio import TARGET_SR, decode_audio_file, duration_s, pcm_to_float, resample
from .engine import ASREngine, build_engine
from .filters import clean_transcript, should_transcribe
from .languages import to_model_language
from .streaming import Final, Partial, UtteranceSegmenter, energy_vad, silero_vad

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("voxrag.asr")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "engine", None) is None:
        app.state.engine = build_engine(
            kind=os.getenv("ASR_ENGINE", "qwen"),
            model_id=os.getenv("ASR_MODEL", "Qwen/Qwen3-ASR-0.6B"),
            device=os.getenv("ASR_DEVICE", "cpu"),
            dtype=os.getenv("ASR_DTYPE", "float32"),
        )
    if getattr(app.state, "vad_factory", None) is None:
        app.state.vad_factory = energy_vad if os.getenv("ASR_VAD", "silero") == "energy" else silero_vad
    yield


app = FastAPI(title="VoxRAG ASR", version="0.1.0", lifespan=lifespan)


def _engine() -> ASREngine:
    return app.state.engine


async def _transcribe(samples, language: str | None) -> dict:
    """Gate, run the model off the event loop, clean the text."""
    seconds = duration_s(samples)
    ok, reason = should_transcribe(samples, TARGET_SR)
    if not ok:
        return {"text": "", "language": language or "und", "duration": round(seconds, 3), "skipped": reason}
    started = time.perf_counter()
    result = await run_in_threadpool(_engine().transcribe, samples, language)
    took_ms = (time.perf_counter() - started) * 1000
    text = clean_transcript(result.text, seconds)
    log.info("transcribed %.2fs of audio in %.0f ms", seconds, took_ms)
    return {"text": text, "language": result.language, "duration": round(seconds, 3), "latency_ms": round(took_ms)}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "engine": _engine().name}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form("qwen3-asr"),
    language: str | None = Form(None),
) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file larger than 25 MB")
    try:
        to_model_language(language)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    try:
        samples, sr = decode_audio_file(data)
    except Exception:
        raise HTTPException(status_code=400, detail="could not decode audio; send wav, flac or ogg") from None
    return await _transcribe(resample(samples, sr), language)


@app.websocket("/v1/stream")
async def stream(ws: WebSocket) -> None:
    """Protocol:
    client -> {"type": "start", "sample_rate": 48000, "format": "s16le", "language": null}
    client -> binary PCM frames, any size
    client -> {"type": "stop"}
    server -> {"type": "ready"} | {"type": "partial", "text"} | {"type": "final", "text", "language", "start", "end"}
            | {"type": "error", "message"} | {"type": "done"}
    """
    await ws.accept()
    try:
        start = json.loads(await ws.receive_text())
        if start.get("type") != "start":
            raise ValueError("first message must be {'type': 'start', ...}")
        sample_rate = int(start.get("sample_rate", TARGET_SR))
        fmt = start.get("format", "s16le")
        language = start.get("language")
        pcm_to_float(b"", fmt)
        to_model_language(language)
    except (ValueError, TypeError, json.JSONDecodeError) as e:
        await ws.send_json({"type": "error", "message": str(e)})
        await ws.close(code=1003)
        return

    segmenter = UtteranceSegmenter(app.state.vad_factory())
    await ws.send_json({"type": "ready"})

    async def handle(events) -> None:
        for ev in events:
            if isinstance(ev, Partial):
                out = await _transcribe(ev.audio, language)
                if out["text"]:
                    await ws.send_json({"type": "partial", "text": out["text"]})
            elif isinstance(ev, Final):
                out = await _transcribe(ev.audio, language)
                if out["text"]:
                    await ws.send_json(
                        {
                            "type": "final",
                            "text": out["text"],
                            "language": out["language"],
                            "start": round(ev.start_s, 2),
                            "end": round(ev.end_s, 2),
                        }
                    )

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                samples = resample(pcm_to_float(msg["bytes"], fmt), sample_rate)
                await handle(segmenter.push(samples))
            elif msg.get("text") is not None:
                if json.loads(msg["text"]).get("type") == "stop":
                    last = segmenter.flush()
                    await handle([last] if last else [])
                    await ws.send_json({"type": "done"})
                    await ws.close()
                    return
    except WebSocketDisconnect:
        return
