import io

import numpy as np
import pytest

from app.audio import pcm_to_float, resample, rms_dbfs
from app.filters import clean_transcript, collapse_repeats, should_transcribe
from app.languages import to_code, to_model_language
from app.streaming import Final, Partial, SegmenterConfig, UtteranceSegmenter, energy_vad
from conftest import silence, tone


def test_pcm_s16_and_f32():
    s16 = (np.array([0, 16384, -32768], dtype="<i2")).tobytes()
    assert np.allclose(pcm_to_float(s16, "s16le"), [0.0, 0.5, -1.0])
    f32 = np.array([0.25, -0.5], dtype="<f4").tobytes()
    assert np.allclose(pcm_to_float(f32, "f32le"), [0.25, -0.5])
    assert pcm_to_float(s16 + b"\x01", "s16le").size == 3  # a stray odd byte is ignored
    with pytest.raises(ValueError):
        pcm_to_float(b"", "mp3")


def test_resample_length():
    x = tone(1.0, sr=48_000)
    assert resample(x, 48_000).size == 16_000
    assert resample(x, 16_000) is not None


def test_gate_rejects_short_and_quiet():
    assert should_transcribe(tone(0.1), 16_000) == (False, "too_short")
    assert should_transcribe(silence(1.0), 16_000) == (False, "too_quiet")
    assert should_transcribe(tone(1.0), 16_000) == (True, "ok")
    assert rms_dbfs(silence(0.5)) == float("-inf")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("go go go go go go", "go go go"),
        ("I think I think I think I think so", "I think I think I think so"),
        ("the fee is due by July", "the fee is due by July"),
        ("Yes. yes, YES yes yes", "Yes. yes, YES"),
    ],
)
def test_collapse_repeats(text, expected):
    assert collapse_repeats(text) == expected


def test_clean_transcript_drops_filler_on_short_clips():
    assert clean_transcript("Thanks for watching.", clip_seconds=1.0) == ""
    assert clean_transcript("Thanks for watching.", clip_seconds=5.0) == "Thanks for watching."
    assert clean_transcript("   ", clip_seconds=1.0) == ""


def test_languages():
    assert to_model_language("en") == "English"
    assert to_model_language("hi-IN") == "Hindi"
    assert to_model_language("english") == "English"
    assert to_model_language(None) is None
    with pytest.raises(ValueError):
        to_model_language("klingon")
    assert to_code("Hindi,English") == "hi"
    assert to_code("") == "und"


def test_segmenter_finds_one_utterance():
    seg = UtteranceSegmenter(energy_vad(), SegmenterConfig(partial_every_s=0.5))
    events = []
    audio = np.concatenate([silence(0.5), tone(1.2), silence(1.0)])
    for start in range(0, audio.size, 1600):  # 100 ms network packets
        events += seg.push(audio[start : start + 1600])
    finals = [e for e in events if isinstance(e, Final)]
    partials = [e for e in events if isinstance(e, Partial)]
    assert len(finals) == 1
    assert len(partials) >= 1
    f = finals[0]
    assert 0.25 <= f.start_s <= 0.5  # speech began at 0.5 s; pre-roll moves the start earlier
    assert 1.2 <= f.audio.size / 16_000 <= 1.8


def test_segmenter_ignores_clicks_and_flushes():
    seg = UtteranceSegmenter(energy_vad())
    assert seg.push(np.concatenate([silence(0.3), tone(0.064), silence(1.0)])) == []
    seg.push(tone(0.8))
    final = seg.flush()
    assert isinstance(final, Final)
    assert seg.flush() is None


def test_segmenter_forces_cut_on_long_speech():
    seg = UtteranceSegmenter(energy_vad(), SegmenterConfig(max_utterance_s=2.0, partial_every_s=100))
    events = seg.push(tone(5.0))
    assert len([e for e in events if isinstance(e, Final)]) == 2


def _wav_bytes(samples: np.ndarray, sr: int = 16_000) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.engine import EchoEngine
    from app.main import app

    app.state.engine = EchoEngine()
    app.state.vad_factory = energy_vad
    with TestClient(app) as c:
        yield c


def test_http_transcription(client):
    resp = client.post(
        "/v1/audio/transcriptions", files={"file": ("a.wav", _wav_bytes(tone(1.5, sr=48_000), 48_000), "audio/wav")}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "audio of 1.5 seconds"
    assert body["duration"] == pytest.approx(1.5, abs=0.01)


def test_http_skips_silence_without_calling_the_model(client):
    resp = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", _wav_bytes(silence(1.0)), "audio/wav")})
    assert resp.json() == {"text": "", "language": "und", "duration": 1.0, "skipped": "too_quiet"}


def test_http_rejects_bad_input(client):
    assert (
        client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"not audio", "audio/wav")}).status_code == 400
    )
    bad_lang = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", _wav_bytes(tone(1.0)), "audio/wav")},
        data={"language": "klingon"},
    )
    assert bad_lang.status_code == 400


def test_websocket_stream(client):
    audio = np.concatenate([silence(0.3), tone(1.0), silence(0.8)])
    pcm = (audio * 32767).astype("<i2").tobytes()
    with client.websocket_connect("/v1/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": 16000, "format": "s16le"})
        assert ws.receive_json() == {"type": "ready"}
        for i in range(0, len(pcm), 3200):
            ws.send_bytes(pcm[i : i + 3200])
        ws.send_json({"type": "stop"})
        messages = []
        while True:
            msg = ws.receive_json()
            messages.append(msg)
            if msg["type"] == "done":
                break
    finals = [m for m in messages if m["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["text"].startswith("audio of")


def test_websocket_rejects_bad_start(client):
    with client.websocket_connect("/v1/stream") as ws:
        ws.send_json({"type": "start", "format": "mp3"})
        assert ws.receive_json()["type"] == "error"
