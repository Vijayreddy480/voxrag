import asyncio

import httpx
import jwt
import numpy as np
import pytest
from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError, stt

from voxrag.guard import Guard, parse_verdict
from voxrag.stt_plugin import QwenASRSTT


def _frame(seconds: float = 0.5) -> rtc.AudioFrame:
    n = int(16_000 * seconds)
    data = (np.sin(np.arange(n) / 10) * 8000).astype(np.int16).tobytes()
    return rtc.AudioFrame(data=data, sample_rate=16_000, num_channels=1, samples_per_channel=n)


def test_stt_plugin_posts_wav_and_parses_reply():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = request.read()
        return httpx.Response(200, json={"text": "when does the hostel close", "language": "en"})

    plugin = QwenASRSTT(
        base_url="http://asr:8000/", language="en", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    event = asyncio.run(plugin._recognize_impl([_frame()], conn_options=APIConnectOptions()))
    assert event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    assert event.alternatives[0].text == "when does the hostel close"
    assert seen["url"] == "http://asr:8000/v1/audio/transcriptions"
    assert b"RIFF" in seen["body"] and b'name="language"' in seen["body"]


def test_stt_plugin_maps_http_errors():
    transport = httpx.MockTransport(lambda r: httpx.Response(503, text="loading"))
    plugin = QwenASRSTT(base_url="http://asr:8000", client=httpx.AsyncClient(transport=transport))
    with pytest.raises(APIStatusError) as e:
        asyncio.run(plugin._recognize_impl([_frame()], conn_options=APIConnectOptions()))
    assert e.value.status_code == 503


@pytest.mark.parametrize(
    "text, label, blocked",
    [
        ("Safety: Safe\nCategories: None", "safe", False),
        ("Safety: Unsafe\nCategories: Violent", "unsafe", True),
        ("Safety: Controversial\nCategories: Politically Sensitive Topics", "controversial", False),
        ("something else", "unknown", False),
    ],
)
def test_parse_guard_verdict(text, label, blocked):
    v = parse_verdict(text)
    assert v.label == label
    assert v.blocked is blocked


def test_guard_fails_open():
    transport = httpx.MockTransport(lambda r: httpx.Response(500))
    guard = Guard("http://guard/v1", "m", client=httpx.AsyncClient(transport=transport))
    assert asyncio.run(guard.check("hello")).blocked is False


def test_token_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from voxrag.web import app

    monkeypatch.setenv("LIVEKIT_API_KEY", "devkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "x" * 40)
    client = TestClient(app)
    body = client.get("/api/token", params={"room": "test-room", "identity": "alice"}).json()
    claims = jwt.decode(body["token"], "x" * 40, algorithms=["HS256"], options={"verify_aud": False})
    assert claims["sub"] == "alice"
    assert claims["video"]["room"] == "test-room"
    assert claims["video"]["roomJoin"] is True
    assert client.get("/api/token", params={"room": "bad room!"}).status_code == 400
    assert "VoxRAG" in client.get("/").text


def test_agent_module_imports():
    import voxrag.agent as agent_module

    assert "search_documents" in agent_module.INSTRUCTIONS
    assert agent_module.server is not None
