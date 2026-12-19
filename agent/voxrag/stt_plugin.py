"""LiveKit Agents STT plugin that sends each utterance to the VoxRAG ASR service.

The service is batch (one request per utterance). LiveKit's StreamAdapter turns
it into a streaming STT: Silero VAD inside the agent finds where speech starts
and stops, and only then is the audio sent here.
"""

from __future__ import annotations

import httpx
from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, APITimeoutError, stt
from livekit.agents.language import LanguageCode
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given


class QwenASRSTT(stt.STT):
    def __init__(
        self,
        *,
        base_url: str,
        language: str | None = None,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._base_url = base_url.rstrip("/")
        self._language = language
        self._timeout = timeout
        self._client = client

    @property
    def model(self) -> str:
        return "qwen3-asr"

    @property
    def provider(self) -> str:
        return "voxrag-asr"

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        lang = language if is_given(language) else self._language
        wav = rtc.combine_audio_frames(buffer).to_wav_bytes()
        form = {"model": "qwen3-asr"}
        if lang:
            form["language"] = lang
        try:
            resp = await self._http().post(
                f"{self._base_url}/v1/audio/transcriptions",
                files={"file": ("audio.wav", wav, "audio/wav")},
                data=form,
                timeout=httpx.Timeout(self._timeout, connect=conn_options.timeout),
            )
            resp.raise_for_status()
        except httpx.TimeoutException:
            raise APITimeoutError() from None
        except httpx.HTTPStatusError as e:
            raise APIStatusError(
                f"ASR service returned {e.response.status_code}",
                status_code=e.response.status_code,
                body=e.response.text,
            ) from None
        except httpx.HTTPError as e:
            raise APIConnectionError() from e

        body = resp.json()
        detected = body.get("language") or lang or "und"
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(text=body.get("text", ""), language=LanguageCode(detected))],
        )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
