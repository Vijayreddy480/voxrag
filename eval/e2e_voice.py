"""End-to-end voice test: speak a recorded question into the running stack and check the spoken answer.

It does what the browser page does, without a person at the microphone:

1. gets a token from the web service,
2. joins a LiveKit room and waits for the agent's greeting to finish,
3. plays a WAV file into the room as a microphone track,
4. records the agent's spoken answer and its transcript,
5. sends the recorded answer back to the ASR service, to check the audio is real speech,
6. passes if the answer contains every --expect word.

    pip install livekit livekit-api httpx numpy
    python eval/e2e_voice.py --wav question.wav --expect 500

The WAV must be 16-bit PCM; any sample rate, mono or stereo.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import sys
import time
import wave
from dataclasses import dataclass, field

import httpx
import numpy as np
from livekit import rtc

ROOM_RATE = 48000
FRAME_MS = 10
AGENT_RATE = 24000


def read_wav(path: str) -> np.ndarray:
    """Mono int16 at ROOM_RATE."""
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected 16-bit PCM")
        rate, channels = w.getframerate(), w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = pcm.reshape(-1, channels).mean(axis=1)
    if rate != ROOM_RATE:
        n = int(len(audio) * ROOM_RATE / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return audio.astype(np.int16)


def wav_bytes(audio: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.astype(np.int16).tobytes())
    return buf.getvalue()


@dataclass
class Observed:
    states: list[tuple[float, str]] = field(default_factory=list)
    segments: dict[str, tuple[str, str]] = field(default_factory=dict)  # segment id -> (identity, text)
    agent_audio: list[np.ndarray] = field(default_factory=list)
    recording: bool = False
    first_voice_at: float | None = None
    agent_identity: str | None = None
    state_changed: asyncio.Event = field(default_factory=asyncio.Event)

    def state(self) -> str | None:
        return self.states[-1][1] if self.states else None

    def set_state(self, value: str) -> None:
        if value and value != self.state():
            self.states.append((time.monotonic(), value))
            self.state_changed.set()

    async def wait_for(self, wanted: str, timeout: float) -> float:
        deadline = time.monotonic() + timeout
        while self.state() != wanted:
            self.state_changed.clear()
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"agent never reached state '{wanted}' (last: {self.state()})")
            try:
                await asyncio.wait_for(self.state_changed.wait(), left)
            except TimeoutError:
                pass
        return self.states[-1][0]


class Microphone:
    """A microphone track that sends silence until it is given something to say."""

    def __init__(self) -> None:
        self.source = rtc.AudioSource(ROOM_RATE, 1)
        self.track = rtc.LocalAudioTrack.create_audio_track("microphone", self.source)
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self._spoken = asyncio.Event()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def say(self, audio: np.ndarray) -> None:
        self._spoken.clear()
        await self._queue.put(audio)
        await self._spoken.wait()

    async def _run(self) -> None:
        step = ROOM_RATE * FRAME_MS // 1000
        silence = np.zeros(step, dtype=np.int16)
        pending: np.ndarray | None = None
        pos = 0
        start = time.monotonic()
        sent = 0
        while True:
            if pending is None and not self._queue.empty():
                pending, pos = self._queue.get_nowait(), 0
            if pending is not None:
                chunk = pending[pos : pos + step]
                pos += step
                if len(chunk) < step:
                    chunk = np.concatenate([chunk, silence[: step - len(chunk)]])
                if pos >= len(pending):
                    pending = None
                    self._spoken.set()
            else:
                chunk = silence
            frame = rtc.AudioFrame.create(ROOM_RATE, 1, step)
            np.frombuffer(frame.data, dtype=np.int16)[:] = chunk
            await self.source.capture_frame(frame)
            sent += 1
            lag = start + sent * FRAME_MS / 1000 - time.monotonic()
            if lag > 0:
                await asyncio.sleep(lag)

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
        await self.source.aclose()


async def record_agent(track: rtc.Track, seen: Observed) -> None:
    stream = rtc.AudioStream(track, sample_rate=AGENT_RATE, num_channels=1)
    async for event in stream:
        if not seen.recording:
            continue
        samples = np.frombuffer(event.frame.data, dtype=np.int16).copy()
        if seen.first_voice_at is None and np.abs(samples).max() > 500:
            seen.first_voice_at = time.monotonic()
        seen.agent_audio.append(samples)


async def run(args: argparse.Namespace) -> int:
    question = read_wav(args.wav)
    async with httpx.AsyncClient(timeout=30) as http:
        grant = (await http.get(f"{args.web}/api/token")).raise_for_status().json()
    print(f"room {grant['room']} at {grant['url']}")

    seen = Observed()
    room = rtc.Room()
    tasks: list[asyncio.Task] = []

    def on_text(reader: rtc.TextStreamReader, identity: str) -> None:
        async def read() -> None:
            text = await reader.read_all()
            seg = reader.info.attributes.get("lk.segment_id", reader.info.stream_id)
            if text.strip():
                seen.segments[seg] = (identity, text.strip())

        tasks.append(asyncio.create_task(read()))

    def watch(participant: rtc.RemoteParticipant) -> None:
        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            seen.agent_identity = participant.identity
            seen.set_state(participant.attributes.get("lk.agent.state", ""))

    room.register_text_stream_handler("lk.transcription", on_text)
    room.on("participant_connected", watch)
    room.on(
        "participant_attributes_changed",
        lambda changed, p: seen.set_state(changed["lk.agent.state"]) if "lk.agent.state" in changed else None,
    )

    @room.on("track_subscribed")
    def _on_track(track: rtc.Track, _pub: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO and participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            tasks.append(asyncio.create_task(record_agent(track, seen)))

    await room.connect(args.livekit_url or grant["url"], grant["token"])
    for p in room.remote_participants.values():
        watch(p)
    mic = Microphone()
    await room.local_participant.publish_track(
        mic.track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )
    mic.start()

    try:
        t_join = time.monotonic()
        await seen.wait_for("speaking", args.timeout)
        print(f"agent greeting started {time.monotonic() - t_join:.1f} s after joining")
        await seen.wait_for("listening", args.timeout)
        greeting = [t for who, t in seen.segments.values() if who == seen.agent_identity]
        print(f"greeting: {greeting[-1] if greeting else '(no transcript)'}")
        await asyncio.sleep(1.0)

        before = set(seen.segments)
        seen.recording = True
        await mic.say(question)
        t_said = time.monotonic()
        print(f"question sent ({len(question) / ROOM_RATE:.1f} s of audio)")
        t_speak = await seen.wait_for("speaking", args.timeout)
        await seen.wait_for("listening", args.timeout)
        await asyncio.sleep(0.5)
        seen.recording = False
        await asyncio.sleep(0.5)  # let the last transcript streams close
    finally:
        await mic.close()
        await room.disconnect()
        for task in tasks:
            task.cancel()

    new = [seen.segments[s] for s in seen.segments if s not in before]
    heard = " ".join(t for who, t in new if who != seen.agent_identity)
    answer = " ".join(t for who, t in new if who == seen.agent_identity)
    print(f"user transcript : {heard or '(none)'}")
    print(f"agent answer    : {answer or '(none)'}")
    print(f"agent states    : {' -> '.join(s for _, s in seen.states)}")
    first_voice = seen.first_voice_at or t_speak
    print(f"end of question -> agent speaking : {t_speak - t_said:.2f} s")
    print(f"end of question -> first audible  : {first_voice - t_said:.2f} s")

    audio = np.concatenate(seen.agent_audio) if seen.agent_audio else np.zeros(0, dtype=np.int16)
    voiced = np.flatnonzero(np.abs(audio) > 500)
    audio = audio[voiced[0] : voiced[-1] + 1] if len(voiced) else audio[:0]
    print(f"agent audio     : {len(audio) / AGENT_RATE:.1f} s")
    if args.out and len(audio):
        with open(args.out, "wb") as fh:
            fh.write(wav_bytes(audio, AGENT_RATE))
        print(f"saved           : {args.out}")

    spoken = ""
    if args.asr and len(audio):
        async with httpx.AsyncClient(timeout=120) as http:
            files = {"file": ("answer.wav", wav_bytes(audio, AGENT_RATE), "audio/wav")}
            reply = await http.post(f"{args.asr}/v1/audio/transcriptions", files=files, data={"language": "en"})
            spoken = reply.raise_for_status().json().get("text", "")
        print(f"answer audio, re-transcribed: {spoken}")

    failures = []
    if not heard:
        failures.append("the agent produced no transcript of the question")
    if not answer:
        failures.append("the agent gave no answer text")
    if len(audio) < AGENT_RATE // 2:
        failures.append("no audible answer was received")
    for word in args.expect:  # "100|hundred" accepts either
        options = [w.lower() for w in word.split("|")]
        if not any(w in answer.lower() for w in options):
            failures.append(f"answer text lacks '{word}'")
        if args.asr and not any(w in spoken.lower() for w in options):
            failures.append(f"answer audio lacks '{word}'")
    print("PASS" if not failures else "FAIL: " + "; ".join(failures))
    return 0 if not failures else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wav", required=True, help="spoken question, 16-bit PCM WAV")
    parser.add_argument("--expect", nargs="*", default=[], help="words the answer must contain; 'a|b' accepts either")
    parser.add_argument("--web", default="http://localhost:8090", help="web service (token endpoint)")
    parser.add_argument("--livekit-url", default="", help="override the LiveKit URL the web service returns")
    parser.add_argument(
        "--asr", default="http://localhost:8000", help="ASR service, to re-transcribe the answer; '' to skip"
    )
    parser.add_argument("--out", default="", help="save the agent's spoken answer to this WAV file")
    parser.add_argument("--timeout", type=float, default=180, help="seconds to wait for each agent step")
    sys.exit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
