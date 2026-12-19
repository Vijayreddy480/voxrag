"""The VoxRAG voice agent (LiveKit Agents worker).

python -m voxrag.agent console   # talk in the terminal, no LiveKit server needed
python -m voxrag.agent dev       # join rooms on LIVEKIT_URL, reload on code change
python -m voxrag.agent start     # production mode
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterable
from datetime import datetime

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    ModelSettings,
    RunContext,
    StopResponse,
    cli,
    function_tool,
    llm,
    metrics,
)
from livekit.agents import stt as lk_stt
from livekit.plugins import openai, silero

from .config import Settings
from .guard import Guard
from .ingest import load_or_build
from .rag import HybridIndex, format_hits
from .stt_plugin import QwenASRSTT
from .text import strip_think

log = logging.getLogger("voxrag.agent")
SETTINGS = Settings.from_env()

# "/no_think" switches Qwen3 models out of their long reasoning mode; a voice
# turn cannot wait for a page of hidden reasoning before the first word.
INSTRUCTIONS = """/no_think
You are a voice assistant that answers questions about the documents in your knowledge base.

How to answer:
- For any question about the documents, call search_documents first and answer only from the passages it returns.
- Say where the answer came from in plain words, for example "the hostel rules say".
- If the passages do not contain the answer, say you could not find it in the documents.
- Never guess numbers, dates or fees.
- If the question is unclear, ask one short question back.

How to speak:
- Your words are read aloud. Use short sentences. No lists, tables, markdown, links or emojis.
- Two or three sentences unless the user asks for more detail.
"""

REFUSAL = "I can't help with that. I can answer questions about the documents I have."


class VoxRAGAgent(Agent):
    def __init__(self, index: HybridIndex, guard: Guard | None = None) -> None:
        super().__init__(instructions=INSTRUCTIONS)
        self._index = index
        self._guard = guard

    async def on_user_turn_completed(self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage) -> None:
        if self._guard is None:
            return
        text = new_message.text_content or ""
        verdict = await self._guard.check(text)
        if verdict.blocked:
            log.info("guard blocked a turn (%s)", verdict.categories)
            self.session.say(REFUSAL, add_to_chat_ctx=False)
            raise StopResponse()

    # Reasoning blocks must never be spoken or shown, whatever the model emits.
    def tts_node(self, text: AsyncIterable[str], model_settings: ModelSettings):
        return Agent.default.tts_node(self, strip_think(text), model_settings)

    def transcription_node(self, text: AsyncIterable[str], model_settings: ModelSettings):
        return Agent.default.transcription_node(self, strip_think(text), model_settings)

    @function_tool
    async def search_documents(self, context: RunContext, query: str) -> str:
        """Search the knowledge base and return the passages most relevant to the question, each with its source.

        Args:
            query: The user's question rewritten as a short, specific search phrase.
        """
        hits = await asyncio.to_thread(self._index.search, query, SETTINGS.top_k)
        log.info("search %r -> %s", query, [h.chunk.citation for h in hits])
        return format_hits(hits)

    @function_tool
    async def list_documents(self, context: RunContext) -> str:
        """List the documents in the knowledge base, for questions like "what can you answer?"."""
        sources = sorted({c.source for c in self._index.chunks})
        return "Documents: " + ", ".join(sources) if sources else "The knowledge base is empty."

    @function_tool
    async def current_date(self, context: RunContext) -> str:
        """Today's date and the current time, for questions about deadlines relative to today."""
        return datetime.now().strftime("%A %d %B %Y, %H:%M")


server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    """Runs once per worker process, before any call: load models so the first turn is not slow."""
    proc.userdata["vad"] = silero.VAD.load()
    proc.userdata["index"] = load_or_build(SETTINGS)


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    vad = ctx.proc.userdata["vad"]
    session = AgentSession(
        vad=vad,
        stt=lk_stt.StreamAdapter(stt=QwenASRSTT(base_url=SETTINGS.asr_url, language=SETTINGS.asr_language), vad=vad),
        llm=openai.LLM.with_ollama(model=SETTINGS.llm_model, base_url=SETTINGS.llm_base_url),
        tts=openai.TTS(
            base_url=SETTINGS.tts_base_url,
            api_key="not-needed",
            model=SETTINGS.tts_model,
            voice=SETTINGS.tts_voice,
        ),
    )

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent) -> None:
        metrics.log_metrics(ev.metrics)

    guard = Guard(SETTINGS.guard_base_url, SETTINGS.guard_model) if SETTINGS.guard_base_url else None
    await session.start(agent=VoxRAGAgent(ctx.proc.userdata["index"], guard), room=ctx.room, record=False)
    session.generate_reply(
        instructions="Greet the user in one short sentence and say you can answer questions about the documents."
    )


if __name__ == "__main__":
    cli.run_app(server)
