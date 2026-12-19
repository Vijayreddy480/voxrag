"""Text clean-up between the LLM and the speaker."""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator

THINK_START = "<think>"
THINK_END = "</think>"


def _partial_suffix(text: str, tag: str) -> int:
    """Length of the longest end of `text` that could be the start of `tag`."""
    for n in range(min(len(text), len(tag) - 1), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


async def strip_think(chunks: AsyncIterable[str]) -> AsyncIterator[str]:
    """Remove <think>...</think> blocks from a streamed answer.

    Reasoning models such as Qwen3 may emit a (possibly empty) reasoning block
    before the answer. It must never be spoken. Tags can be split across
    streamed chunks, so the end of each chunk that might be half a tag is held
    back until the next chunk arrives.
    """
    inside = False
    trim = False  # drop whitespace right after a closed block, even if it arrives later
    buf = ""
    async for chunk in chunks:
        buf += chunk
        out: list[str] = []
        while buf:
            if inside:
                i = buf.find(THINK_END)
                if i < 0:
                    keep = _partial_suffix(buf, THINK_END)
                    buf = buf[len(buf) - keep :] if keep else ""
                    break
                buf = buf[i + len(THINK_END) :]
                inside = False
                trim = True
            else:
                if trim:
                    buf = buf.lstrip()
                    if not buf:
                        break
                    trim = False
                i = buf.find(THINK_START)
                if i < 0:
                    keep = _partial_suffix(buf, THINK_START)
                    out.append(buf[: len(buf) - keep])
                    buf = buf[len(buf) - keep :] if keep else ""
                    break
                out.append(buf[:i])
                buf = buf[i + len(THINK_START) :]
                inside = True
        text = "".join(out)
        if text:
            yield text
    if buf and not inside:
        yield buf
