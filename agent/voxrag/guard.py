"""Optional safety check on what the user says, using Qwen3Guard-Gen.

Serve the guard model behind any OpenAI-compatible endpoint (for example vLLM:
`vllm serve Qwen/Qwen3Guard-Gen-0.6B --port 8001`) and set GUARD_BASE_URL.
When GUARD_BASE_URL is empty the guard is off.

Qwen3Guard-Gen answers in a fixed format:
    Safety: Safe | Unsafe | Controversial
    Categories: ...
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import httpx

log = logging.getLogger("voxrag.guard")

_SAFETY = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)", re.IGNORECASE)
_CATEGORIES = re.compile(r"Categories:\s*(.+)", re.IGNORECASE)


@dataclass(frozen=True)
class Verdict:
    label: str  # "safe", "unsafe", "controversial" or "unknown"
    categories: str = ""

    @property
    def blocked(self) -> bool:
        return self.label == "unsafe"


def parse_verdict(text: str) -> Verdict:
    m = _SAFETY.search(text or "")
    if not m:
        return Verdict("unknown")
    cats = _CATEGORIES.search(text)
    return Verdict(m.group(1).lower(), cats.group(1).strip() if cats else "")


class Guard:
    def __init__(self, base_url: str, model: str, timeout: float = 5.0, client: httpx.AsyncClient | None = None):
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._timeout = timeout
        self._client = client or httpx.AsyncClient()

    async def check(self, user_text: str) -> Verdict:
        """Fails open: if the guard is down, the conversation continues and the error is logged."""
        try:
            resp = await self._client.post(
                self._url,
                json={
                    "model": self._model,
                    "messages": [{"role": "user", "content": user_text}],
                    "max_tokens": 64,
                    "temperature": 0,
                },
                timeout=self._timeout,
            )
            resp.raise_for_status()
            return parse_verdict(resp.json()["choices"][0]["message"]["content"])
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            log.warning("guard unavailable, allowing the turn: %s", e)
            return Verdict("unknown")
