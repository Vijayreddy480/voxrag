"""Split pages into overlapping chunks that remember their section heading.

Paragraph boundaries are respected where possible; a chunk is closed when the
next paragraph would push it over `max_words`, and the next chunk starts with the
last `overlap_words` of the previous one so a fact split across the boundary is
still found. A new Markdown heading always starts a new chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Page

HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    page: int
    section: str
    text: str

    @property
    def search_text(self) -> str:
        """What gets indexed: the heading adds context the paragraph alone may lack."""
        return f"{self.section}\n{self.text}" if self.section else self.text

    @property
    def citation(self) -> str:
        if self.source.lower().endswith(".pdf"):
            return f"{self.source}, page {self.page}"
        return f"{self.source} / {self.section}" if self.section else self.source


class _Builder:
    def __init__(self, page: Page, max_words: int, overlap_words: int, out: list[Chunk]):
        self.page, self.max_words, self.overlap, self.out = page, max_words, overlap_words, out
        self.section = ""
        self.words: list[str] = []
        self.fresh = 0  # words added since the last emitted chunk (overlap does not count)

    def emit(self, carry: bool) -> None:
        if self.fresh:
            self.out.append(Chunk(len(self.out), self.page.source, self.page.page, self.section, " ".join(self.words)))
        self.words = self.words[-self.overlap :] if carry and self.overlap else []
        self.fresh = 0

    def add(self, words: list[str]) -> None:
        if self.fresh and len(self.words) + len(words) > self.max_words:
            self.emit(carry=True)
        self.words.extend(words)
        self.fresh += len(words)
        while len(self.words) > self.max_words:  # a single very long paragraph
            head, self.words = self.words[: self.max_words], self.words[self.max_words - self.overlap :]
            self.out.append(Chunk(len(self.out), self.page.source, self.page.page, self.section, " ".join(head)))
            self.fresh = len(self.words) - self.overlap

    def heading(self, title: str) -> None:
        self.emit(carry=False)
        self.section = title


def chunk_pages(pages: list[Page], max_words: int = 160, overlap_words: int = 30) -> list[Chunk]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")
    chunks: list[Chunk] = []
    for page in pages:
        b = _Builder(page, max_words, overlap_words, chunks)
        for block in re.split(r"\n\s*\n", page.text):
            lines = [ln for ln in block.strip().splitlines() if ln.strip()]
            body: list[str] = []
            for line in lines:
                m = HEADING.match(line)
                if m:
                    if body:
                        b.add(" ".join(body).split())
                        body = []
                    b.heading(m.group(2).strip())
                else:
                    body.append(line.strip())
            if body:
                b.add(" ".join(body).split())
        b.emit(carry=False)
    return chunks
