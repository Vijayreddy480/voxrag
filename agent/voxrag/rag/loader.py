"""Read documents from a folder: Markdown, plain text and PDF (text layer only)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class Page:
    source: str  # path relative to the docs folder, with forward slashes
    page: int  # 1-based page for PDFs, always 1 for text files
    text: str


def load_documents(folder: Path) -> list[Page]:
    if not folder.is_dir():
        raise FileNotFoundError(f"docs folder not found: {folder}")
    pages: list[Page] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        rel = path.relative_to(folder).as_posix()
        if path.suffix.lower() == ".pdf":
            pages.extend(_load_pdf(path, rel))
        else:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                pages.append(Page(rel, 1, text))
    return pages


def _load_pdf(path: Path, rel: str) -> list[Page]:
    from pypdf import PdfReader

    out = []
    for number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            out.append(Page(rel, number, text))
    return out
