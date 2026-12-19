import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "asr"))


def tone(seconds: float, sr: int = 16_000, freq: float = 220.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds: float, sr: int = 16_000) -> np.ndarray:
    return np.zeros(int(seconds * sr), dtype=np.float32)


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir()
    (d / "hostel.md").write_text(
        "# Hostel\n\n## Timings\n\nThe hostel gates close at 10 pm on weekdays.\n\n"
        "## Mess\n\nDinner is served from 7:30 to 9:30 pm.\n",
        encoding="utf-8",
    )
    (d / "fees.txt").write_text("Tuition fee is 1,20,000 rupees per year. Cash is not accepted.\n", encoding="utf-8")
    (d / "ignored.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    return d
