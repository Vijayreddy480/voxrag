import asyncio

import pytest

from voxrag.text import strip_think


async def _collect(chunks):
    async def gen():
        for c in chunks:
            yield c

    return "".join([part async for part in strip_think(gen())])


@pytest.mark.parametrize(
    "chunks, expected",
    [
        (["Hello there."], "Hello there."),
        (["<think>\n\n</think>\n\nThe fee is 500 rupees."], "The fee is 500 rupees."),
        (["<thi", "nk>plan the answer</th", "ink>", " Gates close at 10 pm."], "Gates close at 10 pm."),
        (["Before <think>hidden</think>after"], "Before after"),
        (["a < b and <t", "able>"], "a < b and <table>"),
        (["<think>never closed"], ""),
    ],
)
def test_strip_think(chunks, expected):
    assert asyncio.run(_collect(chunks)) == expected
