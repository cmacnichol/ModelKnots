"""The prompts in the repository. Results are compared by fingerprint, so it must not change."""

import re
from pathlib import Path

import pytest

from modelknots import prompt

PROMPTS = Path(__file__).parent.parent / "prompts"


@pytest.mark.parametrize("line_end", [b"\n", b"\r\n"], ids=["macos", "windows"])
@pytest.mark.parametrize("path", sorted(PROMPTS.glob("*.txt")), ids=lambda path: path.stem)
def test_a_prompt_has_the_recorded_fingerprint(path, line_end, tmp_path):
    about = (PROMPTS / "README.md").read_text(encoding="utf-8").split(f"## {path.name}\n")[1]
    recorded = re.search(r"\| SHA-256 \| `([0-9a-f]{64})` \|", about)
    copy = tmp_path / path.name
    copy.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", line_end))

    assert prompt.read(copy).fingerprint == recorded[1]


def test_there_is_a_prompt():
    assert (PROMPTS / "three-men-in-a-boat.txt").is_file()
