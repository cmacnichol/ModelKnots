"""Choosing what every answer reads."""

import re
from pathlib import Path

import pytest

from modelknots import prompt

README = (Path(__file__).parent.parent / "prompts" / "README.md").read_text(encoding="utf-8")


def test_a_run_takes_a_built_in_prompt_by_its_name(start, run, omlx):
    result = start("--prompt", "three-men-in-a-boat")

    assert result.code == 0
    # Before the question, and the same as with its path. So it goes on with the same series.
    assert "Prompt    three-men-in-a-boat.txt, 512 tokens out, a first answer" in result.out
    assert "sha256 816cce51175c" in run("show").line("Prompt three-men-in-a-boat.txt,")
    assert all("Harris" in chat["messages"][0]["content"] for chat in omlx.chats)


def test_a_file_of_the_user_comes_first(start, run, tmp_path):
    (tmp_path / "three-men-in-a-boat.txt").write_text("My own.", encoding="utf-8")

    start("--prompt", "three-men-in-a-boat.txt")

    assert "816cce51175c" not in run("show").out


def test_an_unknown_name_says_which_there_are(start, omlx):
    result = start("--prompt", "four-men")

    assert result.code == 1 and start.asked == 0 and omlx.chats == []
    assert result.err == (
        "error: the prompt four-men could not be read, because there is no such file. "
        "Built in: three-men-in-a-boat, sqlite-printf, the-spring-chart\n"
    )


def test_they_are_listed_with_what_they_are_for(run, start, studio):
    assert run("prompts").out.splitlines() == [
        "Built in",
        "  three-men-in-a-boat  about 16,000 tokens  English prose, to be retold at length",
        "  sqlite-printf        about 18,000 tokens  C code, to write tests for",
        "  the-spring-chart     about 16,000 tokens  The background of a story, to write it",
    ]

    start()
    run("job", "add", "nightly", "studio", "--prompt", "prompt.txt", config=studio)
    assert "  stored:prompt.txt    21 characters" in run("prompts").out


def test_a_run_takes_a_prompt_that_a_job_has_stored(start, run, studio, tmp_path):
    start(answer="n")
    run("job", "add", "nightly", "studio", "--prompt", "prompt.txt", config=studio)
    (tmp_path / "prompt.txt").unlink()

    assert start("--prompt", "stored:prompt.txt").code == 0
    assert run("show").line("Prompt prompt.txt,")
    assert "no prompt other.txt is stored" in start("--prompt", "stored:other.txt").err


@pytest.mark.parametrize("each", prompt.BUILT_IN, ids=lambda each: each.name)
def test_nobody_has_edited_one(each):
    """Even one changed character would begin a new series."""
    [about] = [part for part in README.split("\n## ") if part.startswith(f"{each.name}.txt\n")]
    [known] = re.findall(r"^\| SHA-256 \| `([0-9a-f]{64})` \|$", about, re.MULTILINE)
    counts = [int(count.replace(",", "")) for count in re.findall(r"\| ([\d,]+) \(tok", about)]

    assert prompt.read_built_in(each).fingerprint == known
    # Tokenizers differ most in how fine they split code.
    assert counts and all(abs(count - each.tokens) < each.tokens / 10 for count in counts)
