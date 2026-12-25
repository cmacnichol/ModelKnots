from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from fake_omlx import FakeOmlx, Model

from modelknots import measure
from modelknots.cli import main

KEY_ENV = "MODELKNOTS_TEST_KEY"


@dataclass
class Result:
    code: int
    out: str
    err: str

    def line(self, start: str) -> str:
        """The one line of the output that begins with this, with single spaces."""
        found = [" ".join(line.split()) for line in self.out.splitlines()]
        found = [line for line in found if line.split(" ")[: len(start.split())] == start.split()]
        assert len(found) == 1, f"{len(found)} lines begin with {start!r} in:\n{self.out}{self.err}"
        return found[0]


@pytest.fixture
def omlx(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeOmlx]:
    with FakeOmlx().running() as fake:
        monkeypatch.setenv(KEY_ENV, fake.key)
        yield fake


@pytest.fixture
def run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Callable[..., Result]:
    """Runs the command in a folder of its own, with this text as its config file."""
    monkeypatch.chdir(tmp_path)

    def run(*arguments: str, config: str | None = None) -> Result:
        if config is not None:
            (tmp_path / "config").mkdir(exist_ok=True)
            (tmp_path / "config" / "modelknots.yml").write_text(config, encoding="utf-8")
        code = main(list(arguments))
        printed = capsys.readouterr()
        return Result(code, printed.out, printed.err)

    return run


@pytest.fixture
def studio(omlx: FakeOmlx) -> str:
    """A config file with the simulated oMLX as its one provider, `studio`."""
    return f"""
providers:
  - name: studio
    type: omlx
    address: {omlx.address}
    key_env: {KEY_ENV}
"""


@pytest.fixture
def start(run, omlx, studio, monkeypatch, tmp_path):
    """Runs a test of `Qwen3-30B-4bit`, or of what is named, and answers the question with this."""
    monkeypatch.setattr(measure, "POLL_S", 0.01)
    monkeypatch.setattr(measure, "UNLOAD_S", 3)
    monkeypatch.setattr(measure, "BUSY_S", 3)
    monkeypatch.setattr(measure, "AWAY_S", 0.2, raising=False)
    omlx.models = [Model("Qwen3-30B-4bit"), Model("Gemma-4"), Model("Phi-5")]
    (tmp_path / "prompt.txt").write_text("It was a dark night.\n", encoding="utf-8")

    def start(*more: str, answer="y", model: str | None = "Qwen3-30B-4bit", models=()):
        start.asked = 0

        def reply(question: str) -> str:
            start.asked += 1
            return answer() if callable(answer) else answer

        monkeypatch.setattr("builtins.input", reply)
        named = models or ([model] if model else [])
        return run("run", "studio", *named, "--prompt", "prompt.txt", *more, config=studio)

    return start
