import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pytest
from fake_modelharbor import Artifact, Engine, FakeModelHarbor
from fake_omlx import FakeOmlx, Model

from modelknots import copying, measure
from modelknots.cli import main

KEY_ENV = "MODELKNOTS_TEST_KEY"
REVISION = "0123456789abcdef0123456789abcdef01234567"

ADDED = {
    3: {"test": ("configuration", "configuration_fingerprint", "memory_limit_bytes")},
    4: {"test": ("skip_reason",), "sample": ("load_within",)},
    5: {
        "test": (
            "alias",
            "source_repository",
            "revision",
            "quantization",
            "format",
            "origin",
            "unknown_reason",
        )
    },
    6: {
        "run": ("ssd_bytes_per_s",),
        "test": ("was_loaded", "loaded_bytes", "load_bytes_per_s"),
        "sample": ("load_bytes_per_s",),
    },
    7: {"test": ("host_before", "host_after")},
    8: {"run": ("note",), "test": ("memory_used_bytes",)},
    9: {"copy": ()},
    10: {
        "copied": (),
        "copy": (
            "goes_back_to", "brings", "request_note", "forgotten", "copy_s", "waited_s",
            "unknown_reason",
        ),
    },
}
"""The columns that came with each layout of the results file. A table without any is new itself."""


def to_layout(layout: int, path: Path) -> None:
    """Turns a results file into one of that older layout."""
    with closing(sqlite3.connect(path)) as db:
        for newer in range(max(ADDED), layout, -1):
            for table, columns in ADDED[newer].items():
                if not columns:
                    db.execute(f"DROP TABLE {table}")
                for column in columns:
                    db.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        db.execute(f"PRAGMA user_version = {layout}")
        db.commit()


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

    def under(self, head: str) -> list[str]:
        """What is behind this head and in the lines below it that have none."""
        lines = self.out.splitlines()
        [at] = [number for number, line in enumerate(lines) if line.startswith(f"{head}  ")]
        found = [lines[at].removeprefix(head).strip()]
        for line in lines[at + 1 :]:
            if not line.startswith(" " * 10):
                break
            found.append(line.strip())
        return found

    def section(self, title: str) -> list[str]:
        """What is below this title, one in each, with single spaces."""
        lines = self.out.splitlines()
        found: list[str] = []
        for line in lines[lines.index(title) + 1 :]:
            if not line.startswith("  "):
                break
            words = " ".join(line.split())
            if line.startswith("    "):
                found[-1] += f" {words}"
            else:
                found.append(words)
        return found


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
    """Runs a test of `Qwen3-30B-4bit`, or of what is named, and answers each question with this. It
    keeps what was asked in `questions`."""
    monkeypatch.setattr(measure, "POLL_S", 0.01)
    monkeypatch.setattr(measure, "UNLOAD_S", 3)
    monkeypatch.setattr(measure, "BUSY_S", 3)
    monkeypatch.setattr(measure, "AWAY_S", 0.2, raising=False)
    monkeypatch.setattr(measure, "REFRESH_S", 3)
    monkeypatch.setattr(measure, "ASK_MODELHARBOR_S", 0.01)
    monkeypatch.setattr(copying, "ASK_S", 0.01)
    monkeypatch.setattr(copying, "WAIT_S", 3)
    monkeypatch.setattr(copying, "SETTLE_S", 0.05)
    omlx.models = [Model("Qwen3-30B-4bit"), Model("Gemma-4"), Model("Phi-5")]
    (tmp_path / "prompt.txt").write_text("It was a dark night.\n", encoding="utf-8")

    def start(
        *more: str, answer="y", model: str | None = "Qwen3-30B-4bit", models=(), config=studio
    ):
        start.asked, start.questions = 0, []

        def reply(question: str) -> str:
            start.asked += 1
            start.questions.append(question.strip())
            return answer() if callable(answer) else answer

        monkeypatch.setattr("builtins.input", reply)
        named = models or ([model] if model else [])
        return run("run", "studio", *named, "--prompt", "prompt.txt", *more, config=config)

    return start


@pytest.fixture
def harbor(omlx):
    """One that watches the simulated oMLX and knows its first model."""
    engine = Engine([("Qwen3-30B-4bit", 7)], url=omlx.address)
    artifact = Artifact(7, "qwen3-30b", "mlx-community/Qwen3-30B-4bit", REVISION)
    with FakeModelHarbor([engine], [artifact]).running() as fake:
        yield fake


@pytest.fixture
def with_harbor(harbor, studio):
    """The config file with this ModelHarbor, and with its first engine as the provider's."""

    def with_harbor(named: str | None = "host-1/omlx", key_env: str | None = None) -> str:
        name = f"    modelharbor_engine: {named}\n" if named else ""
        key = f"  key_env: {key_env}\n" if key_env else ""
        return f"{studio}{name}\nmodelharbor:\n  address: {harbor.address}\n{key}"

    return with_harbor


@pytest.fixture
def start_with(start, with_harbor):
    """Runs a test with this ModelHarbor, and its first engine, in the config file."""

    def start_with(*more, named="host-1/omlx", key_env=None, **how):
        return start(*more, config=with_harbor(named, key_env), **how)

    return start_with
