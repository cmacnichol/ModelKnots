import os
import re
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from browsing import Browser
from fake_modelharbor import NAS, SSD, Artifact, Engine, FakeModelHarbor
from fake_omlx import FakeOmlx, Model
from keeping import DATABASE, PASSWORD_ENV, SERVER, on_the_server, opened, place, section

from modelknots import cli, config, copying, measure, service
from modelknots.cli import main
from modelknots.web.access import PASSWORD
from modelknots.web.server import open_to

KEY_ENV = "MODELKNOTS_TEST_KEY"
SECRET = "correct horse"
"""The password of the web app, when it has one."""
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
    11: {"figures": ()},
    12: {"run": ("computer", "job"), "job_start": (), "job": (), "prompt": (), "service": ()},
    13: {"provider": ()},
    14: {"run": ("ssd_measured", "ssd_unknown_reason")},
    15: {"run": ("matchup_id", "matchup_round", "matchup_side"), "matchup": ()},
    16: {"provider": ("host",)},
}
"""The columns that came with each layout of the results file. A table without any is new itself."""


def to_layout(layout: int, path: Path) -> None:
    """Turns a results file into one of that older layout."""
    if SERVER and not path.exists():
        pytest.skip("only files had this layout")
    with closing(sqlite3.connect(path)) as db:
        _take_out(db, layout)
        db.execute(f"PRAGMA user_version = {layout}")
        db.commit()


def to_layout_anywhere(layout: int) -> None:
    """The same for the results of this test, also in a database. Those began with layout 10."""
    with opened(Path()) as db:
        _take_out(db, layout)
        db.execute(
            f"UPDATE layout SET number = {layout}" if SERVER else f"PRAGMA user_version = {layout}"
        )


def _take_out(db, layout: int) -> None:
    for newer in range(max(ADDED), layout, -1):
        for table, columns in ADDED[newer].items():
            if not columns:
                db.execute(f"DROP TABLE {table}")
            for column in columns:
                db.execute(f"ALTER TABLE {table} DROP COLUMN {column}")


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


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """`MODELKNOTS_TEST_PART=2/4` runs the second of four parts, so that several processes or
    computers can share the tests. It takes every fourth, because the slow ones are next to each
    other."""
    part, _, parts = os.environ.get("MODELKNOTS_TEST_PART", "1/1").partition("/")
    assert 1 <= int(part) <= int(parts)
    items[:] = items[int(part) - 1 :: int(parts)]


@pytest.fixture(scope="session")
def database():
    """One on the server, for all tests of this process."""
    with on_the_server("postgres") as server:
        server.execute(f"CREATE DATABASE {DATABASE}")
        yield
        server.execute(f"DROP DATABASE {DATABASE} WITH (FORCE)")


@pytest.fixture(autouse=True)
def folder_of_its_own(tmp_path, monkeypatch) -> None:
    """For every test, also one that needs no command. The usual results file is named from the
    folder one is in, so without this a test could write to the results of whoever runs it."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def without_the_keys_of_the_user(monkeypatch) -> None:
    """A test must neither find them nor send them anywhere."""
    for name in os.environ:
        if name.startswith("MODELKNOTS_") and not name.startswith("MODELKNOTS_TEST_"):
            monkeypatch.delenv(name)


@pytest.fixture(autouse=bool(SERVER))
def empty_database(database, monkeypatch):
    monkeypatch.setenv(PASSWORD_ENV, urlsplit(SERVER).password)
    with on_the_server(DATABASE) as db:
        db.execute("DROP SCHEMA IF EXISTS modelknots CASCADE")


@pytest.fixture
def omlx(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeOmlx]:
    with FakeOmlx().running() as fake:
        monkeypatch.setenv(KEY_ENV, fake.key)
        yield fake


@pytest.fixture
def run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> Callable[..., Result]:
    """Runs the command with this text as its config file."""

    def run(*arguments: str, config: str | None = None) -> Result:
        if config is not None:
            if SERVER and "postgresql:" not in config:
                config += section()
            (tmp_path / "config").mkdir(exist_ok=True)
            (tmp_path / "config" / "modelknots.yml").write_text(config, encoding="utf-8")
        elif (
            SERVER
            and arguments[0] in ("show", "compare", "series", "note", "matchup")
            and not (tmp_path / "config").exists()
        ):
            # These do without a config file, but not without the name of the database.
            return run(*arguments, config="providers: []\n")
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


@pytest.fixture
def glm(harbor, omlx):
    """A model that is only on a colder tier. What happens to it and to oMLX is in one log."""
    harbor.omlx, harbor.log = omlx, omlx.log
    harbor.artifacts[0].assigned = SSD
    model = Artifact(
        8, "glm-5", "someone/GLM-5-4bit", "89abcdef" * 5, copies={NAS: "verified"}, assigned=NAS
    )
    harbor.artifacts.append(model)
    return model


@pytest.fixture
def draft(harbor, glm):
    """What `glm-5` needs."""
    draft = Artifact(
        9, "glm-5-draft", "someone/GLM-5-draft-4bit", "1" * 40, role="draft", bytes=2_000_000_000,
        copies={NAS: "verified"},
    )
    harbor.artifacts.append(draft)
    glm.needs = ["glm-5-draft"]
    return draft


@pytest.fixture
def moves(harbor):
    """What was changed in ModelHarbor: the artifact and tier of each request."""
    return lambda: [(sent["artifact"], sent["tier"]) for sent in harbor.asked]


@pytest.fixture
def stored(tmp_path):
    def stored(what: str) -> list[tuple]:
        with opened(tmp_path) as db:
            return db.execute(what).fetchall()

    return stored


@pytest.fixture
def impatient(monkeypatch):
    """Does not wait long for what ModelHarbor does not begin."""
    monkeypatch.setattr(copying, "WAIT_S", 0.15)


@pytest.fixture
def when_it_says(monkeypatch):
    """Does something once, as soon as ModelKnots is about to say this."""

    def when_it_says(text, do):
        say, left = cli._say, [do]

        def said(line):
            if left and text in line:
                left.pop()()
            say(line)

        monkeypatch.setattr(cli, "_say", said)

    return when_it_says


@pytest.fixture
def wrongly_valid(harbor, omlx, stored):
    """The samples that count although ModelHarbor was copying or removing something."""
    during = []

    def look(path):
        if "chat/completions" in path:
            during.append(any(job.state == "running" for job in harbor.jobs))

    omlx.on_request = look

    def wrongly_valid() -> list[str]:
        states = [state for state, in stored("SELECT state FROM sample ORDER BY id")]
        # One of a run that was killed may be missing.
        latest = zip(reversed(states), reversed(during), strict=False)
        return [state for state, was_moving in latest if was_moving and state == "valid"]

    return wrongly_valid


@pytest.fixture
def charted(tmp_path):
    """The figures for charts as they are, one row for each test."""

    def charted() -> list[SimpleNamespace]:
        with opened(tmp_path) as db:
            found = db.execute("SELECT * FROM figures ORDER BY test_id")
            names = [column[0] for column in found.description]
            return [SimpleNamespace(**dict(zip(names, row, strict=True))) for row in found]

    return charted


@pytest.fixture
def app(run, studio, start):
    """Opens the web app, with the simulated oMLX as `studio`, and a browser for it."""
    opened, browsers = [], []

    def app(config_text: str = studio, address: str = "127.0.0.1:0") -> Browser:
        run("prompts", config=config_text)
        said: list[str] = []
        at_work = service.Service(place(), [], said.append)
        web = open_to(address, at_work, config.DEFAULT_PATH, place(), said.append)
        web.__enter__()
        opened.append((web, at_work))
        [port] = re.findall(r"^The web app is at http://\S+:(\d+)$", said[0])
        browsers.append(Browser(f"http://127.0.0.1:{port}"))
        browsers[-1].service, browsers[-1].said = at_work, said
        return browsers[-1]

    yield app
    for browser in browsers:
        browser.close()
    for web, at_work in opened:
        if at_work.is_busy:
            at_work.command.stop()
            at_work.command.wait(60)
        web.__exit__(None, None, None)


@pytest.fixture
def with_password(monkeypatch):
    monkeypatch.setenv(PASSWORD, SECRET)


@pytest.fixture
def no_requests(monkeypatch):
    """Fails when the web app asks anyone."""
    def ask(*_, **__):
        raise AssertionError("a provider was asked")

    monkeypatch.setattr("modelknots.http.Api.__init__", ask)
