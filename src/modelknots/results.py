"""The results file. Everything is written as soon as it is known, so a run that breaks off keeps
what it has."""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from modelknots import __version__
from modelknots.config import ProviderConfig
from modelknots.problems import Problem
from modelknots.prompt import Prompt
from modelknots.providers.base import Answer, Snapshot

DEFAULT_PATH = Path("data/modelknots.db")
LAYOUT = 1
"""Kept in the file as `user_version`. Raise it with every change of the tables."""
TABLES = f"""
BEGIN;
CREATE TABLE run (
    id INTEGER PRIMARY KEY,
    started TEXT NOT NULL,
    ended TEXT,
    provider TEXT NOT NULL,
    provider_type TEXT NOT NULL,
    address TEXT NOT NULL,
    engine TEXT NOT NULL,
    engine_version TEXT,
    prompt_name TEXT NOT NULL,
    prompt_fingerprint TEXT NOT NULL,
    output_tokens INTEGER NOT NULL,
    modelknots_version TEXT NOT NULL
);
CREATE TABLE test (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES run (id),
    model TEXT NOT NULL,
    preset TEXT NOT NULL,
    started TEXT NOT NULL,
    ended TEXT,
    load_s REAL,
    end_to_end_s REAL,
    error TEXT
);
CREATE TABLE sample (
    id INTEGER PRIMARY KEY,
    test_id INTEGER NOT NULL REFERENCES test (id),
    first_answer INTEGER NOT NULL,
    first_token_s REAL NOT NULL,
    total_s REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    cached_tokens INTEGER,
    output_tokens INTEGER NOT NULL,
    prompt_tokens_per_s REAL,
    generation_tokens_per_s REAL,
    engine_figures TEXT NOT NULL,
    reasoning TEXT NOT NULL,
    text TEXT NOT NULL
);
PRAGMA user_version = {LAYOUT};
COMMIT;
"""


@dataclass(frozen=True)
class StoredTest:
    model: str
    preset: str
    ended: bool
    load_s: float | None
    end_to_end_s: float | None
    error: str | None
    first_answer: Answer | None
    measured: tuple[Answer, ...]


@dataclass(frozen=True)
class StoredRun:
    id: int
    started: datetime
    provider: str
    engine: str
    engine_version: str | None
    prompt_name: str
    prompt_fingerprint: str
    output_tokens: int
    tests: tuple[StoredTest, ...]


class Results:
    def __init__(self, path: Path, *, create: bool) -> None:
        where = path.as_posix()
        if not create and not path.is_file():
            raise Problem(f"there are no results in {where} yet")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, isolation_level=None)
            layout = self._db.execute("PRAGMA user_version").fetchone()[0]
            empty = not self._db.execute("SELECT 1 FROM sqlite_master").fetchone()
            if layout == 0 and empty and create:
                self._db.executescript(TABLES)
                layout = LAYOUT
        except (OSError, sqlite3.Error) as error:
            raise Problem(f"{where} cannot be used for results ({error})") from None
        if layout > LAYOUT:
            raise Problem(f"{where} was written by a newer ModelKnots")
        if layout != LAYOUT:
            raise Problem(f"{where} is not a results file of ModelKnots")
        self._db.row_factory = sqlite3.Row

    def close(self) -> None:
        self._db.close()

    def start_run(
        self, provider: ProviderConfig, snapshot: Snapshot, prompt: Prompt, output_tokens: int
    ) -> int:
        return self._insert(
            "run",
            started=_now(),
            provider=provider.name,
            provider_type=provider.type,
            address=provider.address,
            engine=snapshot.engine,
            engine_version=snapshot.version,
            prompt_name=prompt.name,
            prompt_fingerprint=prompt.fingerprint,
            output_tokens=output_tokens,
            modelknots_version=__version__,
        )

    def end_run(self, run: int) -> None:
        self._db.execute("UPDATE run SET ended = ? WHERE id = ?", (_now(), run))

    def start_test(self, run: int, model: str, preset: str) -> int:
        return self._insert("test", run_id=run, model=model, preset=preset, started=_now())

    def set_load(self, test: int, seconds: float) -> None:
        self._db.execute("UPDATE test SET load_s = ? WHERE id = ?", (seconds, test))

    def set_end_to_end(self, test: int, seconds: float) -> None:
        self._db.execute("UPDATE test SET end_to_end_s = ? WHERE id = ?", (seconds, test))

    def end_test(self, test: int, error: str | None) -> None:
        self._db.execute("UPDATE test SET ended = ?, error = ? WHERE id = ?", (_now(), error, test))

    def add_sample(self, test: int, answer: Answer, *, first_answer: bool) -> None:
        self._insert(
            "sample",
            test_id=test,
            first_answer=first_answer,
            first_token_s=answer.first_token_s,
            total_s=answer.total_s,
            prompt_tokens=answer.prompt_tokens,
            cached_tokens=answer.cached_tokens,
            output_tokens=answer.output_tokens,
            prompt_tokens_per_s=answer.prompt_tokens_per_s,
            generation_tokens_per_s=answer.generation_tokens_per_s,
            engine_figures=json.dumps(answer.engine_figures),
            reasoning=answer.reasoning,
            text=answer.text,
        )

    def read(self, number: int | None) -> StoredRun:
        """That run, or the latest."""
        run = self._db.execute(
            "SELECT * FROM run WHERE id = coalesce(?, (SELECT max(id) FROM run))", (number,)
        ).fetchone()
        if run is None:
            raise Problem("there is no run yet" if number is None else f"there is no run {number}")
        tests = self._db.execute("SELECT * FROM test WHERE run_id = ? ORDER BY id", (run["id"],))
        return StoredRun(
            id=run["id"],
            started=datetime.fromisoformat(run["started"]),
            provider=run["provider"],
            engine=run["engine"],
            engine_version=run["engine_version"],
            prompt_name=run["prompt_name"],
            prompt_fingerprint=run["prompt_fingerprint"],
            output_tokens=run["output_tokens"],
            tests=tuple(self._test(row) for row in tests.fetchall()),
        )

    def _test(self, row: sqlite3.Row) -> StoredTest:
        samples = self._db.execute(
            "SELECT * FROM sample WHERE test_id = ? ORDER BY id", (row["id"],)
        ).fetchall()
        return StoredTest(
            model=row["model"],
            preset=row["preset"],
            ended=row["ended"] is not None,
            load_s=row["load_s"],
            end_to_end_s=row["end_to_end_s"],
            error=row["error"],
            first_answer=next((_answer(row) for row in samples if row["first_answer"]), None),
            measured=tuple(_answer(row) for row in samples if not row["first_answer"]),
        )

    def _insert(self, table: str, **values: object) -> int:
        names = ", ".join(values)
        marks = ", ".join("?" * len(values))
        with closing(self._db.cursor()) as cursor:
            cursor.execute(
                f"INSERT INTO {table} ({names}) VALUES ({marks})", tuple(values.values())
            )
            assert cursor.lastrowid is not None
            return cursor.lastrowid


def _answer(row: sqlite3.Row) -> Answer:
    return Answer(
        first_token_s=row["first_token_s"],
        total_s=row["total_s"],
        prompt_tokens=row["prompt_tokens"],
        cached_tokens=row["cached_tokens"],
        output_tokens=row["output_tokens"],
        reasoning=row["reasoning"],
        text=row["text"],
        engine_figures=json.loads(row["engine_figures"]),
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
