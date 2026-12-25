"""The results file. Everything is written as soon as it is known, so a run that breaks off keeps
what it has."""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from modelknots import __version__
from modelknots.berth import HostCheck, Moment
from modelknots.choosing import Choice
from modelknots.config import ProviderConfig
from modelknots.configuration import Configuration
from modelknots.judging import Sample, State, Verdict, for_median, together
from modelknots.lock import Lock
from modelknots.modelharbor import (
    Artifact,
    Brought,
    Copied,
    CopiedModel,
    Copyable,
    Loan,
    Origin,
)
from modelknots.problems import Problem
from modelknots.prompt import Prompt
from modelknots.providers.base import Answer, Snapshot

DEFAULT_PATH = Path("data/modelknots.db")
LAYOUT = 10
"""Kept in the file as `user_version`. Raise it with every change of the tables, and add the way
from the one before to `CHANGES`."""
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
    modelknots_version TEXT NOT NULL,
    ssd_bytes_per_s REAL,
    note TEXT
);
CREATE TABLE test (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES run (id),
    model TEXT NOT NULL,
    preset TEXT NOT NULL,
    started TEXT NOT NULL,
    ended TEXT,
    load_s REAL,
    error TEXT,
    skip_reason TEXT,
    configuration TEXT,
    configuration_fingerprint TEXT,
    memory_limit_bytes INTEGER,
    alias TEXT,
    source_repository TEXT,
    revision TEXT,
    quantization TEXT,
    format TEXT,
    origin TEXT,
    unknown_reason TEXT,
    was_loaded INTEGER,
    loaded_bytes INTEGER,
    load_bytes_per_s REAL,
    host_before TEXT,
    host_after TEXT,
    memory_used_bytes INTEGER
);
CREATE TABLE sample (
    id INTEGER PRIMARY KEY,
    test_id INTEGER NOT NULL REFERENCES test (id),
    number INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    load_s REAL,
    first_token_s REAL NOT NULL,
    total_s REAL NOT NULL,
    prompt_tokens INTEGER,
    cached_tokens INTEGER,
    output_tokens INTEGER,
    cache_kept_out TEXT,
    prompt_tokens_per_s REAL,
    generation_tokens_per_s REAL,
    engine_figures TEXT NOT NULL,
    reasoning TEXT NOT NULL,
    text TEXT NOT NULL,
    state TEXT NOT NULL,
    reason TEXT,
    load_within INTEGER NOT NULL DEFAULT 0,
    load_bytes_per_s REAL
);
CREATE TABLE copy (
    id INTEGER PRIMARY KEY,
    test_id INTEGER NOT NULL REFERENCES test (id),
    modelharbor TEXT NOT NULL,
    artifact INTEGER NOT NULL,
    alias TEXT NOT NULL,
    bytes INTEGER,
    tier TEXT NOT NULL,
    tier_before TEXT,
    asked TEXT NOT NULL,
    put_back TEXT,
    taken_off TEXT,
    goes_back_to TEXT NOT NULL,
    brings TEXT NOT NULL,
    request_note TEXT,
    forgotten TEXT,
    copy_s REAL,
    waited_s REAL,
    unknown_reason TEXT
);
CREATE TABLE copied (
    id INTEGER PRIMARY KEY,
    copy_id INTEGER NOT NULL REFERENCES copy (id),
    alias TEXT NOT NULL,
    source_tier TEXT,
    source_role TEXT,
    bytes INTEGER
);
PRAGMA user_version = {LAYOUT};
COMMIT;
"""
"""A sample has the number 0 when it is a first answer, and `load_s` is then the load before it. A
test has a `load_s` only for a load after which the first answer never came. With `load_within`, the
load happened within the first answer: `load_s` is then the engine's own time for it, if it reports
one, and the times of the answer hold it too. The speeds never do. `loaded_bytes` is how much each
load of the test read, and `was_loaded` whether the model was loaded when the run began. A load came
from memory when its `load_bytes_per_s` is above the run's `ssd_bytes_per_s`, which the config file
had for the SSD. The speed of a load and the fingerprint are there for queries: ModelKnots itself
calculates them again. `host_before` and `host_after` are what Berth saw on the host, as JSON. They
are empty without a Berth, and `problem` in them says why nothing could be checked.
`memory_used_bytes` is what the engine measured for the model after its load, so without the memory
that a long prompt takes besides. `note` is what the user wrote about the run. A `copy` is stored
before ModelHarbor, at the address in `modelharbor`, is asked to make it. Until `put_back`, when its
assigned tier needed no restoring any more, the model may still be assigned to `tier` instead of
`tier_before`. Without a `tier_before` it had no assigned tier: ModelHarbor was asked to move it to
`tier` once, and `put_back` is when it accepted to move it back to `goes_back_to`, or need not.
Until `taken_off`, it may still be on `tier`. `brings` is what came along, as JSON: for each the
`artifact`, `name` and `bytes`, and in `stays` whether ModelHarbor leaves it on `tier`. When a run
ends before `put_back` or `taken_off`, the next one sees to it, so both can be later than the run.
It finds the request among ModelHarbor's by the `request_note`. Neither matters any more once the
copy is `forgotten`, because the request changed nothing, someone else has decided about the model
since, or the user has dismissed it. `copy_s` is what the transfer took with the check of the files,
on ModelHarbor's clock. It is a part of the end-to-end time, and `unknown_reason` says why it is
empty. `waited_s` is the rest of the time from `asked` until the engine listed the model, and no
part of the end-to-end time.
`copied` has each model that was transferred for a copy, the tested one first and then what came
along, such as its draft model. Its `source_tier` is the one it really came from. A test that found
its model copied for an earlier test of the run has no `copy`."""
CHANGES = {
    1: (
        "ALTER TABLE sample RENAME TO old_sample",
        """
        CREATE TABLE sample (
            id INTEGER PRIMARY KEY,
            test_id INTEGER NOT NULL REFERENCES test (id),
            number INTEGER NOT NULL,
            attempt INTEGER NOT NULL,
            load_s REAL,
            first_token_s REAL NOT NULL,
            total_s REAL NOT NULL,
            prompt_tokens INTEGER,
            cached_tokens INTEGER,
            output_tokens INTEGER,
            cache_kept_out TEXT,
            prompt_tokens_per_s REAL,
            generation_tokens_per_s REAL,
            engine_figures TEXT NOT NULL,
            reasoning TEXT NOT NULL,
            text TEXT NOT NULL,
            state TEXT NOT NULL,
            reason TEXT
        )
        """,
        """
        INSERT INTO sample (
            id, test_id, number, attempt, load_s, first_token_s, total_s, prompt_tokens,
            cached_tokens, output_tokens, prompt_tokens_per_s, generation_tokens_per_s,
            engine_figures, reasoning, text, state, reason
        )
        SELECT old.id, old.test_id,
            CASE WHEN first_answer THEN 0
                ELSE row_number() OVER (PARTITION BY old.test_id, first_answer ORDER BY old.id)
            END,
            1, CASE WHEN first_answer THEN test.load_s END, first_token_s, total_s, prompt_tokens,
            cached_tokens, old.output_tokens, prompt_tokens_per_s, generation_tokens_per_s,
            engine_figures, reasoning, text,
            CASE WHEN cached_tokens > 0 OR old.output_tokens != run.output_tokens THEN 'invalid'
                ELSE 'unverified' END,
            CASE
                WHEN cached_tokens > 0 THEN printf(
                    '%,d of %,d prompt tokens came from the cache', cached_tokens, prompt_tokens)
                WHEN old.output_tokens != run.output_tokens THEN printf(
                    '%,d tokens came out instead of %,d', old.output_tokens, run.output_tokens)
                ELSE 'it was stored before samples were judged' END
        FROM old_sample AS old
        JOIN test ON test.id = old.test_id
        JOIN run ON run.id = test.run_id
        """,
        "UPDATE test SET load_s = NULL WHERE id IN (SELECT test_id FROM sample WHERE number = 0)",
        "DROP TABLE old_sample",
        "ALTER TABLE test DROP COLUMN end_to_end_s",
    ),
    2: (
        "ALTER TABLE test ADD COLUMN configuration TEXT",
        "ALTER TABLE test ADD COLUMN configuration_fingerprint TEXT",
        "ALTER TABLE test ADD COLUMN memory_limit_bytes INTEGER",
    ),
    3: (
        "ALTER TABLE test ADD COLUMN skip_reason TEXT",
        "ALTER TABLE sample ADD COLUMN load_within INTEGER NOT NULL DEFAULT 0",
    ),
    4: (
        "ALTER TABLE test ADD COLUMN alias TEXT",
        "ALTER TABLE test ADD COLUMN source_repository TEXT",
        "ALTER TABLE test ADD COLUMN revision TEXT",
        "ALTER TABLE test ADD COLUMN quantization TEXT",
        "ALTER TABLE test ADD COLUMN format TEXT",
        "ALTER TABLE test ADD COLUMN origin TEXT",
        "ALTER TABLE test ADD COLUMN unknown_reason TEXT",
    ),
    5: (
        "ALTER TABLE run ADD COLUMN ssd_bytes_per_s REAL",
        "ALTER TABLE test ADD COLUMN was_loaded INTEGER",
        "ALTER TABLE test ADD COLUMN loaded_bytes INTEGER",
        "ALTER TABLE test ADD COLUMN load_bytes_per_s REAL",
        "ALTER TABLE sample ADD COLUMN load_bytes_per_s REAL",
    ),
    6: (
        "ALTER TABLE test ADD COLUMN host_before TEXT",
        "ALTER TABLE test ADD COLUMN host_after TEXT",
    ),
    7: (
        "ALTER TABLE run ADD COLUMN note TEXT",
        "ALTER TABLE test ADD COLUMN memory_used_bytes INTEGER",
    ),
    8: (
        """
        CREATE TABLE copy (
            id INTEGER PRIMARY KEY,
            test_id INTEGER NOT NULL REFERENCES test (id),
            modelharbor TEXT NOT NULL,
            artifact INTEGER NOT NULL,
            alias TEXT NOT NULL,
            bytes INTEGER,
            tier TEXT NOT NULL,
            tier_before TEXT NOT NULL,
            asked TEXT NOT NULL,
            put_back TEXT,
            taken_off TEXT
        )
        """,
    ),
    9: (
        "ALTER TABLE copy RENAME TO old_copy",
        """
        CREATE TABLE copy (
            id INTEGER PRIMARY KEY,
            test_id INTEGER NOT NULL REFERENCES test (id),
            modelharbor TEXT NOT NULL,
            artifact INTEGER NOT NULL,
            alias TEXT NOT NULL,
            bytes INTEGER,
            tier TEXT NOT NULL,
            tier_before TEXT,
            asked TEXT NOT NULL,
            put_back TEXT,
            taken_off TEXT,
            goes_back_to TEXT NOT NULL,
            brings TEXT NOT NULL,
            request_note TEXT,
            forgotten TEXT,
            copy_s REAL,
            waited_s REAL,
            unknown_reason TEXT
        )
        """,
        """
        INSERT INTO copy
        SELECT id, test_id, modelharbor, artifact, alias, bytes, tier, tier_before, asked, put_back,
            taken_off, tier_before, '[]', NULL, NULL, NULL, NULL, NULL
        FROM old_copy
        """,
        "DROP TABLE old_copy",
        """
        CREATE TABLE copied (
            id INTEGER PRIMARY KEY,
            copy_id INTEGER NOT NULL REFERENCES copy (id),
            alias TEXT NOT NULL,
            source_tier TEXT,
            source_role TEXT,
            bytes INTEGER
        )
        """,
    ),
}
"""What turns a file with this layout into one with the next. These stay as they are when `TABLES`
changes."""


TESTED, FAILED, SKIPPED = OUTCOMES = ("tested", "failed", "skipped")
"""What can become of a test."""


@dataclass(frozen=True)
class Load:
    """One whose time was measured."""

    seconds: float
    bytes: int | None
    """How much of the model's files it read, if that is known."""
    ssd_bytes_per_s: float | None
    """How fast the SSD reads, if the user had set it."""

    @property
    def bytes_per_s(self) -> float | None:
        return self.bytes / self.seconds if self.bytes and self.seconds else None

    @property
    def is_from_memory(self) -> bool | None:
        """None when nobody can tell."""
        if self.bytes_per_s is None or self.ssd_bytes_per_s is None:
            return None
        return self.bytes_per_s > self.ssd_bytes_per_s


@dataclass(frozen=True)
class StoredTest:
    choice: Choice
    load_s: float | None
    """Of a load after which the first answer never came."""
    error: str | None
    """Why it failed, if it did."""
    skip_reason: str | None
    """Why it was not carried out, if it was not."""
    configuration: Configuration | None
    """None when it was stored before this was recorded, or ended before it was read."""
    memory_limit_bytes: int | None
    """The engine's, right before the load."""
    artifact: Artifact | None
    """None when it was stored before this was recorded, or ended before it was looked up."""
    was_loaded: bool | None
    """Whether the model was loaded when the run began. None when it was stored before this was
    recorded."""
    loaded_bytes: int | None
    ssd_bytes_per_s: float | None
    host_before: HostCheck | None
    """Right before the model was first loaded. None without a Berth, or when the test did not come
    that far."""
    host_after: HostCheck | None
    """The same after the last sample."""
    memory_used_bytes: int | None
    """By the model after its load. None when nothing was loaded, when the engine did not measure it
    or when it was stored before this was recorded."""
    samples: tuple[Sample, ...]
    """In the order they were taken."""
    copy: Copied | None
    """What was copied to the serving tier for this test. None when nothing was."""
    copied_for: Choice | None
    """The earlier test of the run that its model was copied for, if it was."""

    @property
    def end_to_end_s(self) -> float | None:
        """With the copy, unless that has no time. None when it was not measured."""
        first = self.first_answer
        if first is None or first.end_to_end_s is None:
            return None
        copy_s = self.copy.seconds if self.copy else None
        return first.end_to_end_s + (copy_s or 0)

    @property
    def is_incomplete(self) -> bool:
        """Whether its end-to-end time lacks a copy, because nobody can tell how long it took."""
        return self.copy is not None and self.copy.seconds is None

    @property
    def load(self) -> Load | None:
        """The one that the time to the first answer holds, or the one after which no first answer
        came. None when it was not measured."""
        first = self.first_answer
        seconds = first.load_s if first else self.load_s
        if seconds is None:
            return None
        return Load(seconds, self.loaded_bytes, self.ssd_bytes_per_s)

    @property
    def outcome(self) -> str:
        return SKIPPED if self.skip_reason else FAILED if self.error else TESTED

    @property
    def first_answer(self) -> Sample | None:
        """The last one, when it was repeated."""
        return next((sample for sample in reversed(self.samples) if sample.is_first_answer), None)

    @property
    def measured(self) -> list[Sample]:
        return [sample for sample in self.samples if not sample.is_first_answer]

    @property
    def usable(self) -> list[Sample]:
        """Those of the measured ones that its speeds are made of."""
        return for_median(self.measured)

    @property
    def is_unverified(self) -> bool:
        return any(sample.verdict.state == State.UNVERIFIED for sample in self.usable)


@dataclass(frozen=True)
class StoredCopy:
    """A copy for a test of which an earlier run did not see the end."""

    id: int
    run: int
    modelharbor: str
    """The address of the one that was asked."""
    loan: Loan
    asked: datetime
    request_note: str | None
    """None when it was stored before this was recorded."""
    is_put_back: bool
    """Whether its assigned tier needs nothing any more."""


@dataclass(frozen=True)
class StoredRun:
    id: int
    started: datetime
    ended: bool
    provider: str
    provider_type: str
    address: str
    engine: str
    engine_version: str | None
    prompt_name: str
    prompt_fingerprint: str
    output_tokens: int
    note: str | None
    """What the user wrote about it."""
    tests: tuple[StoredTest, ...]


class Results:
    def __init__(self, path: Path, *, create: bool) -> None:
        where = path.as_posix()
        self._path = path
        self._locks: dict[int, Lock] = {}
        """One for each run that nobody else may take for a stopped one."""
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
            if layout in CHANGES:
                layout = self._convert()
        except (OSError, sqlite3.Error) as error:
            raise Problem(f"{where} cannot be used for results ({error})") from None
        if layout > LAYOUT:
            raise Problem(f"{where} was written by a newer ModelKnots")
        if layout != LAYOUT:
            raise Problem(f"{where} is not a results file of ModelKnots")
        self._db.row_factory = sqlite3.Row

    def _convert(self) -> int:
        with self._all_or_nothing():
            # Someone else may have converted it since.
            layout: int = self._db.execute("PRAGMA user_version").fetchone()[0]
            while layout in CHANGES:
                for change in CHANGES[layout]:
                    self._db.execute(change)
                layout += 1
            self._db.execute(f"PRAGMA user_version = {layout}")
        return layout

    @contextmanager
    def _all_or_nothing(self) -> Iterator[None]:
        """When something within it fails, the file stays as it was."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def close(self) -> None:
        for lock in self._locks.values():
            lock.release()
        self._locks.clear()
        self._db.close()

    def start_run(
        self,
        provider: ProviderConfig,
        snapshot: Snapshot,
        prompt: Prompt,
        output_tokens: int,
        note: str | None = None,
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
            ssd_bytes_per_s=provider.ssd_bytes_per_s,
            note=note,
        )

    def set_note(self, run: int, note: str | None) -> None:
        self._db.execute("UPDATE run SET note = ? WHERE id = ?", (note, run))

    def end_run(self, run: int) -> None:
        self._db.execute("UPDATE run SET ended = ? WHERE id = ?", (_now(), run))

    def start_test(self, run: int, choice: Choice, *, was_loaded: bool) -> int:
        """`was_loaded` is whether the model was loaded when the run began."""
        return self._insert(
            "test",
            run_id=run,
            model=choice.model,
            preset=choice.preset,
            started=_now(),
            was_loaded=was_loaded,
        )

    def set_model(self, test: int, model: str) -> None:
        """What the engine calls it, once it knows it."""
        self._db.execute("UPDATE test SET model = ? WHERE id = ?", (model, test))

    def start_copy(self, test: int, modelharbor: str, loan: Loan, request_note: str) -> int:
        """Before ModelHarbor is asked, so that it can be undone whatever happens. From now on until
        `close`, other windows see that the run is going on."""
        run = self._db.execute("SELECT run_id FROM test WHERE id = ?", (test,)).fetchone()[0]
        if not self._lock(run):
            raise Problem(f"another window has the lock of run {run}")
        return self._insert(
            "copy",
            test_id=test,
            modelharbor=modelharbor,
            artifact=loan.model.artifact,
            alias=loan.model.alias,
            bytes=loan.model.bytes,
            tier=loan.tier,
            tier_before=loan.tier_before,
            asked=_now(),
            request_note=request_note,
            goes_back_to=loan.goes_back_to,
            brings=json.dumps([asdict(each) for each in loan.model.brings]),
        )

    def set_copied(self, copy: int, copied: Copied) -> None:
        with self._all_or_nothing():
            self._db.execute(
                "UPDATE copy SET copy_s = ?, waited_s = ?, unknown_reason = ? WHERE id = ?",
                (copied.seconds, copied.waited_s, copied.unknown_because, copy),
            )
            for model in copied.models:
                self._insert(
                    "copied",
                    copy_id=copy,
                    alias=model.alias,
                    source_tier=model.source,
                    source_role=model.source_role,
                    bytes=model.bytes,
                )

    def set_put_back(self, copy: int) -> None:
        self._db.execute("UPDATE copy SET put_back = ? WHERE id = ?", (_now(), copy))

    def set_taken_off(self, copy: int) -> None:
        self._db.execute("UPDATE copy SET taken_off = ? WHERE id = ?", (_now(), copy))

    def forget_copy(self, copy: int) -> None:
        """When there is nothing for ModelKnots to undo any more, or the user has dismissed it."""
        self._db.execute("UPDATE copy SET forgotten = ? WHERE id = ?", (_now(), copy))

    def copies_left(self) -> list[StoredCopy]:
        """Those of earlier runs that may not be undone yet, the latest first. A run that is still
        going on, or that another window takes care of, is left out. The others are this one's to
        take care of until `close`."""
        rows = self._db.execute(
            "SELECT copy.*, test.run_id FROM copy JOIN test ON test.id = copy.test_id "
            "WHERE forgotten IS NULL AND (put_back IS NULL OR taken_off IS NULL) "
            "ORDER BY copy.id DESC"
        ).fetchall()
        return [_stored_copy(row) for row in rows if self._lock(row["run_id"])]

    def _lock(self, run: int) -> bool:
        """False when another window has it. Whoever kept it and was stopped has it no more."""
        if run not in self._locks:
            # Where SQLite keeps the files it needs beside this one, also when this is a link.
            path = self._path.resolve()
            lock = Lock.take(path.with_name(f"{path.name}-run{run}"))
            if not lock:
                return False
            self._locks[run] = lock
        return True

    def set_artifact(self, test: int, artifact: Artifact) -> None:
        self._db.execute(
            "UPDATE test SET alias = ?, source_repository = ?, revision = ?, quantization = ?, "
            "format = ?, origin = ?, unknown_reason = ? WHERE id = ?",
            (
                artifact.alias,
                artifact.repository,
                artifact.revision,
                artifact.quantization,
                artifact.format,
                artifact.origin,
                artifact.unknown_because,
                test,
            ),
        )

    def set_configuration(self, test: int, configuration: Configuration) -> None:
        self._db.execute(
            "UPDATE test SET configuration = ?, configuration_fingerprint = ? WHERE id = ?",
            (configuration.to_json(), configuration.fingerprint, test),
        )

    def set_memory_limit(self, test: int, limit: int | None) -> None:
        self._db.execute("UPDATE test SET memory_limit_bytes = ? WHERE id = ?", (limit, test))

    def set_load(self, test: int, seconds: float) -> None:
        self._db.execute("UPDATE test SET load_s = ? WHERE id = ?", (seconds, test))

    def set_loaded_bytes(self, test: int, loaded_bytes: int) -> None:
        """How much each load of the test read. Known only after them."""
        with self._all_or_nothing():
            self._db.execute(
                "UPDATE test SET loaded_bytes = :bytes, load_bytes_per_s = :bytes / load_s "
                "WHERE id = :test",
                {"bytes": loaded_bytes, "test": test},
            )
            self._db.execute(
                "UPDATE sample SET load_bytes_per_s = :bytes / load_s WHERE test_id = :test",
                {"bytes": loaded_bytes, "test": test},
            )

    def set_memory_used(self, test: int, used: int) -> None:
        self._db.execute("UPDATE test SET memory_used_bytes = ? WHERE id = ?", (used, test))

    def set_host_check(self, test: int, moment: Moment, check: HostCheck) -> None:
        self._db.execute(f"UPDATE test SET host_{moment} = ? WHERE id = ?", (check.to_json(), test))

    def end_test(
        self, test: int, *, error: str | None = None, skip_reason: str | None = None
    ) -> None:
        self._db.execute(
            "UPDATE test SET ended = ?, error = ?, skip_reason = ? WHERE id = ?",
            (_now(), error, skip_reason, test),
        )

    def add_sample(self, test: int, sample: Sample) -> int:
        """Before it is judged, so that it is kept whatever happens."""
        answer = sample.answer
        return self._insert(
            "sample",
            test_id=test,
            number=sample.number,
            attempt=sample.attempt,
            load_s=sample.load_s,
            load_within=answer.holds_load,
            first_token_s=answer.first_token_s,
            total_s=answer.total_s,
            prompt_tokens=answer.prompt_tokens,
            cached_tokens=answer.cached_tokens,
            output_tokens=answer.output_tokens,
            cache_kept_out=answer.cache_kept_out,
            prompt_tokens_per_s=answer.prompt_tokens_per_s,
            generation_tokens_per_s=answer.generation_tokens_per_s,
            engine_figures=json.dumps(answer.engine_figures),
            reasoning=answer.reasoning,
            text=answer.text,
            state=sample.verdict.state,
            reason=sample.verdict.reason,
        )

    def set_verdict(self, sample: int, verdict: Verdict) -> None:
        self._db.execute(
            "UPDATE sample SET state = ?, reason = ? WHERE id = ?",
            (verdict.state, verdict.reason, sample),
        )

    def add_to_verdicts(self, test: int, verdict: Verdict) -> None:
        """What is found out later about all samples of a test."""
        with self._all_or_nothing():
            samples = self._db.execute(
                "SELECT id, state, reason FROM sample WHERE test_id = ?", (test,)
            )
            for row in samples.fetchall():
                known = Verdict(State(row["state"]), row["reason"])
                self.set_verdict(row["id"], together(known, verdict))

    def read(self, number: int | None) -> StoredRun:
        """That run, or the latest."""
        run = self._db.execute(
            "SELECT * FROM run WHERE id = coalesce(?, (SELECT max(id) FROM run))", (number,)
        ).fetchone()
        if run is None:
            raise Problem("there is no run yet" if number is None else f"there is no run {number}")
        return self._run(run)

    def read_all(self) -> list[StoredRun]:
        """In order of time."""
        runs = self._db.execute("SELECT * FROM run ORDER BY id").fetchall()
        return [self._run(run) for run in runs]

    def _run(self, run: sqlite3.Row) -> StoredRun:
        rows = self._db.execute("SELECT * FROM test WHERE run_id = ? ORDER BY id", (run["id"],))
        tests: list[StoredTest] = []
        for row in rows.fetchall():
            tests.append(self._test(row, run["ssd_bytes_per_s"], tests))
        return StoredRun(
            id=run["id"],
            started=datetime.fromisoformat(run["started"]),
            ended=run["ended"] is not None,
            provider=run["provider"],
            provider_type=run["provider_type"],
            address=run["address"],
            engine=run["engine"],
            engine_version=run["engine_version"],
            prompt_name=run["prompt_name"],
            prompt_fingerprint=run["prompt_fingerprint"],
            output_tokens=run["output_tokens"],
            note=run["note"],
            tests=tuple(tests),
        )

    def _test(
        self, row: sqlite3.Row, ssd_bytes_per_s: float | None, earlier: Sequence[StoredTest]
    ) -> StoredTest:
        """`earlier` are the tests before it in the same run."""
        samples = self._db.execute(
            "SELECT * FROM sample WHERE test_id = ? ORDER BY id", (row["id"],)
        ).fetchall()
        stored = row["configuration"]
        artifact = _artifact(row)
        # A test that ended before the engine listed the model has no artifact.
        copy = self._copy(row["id"], is_certain=artifact is not None)
        copied_for = None if copy else next(
            (
                test.choice
                for test in reversed(earlier)
                if test.copy and test.copy.models
                # It still has the alias when it ended before the engine listed the model.
                and (
                    test.choice.model == row["model"]
                    or artifact and test.copy.models[0].alias == artifact.alias
                )
            ),
            None,
        )
        if artifact and artifact.origin == Origin.COPIED and not copy and not copied_for:
            copy = Copied((), None, None, None)
        return StoredTest(
            choice=Choice(row["model"], row["preset"]),
            load_s=row["load_s"],
            error=row["error"] if row["ended"] else "it never came to an end",
            skip_reason=row["skip_reason"],
            configuration=stored and Configuration.from_json(stored),
            memory_limit_bytes=row["memory_limit_bytes"],
            artifact=artifact,
            was_loaded=None if row["was_loaded"] is None else bool(row["was_loaded"]),
            loaded_bytes=row["loaded_bytes"],
            ssd_bytes_per_s=ssd_bytes_per_s,
            host_before=_host_check(row["host_before"]),
            host_after=_host_check(row["host_after"]),
            memory_used_bytes=row["memory_used_bytes"],
            samples=tuple(_sample(row) for row in samples),
            copy=copy,
            copied_for=copied_for,
        )

    def _copy(self, test: int, *, is_certain: bool) -> Copied | None:
        """`is_certain` is whether the model arrived, even when nothing else was recorded."""
        copy = self._db.execute("SELECT * FROM copy WHERE test_id = ?", (test,)).fetchone()
        if copy is None:
            return None
        models = self._db.execute(
            "SELECT * FROM copied WHERE copy_id = ? ORDER BY id", (copy["id"],)
        ).fetchall()
        if not models and not is_certain:
            return None
        return Copied(
            tuple(
                CopiedModel(row["alias"], row["source_tier"], row["source_role"], row["bytes"])
                for row in models
            ) or (CopiedModel(copy["alias"]),),
            copy["copy_s"],
            copy["waited_s"],
            copy["unknown_reason"],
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


def _artifact(row: sqlite3.Row) -> Artifact | None:
    if row["origin"] is None:
        return None
    return Artifact(
        alias=row["alias"],
        repository=row["source_repository"],
        revision=row["revision"],
        quantization=row["quantization"],
        format=row["format"],
        origin=Origin(row["origin"]),
        unknown_because=row["unknown_reason"],
    )


def _stored_copy(row: sqlite3.Row) -> StoredCopy:
    before = row["tier_before"]
    model = Copyable(
        artifact=row["artifact"],
        alias=row["alias"],
        bytes=row["bytes"],
        source=row["goes_back_to"],
        brings=tuple(Brought(**each) for each in json.loads(row["brings"])),
        fits=None,
        assigned_tier=before,
        goes_back_to=row["goes_back_to"],
        used_by=None,
        asked_for=None,
    )
    return StoredCopy(
        id=row["id"],
        run=row["run_id"],
        modelharbor=row["modelharbor"],
        loan=Loan(model, row["tier"], None, before, row["goes_back_to"], None),
        asked=datetime.fromisoformat(row["asked"]),
        request_note=row["request_note"],
        is_put_back=row["put_back"] is not None,
    )


def _host_check(stored: str | None) -> HostCheck | None:
    return HostCheck.from_json(stored) if stored else None


def _sample(row: sqlite3.Row) -> Sample:
    return Sample(
        number=row["number"],
        attempt=row["attempt"],
        load_s=row["load_s"],
        verdict=Verdict(State(row["state"]), row["reason"]),
        answer=Answer(
            first_token_s=row["first_token_s"],
            total_s=row["total_s"],
            prompt_tokens=row["prompt_tokens"],
            cached_tokens=row["cached_tokens"],
            output_tokens=row["output_tokens"],
            cache_kept_out=row["cache_kept_out"],
            reasoning=row["reasoning"],
            text=row["text"],
            engine_figures=json.loads(row["engine_figures"]),
            holds_load=bool(row["load_within"]),
        ),
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
