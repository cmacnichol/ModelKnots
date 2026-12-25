"""The stored results. Everything is written as soon as it is known, so a run that breaks off keeps
what it has."""

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path

from modelknots import __version__
from modelknots.berth import HostCheck, Moment
from modelknots.choosing import Choice
from modelknots.config import PostgresConfig, ProviderConfig
from modelknots.configuration import Configuration
from modelknots.judging import Sample, State, Verdict, for_median, together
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
from modelknots.storage import FileStorage, NoResults, Row, Storage, StorageFailed
from modelknots.tables import prepare

DEFAULT_PATH = Path("data/modelknots.db")
Place = Path | PostgresConfig
"""Where results are: in a file, or in a database on a server."""

TESTED, FAILED, SKIPPED = OUTCOMES = ("tested", "failed", "skipped")
"""What can become of a test."""
HAS_ENDED = "(test.ended IS NOT NULL OR run.ended IS NOT NULL)"
WAS_STOPPED = (
    "EXISTS (SELECT 1 FROM run AS later WHERE later.provider = run.provider "
    "AND (later.started, later.id) > (run.started, run.id))"
)
"""Whether a run without an end was, unless another ModelKnots has its lock. That happens when two
computers have a provider of the same name."""
AT_ONCE = 100
"""How many figures to store with one statement."""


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
    id: int
    started: datetime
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
    def prompt_tokens(self) -> int | None:
        """In the usable samples. They all had the same prompt."""
        return self.usable[0].answer.prompt_tokens if self.usable else None

    @property
    def state(self) -> State | None:
        """That of the usable samples, or invalid when there are only others. None without any."""
        if self.usable:
            return self.usable[0].verdict.state
        return State.INVALID if self.measured else None

    @property
    def is_unverified(self) -> bool:
        return self.state == State.UNVERIFIED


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
    def __init__(self, where: Place | Storage, *, create: bool) -> None:
        """Raises `NoResults` when there are none and it may not `create` what they go into. A
        storage that is open already may be in the middle of something that is all or nothing."""
        try:
            self._storage = _open(where, create=create)
            try:
                prepare(self._storage, create=create)
            except BaseException:
                self._storage.close()
                raise
        except StorageFailed as failure:
            raise Problem(f"{_name(where)} cannot be used for results ({failure.why})") from None

    @classmethod
    def if_any(cls, where: Place) -> "Results | None":
        try:
            return cls(where, create=False)
        except NoResults:
            return None

    def close(self) -> None:
        self._storage.close()

    def start_run(
        self,
        provider: ProviderConfig,
        snapshot: Snapshot,
        prompt: Prompt,
        output_tokens: int,
        note: str | None = None,
    ) -> int:
        """From now on until `close`, other windows see that the run is going on."""
        with self._storage.all_or_nothing():
            run = self._insert(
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
            # Before anyone else can see the run, and take it for a stopped one.
            if not self._storage.lock(run):
                raise Problem(f"another window has the lock of run {run}")
        return run

    def set_note(self, run: int, note: str | None) -> None:
        self._storage.execute("UPDATE run SET note = ? WHERE id = ?", (note, run))

    def end_run(self, run: int) -> None:
        self._storage.execute("UPDATE run SET ended = ? WHERE id = ?", (_now(), run))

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
        self._storage.execute("UPDATE test SET model = ? WHERE id = ?", (model, test))

    def start_copy(self, test: int, modelharbor: str, loan: Loan, request_note: str) -> int:
        """Before ModelHarbor is asked, so that it can be undone whatever happens."""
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
        with self._storage.all_or_nothing():
            self._storage.execute(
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
        self._storage.execute("UPDATE copy SET put_back = ? WHERE id = ?", (_now(), copy))

    def set_taken_off(self, copy: int) -> None:
        self._storage.execute("UPDATE copy SET taken_off = ? WHERE id = ?", (_now(), copy))

    def forget_copy(self, copy: int) -> None:
        """When there is nothing for ModelKnots to undo any more, or the user has dismissed it."""
        self._storage.execute("UPDATE copy SET forgotten = ? WHERE id = ?", (_now(), copy))

    def copies_left(self) -> list[StoredCopy]:
        """Those of earlier runs that may not be undone yet, the latest first. A run that is still
        going on, or that another window takes care of, is left out. The others are this one's to
        take care of until `close`."""
        rows = self._storage.execute(
            "SELECT copy.*, test.run_id FROM copy JOIN test ON test.id = copy.test_id "
            "WHERE forgotten IS NULL AND (put_back IS NULL OR taken_off IS NULL) "
            "ORDER BY copy.asked DESC, copy.id DESC"
        )
        return [_stored_copy(row) for row in rows if self._storage.lock(row["run_id"])]

    def set_artifact(self, test: int, artifact: Artifact) -> None:
        self._storage.execute(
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
        self._storage.execute(
            "UPDATE test SET configuration = ?, configuration_fingerprint = ? WHERE id = ?",
            (configuration.to_json(), configuration.fingerprint, test),
        )

    def set_memory_limit(self, test: int, limit: int | None) -> None:
        self._storage.execute("UPDATE test SET memory_limit_bytes = ? WHERE id = ?", (limit, test))

    def set_load(self, test: int, seconds: float) -> None:
        self._storage.execute("UPDATE test SET load_s = ? WHERE id = ?", (seconds, test))

    def set_loaded_bytes(self, test: int, loaded_bytes: int) -> None:
        """How much each load of the test read. Known only after them."""
        with self._storage.all_or_nothing():
            self._storage.execute(
                "UPDATE test SET loaded_bytes = ?, load_bytes_per_s = ? / NULLIF(load_s, 0) "
                "WHERE id = ?",
                (loaded_bytes, loaded_bytes, test),
            )
            self._storage.execute(
                "UPDATE sample SET load_bytes_per_s = ? / NULLIF(load_s, 0) WHERE test_id = ?",
                (loaded_bytes, test),
            )

    def set_memory_used(self, test: int, used: int) -> None:
        self._storage.execute("UPDATE test SET memory_used_bytes = ? WHERE id = ?", (used, test))

    def set_host_check(self, test: int, moment: Moment, check: HostCheck) -> None:
        self._storage.execute(
            f"UPDATE test SET host_{moment} = ? WHERE id = ?", (check.to_json(), test)
        )

    def end_test(
        self, test: int, *, error: str | None = None, skip_reason: str | None = None
    ) -> None:
        self._storage.execute(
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
        self._storage.execute(
            "UPDATE sample SET state = ?, reason = ? WHERE id = ?",
            (verdict.state, verdict.reason, sample),
        )

    def add_to_verdicts(self, test: int, verdict: Verdict) -> None:
        """What is found out later about all samples of a test."""
        with self._storage.all_or_nothing():
            samples = self._storage.execute(
                "SELECT id, state, reason FROM sample WHERE test_id = ?", (test,)
            )
            for row in samples:
                known = Verdict(State(row["state"]), row["reason"])
                self.set_verdict(row["id"], together(known, verdict))

    def read(self, number: int | None) -> StoredRun:
        """That run, or the latest. One that was taken over from a file can have a higher number
        than later ones."""
        chosen = number
        if chosen is None:
            latest = self._storage.execute(
                "SELECT id FROM run ORDER BY started DESC, id DESC LIMIT 1"
            )
            chosen = latest[0]["id"] if latest else None
        runs = self._runs("run.id = ?", (chosen,))
        if not runs:
            raise Problem("there is no run yet" if number is None else f"there is no run {number}")
        return runs[0]

    def read_all(self) -> list[StoredRun]:
        """In order of time."""
        return self._runs("1 = 1")

    def _runs(self, which: str, values: Sequence[object] = ()) -> list[StoredRun]:
        """`which` is what has to be true of them. It takes as many statements for all of them as
        for one, because a server on another computer needs its time for each."""

        def rows(table: str, *joins: str, order: str = "") -> Sequence[Row]:
            return self._storage.execute(
                f"SELECT {table}.* FROM {' JOIN '.join((table, *joins))} WHERE {which} "
                f"ORDER BY {order}{table}.id",
                values,
            )

        run, test = "run ON run.id = test.run_id", "test ON test.id = {}.test_id"
        runs = rows("run", order="run.started, ")
        of_runs = _Rows(
            tests=_by("run_id", rows("test", run)),
            samples=_by("test_id", rows("sample", test.format("sample"), run)),
            copies=_by("test_id", rows("copy", test.format("copy"), run)),
            copied=_by(
                "copy_id",
                rows("copied", "copy ON copy.id = copied.copy_id", test.format("copy"), run),
            ),
        )
        return [_run(run, of_runs) for run in runs]

    def lacks_figures(self) -> bool:
        """Whether a test that is over has none yet."""
        return bool(self._over("NOT EXISTS (SELECT 1 FROM figures WHERE test_id = test.id)"))

    def _over(self, which: str = "1 = 1") -> list[int]:
        """The tests that are over, of those that `which` is true of."""
        rows = self._storage.execute(
            f"SELECT test.id, test.run_id, {HAS_ENDED} AS has_ended FROM test "
            f"JOIN run ON run.id = test.run_id WHERE ({HAS_ENDED} OR {WAS_STOPPED}) AND {which} "
            "ORDER BY test.id"
        )
        doubtful = {row["run_id"] for row in rows if not row["has_ended"]}
        going_on = {run for run in doubtful if self._storage.is_locked_by_others(run)}
        return [row["id"] for row in rows if row["has_ended"] or row["run_id"] not in going_on]

    def set_figures(
        self, calculate: Callable[[Sequence[StoredRun]], Mapping[int, Mapping[str, object]]]
    ) -> None:
        """Of every test that is over. `calculate` returns the columns of each test by its id. If
        two did this at the same time, older figures could take the place of newer ones."""
        with self._storage.one_at_a_time():
            # Before the results are read, since another test may end meanwhile.
            over = self._over()
            figures = calculate(self.read_all())
            stored = {
                row["test_id"]: row for row in self._storage.execute("SELECT * FROM figures")
            }
            changed = [
                {"test_id": test, **figures[test]}
                for test in over
                if not _is_as_stored(figures[test], stored.get(test))
            ]
            for rows in batched(changed, AT_ONCE):
                names = list(rows[0])
                marks = f"({', '.join('?' * len(names))})"
                self._storage.execute(
                    f"INSERT INTO figures ({', '.join(names)}) "
                    f"VALUES {', '.join([marks] * len(rows))} ON CONFLICT (test_id) DO UPDATE SET "
                    f"{', '.join(f'{name} = excluded.{name}' for name in names)}",
                    [row[name] for row in rows for name in names],
                )

    def _insert(self, table: str, **values: object) -> int:
        names = ", ".join(values)
        marks = ", ".join("?" * len(values))
        [row] = self._storage.execute(
            f"INSERT INTO {table} ({names}) VALUES ({marks}) RETURNING id", tuple(values.values())
        )
        number: int = row["id"]
        return number


def _open(where: Place | Storage, *, create: bool) -> Storage:
    if isinstance(where, Path):
        return FileStorage(where, create=create)
    if not isinstance(where, PostgresConfig):
        return where
    # Only here, because its driver is optional.
    from modelknots.postgresql import PostgresStorage

    return PostgresStorage(where)


def _name(where: Place | Storage) -> str:
    if isinstance(where, Path):
        return where.as_posix()
    return str(where) if isinstance(where, PostgresConfig) else where.where


@dataclass(frozen=True)
class _Rows:
    """What belongs to some runs, each by the number of what it is a part of."""

    tests: defaultdict[int, list[Row]]
    samples: defaultdict[int, list[Row]]
    copies: defaultdict[int, list[Row]]
    copied: defaultdict[int, list[Row]]


def _by(column: str, rows: Sequence[Row]) -> defaultdict[int, list[Row]]:
    found: defaultdict[int, list[Row]] = defaultdict(list)
    for row in rows:
        found[row[column]].append(row)
    return found


def _run(run: Row, rows: _Rows) -> StoredRun:
    tests: list[StoredTest] = []
    for row in rows.tests[run["id"]]:
        tests.append(_test(row, run["ssd_bytes_per_s"], tests, rows))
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
    row: Row, ssd_bytes_per_s: float | None, earlier: Sequence[StoredTest], rows: _Rows
) -> StoredTest:
    """`earlier` are the tests before it in the same run."""
    stored = row["configuration"]
    artifact = _artifact(row)
    # A test that ended before the engine listed the model has no artifact.
    copy = _copy(row["id"], rows, is_certain=artifact is not None)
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
        id=row["id"],
        started=datetime.fromisoformat(row["started"]),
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
        samples=tuple(_sample(sample) for sample in rows.samples[row["id"]]),
        copy=copy,
        copied_for=copied_for,
    )


def _copy(test: int, rows: _Rows, *, is_certain: bool) -> Copied | None:
    """`is_certain` is whether the model arrived, even when nothing else was recorded."""
    copies = rows.copies[test]
    if not copies:
        return None
    copy = copies[0]
    models = rows.copied[copy["id"]]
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


def _is_as_stored(figures: Mapping[str, object], row: Row | None) -> bool:
    """A file gives a time back as its text, and a server as a time."""
    if row is None:
        return False
    stored = {name: row[name] for name in figures}
    return figures == {
        name: value.astimezone(UTC).isoformat() if isinstance(value, datetime) else value
        for name, value in stored.items()
    }


def _artifact(row: Row) -> Artifact | None:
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


def _stored_copy(row: Row) -> StoredCopy:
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


def _sample(row: Row) -> Sample:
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
