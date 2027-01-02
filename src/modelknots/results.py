"""The stored results. Everything is written as soon as it is known, so a run that breaks off keeps
what it has."""

import json
import platform
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from itertools import batched
from pathlib import Path
from typing import Any, Self

from modelknots import __version__
from modelknots.berth import HostCheck, Moment
from modelknots.choosing import Choice
from modelknots.config import Config, PostgresConfig, ProviderConfig
from modelknots.configuration import Configuration
from modelknots.jobs import Jobs
from modelknots.judging import Sample, State, Verdict, for_median, together
from modelknots.lasting import LastingStorage
from modelknots.modelharbor import (
    Artifact,
    Brought,
    Copied,
    CopiedModel,
    Copyable,
    Drive,
    Loan,
    Origin,
)
from modelknots.problems import Problem
from modelknots.prompt import Prompt
from modelknots.providers.base import Answer, Snapshot
from modelknots.storage import (
    FileStorage,
    NoResults,
    Row,
    Storage,
    StorageFailed,
    TakenOver,
    insertion,
)
from modelknots.stored_providers import StoredProviders, that_count
from modelknots.tables import NAMES, prepare, try_to_make

DEFAULT_PATH = Path("data/modelknots.db")
Place = Path | PostgresConfig
"""Where results are: in a file, or in a database on a server."""

TESTED, FAILED, SKIPPED, GOING_ON = OUTCOMES = ("tested", "failed", "skipped", "going on")
"""What can become of a test."""
IN_NO_MATCHUP = "run.matchup_id IS NULL"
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
class SsdSpeed:
    """How fast the SSD of the provider's host reads, as it counts for one run."""

    bytes_per_s: float | None = None
    is_measured: bool = False
    """By ModelHarbor's agent. Otherwise the user had set it for the provider."""
    not_measured_because: str | None = None
    """None also without a ModelHarbor, or when the run was stored before this was recorded."""

    @classmethod
    def for_run(cls, provider: ProviderConfig, drive: Drive | None) -> Self:
        """`drive` is what ModelHarbor knows, when there is one."""
        if drive and drive.bytes_per_s:
            return cls(drive.bytes_per_s, True)
        return cls(provider.ssd_bytes_per_s, False, drive.problem if drive else None)


MARGIN = 0.2
"""How much faster than the SSD reads a load has to be, as a share, to count as one from memory. Two
measurements of the same SSD were 14% apart."""


@dataclass(frozen=True)
class Load:
    """One whose time was measured."""

    seconds: float
    bytes: int | None
    """How much of the model's files it read, if that is known."""
    ssd_bytes_per_s: float | None
    """How fast the SSD reads, if that is known."""

    @property
    def bytes_per_s(self) -> float | None:
        return self.bytes / self.seconds if self.bytes and self.seconds else None

    @property
    def is_from_memory(self) -> bool | None:
        """None when nobody can tell."""
        if self.bytes_per_s is None or self.ssd_bytes_per_s is None:
            return None
        return self.bytes_per_s > self.ssd_bytes_per_s * (1 + MARGIN)


@dataclass(frozen=True)
class StoredTest:
    id: int
    started: datetime
    choice: Choice
    load_s: float | None
    """Of a load after which the first answer never came."""
    error: str | None
    """Why it failed, if it did, or that it has not ended yet."""
    is_going_on: bool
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
        if self.is_going_on:
            return GOING_ON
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
    job: str | None
    """The one that its run was started for, if it was."""
    modelharbor: str
    """The address of the one that was asked."""
    loan: Loan
    asked: datetime
    request_note: str | None
    """None when it was stored before this was recorded."""
    is_put_back: bool
    """Whether its assigned tier needs nothing any more."""


@dataclass(frozen=True)
class Turn:
    """Which part of a matchup a run is."""

    matchup: int
    round: int
    """From 1, as the side."""
    side: int


@dataclass(frozen=True)
class Side:
    """One of those that a matchup holds against each other."""

    provider: str
    address: str
    choice: Choice
    host: str | None = None
    """What the user calls the computer of the provider, if they have said."""

    def __str__(self) -> str:
        return f"{self.choice}, through {self.provider}"


@dataclass(frozen=True)
class StoredRun:
    id: int
    started: datetime
    ended: bool
    is_going_on: bool
    """When neither is true, it broke off."""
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
    computer: str | None
    """The one that ModelKnots ran on. None when it was stored before this was recorded."""
    job: str | None
    """The one it was started for, if it was."""
    ssd: SsdSpeed
    tests: tuple[StoredTest, ...]
    turn: Turn | None = None
    """None unless it is a part of a matchup. Then it is in no series."""


@dataclass(frozen=True)
class StoredMatchup:
    id: int
    started: datetime
    ended: bool
    is_going_on: bool
    """When neither is true, it broke off."""
    sides: tuple[Side, ...]
    rounds: int
    prompt_name: str
    prompt_fingerprint: str
    output_tokens: int
    runs: tuple[StoredRun, ...]
    """In order of time, as far as there are any. Each has one test at most."""


@dataclass(frozen=True)
class Asked:
    """What one test has asked of its model. For whoever counts how much a model is used."""

    model: str
    alias: str | None
    repository: str | None
    revision: str | None
    started: datetime
    ended: datetime | None
    """None while it is going on. About right when its run broke off."""
    requests: int
    """Those that were answered in full, also of samples that do not count."""


class Results:
    def __init__(
        self,
        where: Place | Storage,
        *,
        create: bool,
        say: Callable[[str], None] | None = None,
    ) -> None:
        """Raises `NoResults` when there are none and it may not `create` what they go into. A
        storage that is open already may be in the middle of something that is all or nothing. With
        `say` they are for a run. Then it is a problem when nothing can be written, and later on
        `say` is told when they are away."""
        with _usable(where):
            storage = _open(where, create=create)
            try:
                prepare(storage, create=create)
                if say:
                    storage.try_out(NAMES)
            except BaseException:
                storage.close()
                raise
        self._storage = LastingStorage(storage, say, self._check_that_nobody_took_over)
        self._marks: dict[int, set[str | None]] = {}
        """When each copy that this ModelKnots takes care of was put back, taken off or forgotten,
        as far as it knows."""
        self._in_progress: int | None = None
        """The test that was begun last, until its end is stored."""
        self.has_all = False
        """Whether this run is stored to its end."""

    @classmethod
    def for_a_run(cls, where: Place, say: Callable[[str], None]) -> "Results | None":
        """None when there are none yet."""
        try:
            return cls(where, create=False, say=say)
        except NoResults:
            return None

    @staticmethod
    def check_that_they_can_begin(where: Place) -> None:
        """For a run when there are none yet, before the user has agreed to it. There are none
        afterwards either."""
        with _usable(where), closing(_open(where, create=True)) as storage:
            storage.try_out(())
            try_to_make(storage)

    @property
    def failure(self) -> StorageFailed | None:
        """Why nothing is stored any more, if that is so. What this run has found out can still be
        read then, and nothing else."""
        return self._storage.failure

    @property
    def cut_off(self) -> Choice | None:
        """The test of this run that is not stored to its end."""
        if self._in_progress is None:
            return None
        [row] = self._storage.read(
            "SELECT model, preset FROM test WHERE id = ?", (self._in_progress,)
        )
        return Choice(row["model"], row["preset"])

    def stay(self) -> None:
        """Call this now and then where a run stores nothing for long. When the connection was lost,
        other windows take it for a stopped one until it has noticed that."""
        self._storage.stay()

    def close(self) -> None:
        self._storage.close()

    @property
    def jobs(self) -> Jobs:
        """They are stored beside the results."""
        return Jobs(self._storage)

    @property
    def providers(self) -> StoredProviders:
        """The same."""
        return StoredProviders(self._storage)

    def check_that_nobody_tests(self, provider: ProviderConfig) -> None:
        """Before anything is asked or changed. Raises who does."""
        if any(map(self._storage.is_locked_by_others, _locks(provider))):
            raise Problem(f"{self._who_tests(provider)}. Nothing was started")

    def have_to_ourselves(self, provider: ProviderConfig) -> None:
        """Until `close`, no other ModelKnots with these results tests it. Two of them would unload
        each other's models. Raises who does when that is so already."""
        if not all(map(self._storage.lock, _locks(provider))):
            raise Problem(f"{self._who_tests(provider)}. Nothing was started")

    def change_provider(self, before: ProviderConfig, after: ProviderConfig | None) -> None:
        """Without `after` it is removed. Refused while a run tests it, and no run can begin with it
        from now on until `close`."""
        if not all(map(self._storage.lock, _locks(before))):
            raise Problem(f"{self._who_tests(before)}. It stays as it is until that has ended")
        self.providers.change(before, after)

    def _who_tests(self, provider: ProviderConfig) -> str:
        for matchup in self._storage.read(
            "SELECT id, started, sides FROM matchup WHERE ended IS NULL "
            "ORDER BY started DESC, id DESC"
        ):
            if any(
                side.provider == provider.name
                or side.address.lower() == provider.address.lower()
                for side in _sides(matchup["sides"])
            ) and self._storage.is_locked_by_others(_lock_of_matchup(matchup["id"])):
                since = datetime.fromisoformat(matchup["started"]).astimezone()
                return (
                    f"{provider.name} is part of matchup {matchup['id']}, which has been going on "
                    f"since {since:%H:%M}"
                )
        for run in self._storage.read(
            "SELECT id, started FROM run WHERE ended IS NULL AND (provider = ? OR address = ?) "
            "ORDER BY started DESC, id DESC",
            (provider.name, provider.address),
        ):
            if self._storage.is_locked_by_others(run["id"]):
                since = datetime.fromisoformat(run["started"]).astimezone()
                return f"{provider.name} is being tested by run {run['id']} since {since:%H:%M}"
        return f"another ModelKnots is testing {provider.name}"

    def start_run(
        self,
        provider: ProviderConfig,
        snapshot: Snapshot,
        prompt: Prompt,
        output_tokens: int,
        note: str | None = None,
        job: str | None = None,
        drive: Drive | None = None,
        turn: Turn | None = None,
    ) -> int:
        """From now on until `close`, other windows see that the run is going on."""
        self.has_all = False
        ssd = SsdSpeed.for_run(provider, drive)
        return self._storage.begin_run(dict(
            started=now(),
            provider=provider.name,
            provider_type=provider.type,
            address=provider.address,
            engine=snapshot.engine,
            engine_version=snapshot.version,
            prompt_name=prompt.name,
            prompt_fingerprint=prompt.fingerprint,
            output_tokens=output_tokens,
            modelknots_version=__version__,
            ssd_bytes_per_s=ssd.bytes_per_s,
            ssd_measured=ssd.is_measured,
            ssd_unknown_reason=ssd.not_measured_because,
            note=note,
            computer=this_computer(),
            job=job,
            matchup_id=turn and turn.matchup,
            matchup_round=turn and turn.round,
            matchup_side=turn and turn.side,
        ))

    def start_matchup(
        self, sides: Sequence[Side], rounds: int, prompt: Prompt, output_tokens: int
    ) -> int:
        """The same for a matchup. Its runs come one after the other."""
        matchup = self._storage.begin("matchup", dict(
            started=now(),
            sides=json.dumps([
                {"provider": side.provider, "address": side.address, "host": side.host}
                | asdict(side.choice)
                for side in sides
            ]),
            rounds=rounds,
            prompt_name=prompt.name,
            prompt_fingerprint=prompt.fingerprint,
            output_tokens=output_tokens,
        ))
        self._storage.lock(_lock_of_matchup(matchup))
        return matchup

    def end_matchup(self, matchup: int) -> None:
        """Also when it was interrupted."""
        self._storage.execute(
            "UPDATE matchup SET ended = ? WHERE id = ?", (now(), matchup), stops=False
        )

    def read_matchup(self, number: int | None) -> StoredMatchup:
        """That one, or the latest."""
        which, values = ("WHERE id = ?", (number,)) if number else ("", ())
        rows = self._storage.read(
            f"SELECT * FROM matchup {which} ORDER BY started DESC, id DESC LIMIT 1", values
        )
        if not rows:
            raise Problem(
                f"there is no matchup {number}" if number else "there is no matchup yet"
            )
        [row] = rows
        has_ended = row["ended"] is not None
        return StoredMatchup(
            id=row["id"],
            started=datetime.fromisoformat(row["started"]),
            ended=has_ended,
            is_going_on=not has_ended
            and self._storage.is_at_work_elsewhere(_lock_of_matchup(row["id"])),
            sides=_sides(row["sides"]),
            rounds=row["rounds"],
            prompt_name=row["prompt_name"],
            prompt_fingerprint=row["prompt_fingerprint"],
            output_tokens=row["output_tokens"],
            runs=tuple(self._read_runs("run.matchup_id = ?", (row["id"],))),
        )

    def set_note(self, run: int, note: str | None) -> None:
        self._storage.execute("UPDATE run SET note = ? WHERE id = ?", (note, run))

    def end_run(self, run: int) -> None:
        self._storage.execute(
            "UPDATE run SET ended = ? WHERE id = ?", (now(), run), stops=False
        )
        self.has_all = not self.failure

    def start_test(self, run: int, choice: Choice, *, was_loaded: bool) -> int:
        """`was_loaded` is whether the model was loaded when the run began."""
        test = self._storage.begin("test", dict(
            run_id=run,
            model=choice.model,
            preset=choice.preset,
            started=now(),
            was_loaded=was_loaded,
        ))
        self._in_progress = test
        return test

    def set_model(self, test: int, model: str) -> None:
        """What the engine calls it, once it knows it."""
        self._storage.execute("UPDATE test SET model = ? WHERE id = ?", (model, test))

    def start_copy(self, test: int, modelharbor: str, loan: Loan, request_note: str) -> int:
        """Before ModelHarbor is asked, so that it can be undone whatever happens."""
        copy = self._storage.begin("copy", dict(
            test_id=test,
            modelharbor=modelharbor,
            artifact=loan.model.artifact,
            alias=loan.model.alias,
            bytes=loan.model.bytes,
            tier=loan.tier,
            tier_before=loan.tier_before,
            asked=now(),
            request_note=request_note,
            goes_back_to=loan.goes_back_to,
            brings=json.dumps([asdict(each) for each in loan.model.brings]),
        ))
        self._marks[copy] = set()
        # The connection may have been lost with the answer to that. Who came in between found no
        # request in ModelHarbor, and has forgotten the copy.
        self._storage.check()
        return copy

    def set_copied(self, copy: int, copied: Copied) -> None:
        numbered = [(self._storage.number("copied"), model) for model in copied.models]

        def store(storage: Storage) -> None:
            storage.execute(
                "UPDATE copy SET copy_s = ?, waited_s = ?, unknown_reason = ? WHERE id = ?",
                (copied.seconds, copied.waited_s, copied.unknown_because, copy),
            )
            for number, model in numbered:
                storage.insert("copied", number, dict(
                    copy_id=copy,
                    alias=model.alias,
                    source_tier=model.source,
                    source_role=model.source_role,
                    bytes=model.bytes,
                ))

        self._storage.change(store)

    def set_put_back(self, copy: int) -> None:
        self._mark(copy, "put_back")

    def set_taken_off(self, copy: int) -> None:
        self._mark(copy, "taken_off")

    def forget_copy(self, copy: int) -> None:
        """When there is nothing for ModelKnots to undo any more, or the user has dismissed it."""
        self._mark(copy, "forgotten")

    def _mark(self, copy: int, what: str) -> None:
        """Stops nothing when it fails: the next run asks ModelHarbor what became of the copy."""
        when = now()
        self._marks.setdefault(copy, set()).add(when)
        self._storage.execute(
            f"UPDATE copy SET {what} = ? WHERE id = ?", (when, copy), stops=False
        )

    def _check_that_nobody_took_over(self, storage: Storage) -> None:
        """While the locks were gone. Whoever still has one was found out already."""
        for copy, known in self._marks.items():
            for row in storage.execute(
                "SELECT copy.*, test.run_id FROM copy JOIN test ON test.id = copy.test_id "
                "WHERE copy.id = ?",
                (copy,),
            ):
                marks = {row["put_back"], row["taken_off"], row["forgotten"]}
                if marks - known - {None}:
                    raise TakenOver(storage.where, row["run_id"])

    def copies_left(self) -> list[StoredCopy]:
        """Those of earlier runs that may not be undone yet, the latest first. A run that is still
        going on, or that another window takes care of, is left out. The others are this one's to
        take care of until `close`."""
        rows = self._storage.read(
            "SELECT copy.*, test.run_id, run.job FROM copy JOIN test ON test.id = copy.test_id "
            "JOIN run ON run.id = test.run_id "
            "WHERE forgotten IS NULL AND (put_back IS NULL OR taken_off IS NULL) "
            "ORDER BY copy.asked DESC, copy.id DESC"
        )
        ours = [row for row in rows if self._storage.lock(row["run_id"])]
        self._marks |= {row["id"]: {row["put_back"], row["taken_off"]} for row in ours}
        return [_stored_copy(row) for row in ours]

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

        def store(storage: Storage) -> None:
            storage.execute(
                "UPDATE test SET loaded_bytes = ?, load_bytes_per_s = ? / NULLIF(load_s, 0) "
                "WHERE id = ?",
                (loaded_bytes, loaded_bytes, test),
            )
            storage.execute(
                "UPDATE sample SET load_bytes_per_s = ? / NULLIF(load_s, 0) WHERE test_id = ?",
                (loaded_bytes, test),
            )

        self._storage.change(store)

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
            (now(), error, skip_reason, test),
            stops=False,
        )
        if not self.failure:
            self._in_progress = None

    def add_sample(self, test: int, sample: Sample) -> None:
        answer = sample.answer
        self._storage.add("sample", dict(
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
        ))

    def add_to_verdicts(self, test: int, verdict: Verdict) -> None:
        """What is found out later about all samples of a test."""
        samples = self._storage.read(
            "SELECT number, attempt, state, reason FROM sample WHERE test_id = ?", (test,)
        )
        # Not within `store`: it would add the reason once more when it is called again.
        verdicts = {
            (row["number"], row["attempt"]):
                together(Verdict(State(row["state"]), row["reason"]), verdict)
            for row in samples
        }

        def store(storage: Storage) -> None:
            # In memory, a sample may have another `id`.
            for (number, attempt), both in verdicts.items():
                storage.execute(
                    "UPDATE sample SET state = ?, reason = ? "
                    "WHERE test_id = ? AND number = ? AND attempt = ?",
                    (both.state, both.reason, test, number, attempt),
                )

        self._storage.change(store)

    def read(self, number: int | None) -> StoredRun:
        """That run, or the latest. One that was taken over from a file can have a higher number
        than later ones."""
        chosen = number
        if chosen is None:
            latest = self._storage.read("SELECT id FROM run ORDER BY started DESC, id DESC LIMIT 1")
            chosen = latest[0]["id"] if latest else None
        runs = self._read_runs("run.id = ?", (chosen,))
        if not runs:
            raise Problem("there is no run yet" if number is None else f"there is no run {number}")
        return runs[0]

    def read_all(self) -> list[StoredRun]:
        """In order of time."""
        return self._read_runs()

    def latest(self, limit: int) -> list[StoredRun]:
        """The last one first."""
        rows = self._storage.read(
            "SELECT id FROM run ORDER BY started DESC, id DESC LIMIT ?", (limit,)
        )
        marks = ", ".join("?" * len(rows))
        found = [row["id"] for row in rows]
        return self._read_runs(f"run.id IN ({marks})", found)[::-1] if rows else []

    def _read_runs(self, which: str = "1 = 1", values: Sequence[object] = ()) -> list[StoredRun]:
        return _runs(self._storage.read, self._storage.is_at_work_elsewhere, which, values)

    def figures(self) -> list[dict[str, Any]]:
        """Of every test that has some, in order of time."""
        rows = self._storage.read("SELECT * FROM figures ORDER BY started, test_id")
        return [dict(row) for row in rows]

    def asked(self, since: datetime) -> list[Asked]:
        """Of each test since then that was not skipped, in order of time."""
        return self._storage.once(lambda storage: _asked(storage, since))

    def lacks_figures(self) -> bool:
        """Whether a test that is over has none yet."""
        without = "NOT EXISTS (SELECT 1 FROM figures WHERE test_id = test.id)"
        return self._storage.once(lambda storage: bool(_over(storage, without)))

    def set_figures(
        self, calculate: Callable[[Sequence[StoredRun]], Mapping[int, Mapping[str, object]]]
    ) -> None:
        """Of every test that is over, but for those of matchups. `calculate` returns
        the columns of each test by its id."""
        self._storage.once(lambda storage: _set_figures(storage, calculate))


def _over(storage: Storage, which: str = "1 = 1") -> list[int]:
    """The tests that are over and in no matchup, of those that `which` is true of."""
    rows = storage.execute(
        f"SELECT test.id, test.run_id, {HAS_ENDED} AS has_ended FROM test "
        f"JOIN run ON run.id = test.run_id WHERE ({HAS_ENDED} OR {WAS_STOPPED}) AND {which} "
        f"AND {IN_NO_MATCHUP} "
        "ORDER BY test.id"
    )
    doubtful = {row["run_id"] for row in rows if not row["has_ended"]}
    going_on = {run for run in doubtful if storage.is_locked_by_others(run)}
    return [row["id"] for row in rows if row["has_ended"] or row["run_id"] not in going_on]


def _asked(storage: Storage, since: datetime) -> list[Asked]:
    rows = storage.execute(
        "SELECT test.id, test.run_id, test.model, test.alias, test.source_repository, "
        "test.revision, test.started, COALESCE(test.ended, run.ended) AS ended, "
        "COUNT(sample.id) AS requests, "
        "COALESCE(SUM(sample.total_s + COALESCE(sample.load_s, 0)), 0) AS busy_s "
        "FROM test JOIN run ON run.id = test.run_id LEFT JOIN sample ON sample.test_id = test.id "
        "WHERE test.started >= ? AND test.skip_reason IS NULL "
        "GROUP BY test.id, run.id ORDER BY test.started, test.id",
        (since.astimezone(UTC).isoformat(timespec="seconds"),),
    )
    going_on = {
        run
        for run in {row["run_id"] for row in rows if row["ended"] is None}
        if storage.is_locked_by_others(run)
    }

    def ended(row: Row) -> datetime | None:
        if row["ended"] is not None:
            return datetime.fromisoformat(row["ended"])
        if row["run_id"] in going_on:
            return None
        return datetime.fromisoformat(row["started"]) + timedelta(seconds=row["busy_s"])

    return [
        Asked(
            model=row["model"],
            alias=row["alias"],
            repository=row["source_repository"],
            revision=row["revision"],
            started=datetime.fromisoformat(row["started"]),
            ended=ended(row),
            requests=row["requests"],
        )
        for row in rows
    ]


def _set_figures(
    storage: Storage,
    calculate: Callable[[Sequence[StoredRun]], Mapping[int, Mapping[str, object]]],
) -> None:
    # If two did this at the same time, older figures could take the place of newer ones.
    with storage.one_at_a_time():
        # Before the results are read, since another test may end meanwhile.
        over = _over(storage)
        figures = calculate(
            _runs(storage.execute, storage.is_locked_by_others, IN_NO_MATCHUP)
        )
        stored = {row["test_id"]: row for row in storage.execute("SELECT * FROM figures")}
        changed = [
            {"test_id": test, **figures[test]}
            for test in over
            if not _is_as_stored(figures[test], stored.get(test))
        ]
        for rows in batched(changed, AT_ONCE):
            names = list(rows[0])
            storage.execute(
                f"{insertion('figures', names, len(rows))} ON CONFLICT (test_id) DO UPDATE SET "
                f"{', '.join(f'{name} = excluded.{name}' for name in names)}",
                [row[name] for row in rows for name in names],
            )


def with_providers(settings: Config, place: Place) -> Config:
    """The config with the providers that count: those stored with these results, or else its own.
    It makes no results."""
    try:
        with closing(Results(place, create=False)) as store:
            stored = store.providers.all()
    except NoResults:
        stored = []
    return that_count(settings, stored, _name(place))


@contextmanager
def _usable(where: Place | Storage) -> Iterator[None]:
    try:
        yield
    except StorageFailed as failure:
        raise Problem(f"{_name(where)} cannot be used for results ({failure.why})") from None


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


def this_computer() -> str:
    """Its name. A container has another one each time, unless it was given one."""
    name = platform.node()
    return "a container" if not name or re.fullmatch(r"[0-9a-f]{12}", name) else name


def _locks(provider: ProviderConfig) -> tuple[str, str]:
    """On another computer, it may have another name or another address."""
    return f"provider {provider.name}", f"address {provider.address.lower()}"


def _lock_of_matchup(matchup: int) -> str:
    return f"matchup {matchup}"


def _sides(stored: str) -> tuple[Side, ...]:
    return tuple(
        Side(
            side["provider"],
            side["address"],
            Choice(side["model"], side["preset"]),
            # Those of layout 15 have none.
            side.get("host"),
        )
        for side in json.loads(stored)
    )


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


def _runs(
    read: Callable[[str, Sequence[object]], Sequence[Row]],
    is_at_work_elsewhere: Callable[[int], bool],
    which: str = "1 = 1",
    values: Sequence[object] = (),
) -> list[StoredRun]:
    """In order of time. `which` is what has to be true of them. `is_at_work_elsewhere` says whether
    another ModelKnots is, and is only asked about a run that has not ended. Apart from that it
    takes as many statements for all of them as for one, because a server on another computer needs
    its time for each."""

    def rows(table: str, *joins: str, order: str = "") -> Sequence[Row]:
        return read(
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
    return [
        _run(run, of_runs, is_going_on=run["ended"] is None and is_at_work_elsewhere(run["id"]))
        for run in runs
    ]


def _run(run: Row, rows: _Rows, *, is_going_on: bool) -> StoredRun:
    tests: list[StoredTest] = []
    for row in rows.tests[run["id"]]:
        tests.append(_test(run, row, tests, rows, is_going_on=is_going_on and not row["ended"]))
    return StoredRun(
        id=run["id"],
        started=datetime.fromisoformat(run["started"]),
        ended=run["ended"] is not None,
        is_going_on=is_going_on,
        provider=run["provider"],
        provider_type=run["provider_type"],
        address=run["address"],
        engine=run["engine"],
        engine_version=run["engine_version"],
        prompt_name=run["prompt_name"],
        prompt_fingerprint=run["prompt_fingerprint"],
        output_tokens=run["output_tokens"],
        note=run["note"],
        computer=run["computer"],
        job=run["job"],
        ssd=SsdSpeed(
            run["ssd_bytes_per_s"], bool(run["ssd_measured"]), run["ssd_unknown_reason"]
        ),
        tests=tuple(tests),
        turn=None if run["matchup_id"] is None else Turn(
            run["matchup_id"], run["matchup_round"], run["matchup_side"]
        ),
    )


def _test(
    run: Row, row: Row, earlier: Sequence[StoredTest], rows: _Rows, *, is_going_on: bool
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
    without_end = "it has not ended yet" if is_going_on else "it never came to an end"
    return StoredTest(
        id=row["id"],
        started=datetime.fromisoformat(row["started"]),
        choice=Choice(row["model"], row["preset"]),
        load_s=row["load_s"],
        error=row["error"] if row["ended"] else without_end,
        is_going_on=is_going_on,
        skip_reason=row["skip_reason"],
        configuration=stored and Configuration.from_json(stored),
        memory_limit_bytes=row["memory_limit_bytes"],
        artifact=artifact,
        was_loaded=None if row["was_loaded"] is None else bool(row["was_loaded"]),
        loaded_bytes=row["loaded_bytes"],
        ssd_bytes_per_s=run["ssd_bytes_per_s"],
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
        job=row["job"],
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


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
