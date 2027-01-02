"""One run. For each test: everything out of memory, the model loaded, a first answer and the
measured samples."""

import time
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial

from modelknots import clock
from modelknots.berth import HostCheck, Moment
from modelknots.choosing import Choice, check
from modelknots.configuration import Configuration
from modelknots.copying import CopyForTest, minutes
from modelknots.judging import (
    FIRST_ANSWER,
    NOT_JUDGED,
    SETTINGS_UNKNOWN,
    VALID,
    Sample,
    State,
    Verdict,
    judge,
    judge_settings,
)
from modelknots.modelharbor import Artifact
from modelknots.problems import Problem
from modelknots.prompt import Prompt
from modelknots.providers.base import Answer, Provider, Snapshot
from modelknots.results import Results
from modelknots.storage import StorageFailed

SAMPLES = 3
ATTEMPTS = 2
"""How often a sample is taken at most. Only one that someone else disturbed is repeated."""
POLL_S = 0.5
ENDING_S = 0.02
"""How long to wait after an answer before the look at who else is active. The engine may still
count the request that it has just answered."""
SETTLE_S = 0.5
"""How long a model may still be in use after its answer is complete."""
UNLOAD_S = 120
"""How long the models may take to leave memory once nothing is in use."""
ASK_AGAIN_S = 5
"""When to ask again for a model that is still there. Someone may have loaded it once more."""
BUSY_S = 300
"""How long to wait for a model that is answering a request: before a test, before a repetition and
at the end."""
REFRESH_S = 300
"""How long to wait before a load for ModelHarbor to have the engine look for new models."""
ASK_MODELHARBOR_S = 1
HOST_CHECK_IS_OLD_S = 5
"""When to look at the host again, because the load had to wait."""
AWAY_S = 60
"""How long to wait for a provider that does not answer, for example while it starts again."""


type Say = Callable[[str], None]


@dataclass(frozen=True)
class Plan:
    choices: tuple[Choice, ...]
    prompt: Prompt
    output_tokens: int
    identify: Callable[[str, Artifact | None], Artifact]
    """Tells what a model is, by the name the engine uses. It is asked right before the load and,
    together with what it said then, at the end of the test."""
    loaded: Collection[str]
    """The models that were loaded when the run began."""
    check_host: Callable[[], HostCheck | None]
    """Tells what else is on the host. None without a Berth."""
    refresh_is_pending: Callable[[], bool] | None
    """Tells whether ModelHarbor will unload everything as soon as nothing is in use. None without a
    ModelHarbor."""
    is_fixed: bool
    """Whether the provider serves one model from its start to its end. Then no load is measured."""
    copies: Mapping[Choice, CopyForTest]
    """For what is not on the SSD. Its choice has the alias until the engine lists the model. The
    tests of one model can share a copy."""
    refused: Mapping[Choice, str]
    """Those that are skipped, because their model cannot be copied, with the reason."""

    leftovers: Sequence[CopyForTest]
    """What earlier runs had copied and ModelHarbor may be at work on during this one."""
    latest_end: datetime | None = None
    """No test begins after it, and no copy for one. What is in progress goes on to its end."""
    others: Mapping[str, Provider] = field(default_factory=dict)
    """The providers of the other sides of a matchup that can be on the same host, by name. Nothing
    may be in memory or in use there when a load begins."""

    def why_too_late(self) -> str | None:
        """For a test that is about to begin."""
        if not self.latest_end or datetime.now(UTC) < self.latest_end:
            return None
        return f"it was past {self.latest_end.astimezone():%H:%M}, the latest end of the run"

    def each_copy(self) -> list[CopyForTest]:
        return list(dict.fromkeys(self.copies.values()))

    def may_move(self) -> list[CopyForTest]:
        """What ModelHarbor may copy or remove because a run had asked for that."""
        return [*self.leftovers, *self.each_copy()]


@dataclass(frozen=True)
class Ending:
    left_loaded: str | None
    """What may still be in memory and why, when not everything could be unloaded at the end."""
    was_interrupted: bool


class _Skipped(Exception):
    """The test did not load the model, for this reason."""


class _WaitedTooLong(Problem):
    pass


def carry_out(
    provider: Provider, results: Results, run_id: int, plan: Plan, say: Say
) -> Ending:
    """Stores everything it measures as soon as it has it. Each copy knows itself what is left. When
    nothing can be stored any more, the run ends early, and `results` know why."""
    stored = 0
    was_interrupted = False

    def start_test(choice: Choice) -> int:
        return results.start_test(run_id, choice, was_loaded=choice.model in plan.loaded)

    try:
        try:
            try:
                for number, choice in enumerate(plan.choices, 1):
                    say(f"\nTest {number} of {len(plan.choices)}: {choice}")
                    test_id = start_test(choice)
                    stored = number
                    _test(provider, results, test_id, plan, choice, say)
                    later = [plan.copies.get(each) for each in plan.choices[number:]]
                    copy = plan.copies.get(choice)
                    if copy and copy.is_held and (copy.trouble or copy not in later):
                        _give_back(provider, copy, say)
            finally:
                # One that was to stay for a later test, or whose test was cut off.
                for copy in plan.each_copy():
                    if copy.is_held:
                        _give_back(provider, copy, say)
        except KeyboardInterrupt:
            was_interrupted = True
            reason = "the run was interrupted before this test"
            for choice in plan.choices[stored:]:
                results.end_test(start_test(choice), skip_reason=reason)
    except StorageFailed:
        # `results` know why. The cleaning up does not depend on them.
        pass
    finally:
        try:
            for copy in plan.each_copy():
                # Again, when someone was so impatient as to interrupt that too.
                copy.put_back()
        finally:
            left_loaded = None if plan.is_fixed else leave_empty(provider, say)
    if not results.failure:
        results.end_run(run_id)
    for copy in plan.may_move():
        copy.look_again()
    return Ending(left_loaded, was_interrupted)


def _test(
    provider: Provider, results: Results, test_id: int, plan: Plan, choice: Choice, say: Say
) -> None:
    error: str | None = "ModelKnots stopped unexpectedly"
    skip_reason = None
    test = _TestInProgress(provider, results, test_id, plan, choice, say)
    try:
        if reason := plan.refused.get(choice) or plan.why_too_late():
            raise _Skipped(reason)
        if copy := plan.copies.get(choice):
            test = replace(test, choice=test.get_copied(copy))
        test.carry_out()
        error = None
    except _Skipped as skipped:
        error, skip_reason = None, str(skipped)
        say(f"Skipped: {skip_reason}")
    except Problem as problem:
        error = str(problem)
        say(f"Failed: {error}")
    except KeyboardInterrupt:
        error = "interrupted"
        raise
    except StorageFailed:
        error = "the results could not be stored any more"
        raise
    finally:
        results.end_test(test_id, error=error, skip_reason=skip_reason)


def _give_back(provider: Provider, copy: CopyForTest, say: Say) -> None:
    # The tier first: everything else ModelHarbor does by itself, even when ModelKnots is gone.
    copy.put_back()
    # It takes nothing off that is loaded.
    with suppress(Problem):
        _clear(provider, say)
    copy.wait_until_taken_off()


@dataclass(frozen=True)
class _TestInProgress:
    provider: Provider
    results: Results
    test_id: int
    plan: Plan
    choice: Choice
    say: Say
    out_of_sight: dict[str, None] = field(default_factory=dict)
    """Those of the `others` that nobody could look into, once that is found out."""

    def get_copied(self, copy: CopyForTest) -> Choice:
        """Returns what to test, by the name the engine has for it."""
        self._begin()
        try:
            copy.provide(self.test_id)
        except Problem as problem:
            raise _Skipped(str(problem)) from None
        began = time.monotonic()
        while True:
            # Also after the refresh that has the engine look for it.
            snapshot = self._begin()
            names = copy.names()
            for model in snapshot.models:
                if model.id in names:
                    self.say(f"The engine lists it as {model.id}")
                    copy.store_what_it_took()
                    self.results.set_model(self.test_id, model.id)
                    try:
                        return check(model, self.choice.preset)
                    except Problem as problem:
                        raise _Skipped(str(problem)) from None
            if time.monotonic() - began >= REFRESH_S:
                copy.trouble = (
                    f"the engine did not list {copy.alias} {minutes(REFRESH_S)} after it was "
                    "copied"
                )
                raise _Skipped(copy.trouble)
            time.sleep(ASK_MODELHARBOR_S)

    def carry_out(self) -> None:
        listed = {model.id: model for model in self._begin().models}
        model = listed.get(self.choice.model)
        format = model.format if model else None
        before = self.provider.configuration(self.choice.model, self.choice.preset)
        self.results.set_configuration(self.test_id, before)
        self.results.set_memory_limit(self.test_id, self.provider.memory().limit)
        artifact = self._identify(None, format)
        try:
            try:
                self._take_samples()
            finally:
                self._read_configuration_again(before)
                self._tell_who_was_out_of_sight()
                self._check_host("after")
        finally:
            self._identify(artifact, format)

    def _identify(self, earlier: Artifact | None, format: str | None) -> Artifact:
        """`format` is what the provider says. It is stored also when nobody knows the artifact.
        Returns what ModelHarbor alone says, which is what the next answer is held against."""
        artifact = self.plan.identify(self.choice.model, earlier)
        self.results.set_artifact(self.test_id, artifact.in_format(format))
        return artifact

    def _check_host(self, moment: Moment) -> float:
        """Returns when it looked, because storing that can take minutes."""
        check, looked = self.plan.check_host(), time.monotonic()
        if check:
            self.results.set_host_check(self.test_id, moment, check)
        return looked

    def _take_samples(self) -> None:
        for number in range(SAMPLES + 1):
            for attempt in range(1, ATTEMPTS + 1):
                if number == FIRST_ANSWER:
                    before = self._begin_first_answer(attempt)
                    sample, own_loads = self._first_answer(attempt), 1
                else:
                    before = self._wait_until_ready()
                    sample, own_loads = self._measured(number, attempt), 0
                loads = None if before.loads is None else before.loads + own_loads
                undisturbed = self._store_and_judge(sample, loads)
                if number == FIRST_ANSWER:
                    self._read_footprint()
                if undisturbed:
                    break

    def _begin_first_answer(self, attempt: int) -> Snapshot:
        """When nothing is in use and nothing in memory, with a host check right before."""
        def begin() -> Snapshot:
            return self._begin() if attempt == 1 else self._empty()

        checked = self._check_host("before")
        # Someone may have begun a load while the configuration was read.
        snapshot = begin()
        if time.monotonic() - checked > HOST_CHECK_IS_OLD_S:
            self._check_host("before")
            snapshot = begin()
        return snapshot

    def _begin(self) -> Snapshot:
        """The same as `_empty`, but it leaves everything alone while anything is in use."""
        try:
            return self._empty(only_when_idle=True)
        except _WaitedTooLong as waited:
            raise _Skipped(str(waited)) from None

    def _empty(self, *, only_when_idle: bool = False) -> Snapshot:
        """When the engine is ready for a load: nothing is in use, nothing in memory, and no refresh
        of ModelHarbor will come in between."""
        self._empty_the_others(only_when_idle=only_when_idle)
        snapshot = self._wait_for_others(only_when_idle=only_when_idle)
        if not self.plan.refresh_is_pending:
            return snapshot
        self._wait_for_transfers()
        began = time.monotonic()
        is_waiting = False
        while self.plan.refresh_is_pending():
            if time.monotonic() - began >= REFRESH_S:
                raise _WaitedTooLong(
                    f"ModelHarbor had not refreshed the engine after {minutes(REFRESH_S)} of "
                    "waiting"
                )
            if not is_waiting:
                limit = minutes(REFRESH_S)
                self.say(f"Waiting for ModelHarbor to refresh the engine, up to {limit}")
            is_waiting = True
            time.sleep(ASK_MODELHARBOR_S)
            # It refreshes only while nothing is loaded.
            self._wait_for_others(only_when_idle=only_when_idle)
        # Someone may have loaded a model while ModelHarbor was asked.
        return self._wait_for_others(only_when_idle=only_when_idle)

    def _empty_the_others(self, *, only_when_idle: bool) -> None:
        """One that does not answer keeps no other side from being tested: its engine may have
        crashed. But then nobody can tell what it has in memory."""
        for name, provider in self.plan.others.items():
            if name in self.out_of_sight:
                continue
            try:
                snapshot = _clear(
                    provider, partial(self._say_of, name), only_when_idle=only_when_idle
                )
            except Problem as problem:
                try:
                    provider.look()
                except Problem:
                    self.out_of_sight[name] = None
                    continue
                raise _WaitedTooLong(f"{name}: {problem}") from None
            if snapshot.busy():
                raise _WaitedTooLong(f"{name}: {_still(snapshot)}")
            if snapshot.unseen:
                self.out_of_sight[name] = None

    def _say_of(self, name: str, line: str) -> None:
        self.say(f"{name}: {line}")

    def _tell_who_was_out_of_sight(self) -> None:
        if self.out_of_sight:
            names = " and ".join(self.out_of_sight)
            verdict = Verdict(State.UNVERIFIED, f"nobody could tell what {names} had in memory")
            self.results.add_to_verdicts(self.test_id, verdict)
            self.say(f"note: {verdict.reason}")

    def _wait_for_transfers(self) -> None:
        """Until ModelHarbor is at work on nothing that a run had asked for and given up on."""
        for copy in self.plan.may_move():
            try:
                copy.wait_while_it_moves()
            except Problem as problem:
                raise _WaitedTooLong(str(problem)) from None

    def _read_configuration_again(self, before: Configuration) -> None:
        verdict = SETTINGS_UNKNOWN
        try:
            after = self.provider.configuration(self.choice.model, self.choice.preset)
            verdict = judge_settings(before, after)
            self.results.set_configuration(self.test_id, before.completed_by(after))
        finally:
            # Also when it was interrupted.
            if verdict != VALID:
                self.results.add_to_verdicts(self.test_id, verdict)
                self.say(f"note: {verdict.reason}")

    def _read_footprint(self) -> None:
        """After the first answer, because nothing may come between that and the load. But no later:
        someone may load the model with another preset, which reads another part of it."""
        try:
            footprint = self.provider.footprint(self.choice.model)
        except Problem:
            return
        if footprint.read_bytes is not None:
            self.results.set_loaded_bytes(self.test_id, footprint.read_bytes)
        if footprint.memory_bytes is not None:
            self.results.set_memory_used(self.test_id, footprint.memory_bytes)

    def _first_answer(self, attempt: int) -> Sample:
        model, is_fixed = self.choice.model, self.plan.is_fixed
        self.say("First answer" if is_fixed else f"Loading {model}, then the first answer")
        asked = clock.now()
        is_loaded = self._load()
        load_s = None if is_fixed else clock.now() - asked
        if not is_loaded:
            answer = replace(self._answer(), holds_load=True)
            reported_s = answer.engine_figures.get("load_s")
            return Sample(FIRST_ANSWER, attempt, answer, reported_s, NOT_JUDGED)
        # Nothing comes between these two: together they are the end-to-end time.
        try:
            answer = self._answer()
        except BaseException:
            if load_s is not None:
                self.results.set_load(self.test_id, load_s)
                self._read_footprint()
            raise
        return Sample(FIRST_ANSWER, attempt, answer, load_s, NOT_JUDGED)

    def _measured(self, number: int, attempt: int) -> Sample:
        self.say(f"Sample {number} of {SAMPLES}{', once more' if attempt > 1 else ''}")
        return Sample(number, attempt, self._answer(), None, NOT_JUDGED)

    def _load(self) -> bool:
        return self.provider.load(self.choice.model, self.choice.preset)

    def _answer(self) -> Answer:
        return self.provider.answer(
            self.choice.model,
            self.choice.preset,
            self.plan.prompt.text,
            self.plan.output_tokens,
        )

    def _store_and_judge(self, sample: Sample, loads: int | None) -> bool:
        """True when nobody disturbed it, as far as that can be seen. `loads` is how many the engine
        should have finished by now."""
        verdict = NOT_JUDGED
        try:
            others = _what_others_did(self.provider, self.choice.model, sample.answer, loads)
            if moving := [copy.alias for copy in self.plan.may_move() if copy.has_moved()]:
                reason = f"ModelHarbor was copying or removing {', '.join(moving)} at the same time"
                others = Verdict(State.INVALID, reason)
            is_first = sample.is_first_answer and not self.plan.is_fixed
            verdict = judge(sample.answer, self.plan.output_tokens, others, is_first=is_first)
        finally:
            # Also when it was interrupted. Not before the look at the others: storing can take
            # minutes when the database is away, and whoever disturbed it would be gone.
            self.results.add_sample(self.test_id, replace(sample, verdict=verdict))
        if others.state == State.INVALID:
            self.say(f"  disturbed: {others.reason}")
        return others.state != State.INVALID

    def _wait_until_ready(self) -> Snapshot:
        """Until the model is in memory with nothing else beside it or in use."""
        model = self.choice.model
        self._wait_for_transfers()
        snapshot = self._wait_for_others(keep=model)
        if model in snapshot.ready():
            return snapshot
        self._empty()
        self.say(f"Loading {model} again, because it was no longer in memory")
        self._load()
        # Directly after a load a model is slower, so this answer is not a sample.
        self._answer()
        snapshot = self._wait_for_others(keep=model)
        if model not in snapshot.ready():
            raise Problem(f"someone else unloaded {model} over and over")
        return snapshot

    def _wait_for_others(
        self, *, keep: str | None = None, only_when_idle: bool = False
    ) -> Snapshot:
        """Until nothing is in use, and nothing in memory except this model, if it is."""
        snapshot = _clear(self.provider, self.say, keep=keep, only_when_idle=only_when_idle)
        if snapshot.busy():
            raise _WaitedTooLong(_still(snapshot))
        return snapshot


def _what_others_did(
    provider: Provider, tested: str, answer: Answer, loads: int | None
) -> Verdict:
    """To the sample with this answer, seen directly after it."""
    load_s = answer.engine_figures.get("load_s")
    if load_s is not None and not answer.holds_load:
        reason = f"the engine loaded the model within it, for {load_s:.2f} s"
        return Verdict(State.INVALID, reason)
    time.sleep(ENDING_S)
    began = time.monotonic()
    while True:
        try:
            snapshot = provider.look()
        except Problem:
            return Verdict(
                State.UNVERIFIED, "nobody could tell whether something else was in use"
            )
        if loads is not None and snapshot.loads not in (loads, None):
            return Verdict(State.INVALID, "the engine loaded a model within it")
        if others := snapshot.beside(tested):
            reason = f"{', '.join(others)} was in memory or in use at the same time"
            return Verdict(State.INVALID, reason)
        uses = [active for active in snapshot.active if active.model == tested]
        if not uses and snapshot.unseen:
            names = " and ".join(snapshot.unseen)
            return Verdict(State.UNVERIFIED, f"nobody could tell what {names} had in memory")
        if not uses:
            return VALID
        # Without a counted request, it may only be ModelKnots' own that has just ended.
        own = all(active.preparing for active in uses)
        if not own or time.monotonic() - began >= SETTLE_S:
            reason = f"{tested} was answering another request at the same time"
            return Verdict(State.INVALID, reason)
        time.sleep(SETTLE_S / 10)


def _still(snapshot: Snapshot) -> str:
    return (
        f"{', '.join(snapshot.busy())} was still answering a request or loading "
        f"after {minutes(BUSY_S)} of waiting"
    )


def leave_empty(provider: Provider, say: Say, name: str | None = None) -> str | None:
    """Returns what may still be in memory and why, if anything. `name` is for one of several."""
    say(f"\nMaking sure that nothing stays loaded{f' in {name}' if name else ''}")
    try:
        snapshot = _clear(provider, say)
    except Problem as problem:
        return f"something may still be loaded: {problem}"
    if busy := snapshot.busy():
        left = list(dict.fromkeys(busy + snapshot.loaded()))
        who = "it" if left == busy else ", ".join(busy)
        return (
            f"{', '.join(left)} was left loaded, because {who} is answering a request "
            "or still loading"
        )
    return None


def _clear(
    provider: Provider, say: Say, *, keep: str | None = None, only_when_idle: bool = False
) -> Snapshot:
    """Unloads every model that answers nothing, except the one to keep, and waits until they are
    out of memory and nothing is busy. After `BUSY_S` it gives up on the ones that still are. If
    asked to, it unloads nothing at all while something is busy. A fixed model always stays."""
    began = answered = idle_since = time.monotonic()
    waiting_for = None
    asked: dict[str, float] = {}
    refused = ""

    def wait(what: str, seconds: float) -> None:
        nonlocal waiting_for
        if waiting_for != what:
            say(f"Waiting for {what}, up to {minutes(seconds)}")
        waiting_for = what
        time.sleep(POLL_S)

    while True:
        try:
            snapshot = provider.look()
            busy = snapshot.busy()
            kept = keep in snapshot.ready()
            if snapshot.is_fixed:
                idle = []
            else:
                stays = [keep, *busy] if kept else busy
                idle = [model for model in snapshot.loaded() if model not in stays]
            if not busy and not idle and (
                kept or snapshot.is_fixed or provider.memory().is_free
            ):
                return snapshot
        except Problem:
            idle_since = time.monotonic()
            if idle_since - answered >= AWAY_S:
                raise
            wait("the provider to answer", AWAY_S)
            continue
        now = answered = time.monotonic()
        due = [
            model for model in idle if model not in asked or now - asked[model] >= ASK_AGAIN_S
        ]
        # An unload waits until every load is over, and then cuts off whatever began meanwhile.
        if due and not (busy if only_when_idle else snapshot.loading()):
            # One at a time, each after a fresh look: unloading cuts off an answer in progress.
            if due[0] not in asked:
                say(f"Unloading {due[0]}")
            asked[due[0]] = now
            try:
                provider.unload(due[0])
            except Problem as problem:
                refused = f": {problem}"
        elif busy:
            if now - began >= BUSY_S:
                return snapshot
            idle_since = now
            wait(f"{', '.join(busy)} to finish", BUSY_S)
        elif now - idle_since >= UNLOAD_S:
            seconds = now - idle_since
            raise Problem(f"the memory was not free {seconds:.0f} s after unloading{refused}")
        else:
            time.sleep(POLL_S)
