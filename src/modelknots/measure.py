"""One test: everything out of memory, the model loaded, a first answer and the measured samples."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from modelknots.configuration import Configuration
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
from modelknots.problems import Problem
from modelknots.prompt import Prompt
from modelknots.providers.base import Answer, Provider, Snapshot
from modelknots.results import Results

SAMPLES = 3
ATTEMPTS = 2
"""How often a sample is taken at most. Only one that someone else disturbed is repeated."""
POLL_S = 0.5
SETTLE_S = 0.5
"""How long a model may still be in use after its answer is complete."""
UNLOAD_S = 120
"""How long a model may take to leave memory."""
ASK_AGAIN_S = 5
"""When to ask again for a model that is still there. Someone may have loaded it once more."""
BUSY_S = 300
"""How long to wait for a model that is answering a request, before a repetition and at the end."""
TRIES = 3
"""How often in a row the provider may fail while everything is being unloaded."""


@dataclass(frozen=True)
class Plan:
    model: str
    prompt: Prompt
    output_tokens: int


@dataclass(frozen=True)
class Outcome:
    error: str | None
    left_loaded: str | None
    """What may still be in memory and why, when not everything could be unloaded at the end."""


def test(
    provider: Provider, results: Results, test_id: int, plan: Plan, say: Callable[[str], None]
) -> Outcome:
    """Stores everything it measures as soon as it has it."""
    error: str | None = "ModelKnots stopped unexpectedly"
    left_loaded = None
    try:
        _TestInProgress(provider, results, test_id, plan, say).carry_out()
        error = None
    except Problem as problem:
        error = str(problem)
    except KeyboardInterrupt:
        error = "interrupted"
    finally:
        try:
            results.end_test(test_id, error)
        finally:
            say("Unloading everything")
            left_loaded = _leave_empty(provider)
    return Outcome(error, left_loaded)


@dataclass(frozen=True)
class _TestInProgress:
    provider: Provider
    results: Results
    test_id: int
    plan: Plan
    say: Callable[[str], None]

    def carry_out(self) -> None:
        self.say("Unloading everything")
        if busy := _clear(self.provider, patience_s=0).busy():
            raise Problem(f"{', '.join(busy)} began to answer a request, so it was not unloaded")
        before = self.provider.configuration(self.plan.model)
        self.results.set_configuration(self.test_id, before)
        self.results.set_memory_limit(self.test_id, self.provider.memory().limit)
        try:
            self._take_samples()
        finally:
            self._read_configuration_again(before)

    def _take_samples(self) -> None:
        for number in range(SAMPLES + 1):
            for attempt in range(1, ATTEMPTS + 1):
                sample = self._measured(number, attempt) if number else self._first_answer(attempt)
                undisturbed = self._store_and_judge(sample)
                if undisturbed:
                    break

    def _read_configuration_again(self, before: Configuration) -> None:
        verdict = SETTINGS_UNKNOWN
        try:
            after = self.provider.configuration(self.plan.model)
            verdict = judge_settings(before, after)
            self.results.set_configuration(self.test_id, before.completed_by(after))
        finally:
            # Also when it was interrupted.
            if verdict != VALID:
                self.results.add_to_verdicts(self.test_id, verdict)
                self.say(f"note: {verdict.reason}")

    def _first_answer(self, attempt: int) -> Sample:
        if attempt > 1:
            self._wait_for_others(keep=None)
        self.say(f"Loading {self.plan.model}, then the first answer")
        asked = time.perf_counter()
        self.provider.load(self.plan.model)
        load_s = time.perf_counter() - asked
        # Nothing comes between these two: together they are the end-to-end time.
        try:
            answer = self._answer()
        except BaseException:
            self.results.set_load(self.test_id, load_s)
            raise
        return Sample(FIRST_ANSWER, attempt, answer, load_s, NOT_JUDGED)

    def _measured(self, number: int, attempt: int) -> Sample:
        self._wait_until_ready()
        self.say(f"Sample {number} of {SAMPLES}{', once more' if attempt > 1 else ''}")
        return Sample(number, attempt, self._answer(), None, NOT_JUDGED)

    def _answer(self) -> Answer:
        return self.provider.answer(
            self.plan.model, self.plan.prompt.text, self.plan.output_tokens
        )

    def _store_and_judge(self, sample: Sample) -> bool:
        """True when nobody disturbed it, as far as that can be seen."""
        row = self.results.add_sample(self.test_id, sample)
        others = _what_others_did(self.provider, self.plan.model, sample.answer)
        self.results.set_verdict(row, judge(sample.answer, self.plan.output_tokens, others))
        if others.state == State.INVALID:
            self.say(f"  disturbed: {others.reason}")
        return others.state != State.INVALID

    def _wait_until_ready(self) -> None:
        """Until the model is in memory with nothing else beside it or in use."""
        if self._wait_for_others(keep=self.plan.model):
            return
        self.say(f"Loading {self.plan.model} again, because it was unloaded meanwhile")
        self.provider.load(self.plan.model)
        # Directly after a load a model is slower, so this answer is not a sample.
        self._answer()
        if not self._wait_for_others(keep=self.plan.model):
            raise Problem(f"someone else unloaded {self.plan.model} over and over")

    def _wait_for_others(self, *, keep: str | None) -> bool:
        """Until nothing is in use, and nothing in memory except this model. True when it is."""
        snapshot = _clear(self.provider, patience_s=BUSY_S, keep=keep)
        if busy := snapshot.busy():
            raise Problem(
                f"{', '.join(busy)} was still answering a request or loading "
                f"after {BUSY_S / 60:.0f} minutes of waiting"
            )
        return keep in snapshot.loaded()


def _what_others_did(provider: Provider, tested: str, answer: Answer) -> Verdict:
    """To the sample with this answer, seen directly after it."""
    if (load_s := answer.engine_figures.get("load_s")) is not None:
        reason = f"the engine loaded the model within it, for {load_s:.2f} s"
        return Verdict(State.INVALID, reason)
    began = time.monotonic()
    while True:
        try:
            snapshot = provider.look()
        except Problem:
            return Verdict(
                State.UNVERIFIED, "nobody could tell whether something else was in use"
            )
        if others := snapshot.beside(tested):
            reason = f"{', '.join(others)} was in memory or in use at the same time"
            return Verdict(State.INVALID, reason)
        uses = [active for active in snapshot.active if active.model == tested]
        if not uses:
            return VALID
        # Without a counted request, it may only be ModelKnots' own that has just ended.
        own = all(active.preparing for active in uses)
        if not own or time.monotonic() - began >= SETTLE_S:
            reason = f"{tested} was answering another request at the same time"
            return Verdict(State.INVALID, reason)
        time.sleep(SETTLE_S / 10)


def _leave_empty(provider: Provider) -> str | None:
    try:
        busy = _clear(provider, patience_s=BUSY_S).busy()
    except Problem as problem:
        return f"something may still be loaded: {problem}"
    if busy:
        return (
            f"{', '.join(busy)} was left loaded, because it is answering a request "
            "or still loading"
        )
    return None


def _clear(provider: Provider, *, patience_s: float, keep: str | None = None) -> Snapshot:
    """Unloads every model that answers nothing, except the one to keep, and waits until they are
    out of memory and nothing is busy. After this long it gives up on the ones that still are."""
    began = time.monotonic()
    asked: dict[str, float] = {}
    failures = 0
    while True:
        try:
            snapshot = provider.look()
            now = time.monotonic()
            busy = snapshot.busy()
            idle = [
                model for model in snapshot.loaded() if model != keep and model not in busy
            ]
            due = [
                model for model in idle
                if model not in asked or now - asked[model] >= ASK_AGAIN_S
            ]
            if due:
                # One at a time, each after a fresh look: unloading cuts off an answer in progress.
                asked[due[0]] = now
                provider.unload(due[0])
                continue
            kept = keep in snapshot.loaded()
            if not busy and not idle and (kept or provider.memory().is_free):
                return snapshot
            failures = 0
        except Problem:
            failures += 1
            if failures == TRIES:
                raise
            time.sleep(POLL_S)
            continue
        waited = now - began
        if busy and not idle and waited >= patience_s:
            return snapshot
        if waited >= max(patience_s, UNLOAD_S):
            raise Problem(f"the memory was not free {waited:.0f} s after unloading")
        time.sleep(POLL_S)
