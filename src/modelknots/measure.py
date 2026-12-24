"""One test: everything out of memory, the model loaded, a first answer and the measured samples."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from modelknots.problems import Problem
from modelknots.prompt import Prompt
from modelknots.providers.base import Provider
from modelknots.results import Results

SAMPLES = 3
POLL_S = 0.5
UNLOAD_S = 120
"""How long a model may take to leave memory."""
ASK_AGAIN_S = 5
"""When to ask again for a model that is still there. Someone may have loaded it once more."""
BUSY_S = 300
"""How long to wait at the end for a model that is answering a request."""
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
        _measure(provider, results, test_id, plan, say)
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


def _measure(
    provider: Provider, results: Results, test_id: int, plan: Plan, say: Callable[[str], None]
) -> None:
    say("Unloading everything")
    if busy := _unload_idle(provider, patience_s=0):
        raise Problem(f"{', '.join(busy)} began to answer a request, so it was not unloaded")

    say(f"Loading {plan.model}, then the first answer")
    asked = time.perf_counter()
    provider.load(plan.model)
    loaded = time.perf_counter()
    # Nothing comes between these two: together they are the end-to-end time.
    try:
        first = provider.answer(plan.model, plan.prompt.text, plan.output_tokens)
    finally:
        results.set_load(test_id, loaded - asked)
    results.set_end_to_end(test_id, loaded - asked + first.total_s)
    results.add_sample(test_id, first, first_answer=True)

    for number in range(1, SAMPLES + 1):
        say(f"Sample {number} of {SAMPLES}")
        answer = provider.answer(plan.model, plan.prompt.text, plan.output_tokens)
        results.add_sample(test_id, answer, first_answer=False)


def _leave_empty(provider: Provider) -> str | None:
    try:
        busy = _unload_idle(provider, patience_s=BUSY_S)
    except Problem as problem:
        return f"something may still be loaded: {problem}"
    if busy:
        return (
            f"{', '.join(busy)} was left loaded, because it is answering a request "
            "or still loading"
        )
    return None


def _unload_idle(provider: Provider, *, patience_s: float) -> list[str]:
    """Unloads every model that answers nothing and waits until all are out of memory. After this
    long it returns the ones that are still busy."""
    began = time.monotonic()
    asked: dict[str, float] = {}
    failures = 0
    while True:
        try:
            snapshot = provider.look()
            now = time.monotonic()
            busy = snapshot.busy()
            idle = [model.id for model in snapshot.models if model.loaded and model.id not in busy]
            due = [
                model for model in idle
                if model not in asked or now - asked[model] >= ASK_AGAIN_S
            ]
            if due:
                # One at a time, each after a fresh look: unloading cuts off an answer in progress.
                asked[due[0]] = now
                provider.unload(due[0])
                continue
            if not busy and not idle and provider.memory().is_free:
                return []
            failures = 0
        except Problem:
            failures += 1
            if failures == TRIES:
                raise
            time.sleep(POLL_S)
            continue
        waited = now - began
        if busy and not idle and waited >= patience_s:
            return busy
        if waited >= max(patience_s, UNLOAD_S):
            raise Problem(f"the memory was not free {waited:.0f} s after unloading everything")
        time.sleep(POLL_S)
