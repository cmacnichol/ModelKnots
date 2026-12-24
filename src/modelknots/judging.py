"""Whether a sample shows a real speed, and which samples a result is made of."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from modelknots.providers.base import Answer


class State(StrEnum):
    VALID = "valid"
    INVALID = "invalid"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class Verdict:
    state: State
    reason: str | None
    """None for a valid sample."""


VALID = Verdict(State.VALID, None)
NOT_JUDGED = Verdict(State.UNVERIFIED, "the test ended before it was judged")
FIRST_ANSWER = 0
"""Its number among the samples of a test."""


@dataclass(frozen=True)
class Sample:
    number: int
    """`FIRST_ANSWER`, or from 1. A repeated sample keeps its number."""
    attempt: int
    answer: Answer
    load_s: float | None
    """For a first answer, the load before it."""
    verdict: Verdict

    @property
    def end_to_end_s(self) -> float | None:
        return None if self.load_s is None else self.load_s + self.answer.total_s


    @property
    def is_first_answer(self) -> bool:
        return self.number == FIRST_ANSWER


def judge(answer: Answer, output_tokens: int, others: Verdict) -> Verdict:
    """`others` is what can be said about other requests and models at the same time."""
    reasons: dict[State, list[str]] = {State.INVALID: [], State.UNVERIFIED: []}
    if others.reason:
        reasons[others.state].append(others.reason)
    if answer.cached_tokens is None:
        reasons[State.UNVERIFIED].append("the provider does not say how many tokens were cached")
    elif answer.cached_tokens:
        of = "" if answer.prompt_tokens is None else f" of {answer.prompt_tokens:,}"
        reasons[State.INVALID].append(
            f"{answer.cached_tokens:,}{of} prompt tokens came from the cache"
        )
    if answer.output_tokens is None:
        reasons[State.UNVERIFIED].append("the provider does not say how many tokens came out")
    elif answer.output_tokens != output_tokens:
        reasons[State.INVALID].append(
            f"{answer.output_tokens:,} tokens came out instead of {output_tokens:,}"
        )
    for state, found in reasons.items():
        if found:
            return Verdict(state, ", ".join(found))
    return VALID


def for_median(samples: Sequence[Sample]) -> list[Sample]:
    """The ones that median and spread are made of: the valid ones, else the unverified ones."""
    for state in (State.VALID, State.UNVERIFIED):
        if found := [sample for sample in samples if sample.verdict.state == state]:
            return found
    return []


TOLERANCE = 0.02
"""How far ModelKnots' times may be from the engine's own, as a share of ModelKnots'."""


@dataclass(frozen=True)
class _Part:
    """A part of an answer that both ModelKnots and the engine time. Times are compared and not
    speeds, because engines count the tokens of a speed differently."""

    name: str
    measured_s: Callable[[Answer], float]
    engine_s: Callable[[Answer], float | None]
    allowance_s: float = 0
    """A difference up to this long gives no warning, whatever share it is."""


PARTS = (
    # An engine may start its clock later. oMLX first makes the prompt ready, which a client waits
    # for too.
    _Part(
        "time to first token",
        lambda answer: answer.first_token_s,
        lambda answer: answer.engine_figures.get("first_token_s"),
        allowance_s=0.1,
    ),
    _Part(
        "generation",
        lambda answer: answer.generation_s,
        lambda answer: answer.engine_generation_s,
    ),
    _Part(
        "total time",
        lambda answer: answer.total_s,
        lambda answer: answer.engine_figures.get("total_s"),
    ),
)


@dataclass(frozen=True)
class Difference:
    part: str
    sample: Sample
    measured_s: float
    engine_s: float

    @property
    def share(self) -> float:
        return abs(self.measured_s - self.engine_s) / self.measured_s


def differences(samples: Sequence[Sample]) -> list[Difference]:
    """For each part that the engine timed too differently, the sample where it is furthest off."""
    found = []
    for part in PARTS:
        too_far = [
            difference
            for sample in samples
            if (difference := _difference(part, sample))
            and difference.share > TOLERANCE
            and abs(difference.measured_s - difference.engine_s) > part.allowance_s
        ]
        if too_far:
            found.append(max(too_far, key=lambda difference: difference.share))
    return found


def _difference(part: _Part, sample: Sample) -> Difference | None:
    measured_s, engine_s = part.measured_s(sample.answer), part.engine_s(sample.answer)
    if engine_s is None or measured_s <= 0:
        return None
    return Difference(part.name, sample, measured_s, engine_s)
