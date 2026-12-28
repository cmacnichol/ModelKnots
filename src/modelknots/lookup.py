"""Which stored runs and tests the user means, on the command line and in the web app."""

from collections.abc import Sequence
from dataclasses import dataclass

from modelknots import report_comparison
from modelknots.comparing import Entry, is_same_request
from modelknots.problems import Problem
from modelknots.results import Results, StoredRun


@dataclass(frozen=True)
class TestName:
    name: str
    """NAME or NAME:PRESET."""
    run: int | None
    """None for the latest run that has it."""


def number(text: str) -> int:
    if not text.isdecimal() or not 0 < int(text[:20]) < 10**9:
        raise Problem(f"{text!r} is no number from 1 to 999,999,999")
    return int(text)


def output_tokens(text: str) -> int:
    count = number(text)
    if count < 2:
        raise Problem("it takes at least 2 tokens to measure a speed")
    return count


def run_or_test(text: str) -> int | TestName:
    if text.isdecimal():
        return number(text)
    # A model's name may hold a slash too.
    before, slash, name = text.partition("/")
    has_run = slash and before.isdecimal()
    found = TestName(name, number(before)) if has_run else TestName(text, None)
    if not found.name:
        raise Problem(f"{text!r} names no run and no test")
    return found


def find(store: Results, wanted: TestName) -> Entry:
    """A whole name counts before a name with a preset."""
    return _find([store.read(wanted.run)] if wanted.run else store.read_all()[::-1], wanted)


def in_series(store: Results, wanted: TestName) -> tuple[Entry, list[Entry]]:
    """That test, and all those that its series can be made of. The runs of matchups are in none."""
    runs = [run for run in store.read_all() if not run.turn]
    if wanted.run is None:
        chosen = _find(runs[::-1], wanted)
    else:
        chosen = find(store, wanted)
        if turn := chosen.run.turn:
            raise Problem(
                f"run {wanted.run} is part of matchup {turn.matchup}, so it is in no series. "
                f"`modelknots matchup show {turn.matchup}` shows what it was held against"
            )
    return chosen, [Entry(run, test) for run in runs for test in run.tests]


def _find(runs: Sequence[StoredRun], wanted: TestName) -> Entry:
    for run in runs:
        for test in sorted(run.tests, key=lambda test: test.choice.model != wanted.name):
            if wanted.name in test.choice.names:
                return Entry(run, test)
    if wanted.run is None:
        raise Problem(f"no run has a test {wanted.name}")
    there = ", ".join(test.choice.names[0] for test in runs[0].tests)
    raise Problem(f"run {wanted.run} has no test {wanted.name}. It has: {there or 'none'}")


def compare(store: Results, first: int | TestName, second: int | TestName) -> str:
    match first, second:
        case int(one), int(other):
            return _compare_runs(store, one, other)
        case TestName() as one, TestName() as other:
            return _compare_tests(store, one, other)
    raise Problem("name two runs or two tests, not one of each")


def _compare_runs(store: Results, first: int, second: int) -> str:
    if first == second:
        raise Problem(f"both are the same run {first}")
    return report_comparison.compare_runs(store.read(first), store.read(second))


def _compare_tests(store: Results, first: TestName, second: TestName) -> str:
    one, other = find(store, first), find(store, second)
    if one == other:
        raise Problem(f"both are the same test {one.test.choice.names[0]} of run {one.run.id}")
    if not is_same_request(one.run, other.run):
        raise Problem(
            f"these tests cannot be compared: run {one.run.id} and run {other.run.id} had "
            "another prompt or output length"
        )
    return report_comparison.compare_tests(one, other)
