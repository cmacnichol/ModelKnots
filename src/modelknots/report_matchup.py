"""A stored matchup as text."""

from collections import Counter
from collections.abc import Sequence
from statistics import median

from modelknots import comparing, wording
from modelknots.comparing import Entry
from modelknots.configuration import in_words
from modelknots.judging import State
from modelknots.matchup import about_the_hosts, are_apart, may_be_cached, order
from modelknots.providers.base import engine_name
from modelknots.report_comparison import load
from modelknots.results import TESTED, StoredMatchup, StoredRun, StoredTest


def show(matchup: StoredMatchup) -> str:
    lines = [
        f"Matchup   {matchup.id}, {wording.moment(matchup.started)}{_state(matchup)}",
        wording.prompt(matchup),
        wording.headed("Sides", [
            f"{number}  {side}" for number, side in enumerate(matchup.sides, 1)
        ]),
    ]
    warnings = _held_memory(matchup) + about_the_hosts([side.host for side in matchup.sides])
    if warnings:
        lines.append(wording.headed("Warning", warnings))
    for number, _ in enumerate(matchup.sides, 1):
        lines += ["", *_side(matchup, number)]
    marks = [
        wording.marks(entry.test, entry.first_answer)
        for entry in map(_entry, matchup.runs)
        if entry and not entry.test.error
    ]
    return "\n".join([
        *lines,
        "",
        f"Rounds    {matchup.rounds}. Each begins with the next side",
        *_rounds(matchup),
        *(f"  {line}" for line in wording.explained(marks)),
    ])


def _state(matchup: StoredMatchup) -> str:
    if matchup.is_going_on:
        return ", going on"
    if not matchup.ended:
        return ", broke off"
    is_whole = len(matchup.runs) == len(matchup.sides) * matchup.rounds
    return "" if is_whole else ", interrupted"


def _runs_of(matchup: StoredMatchup, side: int) -> list[StoredRun]:
    return [run for run in matchup.runs if run.turn and run.turn.side == side]


def _entry(run: StoredRun) -> Entry | None:
    return Entry(run, run.tests[0]) if run.tests else None


def _held_memory(matchup: StoredMatchup) -> list[str]:
    """An answer without a load is that of a provider that has its model from its start on."""
    names = dict.fromkeys(
        run.provider
        for run in matchup.runs
        if run.turn and _shares_its_host(matchup, run.turn.side)
        for test in run.tests
        if (first := test.first_answer) and not test.load and not first.answer.holds_load
    )
    return [
        f"{name} could not unload its model, so that held memory while the other sides were tested"
        for name in names
    ]


def _shares_its_host(matchup: StoredMatchup, number: int) -> bool:
    """Whether another side can be on it, as far as anyone has said."""
    side = matchup.sides[number - 1]
    return any(
        other.provider != side.provider and not are_apart(other.host, side.host)
        for other in matchup.sides
    )


def _side(matchup: StoredMatchup, number: int) -> list[str]:
    runs = _runs_of(matchup, number)
    tests = [test for run in runs for test in run.tests]
    lines = [f"Side {number:<5}{matchup.sides[number - 1]}"]
    if runs:
        engines = dict.fromkeys(engine_name(run.engine, run.engine_version) for run in runs)
        lines.append(f"Engine    {', '.join(engines)}")
    if host := _host(matchup.sides[number - 1].host, tests):
        lines.append(wording.headed("Host", host))
    if builds := dict.fromkeys(map(_build, tests)):
        lines.append(wording.headed("Build", list(builds)))
    tested = [test for test in tests if test.outcome == TESTED]
    outcomes = Counter(test.outcome for test in tests)
    lines.append(
        f"Tested    in {outcomes[TESTED]} of {matchup.rounds} rounds"
        + "".join(f", {count} {what}" for what, count in outcomes.items() if what != TESTED)
    )
    return [*lines, *_speeds(tested)] if tested else lines


def _host(name: str | None, tests: Sequence[StoredTest]) -> list[str]:
    """What the user calls it and what its engine reports about it, as far as either is known."""
    reported = dict.fromkeys(
        ", ".join(f"{what} {in_words(value)}" for what, value in part.active.items())
        for test in tests
        if test.configuration and not (part := test.configuration.host).problem
    )
    return [*([name] if name else []), *filter(None, reported)]


def _build(test: StoredTest) -> str:
    artifact = test.artifact
    if not artifact:
        return "not recorded"
    revision = f"revision {artifact.revision}" if artifact.revision else "unknown revision"
    return ", ".join((
        artifact.model or "unknown repository or quantization",
        revision,
        f"{artifact.format or 'unknown'} format",
    ))


def _speeds(tests: Sequence[StoredTest]) -> list[str]:
    """Over all rounds."""
    samples = comparing.pooled(tests)
    states = Counter(sample.verdict.state for test in tests for sample in test.measured)
    counted = ", ".join(f"{states[state]} {state}" for state in State if states[state])
    tokens = dict.fromkeys(wording.tokens_in(test) for test in tests if test.usable)
    lines = [
        f"Samples   {counted}",
        f"Tokens    {', '.join(tokens) or wording.NOTHING} in",
        f"{'':22} {f'Median of {len(samples)}':>14} {'Lowest to highest':>24}",
    ]
    for measure, shown in wording.measures():
        found = comparing.values_of(samples, measure)
        none = wording.NOT_MEASURED if samples else wording.NOTHING
        cells = (
            (shown(median(found)), f"{shown(min(found))} to {shown(max(found))}")
            if found else (none, none)
        )
        lines.append(f"{measure.name:22} {cells[0]:>14} {cells[1]:>24}")
    return lines


def _rounds(matchup: StoredMatchup) -> list[str]:
    there = {(run.turn.round, run.turn.side): run for run in matchup.runs if run.turn}
    lines = [_row("Round", "Side", "Run", "Load", "End to end")]
    for number, side in order(len(matchup.sides), matchup.rounds):
        run = there.get((number, side))
        lines.append(_row(str(number), str(side), *_of_run(matchup, run)))
    return lines


def _of_run(matchup: StoredMatchup, run: StoredRun | None) -> list[str]:
    if not run:
        if matchup.is_going_on:
            return ["-", "still to come"]
        why = "was interrupted" if matchup.ended else "broke off"
        return ["-", f"not tested, because the matchup {why}"]
    entry = _entry(run)
    if not entry:
        return [str(run.id), "nothing stored"]
    test = entry.test
    if trouble := wording.trouble(test):
        return [str(run.id), trouble]
    total = wording.end_to_end(test, entry.first_answer) + wording.marks(test, entry.first_answer)
    cached = may_be_cached(matchup, run) if entry.load else None
    note = f"the load can come from the file cache: {cached}" if cached else ""
    return [str(run.id), load(entry), total, note]


def _row(*cells: str) -> str:
    # What went wrong takes the place of the times.
    times = ("",) if len(cells) == 4 else (">14", ">12", "")
    widths = ("<5", "<4", ">5", *times)
    found = (f"{cell:{width}}" for cell, width in zip(cells, widths, strict=False))
    return f"  {'  '.join(found)}".rstrip()
