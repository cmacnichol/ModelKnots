"""What sets two tests apart, and a series, as text."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Self

from modelknots import comparing, wording
from modelknots.comparing import MEASURES, Entry, Measure
from modelknots.judging import State
from modelknots.measure import SAMPLES
from modelknots.providers.base import engine_name
from modelknots.results import StoredRun


def compare_runs(first: StoredRun, second: StoredRun) -> str:
    found = comparing.pair(first, second)
    lines = [
        wording.headed("First", _run(first)),
        wording.headed("Second", _run(second)),
        wording.prompt(first)
        if comparing.is_same_request(first, second)
        else "Prompt    another prompt or output length, so no tests can be compared",
    ]
    several = len(found.pairs) > 1
    apart = [_Contrast.between(*pair) for pair in found.pairs]
    shared = _Contrast.shared(apart) if several else _Contrast([], [], [])
    lines += shared.lines()
    for (one, other), own in zip(found.pairs, apart, strict=True):
        lines += ["", f"Model     {one.test.choice}"]
        lines += own.without(shared).lines(nothing=f"nothing{' else' * bool(shared.differences)}")
        lines += _compared(one, other)
    for where, entries in (("first", found.only_first), ("second", found.only_second)):
        if entries:
            names = [_named(entry) for entry in entries]
            lines += ["", wording.headed(f"Only in the {where}", names, 20)]
    if several:
        lines += ["", *_summary_of(found.pairs)]
    return "\n".join(lines)


def compare_tests(first: Entry, second: Entry) -> str:
    return "\n".join([
        *(
            wording.headed(head, _run(entry.run, f"{entry.test.choice}, "))
            for head, entry in (("First", first), ("Second", second))
        ),
        wording.prompt(first.run),
        *_Contrast.between(first, second).lines(nothing="nothing"),
        *_compared(first, second),
    ])


def _run(run: StoredRun, of: str = "") -> list[str]:
    return [
        f"{of}run {run.id}, {wording.when(run)}{'' if run.ended else ', not ended'}, "
        f"{engine_name(run.engine, run.engine_version)} through {run.provider}",
        *([f"Note: {run.note}"] if run.note else []),
    ]


def _named(entry: Entry) -> str:
    return f"{entry.test.choice}{f' ({entry.model})' if entry.model else ''}"


IN_BOTH, IN_FIRST, IN_SECOND = "in both", "in the first", "in the second"


@dataclass(frozen=True)
class _Contrast:
    """What sets two tests apart, and what may do so without anyone being able to tell."""

    differences: list[comparing.Difference]
    unknown: list[tuple[str, str]]
    """Where it is unknown, and what."""
    notes: list[tuple[str, str]]
    """Where one is that the other does not have, and what it says."""

    @classmethod
    def between(cls, first: Entry, second: Entry) -> Self:
        one, other = comparing.conditions(first), comparing.conditions(second)
        with_host = comparing.has_host_check((first, second))
        in_first, in_second = (
            comparing.unknown(entry, with_host=with_host) for entry in (first, second)
        )
        unknown = [
            *((IN_BOTH, name) for name in in_first if name in in_second),
            *((IN_FIRST, name) for name in in_first if name not in in_second),
            *((IN_SECOND, name) for name in in_second if name not in in_first),
        ]
        # A test that was skipped was carried out with nothing.
        was_skipped = first.test.skip_reason or second.test.skip_reason
        notes = [
            *((IN_FIRST, note) for note in first.notes if note not in second.notes),
            *((IN_SECOND, note) for note in second.notes if note not in first.notes),
        ]
        apart = [*comparing.differences(one, other), *comparing.other_ssd(first, second)]
        return cls(apart, [] if was_skipped else unknown, notes)

    @classmethod
    def shared(cls, several: Sequence[Self]) -> Self:
        return cls(
            comparing.in_all([one.differences for one in several]),
            comparing.in_all([one.unknown for one in several]),
            comparing.in_all([one.notes for one in several]),
        )

    def without(self, shared: Self) -> Self:
        return type(self)(
            [one for one in self.differences if one not in shared.differences],
            [one for one in self.unknown if one not in shared.unknown],
            [one for one in self.notes if one not in shared.notes],
        )

    def lines(self, nothing: str = "") -> list[str]:
        """`nothing` is what to say when nothing differs, if anything."""
        found = [str(one) for one in self.differences]
        if not found and nothing:
            found = [f"{nothing} that is known"]
        places = dict.fromkeys(place for place, _ in self.unknown)
        unknown = [
            f"{place}: {', '.join(name for there, name in self.unknown if there == place)}"
            for place in places
        ]
        notes = [f"{place}: {note}" for place, note in self.notes]
        heads = (("Differs", found), ("Unknown", unknown), ("Notes", notes))
        return [wording.headed(head, values) for head, values in heads if values]


def _compared(first: Entry, second: Entry) -> list[str]:
    if why := _why_not(first, second):
        return [f"Not compared because {why}"]

    def row(name: str, cells: Iterable[str], verdict: str = "") -> str:
        return f"{name:20}{''.join(f'{cell:>24}' for cell in cells)}  {verdict}".rstrip()

    def each(show: Callable[[Entry], str]) -> list[str]:
        return [show(first), show(second)]

    lines = ["", row("", ("First", "Second"))]
    lines.append(row("Prompt tokens", each(lambda entry: wording.tokens_in(entry.test))))
    medians = zip(wording.medians(first.test), wording.medians(second.test), strict=True)
    for (measure, show), both in zip(wording.measures(), medians, strict=True):
        values = [comparing.values(entry.test, measure) for entry in (first, second)]
        ranges = [f"{show(min(one))} to {show(max(one))}" if one else "" for one in values]
        lines += [row(measure.name, both, _judged(measure, first, second)), row("", ranges)]
    copies = [entry.test.copy for entry in (first, second)]
    if any(copies) or first.test.copied_for or second.test.copied_for:
        is_known = any(copy and copy.seconds is not None for copy in copies)
        lines.append(row("Copy", each(_copy), "reported by ModelHarbor" * is_known))
        if any(sources := each(_sources_of_copy)):
            lines.append(row("", sources))
    after_copy = _where("right after the copy", _is_after_copy(first), _is_after_copy(second))
    return [
        *lines,
        row("Load", each(load), after_copy),
        row("End to end", each(_total), _held_by_total(first, second)),
        row("Memory used", each(lambda entry: wording.memory_used(entry.test.memory_used_bytes))),
        row("Memory limit", each(lambda entry: wording.memory(entry.test.memory_limit_bytes))),
        row("Samples", each(lambda entry: wording.states(entry.test))),
        row("First answer", each(_state_of_first)),
    ]


def _why_not(first: Entry, second: Entry) -> str | None:
    for place, entry in (("the first", first), ("the second", second)):
        if entry.test.skip_reason:
            return f"{place} was skipped: {entry.test.skip_reason}"
        if entry.test.is_going_on:
            return f"{place} has not ended yet"
        if entry.test.error:
            return f"{place} failed: {entry.test.error}"
        if not entry.test.usable:
            return (
                f"every sample of {place} is invalid. `modelknots show {entry.run.id}` says why"
            )
    return None


def _judged(measure: Measure, first: Entry, second: Entry, *, short: bool = False) -> str:
    """`short` is without the doubts about it."""
    before, after = (comparing.values(entry.test, measure) for entry in (first, second))
    if not before or not after:
        return wording.NOT_MEASURED if short else ""
    faster = comparing.is_faster(measure, before, after)
    doubts = []
    if faster is None:
        found = "no clear difference"
        doubts += [
            f"too few samples in the {place}"
            for place, values in (("first", before), ("second", after))
            if len(values) < SAMPLES
        ]
    else:
        share = f"{abs(median(after) / median(before) - 1):.1%}"
        share = "less than 0.1%" if share == "0.0%" else share
        found = f"{share} {'faster' if faster else 'slower'}"
    if first.test.is_unverified or second.test.is_unverified:
        doubts.append("unverified")
    return found if short else ", ".join([found, *doubts])


def _summary_of(pairs: Sequence[tuple[Entry, Entry]]) -> list[str]:
    width = max(len(str(one.test.choice)) for one, _ in pairs)
    rows = []
    for one, other in pairs:
        if why := _why_not(one, other):
            shown = f"not compared because {why}"
        else:
            verdicts = (_judged(measure, one, other, short=True) for measure in MEASURES)
            doubtful = one.test.is_unverified or other.test.is_unverified
            state = State.UNVERIFIED if doubtful else State.VALID
            few = min(len(one.test.usable), len(other.test.usable)) < SAMPLES
            shown = "".join(f"{verdict:22}" for verdict in verdicts)
            shown += f"{'too few ' * few}{state}"
        rows.append(f"  {str(one.test.choice):{width}}  {shown}")
    left_out = sum(bool(_why_not(*pair)) for pair in pairs)
    counted = [f"{len(pairs) - left_out} compared", f"{left_out} not compared" if left_out else ""]
    heads = "".join(f"{measure.name:22}" for measure in MEASURES)
    return [
        f"Summary   {', '.join(filter(None, counted))}",
        f"  {'':{width}}  {heads}Samples",
        *rows,
    ]


def follow(chosen: Entry, entries: Sequence[Entry]) -> str:
    """The series that this test is part of."""
    found = comparing.series(chosen, entries)
    steps = comparing.follow(found.tests)
    name = f"goes by its name in {chosen.run.engine}, {chosen.test.choice.model}"
    lines = [
        wording.headed("Series", [f"{chosen.test.choice}, through {chosen.run.provider}"]),
        wording.prompt(chosen.run),
        wording.headed("Model", [found.model or name]),
    ]
    unknown: dict[str, list[Entry]] = {}
    for step in steps:
        for what in step.unknown:
            unknown.setdefault(what, []).append(step.entry)
    if unknown:
        places = [f"{what} {_in(where)}" for what, where in unknown.items()]
        lines.append(wording.headed("Unknown", places))
    left_out = [
        f"{len(tests)} test{'s' * (len(tests) > 1)} {which}, {_in(tests)}"
        for tests, which in (
            (found.elsewhere, "of this model and preset with another provider, prompt, output "
             "length or name"),
            (found.of_other_models, "of another model under this name"),
        )
        if tests
    ]
    if left_out:
        lines.append(wording.headed("Left out", left_out))
    lines += [
        "",
        _row_of_series("", "", "Prompt", "Prompt", "Generation", "Time to"),
        _row_of_series("Run", "Started", "tokens", "tokens/s", "tokens/s", "first token", "Load",
                       "End to end", "Samples"),
    ]
    for step in steps:
        if note := step.entry.run.note:
            lines.append(f"       Run note: {note}")
        lines += [f"       Change: {change}" for change in step.changes]
        lines += [f"       No longer: {note}" for note in step.ended_notes]
        lines += [f"       Note: {note}" for note in step.notes]
        lines.append(_step(step.entry))
    marks = [_marks(step.entry) for step in steps]
    lines += [f"       {line}" for line in wording.explained(marks)]
    return "\n".join(lines)


def _in(entries: Sequence[Entry]) -> str:
    runs = list(dict.fromkeys(str(entry.run.id) for entry in entries))
    return f"in run{'s' * (len(runs) > 1)} {', '.join(runs)}"


def _step(entry: Entry) -> str:
    test, begins = entry.test, (str(entry.run.id), wording.when(entry.run))
    if why := wording.trouble(test):
        return f"{_row_of_series(*begins)}  {why}"
    state = _state_of_first(entry)
    states = wording.states(test) + ("" if state == State.VALID else f", first answer {state}")
    speeds = (wording.tokens_in(test), *wording.medians(test))
    total = f"{_total(entry)}{_marks(entry)}"
    return _row_of_series(*begins, *speeds, load(entry), total, states)


def _row_of_series(*cells: str) -> str:
    widths = (">5", "<16", ">12", ">12", ">12", ">12", ">14", ">12", "")
    return "  ".join(f"{cell:{width}}" for cell, width in zip(cells, widths, strict=False))


def load(entry: Entry) -> str:
    """Without the time of one from memory, which says nothing about the SSD."""
    if entry.first_answer is None:
        return wording.NOTHING
    if entry.load is None:
        return wording.NOT_MEASURED
    if entry.load.is_from_memory:
        return "from memory"
    whose = f" by {entry.run.engine}" if entry.first_answer.answer.holds_load else ""
    return f"{wording.seconds(entry.load.seconds)}{whose}"


def _copy(entry: Entry) -> str:
    if entry.test.copied_for:
        return "for an earlier test"
    if entry.test.copy is None:
        return "none"
    return wording.copy_seconds(entry.test.copy.seconds)


def _sources_of_copy(entry: Entry) -> str:
    """A slower tier makes a copy slower."""
    models = entry.test.copy.models if entry.test.copy else ()
    tiers = dict.fromkeys(model.source for model in models if model.source)
    return f"from {', '.join(tiers)}" if tiers else ""


def _is_after_copy(entry: Entry) -> bool:
    """Whether a part of its load may have come from memory for that reason. One that did as a whole
    has no time."""
    return bool(entry.test.copy and entry.load and not entry.load.is_from_memory)


def _total(entry: Entry) -> str:
    return wording.end_to_end(entry.test, entry.first_answer)


def _marks(entry: Entry) -> str:
    return "" if entry.test.error else wording.marks(entry.test, entry.first_answer)


def _held_by_total(first: Entry, second: Entry) -> str:
    """What the marks say about each end-to-end time, in words."""
    found = [
        _where(what, mark in _marks(first), mark in _marks(second))
        for mark, what in (
            ("+", "with a copy"),
            ("?", "incomplete"),
            ("^", "without its copy"),
            ("*", "with a load from memory"),
        )
    ]
    return ", ".join(filter(None, found))


def _where(what: str, in_first: bool, in_second: bool) -> str:
    where = {
        (True, True): IN_BOTH, (True, False): IN_FIRST, (False, True): IN_SECOND
    }.get((in_first, in_second))
    return f"{what} {where}" if where else ""


def _state_of_first(entry: Entry) -> str:
    first = entry.test.first_answer
    return first.verdict.state if first else wording.NOTHING
