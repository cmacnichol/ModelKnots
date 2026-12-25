"""A series as charts, one for each figure, because no two of them have the same scale. They have
the same tests at the same places, with equal steps between them."""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from string import ascii_lowercase

from modelknots import comparing, wording
from modelknots.comparing import Entry, Step
from modelknots.results import FAILED, SKIPPED

WIDTH, HEIGHT = 520, 210
LEFT, RIGHT, TOP, BOTTOM = 58, 18, 26, 28
"""The room for what is written around it."""
TICKS = 4
NAMED = 8
"""How many runs can be named below a chart without touching each other."""


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    low: float
    high: float
    """Where the lowest and the highest sample are."""
    run: int
    text: str
    """Its value, as everywhere else."""
    about: str
    is_from_memory: bool


@dataclass(frozen=True)
class Tick:
    y: float
    text: str


@dataclass(frozen=True)
class Change:
    x: float
    letter: str
    run: int
    lines: list[str]


@dataclass(frozen=True)
class Chart:
    name: str
    better: str
    points: list[Point]
    missing: list[tuple[float, str]]
    """Where there is no value because the test failed, and why."""
    ticks: list[Tick]
    runs: list[tuple[float, int]]

    @property
    def line(self) -> str:
        return " ".join(f"{point.x:.1f},{point.y:.1f}" for point in self.points)

    @property
    def latest(self) -> str:
        return self.points[-1].text


@dataclass(frozen=True)
class _Value:
    middle: float
    low: float
    high: float
    is_from_memory: bool = False


def changes(steps: Sequence[Step]) -> list[Change]:
    """What was different from the test before, for the places between two tests."""
    found: list[Change] = []
    for step, x in zip(steps, _places(steps), strict=True):
        lines = [
            *map(str, step.changes),
            *(f"no longer: {note}" for note in step.ended_notes),
            *(f"note: {note}" for note in step.notes),
        ]
        if lines and step is not steps[0]:
            number = len(found)
            letter = ascii_lowercase[number % 26] * (number // 26 + 1)
            found.append(Change(x - _step(steps) / 2, letter, step.entry.run.id, lines))
    return found


def charts(steps: Sequence[Step]) -> list[Chart]:
    """Without those that no test has a value for."""
    of_measures = [
        (measure.name, "more" if measure.more_is_faster else "less", show, _of(measure))
        for measure, show in wording.measures()
    ]
    found = [
        _chart(steps, name, f"{better} is faster", show, value)
        for name, better, show, value in (
            ("End to end", "less", wording.seconds, _end_to_end),
            *of_measures,
            ("Load", "less", wording.seconds, _load),
        )
    ]
    return [chart for chart in found if chart.points]


def _of(measure: comparing.Measure) -> Callable[[Entry], _Value | None]:
    def value(entry: Entry) -> _Value | None:
        found = comparing.values(entry.test, measure)
        middle = dict(zip(comparing.MEASURES, comparing.medians(entry.test), strict=True))[measure]
        return None if middle is None else _Value(middle, min(found), max(found))

    return value


def _load(entry: Entry) -> _Value | None:
    if not entry.first_answer or not entry.load:
        return None
    seconds = entry.load.seconds
    return _Value(seconds, seconds, seconds, wording.is_from_memory(entry.load))


def _end_to_end(entry: Entry) -> _Value | None:
    seconds = entry.test.end_to_end_s
    if not entry.first_answer or seconds is None:
        return None
    return _Value(seconds, seconds, seconds, wording.is_from_memory(entry.load))


def _chart(
    steps: Sequence[Step],
    name: str,
    better: str,
    show: Callable[[float], str],
    value: Callable[[Entry], _Value | None],
) -> Chart:
    entries = [(step.entry, x) for step, x in zip(steps, _places(steps), strict=True)]
    values = [
        (entry, x, found)
        for entry, x in entries
        if entry.test.outcome not in (FAILED, SKIPPED) and (found := value(entry))
    ]
    low, high, step = _scale([one for *_, found in values for one in (found.low, found.high)])

    def place(value: float) -> float:
        return TOP + (HEIGHT - TOP - BOTTOM) * (high - value) / (high - low)

    points = []
    for entry, x, found in values:
        about = [f"Run {entry.run.id}, {wording.when(entry.run)}", f"{name}: {show(found.middle)}"]
        if found.low != found.high:
            about.append(f"samples from {show(found.low)} to {show(found.high)}")
        if found.is_from_memory:
            about.append("with a load from memory")
        points.append(Point(
            x, place(found.middle), place(found.low), place(found.high), entry.run.id,
            show(found.middle), "\n".join(about), found.is_from_memory,
        ))
    every = math.ceil(len(entries) / NAMED)
    return Chart(
        name,
        better,
        points,
        [
            (x, f"Run {entry.run.id}, {wording.trouble(entry.test)}")
            for entry, x in entries
            if entry.test.outcome == FAILED
        ],
        [Tick(place(at), text) for at, text in _ticks(low, high, step)],
        # Counted from the last one, which matters most.
        [(x, entry.run.id) for entry, x in entries[::-1][::every]][::-1],
    )


def _places(steps: Sequence[Step]) -> list[float]:
    if len(steps) == 1:
        return [(LEFT + WIDTH - RIGHT) / 2]
    return [LEFT + _step(steps) * (number + 0.5) for number in range(len(steps))]


def _step(steps: Sequence[Step]) -> float:
    return (WIDTH - LEFT - RIGHT) / len(steps)


def _scale(values: Iterable[float]) -> tuple[float, float, float]:
    """From where to where, and how far the lines are apart. It begins at 0 unless all are far from
    it, where a small change could not be seen."""
    found = sorted(values) or [0.0, 1.0]
    low, high = found[0], found[-1]
    if low < high / 2:
        low = 0
    room = (high - low) * 0.15 or abs(high) * 0.1 or 1
    low, high = max(0, low - room) if low else 0, high + room
    rough = (high - low) / TICKS
    size: float = 10 ** math.floor(math.log10(rough))
    step = next(size * times for times in (1, 2, 2.5, 5, 10) if size * times >= rough)
    return math.floor(low / step) * step, math.ceil(high / step) * step, step


def _ticks(low: float, high: float, step: float) -> list[tuple[float, str]]:
    decimals = next(
        (digits for digits in range(6) if math.isclose(step, round(step, digits))), 6
    )
    count = round((high - low) / step)
    return [
        (at, f"{at:,.{decimals}f}") for at in (low + step * number for number in range(count + 1))
    ]
