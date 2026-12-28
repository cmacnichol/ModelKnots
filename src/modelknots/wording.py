"""How the parts of a result are put into words, wherever they are shown."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import datetime

from modelknots import comparing
from modelknots.berth import LOADED, HostCheck, OtherModel
from modelknots.choosing import Choice
from modelknots.comparing import MEASURES, Measure
from modelknots.config import Config, ProviderConfig
from modelknots.judging import Sample, State
from modelknots.modelharbor import Brought, CopiedModel, Copyable, Loan, gb
from modelknots.providers.base import Active, Snapshot
from modelknots.results import Load, SsdSpeed, StoredMatchup, StoredRun, StoredTest

NOTHING = "-"
"""For a part the test did not get to."""
NOT_MEASURED = "not measured"
"""For a part that was there, but that the provider gave no way to measure."""
NOT_KNOWN = "not known"
"""For a copy that nobody can tell the time of."""
MARKS = {
    "*": "with a load from memory",
    "+": "with the copy. A part of the load right after it may have come from memory",
    "?": "incomplete, because nobody can tell how long the copy took",
    "^": "without the copy, which was for an earlier test of the run",
}
"""Behind an end-to-end time that is not to be held against another one without a thought."""


def headed(head: str, values: Sequence[str], width: int = 10) -> str:
    """The values below each other, behind the head."""
    return "\n".join(
        f"{'' if number else head:{width}}{value}" for number, value in enumerate(values)
    )


def prompt(run: StoredRun | StoredMatchup) -> str:
    return (
        f"Prompt    {run.prompt_name}, {run.output_tokens:,} tokens out, "
        f"sha256 {run.prompt_fingerprint[:12]}"
    )


def note(text: str | None) -> list[str]:
    """What the user wrote about a run, if anything."""
    return [f"Note      {text}"] if text else []


def not_stored(what: str, cut_off: Choice | None) -> str:
    """For a run or a matchup that could store nothing any more. `cut_off` is the test this
    happened in."""
    so = (
        f"Of {cut_off}, nothing but this output may have all that was measured" if cut_off
        else "All that was measured is stored"
    )
    return f"{what} is not stored to its end. {so}"


def ssd(speed: SsdSpeed, provider: str, said: str | None = None) -> list[str]:
    """How fast it reads and who says so. Nothing for a run without a ModelHarbor. `said` is what
    the reader was told right before."""
    if speed.is_measured and speed.bytes_per_s:
        return [
            f"SSD       reads {bytes_speed(speed.bytes_per_s)}, measured by ModelHarbor's agent"
        ]
    if not speed.not_measured_because:
        return []
    is_said = speed.not_measured_because == said
    why = "for the same reason" if is_said else f"because {speed.not_measured_because}"
    if speed.bytes_per_s:
        return [f"SSD       reads {bytes_speed(speed.bytes_per_s)}, as set for {provider}, {why}"]
    return [f"SSD       read speed unknown, {why}"]


def when(run: StoredRun) -> str:
    return moment(run.started)


def moment(at: datetime) -> str:
    return f"{at.astimezone():%Y-%m-%d %H:%M}"


def trouble(test: StoredTest) -> str | None:
    """What went wrong with it, if anything."""
    why = test.skip_reason or test.error
    return f"{test.outcome}: {why}" if why else None


def states(test: StoredTest) -> str:
    counted = Counter(sample.verdict.state for sample in test.measured)
    return ", ".join(f"{counted[state]} {state}" for state in State if counted[state])


def tokens_in(test: StoredTest) -> str:
    """The same text is another number of tokens in each model family, so a speed needs this beside
    it."""
    if test.prompt_tokens is None:
        return NOT_MEASURED if test.usable else NOTHING
    return f"{test.prompt_tokens:,}"


def medians(test: StoredTest) -> list[str]:
    """Of each of the `MEASURES`."""
    none = NOT_MEASURED if test.usable else NOTHING
    found = zip(comparing.medians(test), measures(), strict=True)
    return [none if value is None else show(value) for value, (_, show) in found]


def measures() -> Iterator[tuple[Measure, Callable[[float], str]]]:
    """With what shows them."""
    return zip(MEASURES, (speed, speed, seconds), strict=True)


def memory(limit: int | None) -> str:
    return "not reported" if limit is None else _gib(limit)


def memory_used(used: int | None) -> str:
    """By a model. A result from before this was recorded has none either."""
    return "unknown" if used is None else _gib(used)


def size(count: int | None) -> str:
    """Of files, in bytes."""
    return "size unknown" if count is None else gb(count)


def copy_for_test(loan: Loan) -> list[str]:
    """What the user is asked to agree to when a model is copied for its test."""
    model, tier = loan.model, loan.tier
    if model.fits is None or loan.room is None:
        room = ". Nobody can tell whether it fits"
    else:
        room = f", which has room for {gb(loan.room)}"
    lines = [
        f"{model.alias}, {size(model.bytes)}, from {model.source} to {tier}{room}",
        *(_comes_along(each, tier, "it") for each in model.brings),
    ]
    if loan.is_assigned:
        return [
            *lines,
            f"Its assigned tier in ModelHarbor is {loan.tier_before}. For the time of the test it "
            f"is {tier}",
            f"Afterwards it is {loan.tier_before} again, and ModelHarbor takes the model off "
            f"{tier}",
        ]
    return [
        *lines,
        f"It has no assigned tier in ModelHarbor, so it is moved to {tier} once, for the test",
        f"Afterwards it is moved back to {loan.goes_back_to}, still without an assigned tier",
    ]


def _comes_along(brought: Brought, tier: str, model: str) -> str:
    along = "along" if model == "it" else f"along with {model}"
    then = f"may stay on {tier} afterwards" if brought.stays else f"is taken off {tier} with it"
    return f"{brought.name}, {size(brought.bytes)}, comes {along} and {then}"


def copies_for_tests(loans: Sequence[Loan]) -> list[str]:
    """The same for all models that a run has copied, one for each copy."""
    models = {loan.model.alias: loan for loan in loans}
    if len(loans) == 1:
        return copy_for_test(loans[0])
    tier, room = loans[0].tier, loans[0].room
    has_room = "Nobody can tell whether they fit" if room is None else f"It has room for {gb(room)}"
    rows = [
        (
            alias,
            size(loan.model.bytes),
            f"from {loan.model.source}",
            f"assigned to {loan.tier_before}" if loan.is_assigned
            else f"no assigned tier, back to {loan.goes_back_to}",
            "nobody can tell whether it fits"
            if room is not None and loan.model.fits is None
            else "",
        )
        for alias, loan in models.items()
    ]
    twice = [
        f"{alias} is copied {_times(count)}, because the copy of another model comes in between. "
        "Name its tests one after the other to have it copied once"
        for alias, count in Counter(loan.model.alias for loan in loans).items()
        if count > 1
    ]
    along = [
        _comes_along(each, tier, alias)
        for alias, loan in models.items()
        for each in loan.model.brings
    ]
    return [
        f"{len(models)} models to {tier}, one at a time. {has_room}",
        *(f"  {line}" for line in table(rows)),
        *along,
        *_what_is_asked(tier, {loan.is_assigned for loan in loans}),
        *twice,
    ]


def _what_is_asked(tier: str, are_assigned: set[bool]) -> list[str]:
    """`are_assigned` is whether the models have an assigned tier. Some may have one."""
    before = "before the next one is copied"
    if are_assigned == {True}:
        return [
            f"For the time of its tests, each is assigned to {tier} in ModelHarbor. Afterwards it "
            f"gets its own tier back, and ModelHarbor takes it off {tier} {before}"
        ]
    if are_assigned == {False}:
        return [
            f"For its tests, each is moved to {tier} once. Afterwards it is moved back, still "
            f"without an assigned tier, {before}"
        ]
    return [
        f"For the time of its tests, one with an assigned tier is assigned to {tier} in "
        f"ModelHarbor. Afterwards it gets its own tier back, and ModelHarbor takes it off {tier}",
        f"One without an assigned tier is moved to {tier} once, for its tests. Afterwards it is "
        "moved back, still without an assigned tier",
        f"Each is gone from {tier} {before}",
    ]


def _times(count: int) -> str:
    return "twice" if count == 2 else f"{count} times"


def table(rows: Sequence[Sequence[str]]) -> list[str]:
    """In columns. The second one holds numbers."""
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return [
        "  ".join(
            f"{text:{'>' if at == 1 else ''}{width}}"
            for at, (text, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in rows
    ]


def keys(provider: ProviderConfig) -> str:
    """Where its keys are, by the names of the variables. Never a key."""
    berth = provider.berth and provider.berth.key_env
    named = [
        f"{what} in {variable}" for what, variable in (
            ("key", provider.key_env), ("admin key", provider.admin_key_env),
            ("key of its Berth", berth),
        ) if variable
    ]
    return ", ".join(named) or "no key"


def loaded(snapshot: Snapshot) -> str:
    return ", ".join(
        f"{model.id} (still loading)" if model.loading else model.id
        for model in snapshot.models
        if model.loaded or model.loading
    ) or "nothing"


def active(snapshot: Snapshot) -> str:
    return ", ".join(f"{each.model} ({_use(each)})" for each in snapshot.active) or "no requests"


def _use(active: Active) -> str:
    if active.preparing:
        return "preparing a request"
    if active.running is None:
        return "nobody can tell whether it is in use"
    waiting = "" if active.waiting is None else f", {active.waiting} waiting"
    return f"{active.running} running{waiting}"


def unseen(snapshot: Snapshot) -> str:
    return f"nobody can tell now what {' and '.join(snapshot.unseen)} has in memory"


def unknown_to_skip(provider: ProviderConfig, snapshot: Snapshot) -> str | None:
    """That a model to skip is not there, which may be a slip of the pen."""
    known = {model.id for model in snapshot.models}
    unknown = [name for name in provider.skip if name not in known]
    if not unknown:
        return None
    return f"skip names {', '.join(unknown)}, which {provider.name} does not have"


def left_out(settings: Config) -> str | None:
    """That the config file has providers which do not count, if it does."""
    if not settings.left_out:
        return None
    return (
        f"{settings.where} has other settings for {', '.join(settings.left_out)}, which do not "
        f"count. The providers in {settings.of_providers} do"
    )


def copying(model: Copyable) -> str:
    """What there is to know before ModelHarbor copies it."""
    parts = []
    if model.brings:
        brings = [f"{each.name}, {size(each.bytes)}" for each in model.brings]
        parts.append(f"with {', and '.join(brings)}")
    if model.fits is False:
        parts.append("does not fit")
    return ", ".join(parts)


def copied(model: CopiedModel) -> str:
    if model.source is None:
        source = "an unknown tier"
    else:
        source = f"{model.source} ({model.source_role or 'unknown'} tier)"
    return f"{model.alias}, {size(model.bytes)}, from {source}"


def _gib(size: int) -> str:
    return f"{size / 1024**3:,.1f} GiB"


def end_to_end(test: StoredTest, first: Sample | None) -> str:
    """`first` is its first answer, or None when that says nothing."""
    if first is None:
        return NOTHING
    return NOT_MEASURED if test.end_to_end_s is None else seconds(test.end_to_end_s)


def marks(test: StoredTest, first: Sample | None) -> str:
    """Those of the `MARKS` that belong behind this time."""
    if first is None or test.end_to_end_s is None:
        return ""
    found = "*" if is_from_memory(test.load) else ""
    if test.copy:
        found += "?" if test.is_incomplete else "+"
    elif test.copied_for:
        found += "^"
    return found


def explained(used: Iterable[str]) -> list[str]:
    """What these marks mean."""
    behind = "".join(used)
    return [f"{mark} {meaning}" for mark, meaning in MARKS.items() if mark in behind]


def is_from_memory(load: Load | None) -> bool:
    return bool(load and load.is_from_memory)


def host_check(check: HostCheck) -> list[str]:
    """What else is on the host, one thing in each."""
    if check.problem:
        return [f"not checked, because {check.problem}"]
    unseen = [f"what {engine} has loaded is unknown to Berth" for engine in check.unseen]
    found = [_other_model(model) for model in check.models] + unseen or ["nothing else loaded"]
    if check.reserved_for:
        found.append(f"host reserved in Berth for {check.reserved_for}")
    return found


def _other_model(model: OtherModel) -> str:
    parts = [str(model)]
    if model.reserved_bytes is not None:
        kept = "reserved" if model.is_in_memory else "needed"
        parts.append(f"{model.reserved_bytes / 1e9:,.1f} GB {kept}")
    if model.measured_bytes is not None:
        parts.append(f"{model.measured_bytes / 1e9:,.1f} GB measured")
    if not model.is_from_berth:
        parts.append("not loaded by Berth")
    if model.phase and model.phase != LOADED:
        parts.append(model.phase)
    if model.requests is None:
        parts.append("requests unknown")
    elif model.requests:
        parts.append(f"{model.requests} request{'s' * (model.requests > 1)}")
    return ", ".join(parts)


def count(value: int | None) -> str:
    return "an unknown number" if value is None else f"{value:,}"


def seconds(value: float | None) -> str:
    return NOTHING if value is None else f"{value:,.2f} s"


def copy_seconds(value: float | None) -> str:
    """Of a copy, or of waiting for one."""
    return NOT_KNOWN if value is None else seconds(value)


def bytes_speed(bytes_per_s: float) -> str:
    return f"{bytes_per_s / 1e9:,.2f} GB/s"


def speed(value: float) -> str:
    return f"{value:,.1f}"
