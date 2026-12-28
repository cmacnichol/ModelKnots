"""What sets two tests apart, and which tests belong together."""

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, replace
from statistics import median

from modelknots.configuration import Part, in_words, unlike
from modelknots.judging import Sample, State, for_median
from modelknots.measure import SAMPLES
from modelknots.modelharbor import Artifact
from modelknots.providers import SETTINGS_BY_NAME
from modelknots.providers.base import Answer
from modelknots.results import Load, StoredRun, StoredTest


@dataclass(frozen=True)
class Entry:
    """A test with the run it belongs to."""

    run: StoredRun
    test: StoredTest

    @property
    def name(self) -> str:
        """What the command line takes for it."""
        return f"{self.run.id}/{self.test.choice.names[0]}"

    @property
    def model(self) -> str | None:
        """None when it can only be recognised by its name in the engine."""
        return self.test.artifact.model if self.test.artifact else None

    @property
    def first_answer(self) -> Sample | None:
        """None when it is invalid, so that its times say nothing."""
        first = self.test.first_answer
        return first if first and first.verdict.state != State.INVALID else None

    @property
    def load(self) -> Load | None:
        """The one before that answer or within it, if it was measured. A test that failed is not
        compared, so its load is not either."""
        return self.test.load if self.first_answer and not self.test.error else None

    @property
    def notes(self) -> tuple[str, ...]:
        return self.test.configuration.notes if self.test.configuration else ()


# Which tests belong together


def is_same_request(first: StoredRun, second: StoredRun) -> bool:
    return (first.prompt_fingerprint, first.output_tokens) == (
        second.prompt_fingerprint,
        second.output_tokens,
    )


def _is_same_model(first: Entry, second: Entry) -> bool:
    """Results from before ModelHarbor was configured know only the name in the engine, and have to
    stay comparable. So that decides unless the source of both is known."""
    if first.model and second.model:
        return first.model == second.model
    return _has_same_name(first, second)


def _has_same_name(first: Entry, second: Entry) -> bool:
    return first.test.choice.model == second.test.choice.model


def _has_same_preset(first: Entry, second: Entry) -> bool:
    if {first.run.provider_type, second.run.provider_type} <= SETTINGS_BY_NAME:
        return _has_same_name(first, second)
    return first.test.choice.preset == second.test.choice.preset


@dataclass(frozen=True)
class Pairs:
    pairs: list[tuple[Entry, Entry]]
    only_first: list[Entry]
    only_second: list[Entry]


def pair(first: StoredRun, second: StoredRun) -> Pairs:
    """In the order of the first run."""
    left = [Entry(first, test) for test in first.tests]
    right = [Entry(second, test) for test in second.tests]
    if not is_same_request(first, second):
        return Pairs([], left, right)

    partners: dict[int, Entry] = {}
    # A run can hold one model under two names, so an equal name goes first.
    for same in (_has_same_name, _is_same_model):
        for number, one in enumerate(left):
            if number in partners:
                continue
            for other in right:
                if same(one, other) and _is_same_model(one, other) and _has_same_preset(one, other):
                    partners[number] = other
                    right.remove(other)
                    break
    return Pairs(
        [(left[number], partners[number]) for number in sorted(partners)],
        [one for number, one in enumerate(left) if number not in partners],
        right,
    )


@dataclass(frozen=True)
class Series:
    model: str | None
    """None when its source was never known, so that it goes by its name in the engine."""
    tests: list[Entry]
    elsewhere: list[Entry]
    """Of the same model and preset, but not in this series."""
    of_other_models: list[Entry]
    """Those that had the name of this one."""


def series(chosen: Entry, entries: Sequence[Entry]) -> Series:
    """The one that this test is part of."""
    def is_here(entry: Entry) -> bool:
        return entry.run.provider == chosen.run.provider

    here = [entry for entry in entries if is_here(entry)]
    model = _model_of(chosen, entries)
    names = {chosen.test.choice.model} | {
        entry.test.choice.model for entry in here if model and entry.model == model
    }

    def is_same(entry: Entry) -> bool:
        if entry.model and model:
            return entry.model == model
        return entry.test.choice.model in names

    of_preset = [entry for entry in entries if _has_same_preset(entry, chosen)]
    alike = [entry for entry in of_preset if is_same(entry)]
    # A run can hold the model under two names. They are two choices, and none is a change.
    of_run: dict[int, Entry] = {}
    elsewhere = []
    for entry in alike:
        if not is_here(entry) or not is_same_request(entry.run, chosen.run):
            elsewhere.append(entry)
        elif entry.run.id not in of_run:
            of_run[entry.run.id] = entry
        elif _has_same_name(entry, chosen):
            elsewhere.append(of_run[entry.run.id])
            of_run[entry.run.id] = entry
        else:
            elsewhere.append(entry)
    return Series(
        model,
        list(of_run.values()),
        elsewhere,
        of_other_models=[
            entry
            for entry in of_preset
            if is_here(entry) and _has_same_name(entry, chosen) and not is_same(entry)
        ],
    )


def _model_of(chosen: Entry, entries: Sequence[Entry]) -> str | None:
    """When its source is unknown, what had its name in the run of this provider closest to it, as
    far as that is known."""
    if chosen.model:
        return chosen.model
    known = [
        entry
        for entry in entries
        if entry.model and entry.run.provider == chosen.run.provider
        and _has_same_name(entry, chosen)
    ]
    # By their order and not their numbers, which older runs can have got later.
    order = {run: at for at, run in enumerate(dict.fromkeys(entry.run.id for entry in entries))}
    at = order[chosen.run.id]
    closest = min(known, key=lambda entry: abs(order[entry.run.id] - at), default=None)
    return closest.model if closest else None


def every_series(entries: Sequence[Entry]) -> list[list[Entry]]:
    """The tests that `series` finds the same one for, in order of time. When a run held a model
    under two names, that one can also show a test which has another one for its own."""
    found: dict[Hashable, tuple[int, ...]] = {}
    """By all that `series` goes by, so that a thousand tests do not take a thousand times as long
    as one."""
    together: dict[tuple[int, ...], list[Entry]] = {}
    for entry in entries:
        run = entry.run
        what = (
            run.provider,
            run.provider_type,
            _model_of(entry, entries),
            entry.test.choice,
            run.prompt_fingerprint,
            run.output_tokens,
        )
        if what not in found:
            found[what] = tuple(each.test.id for each in series(entry, entries).tests)
        together.setdefault(found[what], []).append(entry)
    return list(together.values())


# Faster or slower


@dataclass(frozen=True)
class Measure:
    """One of the figures that tests are judged by."""

    name: str
    value: Callable[[Answer], float | None]
    more_is_faster: bool = True


MEASURES = (
    Measure("Prompt tokens/s", lambda answer: answer.prompt_tokens_per_s),
    Measure("Generation tokens/s", lambda answer: answer.generation_tokens_per_s),
    Measure("Time to first token", lambda answer: answer.reading_s, more_is_faster=False),
)


def values(test: StoredTest, measure: Measure) -> list[float]:
    """Of the samples that count."""
    return values_of(test.usable, measure)


def values_of(samples: Sequence[Sample], measure: Measure) -> list[float]:
    found = [measure.value(sample.answer) for sample in samples]
    return [value for value in found if value is not None]


def pooled(tests: Sequence[StoredTest]) -> list[Sample]:
    """The samples that count of several tests of the same, such as one side of a matchup in all its
    rounds. As within a test, the unverified ones count only when there are no others."""
    return for_median([sample for test in tests for sample in test.measured])


def medians(test: StoredTest) -> list[float | None]:
    """Of each of the `MEASURES`. None when no sample that counts has it."""
    found = [values(test, measure) for measure in MEASURES]
    return [median(of_test) if of_test else None for of_test in found]


def is_faster(measure: Measure, first: Sequence[float], second: Sequence[float]) -> bool | None:
    """Whether the second one is. None when there is no clear difference: only samples that do not
    overlap show one, and only when there are as many as a test takes."""
    if min(len(first), len(second)) < SAMPLES:
        return None
    if min(second) > max(first):
        return measure.more_is_faster
    if max(second) < min(first):
        return not measure.more_is_faster
    return None


# What was different


@dataclass(frozen=True)
class Difference:
    name: str
    first: str
    second: str

    def __str__(self) -> str:
        return f"{self.name} from {self.first} to {self.second}"


ARTIFACT = ("source repository", "quantization", "revision")
CONFIGURATION = (
    "settings of the model",
    "decisions of the engine",
    "engine-wide settings",
    "request",
    "host",
)
WITH_NOTES = ("settings of the model", "decisions of the engine")
"""Without these, nobody can tell whether a note still holds."""
ENGINE_VERSION = "engine version"
ON_HOST = "other models on the host"
FORMAT = "format"
COMPUTER = "computer of ModelKnots"
"""Its own clock is the official one, and holds the way to the provider too."""
NEVER_NAMED = (COMPUTER, FORMAT)
"""What nobody has to be told when it is unknown. It is so in every result from before it was
recorded."""
type Conditions = dict[str, Part | None]
"""Whatever a test was carried out with that may affect its speed. What is unknown is None."""


def conditions(entry: Entry) -> Conditions:
    run, test = entry.run, entry.test
    single = {
        "provider": run.provider,
        "provider type": run.provider_type,
        "address": run.address,
        "engine": run.engine,
        ENGINE_VERSION: run.engine_version,
        COMPUTER: run.computer,
        "name in the engine": test.choice.model,
        "preset": test.choice.preset,
    }
    artifact = test.artifact or Artifact()
    revision = artifact.revision and artifact.revision[:12]
    of_artifact = (artifact.repository, artifact.quantization, revision)
    single |= dict(zip(ARTIFACT, of_artifact, strict=True)) | {FORMAT: artifact.format}
    found: Conditions = {
        name: None if value is None else Part({name: value}) for name, value in single.items()
    }
    stored = test.configuration
    # Some decisions of the engine are known only while the model is loaded. When a test fails,
    # nobody can tell whether it still was when they were read.
    decided = stored.decided if stored and not test.error else None
    parts = (
        (stored.model, decided, stored.engine_wide, stored.request, stored.host)
        if stored
        else (None,) * len(CONFIGURATION)
    )
    for name, part in zip(CONFIGURATION, parts, strict=True):
        found[name] = None if part is None or part.problem else part
    others = _others_on_host(test)
    found[ON_HOST] = None if others is None else Part({ON_HOST: others})
    return found


def _others_on_host(test: StoredTest) -> str | None:
    """Those in memory before or after the test. None when nobody can tell for both moments."""
    checks = (test.host_before, test.host_after)
    known = [check for check in checks if check and not check.problem and not check.unseen]
    if len(known) < len(checks):
        return None
    most: Counter[str] = Counter()
    """How many of each were in memory at the same time."""
    in_use: set[str] = set()
    unknown_use: set[str] = set()
    for check in known:
        models = [model for model in check.models if model.is_in_memory]
        most |= Counter(map(str, models))
        unknown_use |= {str(model) for model in models if model.requests is None}
        in_use |= {str(model) for model in models if model.requests}
    found = []
    for name in sorted(most):
        many = f"{most[name]} x " if most[name] > 1 else ""
        use = " (in use)" if name in in_use else " (use unknown)" if name in unknown_use else ""
        found.append(f"{many}{name}{use}")
    return ", ".join(found) or "none"


def has_host_check(entries: Iterable[Entry]) -> bool:
    """Whether any of them has one, even one that found out nothing. Otherwise the user has no
    Berth, and does not have to be told each time what it could have seen."""
    return any(entry.test.host_before for entry in entries)


def differences(first: Conditions, second: Conditions) -> list[Difference]:
    """As far as both are known."""
    return [
        Difference(setting, in_words(old), in_words(new))
        for name, before in first.items()
        if before and (after := second[name])
        for setting, old, new in unlike(before, after)
    ]


def other_ssd(first: Entry, second: Entry) -> list[Difference]:
    """The read speed of the SSD, when one of the two loads would be judged differently with that of
    the other test. It changes no speed, and no two measurements of it are the same."""
    speeds = [
        speed for entry in (first, second) if (speed := entry.test.ssd_bytes_per_s) is not None
    ]
    if len(speeds) < 2 or not any(
        load and replace(load, ssd_bytes_per_s=speed).is_from_memory != load.is_from_memory
        for load in (first.load, second.load)
        for speed in speeds
    ):
        return []
    return [Difference("read speed of the SSD", *(f"{speed / 1e9:.4g} GB/s" for speed in speeds))]


def unknown(entry: Entry, *, with_host: bool) -> list[str]:
    """`with_host` is whether to name the other models on the host too."""
    left_out = NEVER_NAMED if with_host else (*NEVER_NAMED, ON_HOST)
    names = [
        name
        for name, part in conditions(entry).items()
        if part is None and name not in left_out
    ]
    for whole, parts in (("artifact", ARTIFACT), ("configuration", CONFIGURATION)):
        if set(parts) <= set(names):
            at = names.index(parts[0])
            names[at : at + len(parts)] = [whole]
    first = entry.first_answer
    is_known = entry.load and entry.load.is_from_memory is not None
    if first and first.end_to_end_s is not None and not entry.test.error:
        if not is_known:
            # Also when the load was not measured, because the end-to-end time holds it.
            names.append("whether the load came from memory")
        if entry.test.is_incomplete:
            names.append("how long the copy took")
    return names


@dataclass(frozen=True)
class Step:
    """One test of a series."""

    entry: Entry
    changes: list[Difference]
    """From what was last known before it."""
    notes: list[str]
    """Those that were not known to hold before it."""
    ended_notes: list[str]
    """Those that held before it and are known to hold no longer."""
    unknown: list[str]


def follow(entries: Sequence[Entry]) -> list[Step]:
    with_host = has_host_check(entries)
    steps = []
    last_known: Conditions = {}
    last_with_ssd: Entry | None = None
    notes: list[str] = []
    for entry in entries:
        if entry.test.skip_reason:
            # It was never carried out, so a change shows at the next one.
            steps.append(Step(entry, [], [], [], []))
            continue
        now = conditions(entry)
        new = [note for note in entry.notes if note not in notes]
        gone = [note for note in notes if note not in entry.notes]
        if not all(now[name] for name in WITH_NOTES):
            gone = []
        steps.append(
            Step(
                entry,
                changes=[
                    *differences(last_known, now),
                    *(other_ssd(last_with_ssd, entry) if last_with_ssd else []),
                ],
                notes=new,
                ended_notes=gone,
                unknown=unknown(entry, with_host=with_host),
            )
        )
        last_known |= {name: part for name, part in now.items() if part or name not in last_known}
        if entry.test.ssd_bytes_per_s:
            last_with_ssd = entry
        notes = [note for note in notes if note not in gone] + new
    return steps


def in_all[T](lists: Iterable[Sequence[T]]) -> list[T]:
    """What every one of them holds."""
    first, *others = lists
    return [one for one in first if all(one in other for other in others)]
