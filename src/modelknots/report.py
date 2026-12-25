"""A stored run as text."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from statistics import median
from textwrap import wrap
from typing import Any

from modelknots.configuration import Configuration, Part, in_words
from modelknots.judging import Sample, State, differences, for_median
from modelknots.modelharbor import Artifact
from modelknots.providers.base import DEFAULT, Answer, engine_name
from modelknots.results import OUTCOMES, StoredRun, StoredTest

NOTHING = "-"
"""For a part the test did not get to."""
NOT_MEASURED = "not measured"
"""For a part that was there, but that the provider gave no way to measure."""


def show(run: StoredRun, *, configuration: bool = False, answers: bool = False) -> str:
    lines = [
        f"Run       {run.id}, {run.started.astimezone():%Y-%m-%d %H:%M}"
        f"{'' if run.ended else ', not ended'}",
        f"Engine    {engine_name(run.engine, run.engine_version)}, through {run.provider}",
        f"Prompt    {run.prompt_name}, {run.output_tokens:,} tokens out, "
        f"sha256 {run.prompt_fingerprint[:12]}",
    ]
    for test in run.tests:
        lines += ["", *_test(run, test)]
        if configuration and test.configuration:
            lines += ["", *_configuration(run, test, test.configuration)]
        if answers:
            lines += _answers(test)
    if len(run.tests) > 1:
        lines += ["", *_summary(run.tests)]
    return "\n".join(lines)


def _summary(tests: Sequence[StoredTest]) -> list[str]:
    outcomes = Counter(test.outcome for test in tests)
    counted = [f"{outcomes[name]} {name}" for name in OUTCOMES if outcomes[name]]
    width = max(len(str(test.choice)) for test in tests)
    return [
        f"Summary   {', '.join(counted)}",
        f"  {'':{width}}  {'End to end':>12} {'Prompt tokens/s':>16} "
        f"{'Generation tokens/s':>20}  Samples",
        *(f"  {str(test.choice):{width}}  {_in_short(test)}" for test in tests),
    ]


def _in_short(test: StoredTest) -> str:
    if why := test.skip_reason or test.error:
        return f"{test.outcome}: {why}"
    first = test.first_answer
    answers = [sample.answer for sample in for_median(test.measured)]

    def in_the_middle(value: Callable[[Answer], float | None]) -> str:
        if found := _measured(answers, value):
            return _speed(median(found))
        return NOT_MEASURED if answers else NOTHING

    total = _seconds(first.end_to_end_s if first else None)
    reading = in_the_middle(lambda answer: answer.prompt_tokens_per_s)
    generating = in_the_middle(lambda answer: answer.generation_tokens_per_s)
    return f"{total:>12} {reading:>16} {generating:>20}  {_states(test)}"


def _measured(
    answers: Sequence[Answer], value: Callable[[Answer], float | None]
) -> list[float]:
    return [found for answer in answers if (found := value(answer)) is not None]


def _test(run: StoredRun, test: StoredTest) -> list[str]:
    lines = [f"Model     {test.choice}"]
    if test.skip_reason:
        return [*lines, f"Skipped   {test.skip_reason}"]
    if test.error:
        lines.append(f"Failed    {test.error}")
    lines += _artifact(run, test.artifact)
    lines += _settings(test.configuration)
    if test.first_answer:
        answer = test.first_answer.answer
        lines.append(f"Tokens    {_count(answer.prompt_tokens)} in, "
                     f"{_count(answer.output_tokens)} out")
        lines.append(f"Cache     {_cache(answer)}")
    lines += [*_verdicts(test), *_warnings(run, test)]
    lines += ["", *_end_to_end(run, test)]
    if test.first_answer:
        lines += ["", *_speeds(run, test, test.first_answer)]
    return lines


def _artifact(run: StoredRun, artifact: Artifact | None) -> list[str]:
    if artifact is None:
        return ["Artifact  not recorded"]
    if not artifact.is_known:
        return [
            f"Artifact  unknown, so the model goes by its name in {run.engine}: "
            f"{artifact.unknown_because}",
            f"Origin    {artifact.origin}",
        ]
    model = artifact.model or (
        f"{artifact.repository or 'unknown repository'}, "
        f"{artifact.quantization or 'unknown quantization'}"
    )
    revision = f"revision {artifact.revision}" if artifact.revision else "unknown revision"
    lines = [
        f"Artifact  {model}, {revision}",
        f"Alias     {artifact.alias}, {artifact.format} format",
        f"Origin    {artifact.origin}",
    ]
    if artifact.unknown_because:
        name = "" if artifact.model else f"it goes by its name in {run.engine}: "
        lines.append(f"Note      {name}{artifact.unknown_because}")
    return lines


def _settings(configuration: Configuration | None) -> list[str]:
    if configuration is None:
        return ["Settings  not recorded"]
    model = configuration.model
    if model.problem:
        shown = f"could not be read: {model.problem}"
    elif model.active:
        shown = _in_a_row(model.active)
    else:
        shown = "none that affects the speed" if model.inactive else "nothing saved for this model"
    fingerprint = configuration.fingerprint
    known = (
        f"sha256 {fingerprint[:12]}"
        if fingerprint
        else "no fingerprint, because a part of it could not be read"
    )
    return [
        f"Settings  {shown}",
        f"Config    {known} (all of it: --configuration)",
        *(f"Note      {note}" for note in configuration.notes),
    ]


def _configuration(
    run: StoredRun, test: StoredTest, configuration: Configuration
) -> list[str]:
    memory_limit = test.memory_limit_bytes
    lines = []
    saved = "" if test.choice.preset == DEFAULT else ", with the preset over it"
    parts = (
        (f"Saved for the model{saved}", configuration.model),
        (f"What {run.engine} decided", configuration.decided),
        ("Engine-wide settings", configuration.engine_wide),
        ("Request", configuration.request),
        ("Host", configuration.host),
    )
    for title, part in parts:
        lines += [title, *_part(part)]
    limit = (
        "not reported"
        if memory_limit is None
        else f"{memory_limit / 1024**3:,.1f} GiB before the test"
    )
    return [*lines, f"Memory limit  {limit}"]


def _part(part: Part) -> list[str]:
    if part.problem:
        return [f"  could not be read: {part.problem}"]
    if not part.active and not part.inactive:
        return ["  nothing"]
    width = max((len(name) for name in part.active), default=0)
    lines = [f"  {name:{width}}  {in_words(value)}" for name, value in part.active.items()]
    if part.inactive:
        text = f"Without effect: {_in_a_row(part.inactive)}"
        lines += wrap(text, 100, initial_indent="  ", subsequent_indent="    ")
    return lines


def _in_a_row(settings: Mapping[str, Any]) -> str:
    return ", ".join(f"{name} {in_words(value)}" for name, value in settings.items())


def _cache(answer: Answer) -> str:
    if answer.cache_kept_out is None:
        return "how it was kept out was not recorded"
    return f"kept out with {answer.cache_kept_out}"


def _verdicts(test: StoredTest) -> list[str]:
    lines = []
    if test.measured:
        used = {sample.verdict.state for sample in for_median(test.measured)}
        why = {
            State.VALID: "",
            State.UNVERIFIED: ", used because none is valid",
        }.get(used.pop() if used else State.INVALID, ", so there is no median")
        lines.append(f"Samples   {_states(test)}{why}")
    verdicts = {sample.verdict for sample in test.samples}
    if len(verdicts) == 1 < len(test.samples):
        named = [("All", test.samples[0])]
    else:
        named = [(_name(test, sample), sample) for sample in test.samples]
    return lines + [
        f"  {name}: {sample.verdict.state}, {sample.verdict.reason}"
        for name, sample in named
        if sample.verdict.state != State.VALID
    ]


def _states(test: StoredTest) -> str:
    counted = Counter(sample.verdict.state for sample in test.measured)
    return ", ".join(f"{counted[state]} {state}" for state in State if counted[state])


def _warnings(run: StoredRun, test: StoredTest) -> list[str]:
    first = test.first_answer
    shown = [first] if first and first.verdict.state != State.INVALID else []
    return [
        f"Warning   {found.part} differs from {run.engine}'s own by up to {found.share:.0%}: "
        f"{_seconds(found.measured_s)} here, {_seconds(found.engine_s)} there "
        f"({_name(test, found.sample)})"
        for found in differences([*shown, *for_median(test.measured)])
    ]


def _name(test: StoredTest, sample: Sample) -> str:
    name = "First answer" if sample.is_first_answer else f"Sample {sample.number}"
    repeated = sum(other.number == sample.number for other in test.samples) > 1
    return f"{name}, attempt {sample.attempt}" if repeated else name


def _end_to_end(run: StoredRun, test: StoredTest) -> list[str]:
    """The three parts always add up to the total."""
    first = test.first_answer
    load_s = first.load_s if first else test.load_s
    reading_s = first.answer.reading_s if first else None
    notes = {}
    if first and first.answer.holds_load:
        if reading_s is None:
            load_s, reading_s = None, first.answer.first_token_s
            notes["Time to first token"] = "with the load in it"
        else:
            notes["Load"] = f"reported by {run.engine}"
            notes["Time to first token"] = "without that load"
    parts = [
        ("Load", load_s),
        ("Time to first token", reading_s),
        ("Generation", first.answer.generation_s if first else None),
    ]
    total = first.end_to_end_s if first else None
    doubt = f"  {first.verdict.state}" if first and first.verdict.state != State.VALID else ""
    longest = max((seconds for _, seconds in parts if seconds is not None), default=None)
    lines = [f"End to end             {_seconds(total)}{doubt}"]
    for name, seconds in parts:
        shown = NOT_MEASURED if first and seconds is None else _seconds(seconds)
        marks = ["longest"] if total and seconds == longest else []
        marks += [notes[name]] if name in notes else []
        lines.append(f"  {name:19}  {'  '.join(filter(None, (shown, ', '.join(marks))))}")
    return lines


def _speeds(run: StoredRun, test: StoredTest, first: Sample) -> list[str]:
    answers = [sample.answer for sample in for_median(test.measured)]

    def row(
        name: str, value: Callable[[Answer], float | None], figure: str, show: Callable[..., str]
    ) -> str:
        measured = _measured(answers, value)
        own = [
            answer.engine_figures[figure] for answer in answers if figure in answer.engine_figures
        ]
        none = NOT_MEASURED if answers else NOTHING
        of_first = value(first.answer)
        cells = [
            NOT_MEASURED if of_first is None else show(of_first),
            show(median(measured)) if measured else none,
            f"{show(min(measured))} to {show(max(measured))}" if measured else none,
            show(median(own)) if own else NOTHING,
        ]
        return f"{name:22} {cells[0]:>14} {cells[1]:>14} {cells[2]:>24} {cells[3]:>16}"

    heads = (f"Median of {len(answers)}", "Lowest to highest", f"{run.engine}'s median")
    return [
        f"{'':22} {'First answer':>14} {heads[0]:>14} {heads[1]:>24} {heads[2]:>16}",
        row("Prompt tokens/s", lambda a: a.prompt_tokens_per_s, "prompt_tokens_per_s", _speed),
        row(
            "Generation tokens/s",
            lambda a: a.generation_tokens_per_s,
            "generation_tokens_per_s",
            _speed,
        ),
        row("Time to first token", lambda a: a.reading_s, "first_token_s", _seconds),
    ]


def _answers(test: StoredTest) -> list[str]:
    lines = []
    for sample in test.samples:
        name = _name(test, sample)
        if sample.answer.reasoning:
            lines += ["", f"--- {name}, reasoning", sample.answer.reasoning]
        lines += ["", f"--- {name}, answer", sample.answer.text]
    return lines


def _count(value: int | None) -> str:
    return "an unknown number" if value is None else f"{value:,}"


def _seconds(value: float | None) -> str:
    return NOTHING if value is None else f"{value:,.2f} s"


def _speed(value: float) -> str:
    return f"{value:,.1f}"
