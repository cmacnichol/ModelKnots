"""A stored run as text."""

from collections import Counter
from collections.abc import Callable, Mapping
from statistics import median
from textwrap import wrap
from typing import Any

from modelknots.configuration import Configuration, Part, in_words
from modelknots.judging import Sample, State, differences, for_median
from modelknots.providers.base import Answer, engine_name
from modelknots.results import StoredRun, StoredTest

NOTHING = "-"
"""For a part the test did not get to."""
NOT_MEASURED = "not measured"
"""For a part that was there, but that the provider gave no way to measure."""


def show(run: StoredRun, *, configuration: bool = False, answers: bool = False) -> str:
    lines = [
        f"Run       {run.id}, {run.started.astimezone():%Y-%m-%d %H:%M}",
        f"Engine    {engine_name(run.engine, run.engine_version)}, through {run.provider}",
        f"Prompt    {run.prompt_name}, {run.output_tokens:,} tokens out, "
        f"sha256 {run.prompt_fingerprint[:12]}",
    ]
    for test in run.tests:
        lines += ["", *_test(run, test)]
        if configuration and test.configuration:
            lines += ["", *_configuration(run, test.configuration, test.memory_limit_bytes)]
        if answers:
            lines += _answers(test)
    return "\n".join(lines)


def _test(run: StoredRun, test: StoredTest) -> list[str]:
    lines = [f"Model     {test.model}, {test.preset} preset"]
    if test.error:
        lines.append(f"Failed    {test.error}")
    elif not test.ended:
        lines.append("Failed    it never came to an end")
    lines += _settings(test.configuration)
    if test.first_answer:
        answer = test.first_answer.answer
        lines.append(f"Tokens    {_count(answer.prompt_tokens)} in, "
                     f"{_count(answer.output_tokens)} out")
        lines.append(f"Cache     {_cache(answer)}")
    lines += [*_verdicts(test), *_warnings(run, test)]
    lines += ["", *_end_to_end(test)]
    if test.first_answer:
        lines += ["", *_speeds(run, test, test.first_answer)]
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
    run: StoredRun, configuration: Configuration, memory_limit: int | None
) -> list[str]:
    lines = []
    parts = (
        ("Saved for the model", configuration.model),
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
        counted = Counter(sample.verdict.state for sample in test.measured)
        states = ", ".join(f"{counted[state]} {state}" for state in State if counted[state])
        if not counted[State.VALID]:
            states += (
                ", used because none is valid"
                if counted[State.UNVERIFIED]
                else ", so there is no median"
            )
        lines.append(f"Samples   {states}")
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


def _end_to_end(test: StoredTest) -> list[str]:
    first = test.first_answer
    parts = [
        ("Load", first.load_s if first else test.load_s),
        ("Time to first token", first.answer.first_token_s if first else None),
        ("Generation", first.answer.generation_s if first else None),
    ]
    total = first.end_to_end_s if first else None
    doubt = f"  {first.verdict.state}" if first and first.verdict.state != State.VALID else ""
    longest = max((seconds for _, seconds in parts if seconds is not None), default=None)
    lines = [f"End to end             {_seconds(total)}{doubt}"]
    for name, seconds in parts:
        mark = "  longest" if total and seconds == longest else ""
        lines.append(f"  {name:19}  {_seconds(seconds)}{mark}")
    return lines


def _speeds(run: StoredRun, test: StoredTest, first: Sample) -> list[str]:
    answers = [sample.answer for sample in for_median(test.measured)]

    def row(
        name: str, value: Callable[[Answer], float | None], figure: str, show: Callable[..., str]
    ) -> str:
        measured = [found for answer in answers if (found := value(answer)) is not None]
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
        row("Time to first token", lambda a: a.first_token_s, "first_token_s", _seconds),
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
