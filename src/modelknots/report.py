"""A stored run as text."""

from collections.abc import Callable
from statistics import median

from modelknots.providers.base import Answer, engine_name
from modelknots.results import StoredRun, StoredTest

NOTHING = "-"
"""For a part the test did not get to. Not "not measured": that is a part nobody could time."""


def show(run: StoredRun, *, answers: bool) -> str:
    lines = [
        f"Run       {run.id}, {run.started.astimezone():%Y-%m-%d %H:%M}",
        f"Engine    {engine_name(run.engine, run.engine_version)}, through {run.provider}",
        f"Prompt    {run.prompt_name}, {run.output_tokens:,} tokens out, "
        f"sha256 {run.prompt_fingerprint[:12]}",
    ]
    for test in run.tests:
        lines += ["", *_test(run, test)]
        if answers:
            lines += _answers(test)
    return "\n".join(lines)


def _test(run: StoredRun, test: StoredTest) -> list[str]:
    lines = [f"Model     {test.model}, {test.preset} preset"]
    if test.error:
        lines.append(f"Failed    {test.error}")
    elif not test.ended:
        lines.append("Failed    it never came to an end")
    if test.first_answer:
        first = test.first_answer
        lines.append(f"Tokens    {first.prompt_tokens:,} in, {first.output_tokens:,} out")
    lines += ["", *_end_to_end(test)]
    if test.first_answer:
        lines += ["", *_speeds(run, test, test.first_answer)]
    return lines


def _end_to_end(test: StoredTest) -> list[str]:
    first = test.first_answer
    parts = [
        ("Load", test.load_s),
        ("Time to first token", first.first_token_s if first else None),
        ("Generation", first.generation_s if first else None),
    ]
    longest = max((seconds for _, seconds in parts if seconds is not None), default=None)
    lines = [f"End to end             {_seconds(test.end_to_end_s)}"]
    for name, seconds in parts:
        mark = "  longest" if test.end_to_end_s and seconds == longest else ""
        lines.append(f"  {name:19}  {_seconds(seconds)}{mark}")
    return lines


def _speeds(run: StoredRun, test: StoredTest, first: Answer) -> list[str]:
    def row(
        name: str, value: Callable[[Answer], float | None], figure: str, show: Callable[..., str]
    ) -> str:
        measured = [found for answer in test.measured if (found := value(answer)) is not None]
        own = [
            answer.engine_figures[figure]
            for answer in test.measured
            if figure in answer.engine_figures
        ]
        cells = [
            show(value(first)),
            show(median(measured) if measured else None),
            f"{show(min(measured))} to {show(max(measured))}" if measured else show(None),
            show(median(own) if own else None),
        ]
        return f"{name:22} {cells[0]:>14} {cells[1]:>14} {cells[2]:>24} {cells[3]:>16}"

    heads = (f"Median of {len(test.measured)}", "Lowest to highest", f"{run.engine}'s median")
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
    named = [("First answer", test.first_answer)] if test.first_answer else []
    named += [(f"Sample {number}", answer) for number, answer in enumerate(test.measured, 1)]
    lines = []
    for name, answer in named:
        if answer.reasoning:
            lines += ["", f"--- {name}, reasoning", answer.reasoning]
        lines += ["", f"--- {name}, answer", answer.text]
    return lines


def _seconds(value: float | None) -> str:
    return NOTHING if value is None else f"{value:,.2f} s"


def _speed(value: float | None) -> str:
    return NOTHING if value is None else f"{value:,.1f}"
