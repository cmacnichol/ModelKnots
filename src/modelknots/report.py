"""A stored run as text."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from statistics import median
from textwrap import wrap
from typing import Any

from modelknots import wording
from modelknots.comparing import Measure, values
from modelknots.configuration import Configuration, Part, in_words
from modelknots.judging import Sample, State, differences
from modelknots.modelharbor import Artifact, Copied, gb
from modelknots.providers.base import DEFAULT, Answer, engine_name
from modelknots.results import OUTCOMES, Load, StoredRun, StoredTest


def show(run: StoredRun, *, configuration: bool = False, answers: bool = False) -> str:
    lines = [
        f"Run       {run.id}, {wording.when(run)}"
        f"{'' if run.ended else ', not ended'}",
        f"Engine    {engine_name(run.engine, run.engine_version)}, through {run.provider}",
        wording.prompt(run),
        *_turn(run),
        *_started(run),
        *wording.ssd(run.ssd, run.provider),
        *wording.note(run.note),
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


def _turn(run: StoredRun) -> list[str]:
    turn = run.turn
    return [f"Matchup   {turn.matchup}, round {turn.round}, side {turn.side}"] if turn else []


def _started(run: StoredRun) -> list[str]:
    known = [
        f"on {run.computer}" if run.computer else "",
        f"for the job {run.job}" if run.job else "",
    ]
    return [f"Started   {', '.join(filter(None, known))}"] if any(known) else []


def _summary(tests: Sequence[StoredTest]) -> list[str]:
    outcomes = Counter(test.outcome for test in tests)
    counted = [f"{outcomes[name]} {name}" for name in OUTCOMES if outcomes[name]]
    width = max(len(str(test.choice)) for test in tests)
    rows = [f"  {str(test.choice):{width}}  {_in_short(test)}" for test in tests]
    marks = [_marks(test) for test in tests if not wording.trouble(test)]
    return [
        f"Summary   {', '.join(counted)}",
        f"  {'':{width}}  {'End to end':>12} {'Prompt tokens':>14} {'Prompt tokens/s':>16} "
        f"{'Generation tokens/s':>20}  Samples",
        *rows,
        *(f"  {line}" for line in wording.explained(marks)),
    ]


def _in_short(test: StoredTest) -> str:
    if why := wording.trouble(test):
        return why
    reading, generating, _ = wording.medians(test)
    tokens, states = wording.tokens_in(test), wording.states(test)
    total = f"{wording.end_to_end(test, test.first_answer)}{_marks(test)}"
    return f"{total:>12} {tokens:>14} {reading:>16} {generating:>20}  {states}"


def _marks(test: StoredTest) -> str:
    return wording.marks(test, test.first_answer)


def _test(run: StoredRun, test: StoredTest) -> list[str]:
    lines = [f"Model     {test.choice}"]
    if test.skip_reason:
        return [*lines, f"Skipped   {test.skip_reason}", *_copied(test), *_took(test.copy)]
    if test.error:
        lines.append(f"{'Going on' if test.is_going_on else 'Failed':10}{test.error}")
    lines += _artifact(run, test.artifact)
    lines += _copied(test)
    lines += _settings(test.configuration)
    lines += _others(test)
    if test.first_answer:
        answer = test.first_answer.answer
        lines.append(f"Tokens    {wording.count(answer.prompt_tokens)} in, "
                     f"{wording.count(answer.output_tokens)} out")
        lines.append(f"Cache     {_cache(answer)}")
    lines += _memory(test)
    lines += [*_verdicts(test), *_warnings(run, test)]
    lines += ["", *_end_to_end(run, test)]
    if test.first_answer:
        lines += ["", *_speeds(run, test, test.first_answer)]
    return lines


def _others(test: StoredTest) -> list[str]:
    checks = {"before": test.host_before, "after": test.host_after}
    if test.host_before == test.host_after:
        checks = {"before and after": test.host_before}
    found = [
        f"{moment}: {line}"
        for moment, check in checks.items()
        if check
        for line in wording.host_check(check)
    ]
    return [wording.headed("Others", found)] if found else []


def _artifact(run: StoredRun, artifact: Artifact | None) -> list[str]:
    if artifact is None:
        return ["Artifact  not recorded"]
    if not artifact.is_known:
        return [
            f"Artifact  unknown, so the model goes by its name in {run.engine}: "
            f"{artifact.unknown_because}",
            *([f"Format    {artifact.format}"] if artifact.format else []),
            f"Origin    {artifact.origin}",
        ]
    model = artifact.model or (
        f"{artifact.repository or 'unknown repository'}, "
        f"{artifact.quantization or 'unknown quantization'}"
    )
    revision = f"revision {artifact.revision}" if artifact.revision else "unknown revision"
    lines = [
        f"Artifact  {model}, {revision}",
        f"Alias     {artifact.alias}, {artifact.format or 'unknown'} format",
        f"Origin    {artifact.origin}",
    ]
    if artifact.unknown_because:
        name = "" if artifact.model else f"it goes by its name in {run.engine}: "
        lines.append(f"Note      {name}{artifact.unknown_because}")
    return lines


def _copied(test: StoredTest) -> list[str]:
    if test.copied_for:
        why = (
            f"for an earlier test of this run, {test.copied_for}, so the end-to-end time below "
            "does not hold the copy"
        )
        return [wording.headed("Copied", [why])]
    if not test.copy:
        return []
    models = [wording.copied(model) for model in test.copy.models]
    return [wording.headed("Copied", models or ["what, and from where, was not recorded"])]


def _took(copy: Copied | None) -> list[str]:
    """For a test without an end-to-end time, whose copy may have served later ones."""
    if not copy:
        return []
    copy_s, waited_s = map(wording.copy_seconds, (copy.seconds, copy.waited_s))
    return [
        f"Copy      {copy_s}  {', '.join(_of_copy(copy))}",
        f"Waiting   {waited_s}  for the copy",
    ]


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
    before = "" if memory_limit is None else " before the test"
    return [*lines, f"Memory limit  {wording.memory(memory_limit)}{before}"]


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


def _memory(test: StoredTest) -> list[str]:
    if test.memory_used_bytes is not None:
        used = wording.memory_used(test.memory_used_bytes)
        return [f"Memory    {used} used by the model after its load"]
    was_loaded = test.first_answer or test.load
    return ["Memory    used by the model unknown"] if was_loaded else []


def _verdicts(test: StoredTest) -> list[str]:
    lines = []
    if test.state:
        why = {
            State.VALID: "",
            State.UNVERIFIED: ", used because none is valid",
        }.get(test.state, ", so there is no median")
        lines.append(f"Samples   {wording.states(test)}{why}")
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
        f"{wording.seconds(found.measured_s)} here, {wording.seconds(found.engine_s)} there "
        f"({_name(test, found.sample)})"
        for found in differences([*shown, *test.usable])
    ]


def _name(test: StoredTest, sample: Sample) -> str:
    name = "First answer" if sample.is_first_answer else f"Sample {sample.number}"
    repeated = sum(other.number == sample.number for other in test.samples) > 1
    return f"{name}, attempt {sample.attempt}" if repeated else name


def _end_to_end(run: StoredRun, test: StoredTest) -> list[str]:
    """The parts always add up to the total. What was waited for is beside them."""
    first, copy = test.first_answer, test.copy

    def shown(seconds: float | None) -> str:
        return wording.NOT_MEASURED if first and seconds is None else wording.seconds(seconds)

    load_s = test.load.seconds if test.load else None
    reading_s = first.answer.reading_s if first else None
    notes: dict[str, list[str]] = {}
    if first and first.answer.holds_load:
        if reading_s is None:
            load_s, reading_s = None, first.answer.first_token_s
            notes["Time to first token"] = ["with the load in it"]
        else:
            notes["Load"] = [f"reported by {run.engine}"]
            notes["Time to first token"] = ["without that load"]
    if test.load and load_s is not None:
        notes["Load"] = [*notes.get("Load", []), *_of_load(run, test, test.load)]
    if copy:
        notes["Copy"] = _of_copy(copy)
    parts = [
        *([("Copy", copy.seconds)] if copy else []),
        ("Load", load_s),
        ("Time to first token", reading_s),
        ("Generation", first.answer.generation_s if first else None),
    ]
    total = test.end_to_end_s
    doubts = ["incomplete"] if total is not None and test.is_incomplete else []
    if first and first.verdict.state != State.VALID:
        doubts.append(first.verdict.state)
    longest = max((seconds for _, seconds in parts if seconds is not None), default=None)

    def line(name: str, value: str, marks: Sequence[str]) -> str:
        return f"{name:21}  {'  '.join(filter(None, (value, ', '.join(marks))))}"

    lines = [line("End to end", shown(total), doubts)]
    for name, seconds in parts:
        # Without a time, the copy may have been longer than any of the others.
        marks = ["longest"] if total and seconds == longest and not test.is_incomplete else []
        value = wording.copy_seconds(seconds) if name == "Copy" else shown(seconds)
        lines.append(line(f"  {name}", value, [*marks, *notes.get(name, [])]))
    if copy:
        notes_on_waiting = ["for the copy", "not in the end-to-end time"]
        lines.append(line("Waiting", wording.copy_seconds(copy.waited_s), notes_on_waiting))
    return lines


def _of_copy(copy: Copied) -> list[str]:
    """What to know about its time."""
    if copy.seconds is None:
        return [copy.unknown_because or "it was not recorded"]
    notes = ["reported by ModelHarbor"]
    if copy.bytes and copy.bytes_per_s:
        notes.append(f"{gb(copy.bytes)} at {wording.bytes_speed(copy.bytes_per_s)}")
    return notes


def _of_load(run: StoredRun, test: StoredTest, load: Load) -> list[str]:
    """What to know about its time."""
    notes = []
    if load.bytes and load.bytes_per_s:
        notes.append(f"{gb(load.bytes)} at {wording.bytes_speed(load.bytes_per_s)}")
    if load.is_from_memory and load.ssd_bytes_per_s:
        notes.append(
            f"from memory, since the SSD reads {wording.bytes_speed(load.ssd_bytes_per_s)}"
        )
    if test.was_loaded is not None:
        whole = "matchup" if run.turn else "run"
        notes.append(f"{'' if test.was_loaded else 'not '}loaded when the {whole} began")
    if load.is_from_memory is None:
        why = (
            "the size of the model is unknown"
            if load.bytes_per_s is None
            else "the read speed of the SSD is unknown"
            if run.ssd.not_measured_because
            else f"ssd_read_gb_per_s was not set for {run.provider}"
        )
        notes.append(f"cannot tell whether from memory: {why}")
    if test.copy and not load.is_from_memory:
        notes.append("right after the copy, so a part may have come from memory")
    return notes


FIGURES = ("prompt_tokens_per_s", "generation_tokens_per_s", "first_token_s")
"""What the engine calls each of the `MEASURES`."""


def _speeds(run: StoredRun, test: StoredTest, first: Sample) -> list[str]:
    of_median = wording.medians(test)

    def row(number: int, measure: Measure, show: Callable[[float], str]) -> str:
        measured = values(test, measure)
        own = [
            figure
            for sample in test.usable
            if (figure := sample.answer.engine_figures.get(FIGURES[number])) is not None
        ]
        of_first = measure.value(first.answer)
        cells = [
            wording.NOT_MEASURED if of_first is None else show(of_first),
            of_median[number],
            f"{show(min(measured))} to {show(max(measured))}" if measured else of_median[number],
            show(median(own)) if own else wording.NOTHING,
        ]
        return f"{measure.name:22} {cells[0]:>14} {cells[1]:>14} {cells[2]:>24} {cells[3]:>{last}}"

    heads = (f"Median of {len(test.usable)}", "Lowest to highest", f"{run.engine}'s median")
    last = max(16, len(heads[2]) + 1)
    return [
        f"{'':22} {'First answer':>14} {heads[0]:>14} {heads[1]:>24} {heads[2]:>{last}}",
        *(row(number, *how) for number, how in enumerate(wording.measures())),
    ]


def _answers(test: StoredTest) -> list[str]:
    lines = []
    for sample in test.samples:
        name = _name(test, sample)
        if sample.answer.reasoning:
            lines += ["", f"--- {name}, reasoning", sample.answer.reasoning]
        lines += ["", f"--- {name}, answer", sample.answer.text]
    return lines
