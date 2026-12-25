"""What is stored of each test for charts. It is what `show` and `series` say, from the same
calculation, so that a chart never says something else. A login for charts may read nothing but
this, so it holds no answer, no prompt and no address."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC

from modelknots import comparing
from modelknots.comparing import Entry, Step
from modelknots.judging import State
from modelknots.modelharbor import Artifact
from modelknots.results import TESTED, Results, StoredRun
from modelknots.storage import StorageFailed

FOR_THIS, FOR_EARLIER, NO_COPY = "for this test", "for an earlier test", "none"
ADDRESS = re.compile(
    r"""
    ://
    | (?<![\w.]) \d{1,3} (\.\d{1,3}){3} (?![\w.])  # 192.0.2.1
    | [\w\])] : \d{1,5} (?!\w)                     # a host with its port
    | ([\da-f]{0,4}:){2}                           # 2001:db8::1
    """,
    re.VERBOSE | re.IGNORECASE,
)
"""What looks like one. A setting may name another computer, such as the `device` of
`llama-server`."""


@dataclass(frozen=True)
class Figures:
    """Those of one test, by the names of their columns. What is not known or was not measured is
    None. As in a series, a test that failed or was skipped has nothing from `samples` on."""

    run: int
    started: str
    """The test, and not its run."""
    series: str
    """The name of the first test in it, which the command `series` takes. It stays the same unless
    the series turns out to go on from an older one."""
    provider: str
    model: str
    """Its name in the engine."""
    preset: str
    prompt: str
    """The name of its file."""
    prompt_fingerprint: str
    output_tokens: int
    """How long each answer had to be."""
    engine: str
    engine_version: str | None
    source_repository: str | None
    quantization: str | None
    revision: str | None
    configuration_fingerprint: str | None
    changes: str | None
    """Since the test before it in the series, with the notes that came or went, one in each
    line."""
    run_note: str | None
    outcome: str
    """One of the `OUTCOMES`."""
    copy: str
    """For which test of the run ModelHarbor copied the model, if it did. The end-to-end time holds
    only a copy for this one."""
    copy_s: float | None
    samples: State | None = None
    """What those are worth that the speeds are the medians of. Invalid when none counts."""
    samples_used: int | None = None
    first_answer: State | None = None
    """What the load and the end-to-end time are worth. There are none when it is invalid."""
    prompt_tokens: int | None = None
    prompt_tokens_per_s: float | None = None
    generation_tokens_per_s: float | None = None
    time_to_first_token_s: float | None = None
    load_s: float | None = None
    """Also of a load from memory, which is not to be held against another one."""
    load_from_memory: bool | None = None
    load_timed_by_engine: bool | None = None
    """Because it was within the first answer. Otherwise ModelKnots timed it."""
    end_to_end_s: float | None = None
    end_to_end_without_copy_s: float | None = None
    end_to_end_is_incomplete: bool | None = None
    """Whether it lacks the copy, because nobody can tell how long that took."""


def bring_up_to_date(results: Results, *, only_if_missing: bool = False) -> str | None:
    """Calculates the figures of all tests again and stores those that differ. Of all, because a new
    test can show that two series are one. To be called when a run has ended and after whatever else
    changes results, but not within a transaction. `only_if_missing` is for when nothing has
    changed. It never fails, since the results are stored without it. It returns what to tell the
    user when it did not work."""
    try:
        if not only_if_missing or results.lacks_figures():
            results.set_figures(_of_all)
    except StorageFailed as failure:
        why = str(failure)
    except Exception as error:  # Nothing that is wrong with an old result may end a command.
        why = f"{type(error).__name__}: {error}"
    else:
        return None
    return f"the figures for charts are not up to date, but the results are stored: {why}"


def _of_all(runs: Sequence[StoredRun]) -> Mapping[int, Mapping[str, object]]:
    entries = [Entry(run, test) for run in runs for test in run.tests]
    found = {}
    for own in comparing.every_series(entries):
        # Of its own tests alone, because a chart draws no others between them.
        has_one_before = False
        for step in comparing.follow(own):
            changes = _in_words(step) if has_one_before else []
            found[step.entry.test.id] = asdict(_of(step.entry, own[0].name, changes))
            has_one_before = has_one_before or not step.entry.test.skip_reason
    return found


def _of(entry: Entry, series: str, changes: Sequence[str]) -> Figures:
    run, test = entry.run, entry.test
    artifact = test.artifact or Artifact()
    figures = Figures(
        run=run.id,
        started=test.started.astimezone(UTC).isoformat(),
        series=series,
        provider=run.provider,
        model=test.choice.model,
        preset=test.choice.preset,
        prompt=run.prompt_name,
        prompt_fingerprint=run.prompt_fingerprint,
        output_tokens=run.output_tokens,
        engine=run.engine,
        engine_version=run.engine_version,
        source_repository=artifact.repository,
        quantization=artifact.quantization,
        revision=artifact.revision,
        configuration_fingerprint=test.configuration.fingerprint if test.configuration else None,
        changes="\n".join(changes) or None,
        run_note=run.note,
        outcome=test.outcome,
        copy=FOR_THIS if test.copy else FOR_EARLIER if test.copied_for else NO_COPY,
        copy_s=test.copy.seconds if test.copy else None,
    )
    if test.outcome != TESTED:
        return figures
    reading, generating, first_token = comparing.medians(test)
    figures = replace(
        figures,
        samples=test.state,
        samples_used=len(test.usable),
        first_answer=test.first_answer.verdict.state if test.first_answer else None,
        prompt_tokens=test.prompt_tokens,
        prompt_tokens_per_s=reading,
        generation_tokens_per_s=generating,
        time_to_first_token_s=first_token,
    )
    if first := entry.first_answer:
        load = entry.load
        figures = replace(
            figures,
            load_s=load.seconds if load else None,
            load_from_memory=load.is_from_memory if load else None,
            load_timed_by_engine=first.answer.holds_load if load else None,
            end_to_end_s=test.end_to_end_s,
            end_to_end_without_copy_s=first.end_to_end_s,
            end_to_end_is_incomplete=None if test.end_to_end_s is None else test.is_incomplete,
        )
    return figures


def _in_words(step: Step) -> list[str]:
    """What the command `series` says before this test. Only there it can name an address."""
    said = [
        # A version can look like one.
        str(change) if change.name == comparing.ENGINE_VERSION
        else "ModelKnots ran on another computer" if change.name == comparing.COMPUTER
        else _without_address(str(change), f"{change.name} changed")
        for change in step.changes
    ]
    said += [_without_address(f"no longer: {note}", "a note is gone") for note in step.ended_notes]
    said += [_without_address(f"note: {note}", "a new note") for note in step.notes]
    return said


def _without_address(text: str, otherwise: str) -> str:
    return otherwise if ADDRESS.search(text) else text
