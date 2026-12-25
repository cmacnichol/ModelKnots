"""Where a model was copied from, how long that took, and what results with and without a copy say
about each other."""

import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from conftest import Result, to_layout
from fake_modelharbor import NAS, SSD, Artifact, Job
from past import INVALID, QWEN, Past, artifact, failed, past_run, skipped

from modelknots import cli, copying
from modelknots.judging import VALID
from modelknots.modelharbor import Copied, CopiedModel, Origin

GLM, ARCHIVE = "GLM-5-4bit", "archive"
GB = 1_000_000_000
AWAY = (503, b"", {})


@pytest.fixture
def glm(harbor, omlx):
    """A model that is only on a colder tier."""
    harbor.omlx, harbor.log = omlx, omlx.log
    harbor.artifacts[0].assigned = SSD
    model = Artifact(
        8, "glm-5", f"someone/{GLM}", "89abcdef" * 5, copies={NAS: "verified"}, assigned=NAS
    )
    harbor.artifacts.append(model)
    return model


@pytest.fixture
def copy(start_with, glm, monkeypatch):
    """Runs a test of it."""
    monkeypatch.setattr(copying, "FIGURES_S", 0.05)
    return lambda **how: start_with(**({"models": ("glm-5",)} | how))


@pytest.fixture
def stored(tmp_path):
    def stored(what: str) -> list[tuple]:
        with closing(sqlite3.connect(tmp_path / "data" / "modelknots.db")) as db:
            return db.execute(what).fetchall()

    return stored


@pytest.fixture
def times(stored):
    """The time of the copy and the one spent waiting for it."""
    def times() -> tuple[float | None, float | None]:
        [found] = stored("SELECT copy_s, waited_s FROM copy")
        return found

    return times


def models(stored) -> list[tuple]:
    return stored("SELECT alias, source_tier, source_role, bytes FROM copied ORDER BY id")


def took(*jobs: Job) -> float:
    [job] = [job for job in jobs if job.op == "copy"]
    return (job.finished - job.started).total_seconds()


def seconds(line: str) -> float:
    return float(re.search(r"([\d,.]+) s", line)[1].replace(",", ""))


def is_listed(harbor) -> bool:
    return (GLM, 8) in harbor.engines[0].models


# What a run stores and shows


def test_a_copy_is_a_part_of_the_end_to_end_time(copy, run, harbor, stored, times):
    harbor.steps = 30

    assert copy().code == 0

    copy_s, waited_s = times()
    assert copy_s == pytest.approx(took(*harbor.jobs)) and copy_s > 0.2
    assert models(stored) == [("glm-5", NAS, "ready", 17 * GB)]
    shown = run("show")
    assert shown.line("Origin") == "Origin copied"
    assert shown.under("Copied") == ["glm-5, 17.0 GB, from nas (ready tier)"]
    speed = 17 / copy_s
    assert re.fullmatch(
        rf"Copy {copy_s:.2f} s (longest, )?reported by ModelHarbor, 17\.0 GB at {speed:,.2f} GB/s",
        shown.line("Copy"),
    )
    parts = ("Copy", "Load", "Time to first token", "Generation")
    # The row of the table with the speeds has the same name as one of the parts.
    end_to_end = Result(0, shown.out[shown.out.index("End to end") :].partition("\n\n")[0], "")
    assert seconds(end_to_end.line("End to end")) == pytest.approx(
        sum(seconds(end_to_end.line(part)) for part in parts), abs=0.03
    )
    assert end_to_end.line("Waiting") == (
        f"Waiting {waited_s:.2f} s for the copy, not in the end-to-end time"
    )


def test_what_the_copy_waits_for_is_not_in_its_time(copy, harbor, glm, times):
    harbor.others_first, harbor.lists_new = 40, False
    asked, looks = [], []

    def look(path):
        if path == "/api/moves" and not asked:
            asked.append(harbor.now())
        if glm.copies.get(SSD) == "verified":
            looks.append(harbor.now())
        if len(looks) == 40:
            # The engine notices the model late.
            harbor.lists_new = harbor.engines[0].awaits_refresh = True

    harbor.on_request = look

    assert copy().code == 0

    [job] = [job for job in harbor.jobs if job.op == "copy"]
    copy_s, waited_s = times()
    before, after = job.started - asked[0], looks[39] - job.finished
    assert copy_s == pytest.approx(took(job))
    assert min(before, after) > timedelta(seconds=0.1)
    assert waited_s >= (before + after).total_seconds()


@pytest.mark.parametrize("off", [timedelta(days=-3), timedelta(0), timedelta(minutes=5)])
def test_the_clock_of_modelharbor_may_be_wrong(copy, harbor, times, off):
    harbor.clock_is_off = off

    assert copy().code == 0

    copy_s, waited_s = times()
    assert copy_s == pytest.approx(took(*harbor.jobs))
    assert 0 <= waited_s < 60


def test_the_tier_is_the_one_that_it_really_came_from(copy, run, harbor, glm, stored):
    harbor.roles[ARCHIVE], harbor.route = "archive", ARCHIVE
    glm.copies[ARCHIVE] = "verified"

    result = copy()

    assert "from nas to ssd" in result.under("Copies")[0]
    assert models(stored) == [("glm-5", ARCHIVE, "archive", 17 * GB)]
    assert run("show").under("Copied") == ["glm-5, 17.0 GB, from archive (archive tier)"]


def test_a_copy_of_unknown_size_has_no_speed(copy, run, glm, stored):
    glm.bytes = None

    assert copy().code == 0

    assert models(stored) == [("glm-5", NAS, "ready", None)]
    shown = run("show")
    assert shown.under("Copied") == ["glm-5, size unknown, from nas (ready tier)"]
    assert shown.line("Copy").endswith("reported by ModelHarbor")


def test_an_earlier_copy_of_the_same_model_does_not_count(copy, harbor, glm, stored, times):
    long_ago = harbor.now() - timedelta(days=7)
    harbor.jobs.append(Job(
        1, "copy", glm, SSD, "done", source=ARCHIVE, attempts=1, started=long_ago,
        finished=long_ago + timedelta(seconds=0.5),
    ))

    def look(path):
        # Someone had it downloaded instead.
        for job in harbor.jobs[1:]:
            if job.op == "copy" and job.state == "done":
                job.op = "download"

    harbor.on_request = look

    assert copy().code == 0
    assert times() == (None, None)
    assert models(stored) == [("glm-5", None, None, None)]


def test_a_job_that_waited_for_an_approval_before_the_run_counts(copy, harbor, glm, times):
    """The move approves what a rule of ModelHarbor had only proposed."""
    glm.assigned, glm.is_wanted = None, True
    job = Job(1, "copy", glm, SSD, "proposed", source=NAS, rule="demand")
    harbor.jobs.append(job)

    assert copy().code == 0
    assert times()[0] == pytest.approx(took(job))


# What cannot be told


def is_stored_as_not_known(times, shown: Result, why: str) -> None:
    assert times() == (None, None)
    assert shown.line("Copy") == f"Copy not known {why}"
    assert shown.line("End to end").endswith(" s incomplete")
    assert shown.line("Waiting") == "Waiting not known for the copy, not in the end-to-end time"
    assert "longest" not in shown.out


def test_a_copy_that_was_begun_twice_has_no_time(copy, run, harbor, stored, times):
    """ModelHarbor keeps only when it began first, so the time would hold what lay between."""
    harbor.releases = 1

    assert copy().code == 0

    is_stored_as_not_known(times, run("show"), "ModelHarbor began it 2 times, and only says when "
                                               "it did first")
    assert models(stored) == [("glm-5", NAS, "ready", 17 * GB)]


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        ({"detail": "finished after the lease ran out"},
         "ModelHarbor says about its end: finished after the lease ran out"),
        ({"started": None}, "ModelHarbor does not say when it began"),
        ({"started": "later"}, "by ModelHarbor's clock it ended before it began"),
        ({"started": "long before"},
         "by ModelHarbor's clock it took longer than ModelKnots waited for it"),
    ],
)
def test_a_time_that_cannot_be_right_is_not_taken(copy, run, harbor, times, changed, why):
    moved = {"later": timedelta(hours=1), "long before": timedelta(hours=-1)}

    def look(path):
        for job in harbor.jobs:
            if job.op == "copy" and job.state == "done":
                for name, value in changed.items():
                    value = job.finished + moved[value] if value in moved else value
                    setattr(job, name, value)

    harbor.on_request = look

    assert copy().code == 0
    is_stored_as_not_known(times, run("show"), why)


def test_a_modelharbor_that_is_away_for_a_moment_is_asked_again(copy, harbor, monkeypatch, times):
    monkeypatch.setattr(copying, "FIGURES_S", 3)
    asked = []

    def look(path):
        harbor.answers = None
        if is_listed(harbor) and path.startswith("/api/jobs") and len(asked) < 3:
            asked.append(path)
            harbor.answers = AWAY

    harbor.on_request = look

    assert copy().code == 0
    assert times()[0] == pytest.approx(took(*harbor.jobs)) and len(asked) == 3


def test_a_modelharbor_that_stays_away_does_not_end_the_test(copy, run, harbor, omlx, times):
    def look(path):
        is_away = is_listed(harbor) and path.startswith("/api/jobs") and not omlx.chats
        harbor.answers = AWAY if is_away else None

    harbor.on_request = look

    assert copy().code == 0
    is_stored_as_not_known(
        times, run("show"),
        f"ModelHarbor at {harbor.address} answered /api/jobs?limit=200 with status 503",
    )
    assert run("show").under("Copied") == ["glm-5, size unknown, from an unknown tier"]


def test_results_from_before_this_was_recorded_stay_readable(copy, run, tmp_path):
    assert copy().code == 0
    to_layout(9, tmp_path / "data" / "modelknots.db")

    shown = run("show")

    assert shown.code == 0, shown.err
    assert shown.under("Copied") == ["glm-5, size unknown, from an unknown tier"]
    assert shown.line("Copy") == "Copy not known it was not recorded"
    assert shown.line("End to end").endswith(" s incomplete")
    assert copy().code == 0


def test_a_model_that_was_there_already_has_no_copy(copy, run):
    assert copy(models=(QWEN,)).code == 0

    shown = run("show").out

    assert not re.search("^ *(Copied|Copy|Waiting) ", shown, re.MULTILINE)
    assert "incomplete" not in shown


def test_a_test_that_ended_within_the_copy_names_none(copy, run, monkeypatch):
    def said(line):
        if line.startswith("Waiting for ModelHarbor to copy"):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_say", said)

    assert copy().code == 1

    shown = run("show").out
    assert "interrupted" in shown
    assert not re.search("^ *(Copied|Copy|Waiting) ", shown, re.MULTILINE)


def test_a_test_that_failed_after_the_copy_says_what_it_took(copy, run, omlx, times):
    omlx.load_fails[GLM] = (507, "not enough memory")

    assert copy().code == 1

    shown = run("show")
    assert f"Copy {times()[0]:.2f} s reported by ModelHarbor, 17.0 GB at" in shown.line("Copy")
    assert shown.line("End to end") == "End to end -"


# What comes along


@pytest.fixture
def draft(harbor, glm):
    """The model needs it."""
    needed = Artifact(
        9, "glm-5-draft", "someone/GLM-5-draft", "1" * 40, role="draft", bytes=2 * GB,
        copies={ARCHIVE: "verified"},
    )
    harbor.roles[ARCHIVE] = "archive"
    # Then the draft model has that tier too, and goes back to it.
    glm.assigned, glm.copies[ARCHIVE] = ARCHIVE, "verified"
    harbor.artifacts.append(needed)
    glm.needs = ["glm-5-draft"]
    return needed


def test_a_draft_model_that_was_copied_along_is_counted_and_named(
    copy, run, harbor, draft, stored, times
):
    assert copy().code == 0

    assert models(stored) == [
        ("glm-5", NAS, "ready", 17 * GB), ("glm-5-draft", ARCHIVE, "archive", 2 * GB)
    ]
    first, second = [job for job in harbor.jobs if job.op == "copy"]
    assert first.finished <= second.started  # One agent does one after the other.
    assert times()[0] == pytest.approx(took(first) + took(second))
    shown = run("show")
    assert shown.under("Copied") == [
        "glm-5, 17.0 GB, from nas (ready tier)", "glm-5-draft, 2.0 GB, from archive (archive tier)"
    ]
    assert " 19.0 GB at " in shown.line("Copy")


def test_what_is_copied_at_the_same_time_counts_once(copy, harbor, draft, times):
    harbor.agents, harbor.steps = 2, 20

    assert copy().code == 0

    first, second = [job for job in harbor.jobs if job.op == "copy"]
    assert second.started < first.finished
    whole = max(first.finished, second.finished) - min(first.started, second.started)
    assert times()[0] == pytest.approx(whole.total_seconds())
    assert times()[0] < took(first) + took(second)


def test_a_copy_within_the_time_of_another_one_adds_nothing(copy, harbor, glm, draft, times):
    second = replace(draft, id=10, alias="glm-5-head", repo="someone/GLM-5-head", copies={
        ARCHIVE: "verified"
    })
    harbor.artifacts.append(second)
    glm.needs = ["glm-5-draft", "glm-5-head"]
    spans = {"glm-5-draft": (0, 0.5), "glm-5-head": (0.1, 0.2), "glm-5": (0.3, 0.4)}

    def look(path):
        if glm.copies.get(SSD) == "verified":
            for job in harbor.jobs:
                if job.op == "copy" and job.state == "done":
                    began, ended = spans[job.artifact.alias]
                    job.started = datetime(2026, 12, 25, tzinfo=UTC) + timedelta(seconds=began)
                    job.finished = job.started + timedelta(seconds=ended - began)

    harbor.on_request = look

    assert copy().code == 0
    assert times()[0] == pytest.approx(0.5)


def test_between_two_copies_it_waits(copy, harbor, draft, times):
    def look(path):
        first, *others = [job for job in harbor.jobs if job.op == "copy"] or [None]
        if others and others[0].state == "done" and first.finished < others[0].started:
            first.finished = first.started

    harbor.on_request = look

    assert copy().code == 0

    _, second = [job for job in harbor.jobs if job.op == "copy"]
    assert times()[0] == pytest.approx(took(second))


def test_without_the_time_of_the_draft_model_the_copy_has_none(copy, run, harbor, draft, times):
    def look(path):
        for job in harbor.jobs:
            if job.artifact is draft and job.state == "done":
                job.attempts = 2

    harbor.on_request = look

    assert copy().code == 0

    is_stored_as_not_known(times, run("show"), "glm-5-draft: ModelHarbor began it 2 times, and "
                                               "only says when it did first")


def test_a_draft_model_that_was_there_already_is_not_named(copy, harbor, draft, stored):
    draft.copies[SSD] = "verified"
    harbor.artifacts[0].needs = ["glm-5-draft"]  # That one is assigned to the SSD.

    assert copy().code == 0
    assert [name for name, *_ in models(stored)] == ["glm-5"]


# Beside other results. These tests have exact times


COPY = Copied((CopiedModel("qwen3-30b", NAS, "ready", 17 * GB),), 142.0, 31.2, None)
UNKNOWN = replace(COPY, seconds=None, waited_s=None, unknown_because="it was begun twice")
COPIED = Past(copy=COPY, artifact=replace(artifact(), origin=Origin.COPIED))
NOT_KNOWN = replace(COPIED, copy=UNKNOWN)
AGAIN = replace(COPIED, copy=None, preset="fast")
"""Another preset of the model, for which nothing had to be copied any more."""


@pytest.fixture
def compare(run):
    def compare(first="1", second="2") -> Result:
        result = run("compare", first, second)
        assert result.code == 0, result.err
        return result

    return compare


def table(shown: Result) -> list[str]:
    """The lines of a series from its first test on, with single spaces and without the dates."""
    lines = shown.out[shown.out.index("\n  Run ") :].strip("\n").splitlines()[1:]
    return [re.sub(r" \d{4}-\d\d-\d\d \d\d:\d\d", "", " ".join(line.split())) for line in lines]


def part_about(shown: Result, test: str) -> Result:
    parts = shown.out.partition("\n\nSummary ")[0].split("\n\nModel     ")
    [part] = [part for part in parts if part.startswith(test)]
    return Result(0, f"Model     {part}", "")


@pytest.mark.parametrize(("elapsed_s", "waited_s"), [(173.2, 31.2), (141.5, 0)])
def test_the_waiting_time_is_what_the_copy_leaves_of_the_whole(elapsed_s, waited_s):
    """The two clocks may count a little differently."""
    copied = replace(COPY, waited_s=None).within(elapsed_s)

    assert (copied.seconds, copied.waited_s) == (142.0, pytest.approx(waited_s))


def test_the_parts_add_up_with_the_copy_first(run):
    past_run(COPIED)

    shown = run("show").out

    assert shown[shown.index("End to end") :].partition("\n\n")[0].splitlines() == [
        "End to end             145.30 s",
        "  Copy                 142.00 s  longest, reported by ModelHarbor, 17.0 GB at 0.12 GB/s",
        "  Load                 1.50 s  3.0 GB at 2.00 GB/s, not loaded when the run began, right "
        "after the copy, so a part may have come from memory",
        "  Time to first token  0.70 s",
        "  Generation           1.10 s",
        "Waiting                31.20 s  for the copy, not in the end-to-end time",
    ]


def test_a_load_that_is_known_to_come_from_memory_needs_no_doubt(run):
    past_run(replace(COPIED, load_s=0.25))

    load = run("show").line("Load")

    assert ", from memory, since " in load and "right after the copy" not in load


def test_an_incomplete_time_that_is_also_unverified_says_both(run):
    past_run(replace(NOT_KNOWN, verdicts=(INVALID, VALID, VALID, VALID)))

    assert run("show").line("End to end") == "End to end 3.30 s incomplete, invalid"


def test_another_preset_says_that_the_copy_was_for_an_earlier_test(run):
    past_run(COPIED, AGAIN)

    shown = part_about(run("show"), f"{QWEN}, fast")

    assert shown.under("Copied") == [
        f"for an earlier test of this run, {QWEN}, default preset, so the end-to-end time below "
        "does not hold the copy"
    ]
    assert shown.line("End to end") == "End to end 3.30 s"
    assert not re.search("^ *(Copy|Waiting) ", shown.out, re.MULTILINE)


def test_a_test_with_a_copy_of_its_own_does_not_point_to_another_one(run):
    past_run(COPIED, replace(COPIED, preset="fast"))

    shown = part_about(run("show"), f"{QWEN}, fast")

    assert shown.under("Copied") == ["qwen3-30b, 17.0 GB, from nas (ready tier)"]


@pytest.mark.parametrize("preset", ["default", "fast"])
def test_a_copied_model_without_any_copy_in_its_run_is_incomplete(run, preset):
    past_run(replace(AGAIN, preset="default"), AGAIN)

    shown = part_about(run("show"), f"{QWEN}, {preset}")

    assert shown.line("Copy") == "Copy not known it was not recorded"
    assert shown.line("End to end") == "End to end 3.30 s incomplete"
    assert shown.under("Copied") == ["what, and from where, was not recorded"]


def test_the_summary_marks_each_kind_of_end_to_end_time(run):
    memory = {"load_s": 0.25}
    past_run(
        COPIED, AGAIN, Past("Gemma-4", artifact=None, **memory),
        replace(NOT_KNOWN, model="Phi-5"), replace(COPIED, model="GLM", **memory),
    )

    summary = run("show").out.partition("\nSummary ")[2].splitlines()[2:]

    totals = [re.search(r"preset +([\d.]+ s\S*) ", line)[1] for line in summary[:5]]
    assert totals == ["145.30 s+", "3.30 s^", "2.05 s*", "3.30 s?", "144.05 s*+"]
    assert [line.strip() for line in summary[5:]] == [
        "* with a load from memory",
        "+ with the copy. A part of the load right after it may have come from memory",
        "? incomplete, because nobody can tell how long the copy took",
        "^ without the copy, which was for an earlier test of the run",
    ]


def test_compare_says_which_time_holds_a_copy(run, compare):
    past_run()
    past_run(COPIED)

    shown = compare()

    assert shown.line("Copy") == "Copy none 142.00 s reported by ModelHarbor"
    assert shown.line("from") == "from nas"
    assert shown.line("Load") == "Load 1.50 s 1.50 s right after the copy in the second"
    assert shown.line("End to end") == "End to end 3.30 s 145.30 s with a copy in the second"
    assert shown.line("Generation tokens/s").endswith("no clear difference")
    assert compare("2", "1").line("End to end").endswith(" with a copy in the first")
    past_run(replace(COPIED, copy=replace(COPY, models=(CopiedModel("qwen3-30b", ARCHIVE),))))
    assert compare("2", "3").line("End to end").endswith(" with a copy in both")
    assert compare("2", "3").line("from") == "from nas from archive"


def test_compare_says_when_a_time_lacks_its_copy(run, compare):
    past_run(COPIED)
    past_run(NOT_KNOWN)

    shown = compare()

    assert shown.line("Copy") == "Copy 142.00 s not known reported by ModelHarbor"
    assert shown.line("End to end") == (
        "End to end 145.30 s 3.30 s with a copy in the first, incomplete in the second"
    )
    assert shown.under("Unknown") == ["in the second: how long the copy took"]


def test_compare_says_when_the_copy_was_for_an_earlier_test(run, compare):
    past_run(COPIED, AGAIN)

    shown = compare(f"1/{QWEN}", f"1/{QWEN}:fast")

    assert shown.line("Copy") == (
        "Copy 142.00 s for an earlier test reported by ModelHarbor"
    )
    assert shown.line("End to end") == (
        "End to end 145.30 s 3.30 s with a copy in the first, without its copy in the second"
    )


def test_compare_keeps_its_note_about_a_load_from_memory(run, compare):
    past_run()
    past_run(replace(COPIED, load_s=0.25))

    shown = compare()

    assert shown.line("Load") == "Load 1.50 s from memory"
    assert shown.line("End to end").endswith(
        " s with a copy in the second, with a load from memory in the second"
    )


def test_compare_names_no_copy_when_there_was_none(run, compare):
    past_run()
    past_run()

    assert "copy" not in compare().out.lower()


def test_a_copy_before_an_invalid_first_answer_is_in_no_end_to_end_time(run, compare):
    past_run()
    past_run(replace(NOT_KNOWN, verdicts=(INVALID, VALID, VALID, VALID)))

    shown = compare()

    assert shown.line("End to end") == "End to end 3.30 s -"
    assert "Unknown" not in shown.out


def test_a_series_marks_the_time_with_a_copy(run):
    past_run()
    past_run(COPIED)
    past_run(NOT_KNOWN)

    shown = run("series", QWEN)

    assert table(shown) == [
        "1 1,000 2,000.0 511.0 0.50 s 1.50 s 3.30 s 3 valid",
        "2 1,000 2,000.0 511.0 0.50 s 1.50 s 145.30 s+ 3 valid",
        "3 1,000 2,000.0 511.0 0.50 s 1.50 s 3.30 s? 3 valid",
        "+ with the copy. A part of the load right after it may have come from memory",
        "? incomplete, because nobody can tell how long the copy took",
    ]
    assert shown.under("Unknown") == ["how long the copy took in run 3"]


def test_a_series_marks_a_time_whose_copy_was_for_an_earlier_test(run):
    past_run(COPIED, AGAIN)

    assert table(run("series", f"{QWEN}:fast")) == [
        "1 1,000 2,000.0 511.0 0.50 s 1.50 s 3.30 s^ 3 valid",
        "^ without the copy, which was for an earlier test of the run",
    ]


def test_a_series_explains_no_mark_that_it_does_not_show(run):
    past_run(COPIED)
    past_run(failed(copy=UNKNOWN))
    past_run(replace(NOT_KNOWN, error="the engine is gone"))
    past_run(skipped())

    shown = run("series", QWEN)

    assert "?" not in shown.out
    assert shown.under("Unknown") == ["decisions of the engine in runs 2, 3"]
