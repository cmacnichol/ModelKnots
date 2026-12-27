"""Jobs: saved, started by hand, and at their set times."""

import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from conftest import to_layout_anywhere
from fake_omlx import Model
from keeping import only_in_a_file, opened, place

from modelknots import jobs, service
from modelknots.jobs import Schedule
from modelknots.problems import Problem
from modelknots.results import Results

QWEN = "Qwen3-30B-4bit"
NOW = datetime.now().astimezone()


@pytest.fixture
def job(run, start, studio):
    """The command, with the simulated oMLX as `studio`. `add` saves one with the usual prompt."""

    def job(action, *more):
        if action == "add":
            more = (*more, "--prompt", "prompt.txt")
        return run("job", action, *more, config=studio)

    return job


@pytest.fixture
def as_if_saved(tmp_path):
    """Lets jobs be there for so long already."""

    def as_if_saved(**ago):
        saved = (datetime.now(UTC) - timedelta(**ago)).isoformat(timespec="seconds")
        with opened(tmp_path) as db:
            db.execute("UPDATE job SET saved = ?", (saved,))

    return as_if_saved


class AtWork:
    """A service that looks at the clock when a test wants it to."""

    def __init__(self) -> None:
        self.said: list[str] = []
        self.service = service.Service(place(), [], self.said.append)
        self.results = Results(place(), create=True)
        assert self.results.jobs.take_charge("swarm-1")

    def look(self) -> None:
        self.service._look(self.results)

    def finish(self) -> None:
        """What it has started, and then looks again."""
        assert self.service.command.wait(60)
        self.look()

    def close(self) -> None:
        if self.service.is_busy:
            self.service.command.stop()
            self.service.command.wait(60)
        self.results.close()


@pytest.fixture
def at_work(run, studio, start):
    found = []

    def at_work() -> AtWork:
        found.append(AtWork())
        return found[-1]

    yield at_work
    for each in found:
        each.close()


def minutes_ago(minutes: float) -> str:
    """A job has no seconds, so it is up to a minute longer ago. One that is still to start needs 0:
    a minute more could be past `jobs.LATE_S` before the service looks."""
    return f"{datetime.now() - timedelta(minutes=minutes):%H:%M}"


# Saving them


def test_a_job_is_saved_listed_shown_and_removed(job):
    saved = job(
        "add", "nightly", "studio", QWEN, "Gemma-4", "--at", "23:00", "--every", "mon,thu",
        "--until", "6:30", "--note", "after the update", "--output-tokens", "256",
    )
    assert (saved.code, saved.out.splitlines()[0]) == (0, "nightly is saved")
    assert "note: no service is at work, so nothing starts it at its time" in saved.out
    assert job("add", "by hand", "studio").out == "by hand is saved\n"

    assert job("list").out.splitlines() == [
        "Service   none is at work, so no job starts by itself",
        "  by hand  studio, every chat model, by hand",
        "  nightly  studio, 2 tests, every mon, thu at 23:00, until 06:30",
    ]
    shown = job("show", "nightly")
    assert shown.under("Tests") == [QWEN, "Gemma-4"]
    assert shown.line("Prompt").startswith("Prompt prompt.txt, 256 tokens out, sha256 ")
    assert shown.line("Starts") == "Starts every mon, thu at 23:00, until 06:30"
    assert shown.line("Note") == "Note after the update"
    assert shown.line("Waits") == "Waits up to 60 minutes while studio is in use"

    assert job("remove", "nightly").out == "nightly is removed. Its runs stay\n"
    gone = job("show", "nightly")
    assert gone.code == 1 and gone.err == "error: there is no job nightly. There are by hand\n"


def test_there_is_none_yet(job):
    assert job("add", "one", "studio").code == 0 and job("remove", "one").code == 0
    assert job("list").out.splitlines()[1] == "There is no job yet"
    assert "there is no job one. There is none yet" in job("start", "one").err


@pytest.mark.parametrize(
    ("more", "why"),
    [
        (("a/b", "studio"), "'a/b' cannot be the name of a job"),
        (("nightly", "laptop"), "there is no provider 'laptop'"),
        (("nightly", "studio", "--at", "23:00"), "23:00 alone does not say on which days"),
        (("nightly", "studio", "--every", "day"), "needs a time too"),
        (("nightly", "studio", "--at", "24:00", "--every", "day"), "'24:00' is no time from"),
        (("nightly", "studio", "--at", "23:00", "--every", "mo"), "'mo' is no day. Name them as"),
        (("nightly", "studio", "--at", "2020-01-01 23:00"), "2020-01-01 23:00 has passed already"),
        (("nightly", "studio", "--at", "soon 23:00"), "'soon 23:00' is no time such as"),
        (
            ("nightly", "studio", "--at", "2099-01-01 23:00", "--every", "day"),
            "does not start every day too",
        ),
    ],
)
def test_what_makes_no_job_is_refused(job, more, why):
    result = job("add", *more)

    assert result.code == 1 and why in result.err


def test_two_jobs_do_not_share_a_name(job):
    job("add", "nightly", "studio")

    assert "there is a job nightly already" in job("add", "nightly", "studio").err


def test_a_job_keeps_its_prompt_when_the_file_changes(job, tmp_path):
    job("add", "one", "studio")
    before = job("show", "one").line("Prompt")
    job("add", "two", "studio")

    (tmp_path / "prompt.txt").write_text("Something else.", encoding="utf-8")

    assert job("show", "one").line("Prompt") == before
    assert "another text is stored as prompt.txt already" in job("add", "three", "studio").err


def test_results_from_before_there_were_jobs_get_them(job, start, run):
    assert start().code == 0
    to_layout_anywhere(11)

    assert job("add", "nightly", "studio").code == 0
    shown = run("show", "1")
    assert shown.code == 0 and "Started" not in shown.out
    assert start().code == 0
    compared = run("compare", "1", "2")
    assert "computer of ModelKnots" not in compared.out


# When they are due


def test_the_next_time_of_a_schedule():
    every = Schedule.read("23:00", "mon,wed")
    monday = datetime(2026, 12, 28, 12).astimezone()

    first = every.after(monday)
    assert (first.date().isoformat(), first.hour) == ("2026-12-28", 23)
    assert every.after(first).date().isoformat() == "2026-12-30"
    assert every.latest(monday, monday + timedelta(days=3)) == every.after(first)
    assert every.latest(monday, monday + timedelta(hours=1)) is None

    once = Schedule.read("2026-12-28 23:00", None)
    assert once.after(monday) == first and once.after(first) is None
    assert Schedule.read(*every.stored) == every and Schedule.read(*once.stored) == once


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="Windows cannot change it for one process")
def test_a_time_is_that_of_the_clock_also_after_summer_time(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    try:
        daily = Schedule.read("02:30", "day")
        saturday = datetime(2027, 3, 27, 12, tzinfo=UTC)
        first = daily.after(saturday)
        second = daily.after(first)
        third = daily.after(second)
        assert [f"{each.astimezone():%d %H:%M}" for each in (second, third)] == [
            "29 02:30", "30 02:30"
        ]
        # There was no 02:30 on that Sunday.
        assert first.astimezone(UTC).date().isoformat() == "2027-03-28"
    finally:
        monkeypatch.undo()
        time.tzset()


def test_the_latest_end_is_the_next_one_after_the_start():
    start = datetime(2026, 12, 28, 23).astimezone()

    assert jobs.next_at(jobs.clock_time("6:00"), start) - start == timedelta(hours=7)
    assert jobs.next_at(jobs.clock_time("23:00"), start) - start == timedelta(days=1)


# By hand


def test_a_job_that_is_started_by_hand_asks_like_every_run(job, start, omlx, run, monkeypatch):
    job("add", "nightly", "studio", QWEN, "--note", "by night", "--output-tokens", "256")
    questions = []
    monkeypatch.setattr("builtins.input", lambda question: questions.append(question) or "n")

    result = job("start", "nightly")
    assert result.code == 1 and "Nothing was started." in result.out and omlx.chats == []
    assert result.line("Job") == "Job nightly"

    monkeypatch.setattr("builtins.input", lambda question: questions.append(question) or "y")
    result = job("start", "nightly")

    assert result.code == 0 and questions == ["Start? [y/N] "] * 2
    shown = run("show")
    assert shown.line("Started").endswith("for the job nightly")
    assert shown.line("Note") == "Note by night" and "256 tokens out" in shown.out
    assert job("show", "nightly").line("So far").endswith("run 1, started by hand: 1 tested")


def test_no_window_can_do_without_the_question(job, at_work, omlx, as_if_saved):
    """Only the service, for a time that it has noticed itself."""
    job("add", "nightly", "studio", QWEN, "--at", minutes_ago(0), "--every", "day")
    assert "there is no start 1" in job("start", "nightly", "--due", "1").err

    as_if_saved(hours=1)
    working = at_work()
    working.results.jobs.look_at_the_clock(datetime.now(UTC))
    working.close()

    result = job("start", "nightly", "--due", "1")
    assert result.code == 1 and "nightly is not due. Nothing was started" in result.err
    assert omlx.chats == []


# Its latest end


def test_no_test_begins_after_the_latest_end(start, omlx, run, monkeypatch):
    soon = datetime.now(UTC) + timedelta(seconds=1)
    monkeypatch.setattr(jobs, "next_at", lambda clock, after: soon)

    def slowly(number):
        while datetime.now(UTC) < soon:
            time.sleep(0.01)

    omlx.on_chat = slowly
    result = start(QWEN, "Gemma-4", "Phi-5", "--until", "06:00", model=None)

    assert result.code == 1
    assert result.line("Until").endswith("No further test begins after that")
    # What was going on is finished.
    assert "4 valid" in result.out or "3 valid" in result.out
    assert result.out.count("the latest end of the run") >= 2
    assert "1 tested, 2 skipped" in run("show").line("Summary")
    assert {model for model, *_ in stored_tests(run)} == {QWEN, "Gemma-4", "Phi-5"}


def stored_tests(run) -> list[tuple]:
    with opened(Path()) as db:
        return db.execute("SELECT model, skip_reason FROM test").fetchall()


# At a set time


def test_the_service_starts_a_job_that_is_due_without_asking(
    job, at_work, as_if_saved, run, omlx, tmp_path
):
    due = datetime.now() - timedelta(minutes=1)
    job("add", "nightly", "studio", QWEN, "--at", f"{due:%H:%M}", "--every", "day")
    as_if_saved(hours=1)
    working = at_work()

    working.look()
    assert "nightly is due" in working.said[0]
    working.finish()

    assert "Start? Yes, because nightly was due at " in "\n".join(working.said)
    assert len(omlx.chats) == 4
    shown = job("show", "nightly")
    assert shown.line("Service").startswith("Service on swarm-1 since ")
    assert shown.line("So far").endswith("run 1: 1 tested")
    assert shown.line("Starts").endswith(f"next {due + timedelta(days=1):%Y-%m-%d %H:%M}")
    assert run("show").line("Started").endswith("for the job nightly")
    # Once is enough.
    working.look()
    assert not working.service.is_busy and working.results.jobs.waiting() == []


def test_a_job_waits_while_the_provider_is_in_use_and_is_skipped_in_the_end(
    job, at_work, as_if_saved, omlx, monkeypatch
):
    omlx.models = [Model(QWEN, loaded=True, running=1)]
    job("add", "nightly", "studio", QWEN, "--at", minutes_ago(0), "--every", "day")
    as_if_saved(hours=1)
    working = at_work()

    working.look()
    working.finish()
    waiting = job("show", "nightly").line("So far")
    assert waiting.endswith(
        f"waiting: {QWEN} is answering a request or loading. Nothing was started"
    )
    first = working.service.command
    working.look()
    assert working.service.command is first  # Not again at once.

    working.service._not_before.clear()
    working.look()
    assert working.service.command is not first
    working.finish()

    monkeypatch.setattr(jobs.Job, "given_up_at", lambda job, due: due)
    working.look()
    assert "skipped: Qwen3-30B-4bit is answering" in job("show", "nightly").line("So far")
    assert "nightly is skipped" in working.said[-1] and omlx.chats == []


def test_a_job_gives_up_after_its_wait_or_at_its_latest_end():
    due = datetime(2026, 12, 28, 23).astimezone()

    def given_up(wait: int, until: str | None) -> timedelta:
        job = jobs.Job(
            "nightly", "studio", (), None, 512, None, None,
            jobs.clock_time(until) if until else None, wait,
        )
        return job.given_up_at(due) - due

    assert given_up(60, None) == timedelta(hours=1)
    assert given_up(600, "06:00") == timedelta(hours=7)
    assert given_up(60, "06:00") == timedelta(hours=1)


def test_a_time_that_passed_without_a_service_is_not_made_up_for(job, at_work, as_if_saved):
    job("add", "nightly", "studio", QWEN, "--at", minutes_ago(10), "--every", "day")
    as_if_saved(days=3)
    working = at_work()

    working.look()

    assert working.service.command is None
    [line] = job("show", "nightly").under("So far")
    assert line.endswith("skipped: no service was at work at that time")


def test_a_job_that_is_removed_while_it_waits_does_not_start(job, at_work, as_if_saved, stored):
    job("add", "nightly", "studio", QWEN, "--at", minutes_ago(0), "--every", "day")
    as_if_saved(hours=1)
    working = at_work()
    working.results.jobs.look_at_the_clock(datetime.now(UTC))
    job("remove", "nightly")

    working.look()

    assert working.service.command is None
    assert stored("SELECT reason FROM job_start") == [("the job was removed",)]


def test_jobs_that_are_due_together_start_one_after_the_other(job, at_work, as_if_saved, stored):
    for name in ("first", "second"):
        job("add", name, "studio", QWEN, "--at", minutes_ago(0), "--every", "day")
    as_if_saved(hours=1)
    working = at_work()

    working.look()
    first = working.service.command
    working.look()
    assert working.service.command is first
    working.finish()
    assert working.service.command is not first
    working.finish()

    assert stored("SELECT job, id FROM run ORDER BY id") == [("first", 1), ("second", 2)]


def test_there_is_only_one_service_at_a_time(at_work):
    working = at_work()

    with closing(Results(place(), create=True)) as other:
        assert not other.jobs.take_charge("swarm-2")
        assert other.jobs.service().computer == "swarm-1"
        working.close()
        assert not other.jobs.service().is_at_work
        assert any(other.jobs.take_charge("swarm-2") or time.sleep(0.05) for _ in range(100))
        assert other.jobs.service().computer == "swarm-2"


# What an earlier run has left


def test_a_job_undoes_at_a_set_time_what_a_job_has_left_and_nothing_else(
    job, at_work, as_if_saved, start_with, with_harbor, glm, harbor, run, stored, tmp_path,
    monkeypatch,
):
    """Nobody is there to answer."""
    monkeypatch.setattr(jobs, "LATE_S", 600)  # for the second round
    assert start_with(models=("glm-5",)).code == 0
    with opened(tmp_path) as db:
        # As if the first run had been killed right after the copy.
        db.execute("UPDATE copy SET put_back = NULL, taken_off = NULL, forgotten = NULL")
    del harbor.moves[1:]
    glm.assigned, glm.copies["ssd"] = "ssd", "verified"
    config = with_harbor()
    run("job", "add", "nightly", "studio", QWEN, "--at", minutes_ago(0), "--every", "day",
        "--prompt", "prompt.txt", config=config)
    as_if_saved(hours=1)
    working = at_work()

    working.look()
    working.finish()
    said = "\n".join(working.said)
    assert "? No, because nobody is there to answer" in said and glm.assigned == "ssd"

    with opened(tmp_path) as db:
        db.execute("UPDATE run SET job = 'nightly' WHERE id = 1")
        db.execute("DELETE FROM job_start")
        db.execute("UPDATE copy SET put_back = NULL, taken_off = NULL, forgotten = NULL")
    working.look()
    working.finish()
    said = "\n".join(working.said)
    assert "? Yes, because a job has left it" in said and glm.assigned == "nas"
    with pytest.raises(Problem):
        working.results.jobs.start(99)


# The whole service


@pytest.fixture
def served(studio, run, tmp_path):
    started = []

    def served() -> subprocess.Popen:
        process = subprocess.Popen(
            [sys.executable, "-m", "modelknots", "serve"],
            cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", env=os.environ | {"PYTHONUNBUFFERED": "1"},
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        started.append(process)
        return process

    yield served
    for process in started:
        process.kill()
        process.communicate()


def until(process: subprocess.Popen, text: str) -> str:
    """Ends the process when it takes too long, because nothing else would end the reading."""
    too_long = threading.Timer(60, process.kill)
    too_long.start()
    lines = []
    try:
        for line in process.stdout:
            lines.append(line)
            if text in line:
                return "".join(lines)
    finally:
        too_long.cancel()
    raise AssertionError(f"{text!r} did not come. This did:\n{''.join(lines)}")


def interrupt(process: subprocess.Popen) -> None:
    process.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM))


def test_stopping_the_service_in_mid_test_leaves_nothing_loaded(
    job, served, as_if_saved, omlx, run
):
    job("add", "nightly", "studio", QWEN, "Gemma-4", "--at", minutes_ago(0), "--every", "day")
    as_if_saved(hours=1)
    omlx.on_chat = lambda number: time.sleep(2)
    process = served()
    until(process, "Test 1 of 2")
    deadline = time.monotonic() + 20
    while not omlx.chats and time.monotonic() < deadline:
        time.sleep(0.02)

    interrupt(process)
    out, _ = process.communicate(timeout=60)

    assert process.returncode == 0, out
    assert "The service ends as soon as the run has cleaned up" in out
    assert not any(model.loaded for model in omlx.models)
    shown = run("show")
    assert "not ended" not in shown.out and "interrupted" in shown.out
    assert "none is at work" in job("list").out


def test_a_second_service_waits_for_the_first(served, job):
    job("add", "one", "studio")
    first = served()
    assert "It has 1 job" in until(first, "The service is at work on ")
    second = served()
    until(second, "another service has the jobs, on ")

    interrupt(first)
    first.communicate(timeout=30)

    until(second, "The service is at work on ")
    interrupt(second)
    second.communicate(timeout=30)
    assert (first.returncode, second.returncode) == (0, 0)


@only_in_a_file
def test_the_service_makes_the_results_when_there_are_none(served, run, studio, tmp_path):
    assert run("models", "studio", config=studio).code == 0
    process = served()

    assert "It has no job yet" in until(process, "The service is at work on ")
    assert (tmp_path / "data" / "modelknots.db").exists()
