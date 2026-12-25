"""What a run does about a model that an earlier run had copied for a test, and that is still on the
SSD because ModelKnots or its computer stopped."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from datetime import datetime

import pytest
from conftest import to_layout
from fake_modelharbor import NAS, SSD, Job, Move
from fake_omlx import Model
from serving import NOBODY

from modelknots import cli, copying, measure, modelharbor
from modelknots.providers.omlx import Omlx

QWEN, GLM = "Qwen3-30B-4bit", "GLM-5-4bit"
ARCHIVE = "archive"
RESULTS = "data/modelknots.db"
TOKEN_ENV = "MODELHARBOR_TEST_TOKEN"
GIVE_BACK = "Assign glm-5 to nas again? [y/N]"
DISMISS = "Dismiss it? [y/N]"
AFTERWARDS = "Assign glm-5 to nas again after this run? [y/N]"
WITHDRAW = "Withdraw that request? [y/N]"
START = "Start? [y/N]"
BEFORE = (
    "Before that its assigned tier was nas. Once it is nas again, ModelHarbor takes the model off "
    "ssd"
)
WAITS = "Waiting for ModelHarbor, up to"
BY_ITSELF = "ModelHarbor takes it off by itself as soon as it can"

COPYING = "Waiting for ModelHarbor to copy"
"""Right before ModelHarbor is asked."""
SENDING = "sending the request"
"""The answer never comes, and the request may still arrive."""
PART_OF_IT = "% of glm-5"
COPIED = "Copied glm-5"
TESTING = "Sample 2"
LOADS_QWEN = f"load {QWEN} with 0 loaded, 0 bytes"


class Killed(BaseException):
    pass


@pytest.fixture
def stop(start_with, glm, monkeypatch, capsys):
    """Tests the model, and ModelKnots is killed when it is about to say this. `sent` holds what
    was then on its way to ModelHarbor."""

    def stop(moment, **how):
        with monkeypatch.context() as patched:
            say, killed = cli._say, []

            def said(line):
                if moment in line:
                    killed.append(line)
                    raise Killed
                say(line)

            def while_alive(where, name):
                """Whoever is killed does not tidy up either."""
                does = getattr(where, name)
                patched.setattr(where, name, lambda *a, **k: None if killed else does(*a, **k))

            def send(_, artifact, tier, note, *, assign):
                stop.sent = {"artifact": artifact, "tier": tier, "note": note, "assign": assign}
                killed.append(SENDING)
                raise Killed

            patched.setattr(cli, "_say", said)
            if moment == SENDING:
                patched.setattr(modelharbor.ModelHarbor, "_move", send)
            while_alive(copying.CopyForTest, "put_back")
            while_alive(copying.CopyForTest, "wait_until_taken_off")
            while_alive(measure, "_clear")
            while_alive(measure, "_leave_empty")
            with pytest.raises(Killed):
                start_with(models=("glm-5",), **how)
        capsys.readouterr()

    return stop


@pytest.fixture
def again(start_with, start):
    """The next run, which tests another model unless told otherwise."""

    def again(*more, answers=(), **how):
        left = list(answers)
        if answers:
            how["answer"] = lambda: left.pop(0)
        result = start_with(*more, **({"models": (QWEN,)} | how))
        assert not left
        return result

    return again


@pytest.fixture
def copies(tmp_path):
    """What is remembered of each copy: whether it was put back, taken off and forgotten."""

    def copies() -> list[tuple[bool, bool, bool]]:
        with closing(sqlite3.connect(tmp_path / RESULTS)) as db:
            rows = db.execute("SELECT put_back, taken_off, forgotten FROM copy ORDER BY id")
            return [tuple(value is not None for value in row) for row in rows]

    return copies


def is_as_before(glm) -> bool:
    return glm.copies == {NAS: "verified"} and glm.assigned == NAS


def notes(result) -> list[str]:
    """Before the run and once more at its end, which can be hours later."""
    return [line for line in result.out.splitlines() if line.startswith("note: ")]


def first_line(result) -> str:
    """Without the time in it."""
    line = result.under("Leftover")[0]
    before, bracket, rest = line.partition("(")
    datetime.strptime(rest[:16], "%Y-%m-%d %H:%M")
    return f"{before}(then{rest[16:]}" if bracket else line


# What it asks


@pytest.mark.parametrize("moment", [PART_OF_IT, COPIED, TESTING])
def test_what_a_stopped_run_left_gets_its_tier_back(
    stop, again, start, harbor, glm, moves, copies, moment
):
    stop(moment)
    assert glm.assigned == SSD

    result = again()

    assert start.questions == [GIVE_BACK, START]
    assert first_line(result) == (
        "glm-5, 17.0 GB, is assigned to ssd. Run 1 had it assigned there for a test (then) and did "
        "not undo that"
    )
    assert result.under("Leftover")[1:] == [BEFORE]
    assert result.code == 0 and "3 valid" in result.out
    assert moves() == [(8, SSD), (8, NAS)]
    for _ in range(9):
        harbor._work()  # It takes off a loaded model only once the run has unloaded it.
    assert is_as_before(glm)
    again()
    assert start.questions == [START] and copies() == [(True, True, False)]


def test_on_no_it_stays_and_the_next_run_asks_again(stop, again, start, glm, moves, copies):
    stop(COPIED)

    result = again(answers="ny")

    assert "glm-5 stays as it is. The next run asks again\n" in result.out
    assert result.code == 0 and "3 valid" in result.out
    assert glm.assigned == SSD and glm.copies[SSD] == "verified"
    assert moves() == [(8, SSD)] and copies() == [(False, False, False)]
    again(answers="nn")
    assert start.questions == [GIVE_BACK, START]


def test_nothing_is_changed_before_the_answer(stop, again, harbor, omlx, glm):
    stop(TESTING)
    seen = []

    def answer():
        seen.append((glm.assigned, [each.id for each in omlx.models if each.loaded]))
        return "n"

    harbor.received.clear()

    assert again(answer=answer).out.endswith("Nothing was started.\n")
    assert seen == [(SSD, [GLM])] * 2
    assert {method for method, _ in harbor.received} == {"GET"}


def test_a_run_that_does_not_start_has_still_given_it_back(stop, again, glm):
    stop(COPIED)

    assert again(answers="yn").code == 1
    assert is_as_before(glm)


def test_nobody_to_answer_means_no(stop, again, glm):
    stop(COPIED)

    def answer():
        raise EOFError

    assert "The next run asks again" in again(answer=answer).out
    assert glm.assigned == SSD


# What is no longer remembered


@pytest.mark.parametrize("chosen", [ARCHIVE, None])
def test_a_tier_that_the_user_chose_meanwhile_stays(
    stop, again, start, harbor, glm, moves, copies, chosen
):
    stop(COPIED)
    harbor.roles[ARCHIVE] = "archive"
    glm.assigned = chosen

    result = again()

    assert start.questions == [START] and "Leftover" not in result.out
    assert glm.assigned == chosen and moves() == [(8, SSD)]
    assert copies() == [(False, False, True)]
    # Also when they want it on the SSD after all.
    glm.assigned = SSD
    again()
    assert start.questions == [START]


def test_a_model_that_is_off_the_ssd_already_is_not_named(stop, again, start, glm, copies):
    stop(COPIED)
    glm.assigned = NAS
    del glm.copies[SSD]

    assert "Leftover" not in again().out
    assert start.questions == [START]
    assert copies() == [(True, True, False)]


def test_a_model_that_was_assigned_again_since_is_not_modelknots_own(
    stop, again, start, harbor, glm, copies
):
    """Such as by a ModelKnots with another results file."""
    stop(COPIED)
    for tier in (NAS, SSD):
        harbor.moves.append(Move(len(harbor.moves) + 1, glm, tier, "someone's", "done"))

    assert "Leftover" not in again().out
    assert start.questions == [START] and glm.assigned == SSD
    assert copies() == [(False, False, True)]


def test_a_one_time_move_since_changes_nothing(stop, again, start, harbor, glm):
    stop(COPIED)
    harbor.moves.append(Move(2, glm, SSD, "of a front door", "done", assign=False))

    again()
    assert start.questions == [GIVE_BACK, START] and is_as_before(glm)


def test_a_model_that_left_the_library_is_not_named(stop, again, start, glm, copies):
    stop(COPIED)
    glm.assigned, glm.removed = None, "removing"

    assert "Leftover" not in again().out
    assert start.questions == [START] and copies() == [(False, False, True)]


@pytest.mark.parametrize("wanted_by_the_user", [False, True])
def test_a_request_that_was_never_sent_left_nothing(
    stop, again, start, glm, copies, monkeypatch, wanted_by_the_user
):
    stop(COPYING)
    monkeypatch.setattr(copying, "SETTLE_S", 0)
    glm.assigned = SSD if wanted_by_the_user else NAS

    assert "Leftover" not in again().out
    assert start.questions == [START]
    assert glm.assigned == (SSD if wanted_by_the_user else NAS)
    assert copies() == [(False, False, True)]


def test_a_request_that_may_still_arrive_is_not_forgotten(
    stop, again, harbor, glm, copies, monkeypatch
):
    stop(SENDING)
    monkeypatch.setattr(copying, "SETTLE_S", 60)

    assert "Leftover" not in again().out
    assert copies() == [(False, False, False)]
    harbor._ask(stop.sent)
    assert again(answers="yy").code == 0
    assert is_as_before(glm)


# A request that waits for the user


@pytest.fixture
def waiting(stop, harbor):
    """The stopped run left a request that ModelHarbor wants an approval for."""
    harbor.mode = "propose"
    stop("it wants your approval for the copy")


def test_a_request_that_still_waits_is_withdrawn(waiting, again, start, harbor, glm, copies):
    result = again()

    assert start.questions == [WITHDRAW, START]
    assert first_line(result) == (
        "glm-5, 17.0 GB: run 1 asked ModelHarbor to assign it to ssd for a test (then), and that "
        "still waits for your approval"
    )
    assert result.under("Leftover")[1:] == ["Its assigned tier was nas then"]
    assert [move.state for move in harbor.moves] == ["cancelled"]
    assert is_as_before(glm) and "note:" not in result.out
    assert copies() == [(True, True, False)]


def test_a_request_that_the_user_declined_is_not_named(waiting, again, start, harbor, copies):
    harbor.moves[0].state = "cancelled"

    assert "Leftover" not in again().out
    assert start.questions == [START] and copies() == [(False, False, True)]


def test_a_request_that_is_approved_at_the_question_is_asked_about_anew(
    waiting, again, start, harbor, glm
):
    def answer():
        if start.questions == [WITHDRAW]:
            harbor.mode = "auto"
            harbor.approve(harbor.moves[0])
        return "n" if start.questions[-1] == GIVE_BACK else "y"

    result = again(answer=answer)

    assert start.questions == [WITHDRAW, GIVE_BACK, START]
    assert glm.assigned == SSD and result.code == 0


def test_a_tier_that_changes_during_the_question_stays(stop, again, start, harbor, glm, moves):
    stop(COPIED)
    harbor.roles[ARCHIVE] = "archive"

    def answer():
        glm.assigned = ARCHIVE
        return "y"

    assert again(answer=answer).code == 0
    assert start.questions == [GIVE_BACK, START]
    assert glm.assigned == ARCHIVE and moves() == [(8, SSD)]


def test_the_run_goes_by_what_is_loaded_after_the_question(stop, again, start, omlx):
    stop(COPIED)

    def answer():
        if start.asked == 1:
            omlx.models[0].loaded = True
        return "y"

    assert again(answer=answer).line("Unloads") == f"Unloads {QWEN}"


def test_the_way_back_may_wait_for_the_user_too(stop, again, start, harbor, glm, impatient):
    stop(COPIED)
    harbor.mode = "propose"

    result = again()

    waits = (
        "note: glm-5 is still assigned to ssd. ModelHarbor wants your approval before it gives it "
        "back to nas"
    )
    assert notes(result) == [waits, waits] and result.code == 0
    # Nothing is left to ask then.
    result = again()
    assert start.questions == [START]
    assert result.under("Leftover")[1:] == [
        "ModelHarbor waits for your approval to assign it to nas again"
    ]
    assert [move.state for move in harbor.moves] == ["done", "pending"]
    assert notes(result) == [waits]
    harbor.approve(harbor.moves[1])
    result = again()
    assert result.under("Leftover")[1:] == [
        "Its assigned tier is nas again, and ModelHarbor takes it off by itself as soon as it can"
    ]
    assert is_as_before(glm) and notes(result) == []


def test_it_names_another_request_that_would_be_withdrawn(stop, again, harbor, glm):
    stop(COPIED)
    harbor.moves.append(Move(2, glm, ARCHIVE, "the user's"))

    result = again()

    assert result.under("Leftover")[1:] == [
        BEFORE,
        "ModelHarbor then withdraws the request to bring it to archive, which waits for your "
        "approval",
    ]
    assert harbor.moves[1].state == "cancelled" and is_as_before(glm)


def test_the_tier_may_have_another_name_by_now(stop, again, start, harbor, glm, copies):
    stop(COPIED)
    harbor.roles = {"fast" if name == SSD else name: role for name, role in harbor.roles.items()}
    for model in harbor.artifacts:
        model.copies = {"fast" if tier == SSD else tier: how for tier, how in model.copies.items()}
        model.assigned = "fast" if model.assigned == SSD else model.assigned
    harbor.moves[0].tier = "fast"

    result = again()

    assert "glm-5, 17.0 GB, is assigned to fast." in result.out
    assert start.questions == [GIVE_BACK, START]
    assert is_as_before(glm) and copies() == [(True, True, False)]


# When nobody can tell


@pytest.mark.parametrize("why", ["older", "many"])
def test_when_nobody_can_tell_who_assigned_it_the_question_says_so(
    stop, again, start, harbor, glm, tmp_path, monkeypatch, why
):
    stop(COPIED)
    if why == "older":
        to_layout(9, tmp_path / RESULTS)
    else:
        monkeypatch.setattr(modelharbor, "REQUESTS", 3)
        harbor.moves += [
            Move(number, harbor.artifacts[0], NAS, None, "cancelled") for number in (2, 3, 4)
        ]

    result = again()

    assert start.questions == [GIVE_BACK, START]
    assert first_line(result) == (
        "glm-5, 17.0 GB, is assigned to ssd. Run 1 was about to have it assigned there for a test "
        "(then), but nobody can tell whether it did"
    )
    assert result.under("Leftover")[1:] == [
        BEFORE, "Say no if you have assigned it to ssd yourself"
    ]
    assert is_as_before(glm)


def test_without_an_answer_it_says_what_is_left_and_goes_on(stop, again, start, harbor, glm):
    stop(COPIED)
    harbor.answers = (503, b"", {})

    result = again()

    assert result.code == 0 and "3 valid" in result.out
    assert start.questions == [START]
    assert first_line(result) == (
        "glm-5, 17.0 GB, may still be assigned to ssd. Run 1 was to have it assigned there for a "
        "test (then)"
    )
    assert result.under("Leftover")[1:] == [
        "Before that its assigned tier was nas",
        f"Nothing can be done about it now: ModelHarbor at {harbor.address} answered "
        "/api/moves?limit=1000 with status 503",
    ]
    harbor.answers = None
    again()
    assert start.questions == [GIVE_BACK, START]


def test_a_modelharbor_without_an_answer_is_asked_only_once(stop, again, harbor, tmp_path):
    stop(COPIED)
    with closing(sqlite3.connect(tmp_path / RESULTS)) as db:
        named = (
            "test_id, modelharbor, bytes, tier, tier_before, asked, goes_back_to, brings, "
            "request_note"
        )
        db.execute(
            f"INSERT INTO copy ({named}, artifact, alias) SELECT {named}, 9, 'phi-5' FROM copy"
        )
        db.commit()
    harbor.answers = (503, b"", {})
    before = len(harbor.received)

    result = again()

    assert "glm-5, 17.0 GB, may still be" in result.out
    assert "phi-5, 17.0 GB, may still be" in result.out
    asked = [path for _, path in harbor.received[before:]]
    assert len([path for path in asked if path.startswith("/api/moves")]) == 1


@pytest.mark.parametrize("configured", ["another", "none"])
def test_another_modelharbor_is_not_asked(stop, start, harbor, studio, glm, configured):
    stop(COPIED)
    other = f"\nmodelharbor:\n  address: {NOBODY}\n" if configured == "another" else ""
    asked = len(harbor.received)

    answers = ["n", "y"]
    result = start(models=(QWEN,), config=studio + other, answer=lambda: answers.pop(0))

    assert start.questions == [DISMISS, START] and result.code == 0
    assert len(harbor.received) == asked and glm.assigned == SSD
    assert result.under("Leftover")[1:] == [
        "Before that its assigned tier was nas",
        "Nothing can be done about it now: the config file does not name the ModelHarbor at "
        f"{harbor.address}",
        "Once you dismiss it, no run names it or offers to undo it any more, even when the config "
        "file names that ModelHarbor again",
    ]
    assert "glm-5 stays as it is. The next run asks again" in result.out


@pytest.mark.parametrize("assigned", [NAS, None])
def test_what_is_left_at_a_modelharbor_that_is_gone_can_be_dismissed(
    stop, again, start, harbor, studio, glm, moves, copies, assigned
):
    glm.assigned = assigned
    stop(COPIED)
    asked, sent = len(harbor.received), moves()

    result = start(models=(QWEN,), config=studio)

    assert start.questions == [DISMISS, START] and result.code == 0
    assert copies() == [(False, False, True)]
    assert "stays as it is" not in result.out
    result = start(models=(QWEN,), config=studio)
    assert start.questions == [START] and "Leftover" not in result.out
    # Nor when it is there again.
    assert len(harbor.received) == asked
    result = again()
    assert start.questions == [START] and "Leftover" not in result.out
    assert moves() == sent and glm.copies[SSD] == "verified"


def test_only_what_is_left_at_a_modelharbor_that_is_gone_can_be_dismissed(
    stop, again, start, harbor, copies
):
    """One that does not answer now may do so for the next run."""
    stop(COPIED)
    harbor.answers = (503, b"", {})

    result = again()

    assert start.questions == [START] and "may still be assigned to ssd" in result.out
    assert copies() == [(False, False, False)]


def test_nothing_is_asked_about_what_a_modelharbor_that_is_gone_had_yet_to_take_off(
    stop, start, studio, copies
):
    """It got its tier back, and the rest was up to that ModelHarbor."""
    stop("Waiting for ModelHarbor to take glm-5 off")

    result = start(models=(QWEN,), config=studio)

    assert start.questions == [START] and "Leftover" not in result.out
    assert copies() == [(True, False, False)]


# The admin token


def test_a_variable_without_the_token_does_not_keep_a_run_from_starting(
    stop, again, start, glm, monkeypatch
):
    stop(COPIED)
    monkeypatch.delenv(TOKEN_ENV, raising=False)

    result = again(key_env=TOKEN_ENV)

    assert start.questions == [START] and result.code == 0
    assert result.under("Leftover")[1:] == [
        "Before that its assigned tier was nas",
        f"Nothing can be done about it now: {TOKEN_ENV}, the variable with the key of ModelHarbor, "
        "is not set",
    ]
    assert glm.assigned == SSD


@pytest.mark.parametrize("waits", [False, True])
def test_a_wrong_token_is_not_waited_for(stop, again, harbor, glm, waits):
    if waits:
        harbor.mode = "propose"
    stop("it wants your approval for the copy" if waits else COPIED)
    harbor.token = "another"

    result = again()

    assert result.code == 0 and WAITS not in result.out
    why = (
        f"ModelHarbor at {harbor.address} wants its admin token. Put it in an environment "
        "variable, and name that as key_env under modelharbor in the config file"
    )
    note = (
        f"note: ModelHarbor still has the request to assign glm-5 to ssd. Withdraw it there: {why}"
        if waits else
        f"note: glm-5 is still assigned to ssd. Assign it to nas in ModelHarbor again: {why}"
    )
    assert notes(result) == [note, note]
    assert len(harbor.asked) == 1
    harbor.token = None
    assert again(answers="yy").code == 0
    assert is_as_before(glm)


# What was put back but is still there


@pytest.fixture
def given_back(stop, glm):
    """The earlier run gave it its tier back, but did not see its copy leave."""
    stop("Waiting for ModelHarbor to take glm-5 off")
    assert glm.assigned == NAS and glm.copies[SSD] == "verified"


def test_a_copy_that_only_waits_for_modelharbor_is_named_without_a_question(
    given_back, again, start, harbor, glm, copies
):
    harbor.blocks["remove"] = "no agent reaches ssd"

    result = again()

    assert first_line(result) == "glm-5, 17.0 GB, is still on ssd, for a test of run 1 (then)"
    assert result.under("Leftover")[1:] == [
        "Its assigned tier is nas again, and ModelHarbor takes it off by itself as soon as it can "
        "(now: no agent reaches ssd)"
    ]
    # Once more at the end, which can be hours later.
    assert notes(result) == [
        "note: glm-5 is still on ssd: no agent reaches ssd. ModelHarbor takes it off by itself as "
        "soon as it can"
    ]
    assert start.questions == [START] and copies() == [(True, False, False)]
    del glm.copies[SSD]
    assert "Leftover" not in again().out
    assert copies() == [(True, True, False)]


def test_a_removal_that_failed_is_named(given_back, again, start, harbor, glm, copies):
    harbor.fails["remove"] = "a file is locked"
    for _ in range(9):
        harbor._work()

    result = again()

    assert start.questions == [START] and result.code == 0
    assert first_line(result) == "glm-5, 17.0 GB, is still on ssd, for a test of run 1 (then)"
    assert result.under("Leftover")[1:] == [
        "Its assigned tier is nas again, but ModelHarbor could not take it off: a file is locked. "
        "Have it retry that job there"
    ]
    assert copies() == [(True, False, False)]


def test_a_tier_given_back_right_before_the_stop_is_not_asked_about(
    given_back, again, start, harbor, copies, tmp_path
):
    """ModelHarbor had done it, and that was not stored yet. It has no report about the engine."""
    with closing(sqlite3.connect(tmp_path / RESULTS)) as db:
        db.execute("UPDATE copy SET put_back = NULL")
        db.commit()
    harbor.blocks["remove"] = "in use"
    harbor.engines[0].status = "stale"

    assert "Leftover" in again(models=(), model=None).out
    assert start.questions == [START] and copies() == [(True, False, False)]


@pytest.mark.parametrize("chosen", [SSD, None])
def test_a_copy_that_the_user_wants_there_is_forgotten(
    given_back, again, start, glm, copies, chosen
):
    glm.assigned = chosen

    assert "Leftover" not in again().out
    assert start.questions == [START] and copies() == [(True, False, True)]


# While it is loaded


def test_a_loaded_model_is_given_back_without_a_long_wait(stop, again, harbor, omlx, glm):
    stop(TESTING)
    loaded = []

    def look(path):
        if glm.assigned == NAS and not loaded:
            loaded.append([model.id for model in omlx.models if model.loaded])

    harbor.on_request = look

    result = again()

    assert loaded == [[GLM]]  # Nothing is unloaded before the user has agreed to the run.
    assert result.line("note:") == f"note: glm-5 is still on ssd: in use. {BY_ITSELF}"
    assert WAITS not in result.out and result.code == 0
    assert glm.assigned == NAS


def test_a_model_on_its_way_off_is_not_tested_unless_named(stop, again, omlx, glm):
    stop(TESTING)

    result = again(models=(), model=None)

    assert f"  1  {QWEN}, default preset\n  2  Gemma-4, default preset\n" in result.out
    assert f"  {GLM}, default preset" not in result.out and result.code == 0


def test_a_model_that_was_given_back_before_is_not_tested_unless_named(
    given_back, again, start, harbor, omlx, glm
):
    harbor.blocks["remove"] = "in use"
    omlx.models.append(Model(GLM))
    harbor.engines[0].models.append((GLM, 8))

    result = again(models=(), model=None)

    assert f"  {GLM}, default preset" not in result.out and result.code == 0
    assert result.under("Leftover") == [
        "glm-5, 17.0 GB, is still on ssd. ModelHarbor takes it off by itself, so this run does not "
        "test it"
    ]
    result = again(models=(GLM,))
    assert f"  1  {GLM}, default preset\n" in result.out
    assert result.under("Leftover") == [
        "glm-5, 17.0 GB, is still on ssd. ModelHarbor takes it off by itself, so this may be "
        "during its test"
    ]


# When ModelHarbor gets to it only during the run


@pytest.fixture
def disturbed(harbor, omlx):
    """What oMLX was asked to load or to answer while ModelHarbor was removing a model."""
    found = []

    def look(path):
        is_removing = any(job.op == "remove" and job.state == "running" for job in harbor.jobs)
        if is_removing and (path.endswith("/load") or "chat/completions" in path):
            found.append(path)

    omlx.on_request = look
    return found


@pytest.fixture
def remove_now(harbor, glm):
    """ModelHarbor gets to what it was held back from."""

    def remove_now():
        harbor.blocks.clear()
        harbor.jobs.append(Job(len(harbor.jobs) + 1, "remove", glm, SSD, "running"))

    return remove_now


def test_a_model_that_was_loaded_is_gone_before_the_run_loads_another(
    stop, again, harbor, glm, copies, disturbed, monkeypatch
):
    monkeypatch.setattr(copying, "ASK_S", 0.01)
    stop(TESTING)
    harbor.steps = 12

    result = again()

    assert result.code == 0 and is_as_before(glm) and disturbed == []
    assert harbor.log.index("remove glm-5") < harbor.log.index(LOADS_QWEN)
    assert copies() == [(True, True, False)]
    # Only before the run, when it was still loaded.
    assert result.line("note:").startswith("note: glm-5 is still on ssd: in use")
    assert result.out.index("note:") < result.out.index("Tests ")


def test_a_model_that_stays_after_all_does_not_hold_up_the_run(
    stop, again, harbor, glm, impatient, copies
):
    stop(TESTING)
    harbor.blocks["remove"] = "the front door has it"

    result = again()

    assert result.code == 0 and copies() == [(True, False, False)]
    end = result.out[result.out.index("End to end") :]
    assert f"note: glm-5 is still on ssd: the front door has it. {BY_ITSELF}" in end
    assert result.out.count("Waiting for ModelHarbor to take glm-5 off ssd") == 2


@pytest.mark.parametrize("moment", ["Test 1", "Sample 2"])
def test_a_removal_for_an_earlier_run_disturbs_no_result(
    given_back, again, run, harbor, glm, copies, when_it_says, remove_now, moment
):
    harbor.blocks["remove"] = "the front door has it"
    when_it_says(moment, remove_now)

    result = again()

    assert result.code == 0 and copies() == [(True, True, False)] and is_as_before(glm)
    invalid = "ModelHarbor was copying or removing glm-5 at the same time" in run("show").out
    assert invalid == (moment == "Sample 2")
    if moment == "Test 1":
        assert harbor.log.index("remove glm-5") < harbor.log.index(LOADS_QWEN)


def test_a_removal_for_an_earlier_run_is_not_waited_for_when_it_does_not_begin(
    given_back, again, harbor
):
    harbor.blocks["remove"] = "the front door has it"

    result = again()

    assert result.code == 0 and "Waiting for ModelHarbor" not in result.out
    assert len(notes(result)) == 1


# When it is what the run tests


@pytest.mark.parametrize("name", ["glm-5", GLM, f"{GLM}:fast"])
def test_a_model_that_this_run_tests_goes_back_only_afterwards(
    stop, again, run, start, omlx, glm, moves, copies, name
):
    stop(TESTING)
    omlx.models[-1].profiles = {"fast": True}
    during = []
    omlx.on_chat = lambda number: during.append(glm.assigned)

    result = again(models=(name,))

    assert start.questions == [AFTERWARDS, START]
    assert result.under("Leftover")[1:] == [
        BEFORE, "This run tests it, so it goes back only after that"
    ]
    assert result.code == 0 and "3 valid" in result.out
    assert during == [SSD] * 4
    assert moves() == [(8, SSD), (8, NAS)] and is_as_before(glm)
    assert copies() == [(True, True, False)]
    assert run("show").line("Origin") == "Origin local"


def test_it_goes_back_after_ctrl_c_too(stop, again, glm, monkeypatch):
    stop(TESTING)
    say = cli._say

    def said(line):
        if "Sample 1" in line:
            raise KeyboardInterrupt
        say(line)

    monkeypatch.setattr(cli, "_say", said)

    assert again(models=(GLM,)).code == 1
    assert is_as_before(glm)


def test_a_last_ctrl_c_says_what_is_left(stop, again, glm, copies, monkeypatch):
    stop(TESTING)
    left, say = ["Sample 1", "Giving glm-5 back"], cli._say

    def said(line):
        if left and left[0] in line:
            left.pop(0)
            raise KeyboardInterrupt
        say(line)

    monkeypatch.setattr(cli, "_say", said)

    result = again(models=(GLM,))

    assert result.line("note:") == (
        "note: glm-5 is still assigned to ssd. Assign it to nas in ModelHarbor again: ModelKnots "
        "was stopped before that"
    )
    assert "stays as it is" not in result.out and copies() == [(False, False, False)]


def test_ctrl_c_before_the_run_says_what_is_left(stop, again, harbor, glm, monkeypatch):
    stop(COPIED)
    say = cli._say

    def said(line):
        if "Giving glm-5 back" in line:
            raise KeyboardInterrupt
        say(line)

    monkeypatch.setattr(cli, "_say", said)

    result = again()

    assert result.code == 1 and "Provider" not in result.out
    assert result.line("note:").startswith("note: glm-5 is still assigned to ssd.")


def test_a_provider_that_does_not_answer_is_found_out_first(stop, again, start, omlx, studio, glm):
    stop(COPIED)
    down = studio.replace(omlx.address, NOBODY)

    result = start(models=(QWEN,), config=down)

    assert result.code == 1 and "did not answer" in result.err
    assert start.questions == [] and result.out == ""


def test_the_only_model_of_a_provider_goes_back_only_afterwards(
    stop, again, start, harbor, omlx, glm, monkeypatch
):
    stop(TESTING)
    look = Omlx.look

    def fixed(self):
        snapshot = look(self)
        only = tuple(model for model in snapshot.models if model.id == GLM)
        return replace(snapshot, models=only, is_fixed=True)

    monkeypatch.setattr(Omlx, "look", fixed)

    result = again(models=(), model=None)

    assert start.questions == [AFTERWARDS, START] and glm.assigned == NAS
    # Nobody can unload it, so there is nothing to wait for.
    assert result.line("note:") == f"note: glm-5 is still on ssd: in use. {BY_ITSELF}"
    assert WAITS not in result.out


def test_on_no_a_model_that_this_run_tests_stays(stop, again, glm):
    stop(TESTING)

    result = again(models=(GLM,), answers="ny")

    assert result.code == 0 and "3 valid" in result.out
    assert glm.assigned == SSD


def test_a_run_that_does_not_start_does_not_give_back_what_it_would_test(stop, again, glm, copies):
    stop(TESTING)

    result = again(models=(GLM,), answers="yn")

    assert result.out.endswith(
        "Nothing was started.\nglm-5 stays as it is. The next run asks again\n"
    )
    assert glm.assigned == SSD and copies() == [(False, False, False)]


def test_a_model_that_may_be_the_tested_one_goes_back_only_afterwards(
    stop, again, start, harbor, glm
):
    stop(COPIED)
    harbor.engines[0].status = "stale"

    result = again()

    assert start.questions == [AFTERWARDS, START]
    assert result.under("Leftover")[1:] == [
        BEFORE,
        "It goes back only after this run, because nobody can tell whether the run tests it: "
        "ModelHarbor has no current report about this engine (stale)",
    ]
    assert result.code == 0 and glm.assigned == NAS


def test_a_model_that_was_still_being_copied_is_copied_again_for_its_test(
    stop, again, start, run, harbor, glm, moves
):
    harbor.steps = 30
    stop(PART_OF_IT)

    result = again(models=("glm-5",))

    assert start.questions == [GIVE_BACK, START]
    assert result.code == 0 and "3 valid" in result.out
    assert moves() == [(8, SSD), (8, NAS)] * 2 and is_as_before(glm)
    assert run("show").line("Origin") == "Origin copied"


# A newer revision, and several copies


def test_a_copy_that_was_replaced_meanwhile_is_forgotten(
    given_back, again, start, harbor, glm, copies
):
    harbor.update(glm)

    assert "Leftover" not in again().out
    assert start.questions == [START] and copies() == [(True, False, True)]


def test_a_newer_revision_gets_the_tier_back(stop, again, harbor, glm, moves, impatient):
    stop(COPIED)
    newer = harbor.update(glm)

    assert again().code == 0
    assert moves() == [(8, SSD), (9, NAS)] and newer.assigned == NAS


def test_only_the_latest_of_two_copies_counts(
    stop, again, start, harbor, glm, moves, copies, tmp_path
):
    """Between them the user chose another tier, and ModelHarbor could not be asked."""
    harbor.roles[ARCHIVE] = "archive"
    glm.copies[ARCHIVE] = "verified"
    stop(COPIED)
    harbor.moves.append(Move(2, glm, SSD, "the second", "done"))
    with closing(sqlite3.connect(tmp_path / RESULTS)) as db:
        db.execute(
            "INSERT INTO copy (test_id, modelharbor, artifact, alias, tier, tier_before, asked, "
            "goes_back_to, brings, request_note) SELECT test_id, modelharbor, artifact, alias, "
            "tier, 'archive', asked, 'archive', brings, 'the second' FROM copy"
        )
        db.commit()

    assert again().code == 0
    assert start.questions == ["Assign glm-5 to archive again? [y/N]", START]
    assert moves() == [(8, SSD), (8, ARCHIVE)] and glm.assigned == ARCHIVE
    assert copies() == [(False, False, True), (True, True, False)]


# A run that is still going on


CHILD = """
import sys
from modelknots import cli, copying
copying.ASK_S = 0.05
sys.exit(cli.main(sys.argv[1:]))
"""


@pytest.fixture
def window(tmp_path, with_harbor, again, glm):
    """Starts the same command in another process, and waits until it says this."""
    started = []

    def window(until):
        again(answer="n")  # Writes the config file.
        asked = [sys.executable, "-c", CHILD, "run", "studio", "glm-5", "--prompt", "prompt.txt"]
        process = subprocess.Popen(
            asked, cwd=tmp_path, env=dict(os.environ), text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        started.append(process)
        process.stdin.write("y\n")
        process.stdin.flush()
        lines = []
        for line in process.stdout:
            lines.append(line)
            if until in line:
                return process
        raise AssertionError("".join(lines))

    yield window
    for process in started:
        process.kill()
        process.communicate()


def beside(tmp_path) -> list[str]:
    return sorted(path.name for path in (tmp_path / "data").iterdir())


def test_a_run_that_is_still_going_on_is_not_taken_for_a_stopped_one(
    window, again, run, start, harbor, glm, moves, tmp_path, copies
):
    harbor.stuck = True
    first = window(COPYING)
    while glm.copies.get(SSD) != "transferring":
        harbor._work()

    result = again()

    assert start.questions == [START] and "Leftover" not in result.out
    assert result.code == 0 and "3 valid" in result.out
    assert glm.assigned == SSD and moves() == [(8, SSD)]
    assert run("show").code == 0
    assert beside(tmp_path) == ["modelknots.db", "modelknots.db-run1"]

    first.kill()
    first.wait()
    harbor.stuck = False
    result = again()

    assert start.questions == [GIVE_BACK, START]
    assert is_as_before(glm) and result.code == 0
    assert copies() == [(True, True, False)]
    assert beside(tmp_path) == ["modelknots.db"]


def test_a_run_leaves_no_lock_behind(start_with, glm, tmp_path):
    assert start_with(models=("glm-5",)).code == 0
    assert beside(tmp_path) == ["modelknots.db"]


def test_what_another_window_takes_care_of_is_not_asked_about_twice(
    stop, again, start, glm, start_with
):
    stop(COPIED)
    asked_there = []

    def answer():
        assert "Nothing was started." in start_with(models=(QWEN,), answer="n").out
        asked_there.extend(start.questions)
        return "y"

    again(answer=answer)

    assert asked_there == [START]
    assert is_as_before(glm)


def test_reading_commands_change_nothing(stop, run, harbor, glm, copies):
    stop(COPIED)
    asked = len(harbor.received)

    assert run("show").code == 0 and run("series", "glm-5").code == 0

    assert len(harbor.received) == asked and copies() == [(False, False, False)]


@pytest.mark.parametrize("assigned", [NAS, None])
def test_what_is_still_copied_after_a_no_disturbs_no_result(
    stop, again, harbor, glm, wrongly_valid, assigned
):
    glm.assigned = assigned
    harbor.steps = 60
    stop(PART_OF_IT)

    result = again(answers="ny")

    assert "3 valid" in result.out and wrongly_valid() == []
    assert "Waiting for ModelHarbor, which is copying or removing glm-5\n" in result.out
    assert glm.copies[SSD] == "verified" and notes(result) == []


@pytest.mark.parametrize("why", ["this run tests it too", "nobody knows its name"])
def test_a_removal_that_is_going_on_already_disturbs_no_result(
    given_back, again, harbor, omlx, glm, wrongly_valid, why
):
    for model in omlx.models:
        model.loaded = False
    harbor.steps = 60
    harbor.jobs.append(Job(50, "remove", glm, SSD, "running", rule="policy"))
    if why == "nobody knows its name":
        harbor.engines[0].status = "stale"

    again(models=(QWEN,) if harbor.engines[0].status == "stale" else (QWEN, GLM))

    assert wrongly_valid() == [] and SSD not in glm.copies


@pytest.mark.parametrize("assigned", [NAS, None])
def test_a_way_back_that_is_approved_during_the_run_disturbs_no_result(
    stop, again, harbor, glm, impatient, monkeypatch, when_it_says, copies, wrongly_valid, assigned
):
    glm.assigned = assigned
    stop(COPIED)
    harbor.mode = "propose"
    again()
    monkeypatch.setattr(copying, "WAIT_S", 5)
    harbor.steps = 60

    def approve():
        harbor.approve(harbor.moves[-1])
        for _ in range(3):
            harbor._work()

    when_it_says("Sample 1", approve)

    result = again()

    assert "3 valid, 1 invalid" in result.out and wrongly_valid() == []
    assert SSD not in glm.copies and notes(result) == [] and copies() == [(True, True, False)]


def test_a_removal_that_the_user_has_tried_again_disturbs_no_result(
    given_back, again, harbor, glm, when_it_says, copies, wrongly_valid
):
    harbor.fails["remove"] = "a file is locked"
    for _ in range(9):
        harbor._work()

    def retry():
        harbor.fails.clear()
        harbor.steps = 60
        [job] = harbor.jobs[1:]
        job.state, job.detail, job.done = "running", None, 0

    when_it_says("Sample 1", retry)

    result = again()

    assert "3 valid, 1 invalid" in result.out and wrongly_valid() == []
    assert notes(result) == [] and copies() == [(True, True, False)]


def test_a_request_that_ends_because_of_this_is_named_when_the_question_could_not(
    stop, again, harbor, glm, when_it_says
):
    """It came only during the run."""
    stop(TESTING)
    harbor.roles["fast"] = "ready"

    def ask():
        harbor.mode = "propose"
        harbor._ask({"artifact": 8, "tier": "fast", "assign": True, "note": "mine"})
        harbor.mode = "auto"

    when_it_says("Sample 1", ask)

    result = again(models=(GLM,))

    assert is_as_before(glm) and harbor.moves[1].state == "cancelled"
    assert notes(result) == [
        "note: ModelHarbor withdrew a request to bring glm-5 to fast, which waited for your "
        "approval, because glm-5 got its tier back. Ask for that again if you want it"
    ]
