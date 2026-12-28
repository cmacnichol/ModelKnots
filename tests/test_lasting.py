"""A run whose results cannot be stored any more: the database went away, or the disk is full. When
the tests have a server, the connection to it is really cut."""

import _thread
import os
import shutil
import sqlite3
import stat
import threading
import time
from contextlib import closing
from urllib.parse import urlsplit

import conftest
import pytest
import test_leftovers
from cable import ANSWER_LOST, LOST, Cable
from fake_modelharbor import NAS, SSD
from keeping import (
    DATABASE,
    FILE,
    SERVER,
    locked_runs,
    on_the_server,
    only_in_a_file,
    only_in_postgresql,
    place,
    section,
)
from past import past_run

from modelknots import lasting, measure, results, storage
from modelknots.results import Results

QWEN, GEMMA, GLM = "Qwen3-30B-4bit", "Gemma-4", "GLM-5-4bit"
FULL = "database or disk is full"
NOT_STORED = "Nothing can be stored from now on: "
NO_FIGURES = "note: the figures for charts are not up to date, but the results are stored: "


class FullDisk:
    """The same as a cable, for a file."""

    def __init__(self, monkeypatch) -> None:
        self.is_cut = False
        self.on_statement = lambda statement: None
        execute = storage.FileStorage.execute

        def on_a_disk(file, statement, values=()):
            if file.where != ":memory:" and not statement.startswith(("SELECT", "ROLLBACK")):
                self.on_statement(statement)
                if self.is_cut:
                    raise storage.StorageFailed("the results file", FULL)
            return execute(file, statement, values)

        monkeypatch.setattr(storage.FileStorage, "execute", on_a_disk)

    def cut(self) -> None:
        self.is_cut = True

    def mend(self) -> None:
        self.is_cut = False


@pytest.fixture(autouse=True)
def in_a_hurry(monkeypatch):
    monkeypatch.setattr(lasting, "AWAY_S", 0.5)
    monkeypatch.setattr(lasting, "ASK_S", 0.05)


@pytest.fixture
def cable(monkeypatch):
    """What the results go through. After `cut` nothing can be stored, until `mend`."""
    if not SERVER:
        yield FullDisk(monkeypatch)
        return
    server = urlsplit(SERVER)
    with Cable.to((server.hostname, server.port)) as cable:
        monkeypatch.setattr(
            conftest, "section", lambda: section(address=f"127.0.0.1:{cable.port}")
        )
        yield cable


stop, copies = test_leftovers.stop, test_leftovers.copies


@pytest.fixture
def copy(start_with, glm):
    """Runs a test of a model that is not on the SSD."""
    return lambda *more, **how: start_with(*more, **({"models": ("glm-5",)} | how))


def is_as_before(glm) -> bool:
    return glm.copies == {NAS: "verified"} and glm.assigned == NAS


# It stays away


def test_the_run_stops_and_shows_what_it_could_not_store(start, omlx, run, cable):
    omlx.on_chat = lambda number: number == 7 and cable.cut()
    began = time.monotonic()

    result = start(models=(QWEN, GEMMA, "Phi-5"))

    assert result.code == 1 and time.monotonic() - began < 5
    assert len(omlx.chats) == 7 and not any(model.loaded for model in omlx.models)
    assert result.out.count(NOT_STORED) == 1 == result.out.count("Making sure that nothing stays")
    assert result.err.startswith("error: ") and " failed (" in result.err
    shown = result.out.partition("Making sure")[2]
    assert "Run       1, " in shown and ", not ended\n" in shown
    assert "Failed    the results could not be stored any more" in shown
    assert "Median of 3" in shown and "Median of 2" in shown and "Phi-5" not in shown
    assert result.line("note:") == (
        "note: run 1 is not stored to its end. Of Gemma-4, default preset, nothing but this output "
        "may have all that was measured"
    )
    cable.mend()
    stored = run("show").out
    assert "Median of 3" in stored and "Median of 1" in stored and ", not ended\n" in stored


@pytest.mark.parametrize(
    "moment",
    ["Waiting for ModelHarbor to copy", "% of glm-5", "The engine lists it", "Loading", "Sample 2",
     "Giving glm-5 back", "Waiting for ModelHarbor to take", "Making sure"],
)
def test_a_copied_model_gets_its_tier_back_and_the_next_run_sees_it(
    copy, start, start_with, omlx, glm, cable, when_it_says, copies, moment
):
    when_it_says(moment, cable.cut)

    result = copy()

    assert result.code == 1 and result.out.count(NOT_STORED) == 1
    assert is_as_before(glm) and not any(model.loaded for model in omlx.models)
    assert result.out.count("Waiting for ModelHarbor to take glm-5 off ssd") == 1
    assert result.out.count("\nnote: ") == 1
    cable.mend()
    after = start_with(models=(QWEN,))
    assert after.code == 0 and "Leftover" not in after.out and len(start.questions) == 1
    assert copies() == [(True, True, False)]


def test_what_was_to_be_undone_after_the_run_is_undone(
    stop, start_with, start, omlx, glm, cable
):
    stop("Copied glm-5")
    omlx.on_chat = lambda number: number == 3 and cable.cut()

    result = start_with(models=(GLM,))

    assert start.questions == [test_leftovers.AFTERWARDS, "Start? [y/N]"]
    assert result.code == 1 and result.out.count(NOT_STORED) == 1
    assert is_as_before(glm) and not any(model.loaded for model in omlx.models)


def kind_of(statement: str) -> str:
    """Without the values, of which there can be any number."""
    return statement.partition(" VALUES ")[0]


@pytest.mark.parametrize(("fate", "tier"), [(LOST, NAS), (ANSWER_LOST, None)])
def test_whatever_cannot_be_stored_first_the_next_run_sees_what_became_of_the_copy(
    copy, start_with, start, omlx, glm, cable, copies, monkeypatch, fate, tier
):
    """`tier` is the assigned one. A disk that is full loses no answer."""
    glm.assigned = tier
    monkeypatch.setattr(lasting, "AWAY_S", 0.05)
    copy()  # This one makes the tables.
    kinds: list[str] = []
    cable.on_statement = lambda statement: kinds.append(kind_of(statement))
    assert copy().code == 0
    assert len(set(kinds)) >= 20

    for kind in dict.fromkeys(kinds):
        lost = []

        def lose(statement, kind=kind, lost=lost):
            if lost:
                cable.cut()
            elif kind_of(statement) == kind:
                lost.append(statement)
                if fate == LOST or not SERVER:
                    cable.cut()
                return fate

        cable.on_statement = lose
        result = copy()

        # Only the figures for charts come after the run is stored to its end.
        is_stored = NO_FIGURES in result.err
        assert lost and result.code == (0 if is_stored else 1), kind
        assert not is_stored or NOT_STORED not in result.out, kind
        assert result.out.count(NOT_STORED) <= 1, kind
        assert glm.copies == {NAS: "verified"} and glm.assigned == tier, kind
        assert not any(model.loaded for model in omlx.models), kind
        cable.on_statement = lambda _: None
        cable.mend()
        after = start_with(models=(QWEN,), answer="n")
        assert "Leftover" not in after.out and start.questions == ["Start? [y/N]"], kind
        assert not after.err and all(
            forgotten or (put_back and taken_off) for put_back, taken_off, forgotten in copies()
        ), kind


def test_ctrl_c_ends_the_waiting(copy, omlx, glm, cable, when_it_says, monkeypatch):
    monkeypatch.setattr(lasting, "AWAY_S", 60)
    omlx.on_chat = lambda number: number == 3 and cable.cut()
    if SERVER:
        when_it_says("Waiting for the database", _thread.interrupt_main)
    began = time.monotonic()

    result = copy(models=("glm-5", QWEN))

    assert result.code == 1 and time.monotonic() - began < 10
    assert is_as_before(glm) and not any(model.loaded for model in omlx.models)
    assert len(omlx.chats) == 3 and "Median of 2" in result.out
    if SERVER:
        assert "interrupted while ModelKnots waited for it: " in result.err


def test_what_was_measured_is_shown_also_when_the_cleaning_up_is_interrupted(
    start, omlx, cable, when_it_says
):
    omlx.on_chat = lambda number: number == 3 and cable.cut()
    when_it_says("Making sure", _thread.interrupt_main)

    result = start()

    assert result.code == 1 and "Median of 2" in result.out
    assert "note: run 1 is not stored to its end" in result.out


def test_a_matchup_stops_too_and_shows_what_it_could_not_store(
    start, run, omlx, studio, cable, monkeypatch
):
    assert start(answer="n").code == 1
    monkeypatch.setattr("builtins.input", lambda _: "y")
    omlx.on_chat = lambda number: number == 7 and cable.cut()

    result = run(
        "matchup", "run", "--side", "studio", QWEN, "--side", "studio", GEMMA,
        "--prompt", "prompt.txt", config=studio,
    )

    assert result.code == 1 and result.err.startswith("error: ")
    assert len(omlx.chats) == 7 and not any(model.loaded for model in omlx.models)
    assert "note: matchup 1 is not stored to its end. Of Gemma-4, default preset" in result.out
    shown = result.out.partition("Matchup   1, ")[2]
    assert "Median of 3" in shown
    assert "failed: the results could not be stored any more" in shown


def test_a_model_that_stays_loaded_is_named_all_the_same(start, omlx, cable, monkeypatch):
    monkeypatch.setattr(measure, "BUSY_S", 0.05)
    phi = omlx.models[2]

    def cut(number):
        if number == 3:
            cable.cut()
            phi.loaded, phi.running = True, 1

    omlx.on_chat = cut

    result = start()

    assert result.code == 1 and NOT_STORED in result.out
    assert f"note: {phi.id}" in result.out


def test_what_is_stored_already_is_not_called_missing(start, cable, when_it_says):
    when_it_says("Making sure", cable.cut)

    assert start().line("note:") == (
        "note: run 1 is not stored to its end. All that was measured is stored"
    )


@only_in_postgresql
def test_a_run_that_is_stored_is_shown_although_nobody_can_read_it_any_more(start, cable):
    def cut(statement):
        if statement.startswith("SELECT run.* FROM run "):
            cable.cut()

    cable.on_statement = cut

    result = start()

    assert result.code == 1 and result.line("Samples") == "Samples 3 valid"
    assert "note:" not in result.out and "not ended" not in result.out and result.err


def test_nobody_waits_for_the_figures_for_charts(start, run, cable, charted, monkeypatch):
    """The next command makes them."""
    monkeypatch.setattr(lasting, "AWAY_S", 60)
    cable.on_statement = lambda statement: (
        cable.cut() if statement.startswith("INSERT INTO figures (") else None
    )
    began = time.monotonic()

    result = start()

    assert result.code == 0 and time.monotonic() - began < 10
    assert result.line("Samples") == "Samples 3 valid" and result.err.startswith(NO_FIGURES)
    assert "Waiting for" not in result.out and "is not stored" not in result.out
    cable.on_statement = lambda _: None
    cable.mend()
    assert charted() == []
    assert run("show").out in result.out
    assert [row.outcome for row in charted()] == ["tested"]


def test_nothing_is_unloaded_when_the_results_go_away_during_the_question(start, omlx, cable):
    omlx.models[1].loaded = True

    def answer():
        cable.cut()
        return "y"

    result = start(answer=answer)

    assert result.code == 1 and omlx.log == [] and omlx.models[1].loaded
    assert result.err.startswith("error: ") and "Run  " not in result.out


@only_in_postgresql
def test_ctrl_c_also_ends_the_wait_for_an_answer_that_never_comes(
    start, omlx, cable, monkeypatch
):
    def go_silent(number):
        if number == 3:
            cable.go_silent()
            threading.Timer(1.5, _thread.interrupt_main).start()

    omlx.on_chat = go_silent
    began = time.monotonic()

    result = start()

    assert result.code == 1 and time.monotonic() - began < 15
    assert "interrupted while ModelKnots waited for it: no answer yet" in result.err
    assert "Median of 2" in result.out and not any(model.loaded for model in omlx.models)


# It is back in a moment


@only_in_postgresql
@pytest.mark.parametrize("fate", [LOST, ANSWER_LOST])
@pytest.mark.parametrize("first", range(0, 9, 2))
def test_after_a_short_interruption_nothing_is_missing_or_stored_twice(
    copy, run, stored, glm, cable, copies, when_it_says, first, fate
):
    seen = []

    def lose(_):
        seen.append(1)
        # What is stored in one piece has fewer parts, so it succeeds the second time.
        return fate if len(seen) % 9 == first else None

    when_it_says("Test 1 of 2", lambda: setattr(cable, "on_statement", lose))

    result = copy(models=("glm-5", QWEN))

    cable.on_statement = lambda _: None
    assert result.code == 0 and cable.connected > 5
    assert "Waiting for the database" not in result.out and "WARNING" not in result.err
    counted = [
        stored(f"SELECT count(*) FROM {table}")[0][0]
        for table in ("run", "test", "sample", "copy", "copied")
    ]
    assert counted == [1, 2, 8, 1, 1] and is_as_before(glm)
    assert stored("SELECT DISTINCT state, reason FROM sample") == [("valid", None)]
    assert copies() == [(True, True, False)]
    assert run("show").out in result.out and ", not ended" not in result.out


@only_in_postgresql
@pytest.mark.parametrize("fate", [LOST, ANSWER_LOST])
@pytest.mark.parametrize("which", range(5))
def test_a_connection_that_is_lost_during_the_question_or_right_after_it_costs_nothing(
    start, stored, cable, locked, which, fate
):
    """`which` statement after the answer is the one that it is lost with."""
    past_run()
    seen = []

    def lose(_):
        seen.append(1)
        return fate if len(seen) == which + 1 else None

    def answer():
        # Whatever has connected before only read something.
        cable.on_statement, cable.connected = lose, 0
        return "y"

    result = start(answer=answer)

    assert result.code == 0 and cable.connected == 1 and result.err == ""
    assert "Waiting for the database" not in result.out
    counted = [stored(f"SELECT count(*) FROM {table}")[0][0] for table in ("run", "test", "sample")]
    assert counted == [2, 2, 8]
    # When the answer with a number gets lost, no run ever has it.
    [(latest,)] = stored("SELECT max(id) FROM run")
    assert locked == [[latest]]


@pytest.fixture
def locked(omlx, tmp_path):
    """The runs that are locked during the first answer."""
    found = []
    omlx.on_chat = lambda number: number == 1 and found.append(locked_runs(tmp_path))
    return found


@only_in_postgresql
def test_a_server_that_starts_again_is_waited_for(start, omlx, run, cable, monkeypatch):
    monkeypatch.setattr(lasting, "AWAY_S", 20)

    def restart(number):
        if number == 3:
            cable.cut()
            threading.Timer(0.5, cable.mend).start()

    omlx.on_chat = restart

    result = start()

    assert result.code == 0 and result.line("Samples") == "Samples 3 valid"
    assert result.out.count("Waiting for the database") == 1 == result.out.count("It is back\n")
    assert run("show").out in result.out


@only_in_postgresql
def test_a_connection_that_only_the_server_still_has_keeps_no_lock(
    copy, glm, cable, monkeypatch, omlx, tmp_path
):
    """It would otherwise be a minute before the server noticed that, and gave the lock back."""
    monkeypatch.setattr("modelknots.postgresql.ANSWER_S", 0.3)
    locked = []

    def look(number):
        if number == 2:
            cable.go_silent()
            cable.connected = 0
        if number == 3:
            locked.extend(locked_runs(tmp_path))

    omlx.on_chat = look

    result = copy()

    assert result.code == 0 and is_as_before(glm)
    assert locked == [1] and cable.connected == 1 and "Waiting for the database" not in result.out


@only_in_postgresql
@pytest.mark.parametrize("still", [True, False])
def test_the_run_stops_when_another_one_took_care_of_its_copy_meanwhile(
    copy, glm, cable, monkeypatch, omlx, still, stored
):
    """`still` is whether that one is still at work."""
    others = []

    def take_over(number):
        if number != 2:
            return
        cable.cut()
        other = Results(place(), create=False)
        others.append(other)
        while not (left := other.copies_left()):
            time.sleep(0.01)
        if not still:
            other.forget_copy(left[0].id)
            other.close()
        cable.mend()

    omlx.on_chat = take_over
    try:
        result = copy()
    finally:
        others[0].close()

    assert result.code == 1 and "another ModelKnots took run 1 for a stopped one" in result.err
    assert is_as_before(glm) and not any(model.loaded for model in omlx.models)
    assert len(omlx.chats) == 2 and "Median of 1" in result.out
    assert stored("SELECT count(*) FROM sample") == [(1,)]


@only_in_postgresql
def test_the_run_stops_when_its_copy_was_forgotten_before_it_knew_of_it(
    copy, harbor, glm, cable, moves
):
    """The other one finds no request in ModelHarbor, because there is none yet."""
    lost = []

    def lose(statement):
        if statement.startswith("INSERT INTO copy (") and not lost:
            lost.append(statement)
            return ANSWER_LOST
        if lost and len(lost) == 1 and statement.startswith("SELECT * FROM copy "):
            lost.append(statement)
            with on_the_server(DATABASE) as db:
                db.execute("UPDATE copy SET forgotten = '2026-12-25T12:00:00+00:00'")
        return None

    cable.on_statement = lose

    result = copy()

    assert len(lost) == 2 and moves() == []
    assert result.code == 1 and "another ModelKnots took run 1 for a stopped one" in result.err


def test_the_end_of_a_test_is_stored_although_ctrl_c_came_right_then(start, stored, monkeypatch):
    if SERVER:
        from modelknots.postgresql import PostgresStorage as Kept
    else:
        Kept = storage.FileStorage
    execute, pressed = Kept.execute, []

    def press(self, statement, values=()):
        if statement.startswith("UPDATE test SET ended") and self.where != ":memory:":
            pressed.append(statement)
            if len(pressed) == 1:
                raise KeyboardInterrupt
        return execute(self, statement, values)

    monkeypatch.setattr(Kept, "execute", press)

    result = start(models=(QWEN, GEMMA))

    assert result.code == 1 and "Nothing can be stored" not in result.out
    assert stored("SELECT ended IS NOT NULL, skip_reason IS NOT NULL FROM test ORDER BY id") == [
        (1, 0), (1, 1)
    ]


@only_in_postgresql
def test_the_lock_is_taken_again_while_a_model_is_copied(
    copy, glm, harbor, cable, when_it_says, tmp_path
):
    """Although nothing is stored then."""
    locked = []

    def look(path):
        if glm.assigned == SSD and glm.copies.get(SSD) != "verified" and not locked:
            locked.extend(locked_runs(tmp_path))

    when_it_says("Waiting for ModelHarbor to copy", cable.drop)
    harbor.on_request = look

    assert copy().code == 0
    assert locked == [1]


@only_in_postgresql
def test_others_who_were_there_only_during_a_sample_are_seen_although_storing_took_long(
    start, omlx, stored, cable, monkeypatch
):
    """The look at them comes before the storing."""
    monkeypatch.setattr(lasting, "AWAY_S", 20)
    phi = omlx.models[2]

    def disturb(number):
        if number == 3:
            phi.loaded = True
            cable.cut()
            threading.Timer(0.5, lambda: (setattr(phi, "loaded", False), cable.mend())).start()

    omlx.on_chat = disturb

    assert start().code == 0
    assert [state for state, in stored("SELECT state FROM sample ORDER BY id")] == [
        "valid", "valid", "invalid", "valid", "valid",
    ]


@only_in_a_file
def test_the_reason_stays_when_sqlite_has_already_undone_what_belongs_together(tmp_path):
    """It does that itself when the disk is full, for example."""
    with (
        closing(storage.FileStorage(tmp_path / FILE.name, create=True)) as file,
        pytest.raises(storage.StorageFailed, match="the disk is full"),
        file.all_or_nothing(),
    ):
        file.execute("ROLLBACK")
        raise storage.StorageFailed("the results file", "the disk is full")


@only_in_a_file
def test_a_file_that_someone_else_writes_to_for_long_is_waited_for(start, run, monkeypatch, omlx):
    monkeypatch.setattr(lasting, "AWAY_S", 20)
    connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3, "connect", lambda *a, **k: connect(*a, **({"timeout": 0.05} | k))
    )
    other = []

    def write(number):
        if number == 2:
            other.append(connect(FILE, isolation_level=None, check_same_thread=False))
            other[0].execute("BEGIN IMMEDIATE")
            threading.Timer(0.5, other[0].close).start()

    omlx.on_chat = write

    result = start()

    assert result.code == 0 and "Waiting for the results file" in result.out
    assert result.line("Samples") == "Samples 3 valid" and run("show").out in result.out


# Before the run


def test_nothing_is_asked_or_undone_when_nothing_can_be_written(
    stop, start_with, start, omlx, glm, cable, moves
):
    stop("Copied glm-5")
    before = moves()
    if SERVER:
        # As on a server that only repeats what another one has.
        with on_the_server("postgres") as server:
            server.execute(f"ALTER DATABASE {DATABASE} SET default_transaction_read_only = on")
    else:
        FILE.chmod(stat.S_IREAD)
        if os.access(FILE, os.W_OK):
            pytest.skip("root may write to any file")
    omlx.log.clear()
    try:
        result = start_with(models=(QWEN,))
    finally:
        if SERVER:
            with on_the_server("postgres") as server:
                server.execute(f"ALTER DATABASE {DATABASE} RESET default_transaction_read_only")
        else:
            FILE.chmod(stat.S_IREAD | stat.S_IWRITE)

    assert result.code == 1 and "cannot be used for results (" in result.err
    assert "read-only" in result.err or "readonly" in result.err
    assert start.questions == [] and moves() == before and omlx.log == []


@pytest.fixture
def reader(monkeypatch):
    """A user of the database, by the config file for it."""
    name = f"{DATABASE}_reader"
    monkeypatch.setenv("MODELKNOTS_TEST_READER", "throwaway")
    with on_the_server(DATABASE) as db:
        db.execute(f"CREATE ROLE {name} LOGIN PASSWORD 'throwaway'")
        yield name, section(user=name, password_env="MODELKNOTS_TEST_READER")
        db.execute(f"DROP OWNED BY {name} CASCADE")
        db.execute(f"DROP ROLE {name}")


@only_in_postgresql
@pytest.mark.parametrize(
    ("allowed", "missing"),
    [
        ([], "permission denied for database"),
        (["USAGE ON SCHEMA modelknots", "SELECT ON ALL TABLES IN SCHEMA modelknots"],
         "permission denied for table matchup"),
        (["USAGE ON SCHEMA modelknots", "SELECT, INSERT ON ALL TABLES IN SCHEMA modelknots"],
         "permission denied for table matchup"),
        (["USAGE ON SCHEMA modelknots",
          "SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA modelknots"],
         "permission denied for sequence"),
        (["USAGE ON SCHEMA modelknots", "USAGE ON ALL SEQUENCES IN SCHEMA modelknots",
          "SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA modelknots"], None),
    ],
)
def test_a_user_who_may_not_write_is_told_before_the_question(
    start, studio, omlx, reader, allowed, missing
):
    name, config = reader
    if allowed:
        past_run()
    with on_the_server(DATABASE) as db:
        for right in allowed:
            db.execute(f"GRANT {right} TO {name}")

    result = start(config=studio + config)

    if missing:
        assert result.code == 1 and missing in result.err and start.asked == 0
        assert omlx.log == []
    else:
        assert result.code == 0, result.err


@only_in_a_file
@pytest.mark.parametrize("is_first", [True, False])
def test_a_disk_without_room_is_noticed_before_the_question(
    start, omlx, monkeypatch, is_first, run
):
    if not is_first:
        past_run()
    monkeypatch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(9, 9, 1_500_000))

    result = start()

    assert result.err == (
        "error: data/modelknots.db cannot be used for results (its disk has only 1.5 MB left)\n"
    )
    assert start.asked == 0 and omlx.log == []
    assert ("no results" in run("show").err) == is_first


@only_in_a_file
def test_a_file_that_really_grows_no_more_ends_the_run_and_keeps_what_it_has(
    start, omlx, run, monkeypatch
):
    """With SQLite's own answer to that."""
    prepare = results.prepare

    def limit(file, *, create):
        prepare(file, create=create)
        [size] = file.execute("PRAGMA page_count")[0]
        file.execute(f"PRAGMA max_page_count = {size + 3}")

    monkeypatch.setattr(results, "prepare", limit)
    omlx.separator = " word" * 50

    result = start()

    assert result.code == 1 and result.err == f"error: the results file failed ({FULL})\n"
    assert not any(model.loaded for model in omlx.models)
    kept = run("show")
    assert kept.code == 0 and ", not ended" in kept.out
