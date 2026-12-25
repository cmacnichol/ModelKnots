"""Taking the results of a file over into the database that the config file names."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from conftest import to_layout
from fake_modelharbor import NAS, SSD, Move
from keeping import (
    DATABASE,
    NAME,
    locked_runs,
    on_the_server,
    only_in_postgresql,
    opened,
    place,
)
from past import (
    GEMMA,
    NEW,
    QWEN,
    UNVERIFIED,
    VALID,
    Past,
    artifact,
    failed,
    past_run,
    seen,
    skipped,
)

from modelknots import comparing, results, taking_over
from modelknots.choosing import Choice
from modelknots.config import ProviderConfig
from modelknots.modelharbor import Brought, Copied, CopiedModel, Copyable, Loan
from modelknots.prompt import Prompt
from modelknots.providers.base import Snapshot
from modelknots.results import Results
from modelknots.storage import FileStorage

MINE = Path("mine.db")
TABLES = ("run", "test", "sample", "copy", "copied")
CONFIG = "providers: []\n"
PROVIDER = ProviderConfig("studio", "omlx", "http://ai-01.example.lan:8000", None, (), None, None,
                          None)
AWAY = """
providers: []
postgresql:
  address: 127.0.0.1:9
  database: modelknots
  user: someone
  password_env: MODELKNOTS_TEST_AWAY
"""
"""Nobody can reach this one, and its password is missing too."""


@pytest.fixture
def take_over(run):
    return lambda file=MINE, config=CONFIG: run("take-over", str(file), config=config)


@pytest.fixture
def at(monkeypatch):
    """What time it is for the results stored from now on."""

    def at(day: int) -> None:
        monkeypatch.setattr(results, "_now", lambda: f"2026-12-{day:02}T12:00:00+00:00")

    return at


def in_file(file: Path = MINE) -> dict[str, list[tuple]]:
    with closing(sqlite3.connect(file)) as db:
        return {name: db.execute(f"SELECT * FROM {name} ORDER BY id").fetchall() for name in TABLES}


def in_database() -> dict[str, list[tuple]]:
    with opened(Path()) as db:
        return {name: db.execute(f"SELECT * FROM {name} ORDER BY id").fetchall() for name in TABLES}


def schemas() -> list[tuple]:
    with opened(Path()) as db:
        return db.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'modelknots'").fetchall()


def some_of_everything(where: Path = MINE) -> None:
    copied = Copied(
        (CopiedModel("qwen3-30b", "nas", "ready", 17 * 10**9), CopiedModel("a-draft", None, None)),
        60.5, 12.25, None,
    )
    past_run(Past(load_s=1 / 3, host_before=seen("Phi-5")), Past(GEMMA, artifact=None), where=where)
    past_run(
        Past(copy=copied, artifact=artifact(revision=NEW), figures={"a": 0.1}), failed(GEMMA),
        skipped("Phi-5"), version="0.9.0", where=where,
    )
    past_run(
        Past(verdicts=(VALID, UNVERIFIED, VALID, VALID), error="bad ü answer"), ended=False,
        where=where,
    )


# Whether it can


def test_without_a_database_in_the_config_file_it_says_what_is_missing(run, tmp_path):
    past_run(where=MINE)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "modelknots.yml").write_text(CONFIG, encoding="utf-8")

    result = run("take-over", "mine.db")

    assert (result.code, result.out) == (1, "")
    assert result.err == (
        "error: config/modelknots.yml names no database that the results could go into. Add "
        "postgresql to it, as config/modelknots.example.yml shows\n"
    )


def test_without_a_config_file_it_says_so(run):
    past_run(where=MINE)

    assert "there is no config file mine.yml" in run(
        "take-over", "mine.db", "--config", "mine.yml"
    ).err


def test_a_file_that_is_not_there_is_not_made(take_over, tmp_path):
    result = take_over(config=AWAY)

    assert result.code == 1 and result.err == "error: there are no results in mine.db yet\n"
    assert not (tmp_path / "mine.db").exists()


def test_a_file_without_a_run_has_nothing_to_take_over(take_over):
    Results(MINE, create=True).close()

    assert take_over(config=AWAY).err == "error: there is no run in mine.db yet\n"


def test_another_file_is_an_error(take_over):
    MINE.write_text("It was a dark night, and nobody had a database. " * 100, encoding="utf-8")
    assert take_over(config=AWAY).err == "error: mine.db cannot be read (file is not a database)\n"

    MINE.unlink()
    with closing(sqlite3.connect(MINE)) as db:
        db.execute("CREATE TABLE rope (length INTEGER)")
    assert take_over(config=AWAY).err == "error: mine.db is not a results file of ModelKnots\n"


def test_a_file_of_a_newer_modelknots_is_refused(take_over):
    past_run(where=MINE)
    with closing(sqlite3.connect(MINE)) as db:
        db.execute("PRAGMA user_version = 999")

    assert take_over(config=AWAY).err == "error: mine.db was written by a newer ModelKnots\n"


@pytest.mark.parametrize(("model", "moment"), [(QWEN, "Sample 2"), ("glm-5", "Copied glm-5")])
def test_a_run_that_is_still_going_on_is_named_and_nothing_is_taken_over(
    start_with, take_over, when_it_says, glm, tmp_path, model, moment
):
    """Whether or not it had a model copied."""
    past_run(where=MINE)
    found = []
    when_it_says(moment, lambda: found.append(take_over(config=AWAY)))

    assert start_with("--results", "mine.db", models=(model,)).code == 0

    [result] = found
    assert result.code == 1 and "Taken" not in result.out
    assert result.err == (
        "error: run 2 in mine.db is still going on, or another window takes care of what it left. "
        "Nothing was taken over\n"
    )
    assert not list(tmp_path.glob("mine.db-*"))


def test_other_windows_see_that_a_run_is_going_on_from_its_start(start, when_it_says, tmp_path):
    found = []
    when_it_says("Test 1 of 1", lambda: found.append(locked_runs(tmp_path)))

    assert start().code == 0
    assert found == [[1]] and locked_runs(tmp_path) == []


def test_nobody_sees_a_run_before_it_shows_that_it_is_going_on(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    past_run()
    found = []
    with closing(Results(place(), create=False)) as store:
        storage = store._storage._storage
        lock = storage.lock

        def look_and_lock(number):
            with opened(tmp_path) as db:
                found.append(db.execute("SELECT count(*) FROM run").fetchall())
            return lock(number)

        monkeypatch.setattr(storage, "lock", look_and_lock)
        store.start_run(PROVIDER, Snapshot("oMLX", "0.8.9", (), ()), Prompt("a", "b"), 512)

    assert found == [[(1,)]]


def test_no_run_can_begin_or_end_while_the_file_is_read(take_over, monkeypatch):
    past_run(where=MINE)
    look, found = FileStorage.runs_of_others, []

    def write_and_look(self):
        with closing(sqlite3.connect(MINE, timeout=0, isolation_level=None)) as db:
            try:
                db.execute("UPDATE run SET ended = NULL")
            except sqlite3.OperationalError as error:
                found.append(str(error))
        return look(self)

    monkeypatch.setattr(FileStorage, "runs_of_others", write_and_look)
    take_over(config=AWAY)

    assert found == ["database is locked"]


# What comes over


@only_in_postgresql
def test_everything_comes_over_and_the_file_stays_as_it_is(run, take_over):
    some_of_everything()
    run("note", "2", "the host was busy", "--results", "mine.db")
    before = MINE.read_bytes()

    result = take_over()

    assert (result.code, result.err) == (0, "")
    assert result.out == (
        f"From      mine.db\nInto      {NAME}\nTaken     runs 1 to 3, as runs 1 to 3\n"
    )
    assert in_database() == in_file()
    assert all(in_file().values())
    for command in (
        ("show",), ("show", "1", "--configuration", "--answers"), ("show", "2"), ("show", "3"),
        ("compare", "1", "2"), ("compare", f"1/{QWEN}", f"3/{QWEN}"), ("series", QWEN),
        ("series", "2/Gemma-4"), ("show", "4"),
    ):
        there, here = run(*command), run(*command, "--results", "mine.db")
        assert there == here, command
        assert there.out or there.err
    assert MINE.read_bytes() == before
    assert not list(Path().glob("mine.db?*"))


@only_in_postgresql
def test_the_next_run_gets_the_next_number(take_over, start, stored):
    for _ in range(3):
        past_run(where=MINE)
    take_over()

    assert start().line("Run").startswith("Run 4,")
    assert stored("SELECT id, run_id FROM test ORDER BY id") == [(1, 1), (2, 2), (3, 3), (4, 4)]


@only_in_postgresql
def test_numbers_with_a_gap_are_kept_too(take_over):
    for _ in range(4):
        past_run(where=MINE)
    with closing(sqlite3.connect(MINE)) as db:
        db.execute("DELETE FROM run WHERE id = 3")
        db.commit()

    assert take_over().under("Taken") == ["runs 1 to 2, as runs 1 to 2", "run 4, as run 4"]
    assert past_run() == 5


@only_in_postgresql
def test_beside_other_runs_they_get_new_numbers_and_it_says_which(run, take_over, at):
    at(20)
    past_run(Past(GEMMA))
    past_run()
    at(10)
    some_of_everything()

    assert take_over().under("Taken") == ["runs 1 to 3, as runs 3 to 5"]
    there, here = in_database(), in_file()
    assert [row[0] for row in there["run"]] == [1, 2, 3, 4, 5]
    assert [row[1:] for row in there["run"][2:]] == [row[1:] for row in here["run"]]
    for number in (1, 2, 3):
        old = run("show", str(number), "--answers", "--results", "mine.db").out
        new = run("show", str(number + 2), "--answers").out
        assert new == old.replace(f"Run       {number},", f"Run       {number + 2},")
    at(21)
    assert past_run() == 6


@only_in_postgresql
def test_older_runs_with_higher_numbers_are_still_the_older_ones(run, take_over, at):
    at(20)
    past_run(version="0.9.0")
    at(10)
    past_run(version="0.7.0", where=MINE)
    at(11)
    past_run(version="0.8.0", where=MINE)
    take_over()

    assert run("show").line("Run").startswith("Run 1,")
    shown = run("series", QWEN).out.splitlines()
    assert [line.split()[0] for line in shown if "2026-12-" in line] == ["2", "3", "1"]
    assert [line.strip() for line in shown if "Change:" in line] == [
        "Change: engine version from 0.7.0 to 0.8.0", "Change: engine version from 0.8.0 to 0.9.0",
    ]


@only_in_postgresql
def test_each_test_has_its_figures_for_charts_afterwards(run, take_over, at):
    at(3)
    past_run(Past(artifact=artifact(revision=NEW)), where=place())
    run("show")
    at(1)
    past_run(Past(), failed(GEMMA), where=MINE)
    at(2)
    past_run(Past(), where=MINE)

    assert take_over().err == ""

    with opened(Path()) as db:
        found = db.execute(
            "SELECT run, series, outcome, changes FROM figures ORDER BY started, test_id"
        ).fetchall()
    changed = found[-1][3]
    assert found == [
        (2, f"2/{QWEN}", "tested", None),
        (2, f"2/{GEMMA}", "failed", None),
        (3, f"2/{QWEN}", "tested", None),
        (1, f"2/{QWEN}", "tested", changed),
    ]
    assert changed and changed in run("series", f"2/{QWEN}").out


@only_in_postgresql
def test_the_runs_come_over_even_when_their_figures_cannot_be_calculated(
    take_over, monkeypatch
):
    def broken(*_: object) -> None:
        raise ValueError("no luck")

    past_run(where=MINE)
    monkeypatch.setattr(comparing, "every_series", broken)

    taken = take_over()

    assert taken.code == 0
    assert "Taken     run 1, as run 1" in taken.out
    assert "note: the figures for charts are not up to date" in taken.err
    assert len(in_database()["run"]) == 1


@only_in_postgresql
def test_a_name_stands_for_what_it_was_at_that_time(run, take_over, at):
    """Not for what it is in the run with the closest number."""
    at(20)
    past_run(Past(artifact=artifact("someone/new-4bit")))
    for day, tested in (
        (1, Past(artifact=None)), (2, Past(GEMMA)), (3, Past(artifact=artifact("someone/old-4bit")))
    ):
        at(day)
        past_run(tested, where=MINE)
    take_over()

    assert run("series", f"2/{QWEN}").line("Model") == "Model someone/old-4bit, 4bit"


@only_in_postgresql
@pytest.mark.parametrize("layout", [2, 5, 8, 9, 10])
def test_a_file_with_an_older_layout_comes_over_and_stays_as_it_is(run, take_over, layout):
    past_run(Past(), failed(GEMMA), where=MINE)
    past_run(where=MINE)
    to_layout(layout, MINE)
    before = MINE.read_bytes()
    Path("converted.db").write_bytes(before)

    assert take_over().code == 0

    assert MINE.read_bytes() == before
    assert not list(Path().glob("mine.db?*"))
    for command in (("show", "1", "--configuration"), ("show",), ("series", QWEN)):
        assert run(*command) == run(*command, "--results", "converted.db")
    assert in_database() == in_file(Path("converted.db"))


@only_in_postgresql
def test_a_character_that_postgresql_refuses_does_not_stop_it(run, take_over):
    past_run(Past(error="bad \0 answer"), where=MINE)

    assert take_over().code == 0
    assert "bad \N{REPLACEMENT CHARACTER} answer" in run("show").out


# Again


@only_in_postgresql
def test_doing_it_again_adds_nothing(take_over, at):
    """Also when runs began within the same second."""
    at(20)
    past_run()
    at(10)
    some_of_everything()
    take_over()
    before = in_database()

    result = take_over()

    assert result.code == 0
    assert result.under("Taken") == ["nothing"]
    assert result.under("Known") == ["runs 1 to 3, as runs 2 to 4", "What was there stays as it is"]
    assert in_database() == before
    assert past_run() == 5


@only_in_postgresql
def test_only_what_is_new_in_the_file_comes_over(run, take_over):
    """What came over before stays as it is in the database."""
    some_of_everything()
    take_over()
    run("note", "1", "said here")
    run("note", "1", "said there", "--results", "mine.db")
    past_run(Past(GEMMA), where=MINE)

    result = take_over()

    assert result.under("Taken") == ["run 4, as run 4"]
    assert result.under("Known") == ["runs 1 to 3, as runs 1 to 3", "What was there stays as it is"]
    assert run("show", "1").line("Note") == "Note said here"
    assert run("show", "4") == run("show", "4", "--results", "mine.db")
    assert len(in_database()["test"]) == len(in_file()["test"])


@only_in_postgresql
def test_it_says_which_run_was_taken_over_before_its_end(take_over):
    """As from a copy of the file that was made meanwhile, or while an older version ran."""
    past_run(where=MINE)
    past_run(Past(), Past(GEMMA), where=MINE)
    with closing(sqlite3.connect(MINE)) as db, db:
        db.execute("UPDATE run SET ended = NULL WHERE id = 2")
    # It is stopped or still going on, which nobody can tell.
    take_over()
    assert take_over().under("Known") == ["runs 1 to 2, as runs 1 to 2",
                                          "What was there stays as it is"]
    with closing(sqlite3.connect(MINE)) as db, db:
        db.execute("UPDATE run SET ended = started")

    assert take_over().under("Known") == [
        "runs 1 to 2, as runs 1 to 2",
        "What was there stays as it is",
        "run 2 was taken over before it had ended. The rest of it is only in the file",
    ]


@only_in_postgresql
@pytest.mark.parametrize("others", [0, 1])
def test_two_at_once_take_it_over_only_once(run, at, others):
    """Whether or not the database has its tables already."""
    at(20)
    for _ in range(others):
        past_run()
    at(10)
    some_of_everything()

    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda _: taking_over.take_over(MINE, place()), range(4)))

    assert sorted(len(taken.new) for taken in found) == [0, 0, 0, 3]
    assert len(in_database()["run"]) == 3 + others


@only_in_postgresql
def test_a_run_that_writes_to_the_database_meanwhile_is_not_disturbed(
    run, start, take_over, when_it_says, studio
):
    some_of_everything()
    found = []
    when_it_says("Sample 2", lambda: found.append(take_over(config=studio)))

    result = start()

    assert found[0].under("Taken") == ["runs 1 to 3, as runs 2 to 4"]
    assert result.code == 0 and "3 valid" in result.out
    assert run("show", "1").out in result.out
    assert past_run() == 5


@only_in_postgresql
def test_a_run_that_begins_meanwhile_gets_another_number(start, run, take_over, monkeypatch):
    """Its number comes from the server before its row does."""
    from modelknots.postgresql import PostgresStorage

    past_run(provider="laptop")
    some_of_everything()
    number, found = PostgresStorage.number, []

    def slowly(self, table):
        got = number(self, table)
        if table == "run" and not found:
            found.append(take_over())
        return got

    monkeypatch.setattr(PostgresStorage, "number", slowly)

    result = start()

    assert found[0].under("Taken") == ["runs 1 to 3, as runs 2 to 4"]
    assert result.code == 0 and result.err == "" and "Nothing can be stored" not in result.out
    assert run("show", "5").out in result.out


# When it breaks off


@pytest.fixture
def breaks(monkeypatch):
    """Does this in the middle of taking over, once a statement begins like that."""

    def breaks(beginning, do):
        from modelknots.postgresql import PostgresStorage

        execute, left = PostgresStorage.execute, [do]

        def executed(self, statement, values=()):
            if left and statement.startswith(beginning):
                left.pop()()
            return execute(self, statement, values)

        monkeypatch.setattr(PostgresStorage, "execute", executed)

    return breaks


def end_the_connections() -> None:
    with on_the_server("postgres") as server:
        server.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s", (DATABASE,)
        )


@only_in_postgresql
@pytest.mark.parametrize("beginning", ["INSERT INTO run", "INSERT INTO copied", "ALTER TABLE run"])
def test_an_empty_database_is_as_before_when_the_server_goes_away(take_over, breaks, beginning):
    some_of_everything()
    breaks(beginning, end_the_connections)

    result = take_over()

    assert (result.code, result.out) == (1, "")
    assert result.err.startswith(f"error: {NAME} failed (") and result.err.count("\n") == 1
    assert schemas() == []
    assert take_over().under("Taken") == ["runs 1 to 3, as runs 1 to 3"]
    assert in_database() == in_file()
    assert past_run() == 4


@only_in_postgresql
def test_other_runs_and_the_next_number_are_as_before_too(take_over, breaks):
    past_run()
    before = in_database()
    some_of_everything()
    breaks("ALTER TABLE run", end_the_connections)

    assert take_over().code == 1

    assert in_database() == before
    assert past_run() == 2


@only_in_postgresql
def test_after_ctrl_c_it_can_be_done_again(take_over, breaks):
    def interrupt():
        raise KeyboardInterrupt

    some_of_everything()
    breaks("INSERT INTO sample", interrupt)

    result = take_over()

    assert (result.code, result.out) == (1, "")
    assert result.err == "error: interrupted. It can be done again, and adds nothing twice\n"
    assert schemas() == []
    assert take_over().code == 0


@only_in_postgresql
def test_a_schema_of_someone_else_is_left_alone(take_over):
    past_run(where=MINE)
    with opened(Path()) as db:
        db.execute("CREATE SCHEMA modelknots")
        db.execute("CREATE TABLE modelknots.rope (length INTEGER)")

    assert take_over().err == (
        f"error: {NAME} is not a database of ModelKnots: its schema modelknots has other tables\n"
    )


@only_in_postgresql
def test_several_hundred_runs_take_few_statements(take_over, monkeypatch):
    """Each one takes its way to the server and back."""
    from modelknots.postgresql import PostgresStorage

    past_run(*[Past(f"model-{number}") for number in range(5)], where=MINE)
    first = in_file()
    with closing(sqlite3.connect(MINE)) as db:
        for table, tests in (("run", 0), ("test", 1), ("sample", 5)):
            each = len(first[table])
            for id, parent, *rest in first[table]:
                marks = ", ".join("?" * (len(rest) + 2))
                db.executemany(f"INSERT INTO {table} VALUES ({marks})", [
                    (id + more * each, parent + more * tests if tests else parent, *rest)
                    for more in range(1, 400)
                ])
        db.commit()
    assert [len(rows) for rows in in_file().values()] == [400, 2_000, 8_000, 0, 0]
    sent = []
    execute = PostgresStorage.execute
    monkeypatch.setattr(
        PostgresStorage, "execute",
        lambda self, *what: sent.append(what[0][:40]) or execute(self, *what),
    )

    assert take_over().under("Taken") == ["runs 1 to 400, as runs 1 to 400"]

    assert len(sent) < 100
    assert in_database() == in_file()


# What a stopped run left


@only_in_postgresql
def test_what_a_stopped_run_left_is_offered_from_the_database(
    take_over, start_with, start, with_harbor, harbor, glm, draft, moves, stored
):
    brought = Brought(9, "glm-5-draft", 2_000_000_000, stays=False)
    model = Copyable(8, "glm-5", 10**10, "nas", (brought,), True, "nas", "nas", None, None)
    with closing(Results(MINE, create=True)) as store:
        run = store.start_run(PROVIDER, Snapshot("oMLX", "0.8.9", (), ()), Prompt("a", "b"), 512)
        test = store.start_test(run, Choice("glm-5", "default"), was_loaded=False)
        store.start_copy(test, harbor.address, Loan(model, SSD, None, "nas", "nas", 0), "a test")
    glm.copies[SSD], glm.assigned = "verified", SSD
    harbor.moves.append(Move(1, glm, SSD, "a test", "done"))
    past_run()
    question = "Assign glm-5 to nas again? [y/N]"
    from_file = start_with("--results", "mine.db", models=(QWEN,), answer="n")
    assert start.questions[0] == question

    assert take_over(config=with_harbor()).code == 0
    assert in_database()["copy"][0][2:] == in_file()["copy"][0][2:]
    result = start_with(models=(QWEN,))

    assert start.questions == [question, "Start? [y/N]"]
    there, here = result.under("Leftover"), from_file.under("Leftover")
    assert there == [here[0].replace("Run 1 had", "Run 2 had"), *here[1:]]
    assert result.code == 0 and moves() == [(8, NAS)]
    assert glm.copies == {NAS: "verified"} and glm.assigned == NAS
    assert stored("SELECT run_id FROM copy JOIN test ON test.id = test_id "
                  "WHERE put_back IS NOT NULL AND taken_off IS NOT NULL") == [(2,)]


@only_in_postgresql
def test_the_latest_copy_is_the_one_asked_for_last(take_over, at):
    """Not the one with the highest number."""
    copied = Past(copy=Copied((), None, None, None))
    at(20)
    past_run(copied)
    for day in (10, 11):
        at(day)
        past_run(copied, where=MINE)
    take_over()

    with closing(Results(place(), create=False)) as store:
        assert [copy.run for copy in store.copies_left()] == [1, 3, 2]
