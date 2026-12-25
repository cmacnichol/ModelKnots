"""Results in a PostgreSQL database instead of a file. With a server for them, all other tests of
results run there too."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from keeping import (
    DATABASE,
    everything,
    locked_runs,
    on_the_server,
    only_in_postgresql,
    opened,
    place,
    section,
    statements_of_the_readme,
)
from past import GEMMA, NEW, QWEN, UNVERIFIED, VALID, Past, artifact, failed, past_run, skipped

from modelknots import results, tables
from modelknots.config import PostgresConfig
from modelknots.modelharbor import Copied, CopiedModel
from modelknots.results import Results
from modelknots.storage import StorageFailed

SECRET = "pasted-Secret-1234567890"
AWAY = """
providers: []
postgresql:
  address: 127.0.0.1:9
  database: modelknots
  user: someone
  password_env: MODELKNOTS_TEST_AWAY
"""


@pytest.fixture
def away(monkeypatch):
    """A config file with a server that nobody can reach."""
    monkeypatch.setenv("MODELKNOTS_TEST_AWAY", SECRET)
    return AWAY


# What the config file says


@pytest.mark.parametrize(
    ("before", "after", "named"),
    [
        ("  user: someone\n", "", "needs a text for user"),
        ("  password_env: MODELKNOTS_TEST_AWAY\n", "", "needs a text for password_env"),
        ("MODELKNOTS_TEST_AWAY", SECRET, "password_env must be the name of an environment"),
        ("password_env: MODELKNOTS_TEST_AWAY", f"password: {SECRET}", "unknown setting password"),
        ("127.0.0.1:9", f"postgresql://u:{SECRET}@h/d", "address must look like db-01.example.lan"),
        ("127.0.0.1:9", f"h,{SECRET}", "address must look like"),
        ("127.0.0.1:9", "h:port", "address must look like"),
        ("postgresql:", "postgres:", "unknown setting postgres."),
    ],
)
def test_a_mistake_is_an_error_that_names_the_setting(run, before, after, named):
    """And does not read a file that the user no longer means."""
    past_run(where=Path("data/modelknots.db"))

    result = run("show", config=AWAY.replace(before, after))

    assert result.code == 1 and not result.out
    assert named in result.err and SECRET not in result.err


def test_a_missing_password_is_named_and_nothing_is_started(start, omlx, studio, monkeypatch):
    monkeypatch.delenv("MODELKNOTS_TEST_AWAY", raising=False)

    result = start(config=studio + AWAY.removeprefix("\nproviders: []\n"))

    assert result.code == 1 and start.asked == 0
    assert result.err == (
        "error: MODELKNOTS_TEST_AWAY, the variable with the password of the database modelknots "
        "at 127.0.0.1:9, is not set\n"
    )
    assert not any(line.startswith("chat") for line in omlx.log)


def test_the_password_can_be_in_a_file(monkeypatch, tmp_path):
    """As with the secrets of Docker. Spaces belong to a password."""
    setup = PostgresConfig("127.0.0.1", 9, "modelknots", "modelknots", "MODELKNOTS_TEST_AWAY")
    monkeypatch.delenv("MODELKNOTS_TEST_AWAY", raising=False)
    monkeypatch.setenv("MODELKNOTS_TEST_AWAY_FILE", str(tmp_path / "secret"))
    (tmp_path / "secret").write_text(" two words \n", encoding="utf-8")

    assert setup.password() == " two words "


def test_a_server_that_is_away_is_an_error_before_anything_is_started(start, studio, away):
    result = start(config=studio + away.removeprefix("\nproviders: []\n"))

    assert result.code == 1 and start.asked == 0
    assert result.err.startswith(
        "error: the database modelknots at 127.0.0.1:9 cannot be used for results ("
    )
    assert result.err.count("\n") == 1 and SECRET not in result.err


def test_the_brackets_of_an_address_are_no_part_of_the_host(run, away):
    result = run("show", config=away.replace("127.0.0.1:9", "'[::1]:9'"))

    assert "the database modelknots at [::1]:9 cannot be used" in result.err
    assert 'server at "::1"' in result.err


def test_a_named_file_is_used_although_the_config_file_names_a_database(run, away):
    past_run(where=Path("mine.db"))

    assert run("show", "--results", "mine.db", config=away).line("Run").startswith("Run 1")


def test_without_the_driver_the_error_says_how_to_install_it(run, away, monkeypatch):
    monkeypatch.setitem(sys.modules, "psycopg", None)
    monkeypatch.delitem(sys.modules, "modelknots.postgresql", raising=False)

    result = run("show", config=away)

    assert result.code == 1 and "`uv sync --extra postgres` installs it" in result.err


def test_showing_results_asks_only_for_what_it_needs_of_the_config_file(run, tmp_path):
    past_run()

    assert run("show", config="providers: [{}]\n").code == 0
    (tmp_path / "config" / "modelknots.yml").rename(tmp_path / "mine.yml")
    assert run("show", "--config", "mine.yml").code == 0
    result = run("show", "--config", "missing.yml")
    assert result.code == 1 and "there is no config file missing.yml" in result.err


@pytest.mark.parametrize(
    ("address", "shown"),
    [
        ("db-01.example.lan", "db-01.example.lan:5432"),
        ("192.0.2.7:6000", "192.0.2.7:6000"),
        ("'[2001:db8::7]:6000'", "[2001:db8::7]:6000"),
    ],
)
def test_the_address_may_leave_out_the_port(run, address, shown):
    result = run("show", config=AWAY.replace("127.0.0.1:9", address))

    assert f"of the database modelknots at {shown}, is not set" in result.err


# What is in it


@only_in_postgresql
def test_both_kinds_show_the_same(run, monkeypatch):
    monkeypatch.setattr(results, "now", lambda: "2026-12-25T12:00:00+00:00")
    copied = Copied((CopiedModel("qwen3-30b", "nas", "ready", 17 * 10**9),), 60.5, 12.25, None)
    for where in (place(), Path("mine.db")):
        past_run(Past(), Past(GEMMA, artifact=None), where=where)
        past_run(
            Past(copy=copied, artifact=artifact(revision=NEW)), failed(GEMMA), skipped("Phi-5"),
            version="0.9.0", where=where,
        )
        past_run(
            Past(load_s=1 / 3, verdicts=(VALID, UNVERIFIED, VALID, VALID), figures={"a": 0.1}),
            ended=False, where=where,
        )

    for command in (
        ("show",), ("show", "1", "--configuration", "--answers"), ("show", "2"),
        ("note", "2", "the host was busy"), ("show", "2"), ("note", "2", ""),
        ("compare", "1", "2"), ("compare", f"1/{QWEN}", f"3/{QWEN}"), ("series", QWEN),
        ("series", "2/Gemma-4"), ("show", "9"), ("compare", "1", "1"), ("series", "none"),
    ):
        there, here = run(*command), run(*command, "--results", "mine.db")
        assert there == here, command
        assert there.out or there.err


@only_in_postgresql
def test_there_are_no_results_before_the_first_run(run):
    assert run("show").err == f"error: there are no results in {place()} yet\n"
    with opened(Path()) as db:
        assert not db.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'modelknots'").fetchall()


@pytest.fixture
def user(monkeypatch):
    """One who may do no more in the database than what is granted here. Returns the section of the
    config file with them."""
    name = f"{DATABASE}_user"

    def user(*rights: str) -> str:
        with on_the_server(DATABASE) as db:
            db.execute(f"CREATE ROLE {name} LOGIN PASSWORD '{SECRET}'")
            for right in rights:
                db.execute(right.format(database=DATABASE, user=name))
        monkeypatch.setenv("MODELKNOTS_TEST_USER", SECRET)
        return section(user=name, password_env="MODELKNOTS_TEST_USER")

    yield user
    with on_the_server(DATABASE) as db:
        db.execute(f"DROP OWNED BY {name} CASCADE")
        db.execute(f"DROP ROLE {name}")


@only_in_postgresql
def test_the_password_is_in_no_table_and_no_output(start, studio, run, user, omlx):
    mine = user("GRANT CREATE ON DATABASE {database} TO {user}")

    result = start(config=studio + mine)
    shown = run("show", "--configuration", "--answers")
    stored = everything(Path())

    assert result.code == 0 and QWEN in stored
    for text in (result.out, result.err, shown.out, shown.err, stored):
        assert SECRET not in text and omlx.key not in text


@only_in_postgresql
def test_a_schema_that_was_made_for_the_user_is_enough(start, studio, user):
    mine = user("CREATE SCHEMA modelknots AUTHORIZATION {user}")

    assert start(config=studio + mine).code == 0


@only_in_postgresql
def test_another_user_is_told_that_the_right_is_missing(run, start, studio, user):
    """And not that the tables are someone else's."""
    past_run()
    other = user("GRANT CREATE ON DATABASE {database} TO {user}")

    for result in (run("show", config=studio + other), start(config=studio + other)):
        assert result.code == 1
        assert result.err.endswith(
            " cannot be used for results (permission denied for schema modelknots)\n"
        )
    assert start.asked == 0


@only_in_postgresql
def test_the_readme_makes_a_database_that_is_enough(start, studio, monkeypatch):
    name, password = f"{DATABASE}_made", "for-Results-1234567890"
    statements = statements_of_the_readme("CREATE DATABASE")
    for theirs, ours in (("modelknots", name), ("'choose one'", f"'{password}'")):
        assert theirs in statements
        statements = statements.replace(theirs, ours)
    monkeypatch.setenv("MODELKNOTS_TEST_MADE", password)
    config = section(database=name, user=name, password_env="MODELKNOTS_TEST_MADE")
    with closing(on_the_server("postgres")) as db:
        try:
            for statement in statements.strip().splitlines():
                db.execute(statement)
            assert start(config=studio + config).code == 0
        finally:
            db.execute(f"DROP DATABASE IF EXISTS {name}")
            db.execute(f"DROP ROLE IF EXISTS {name}")


@only_in_postgresql
def test_numbers_are_kept_to_their_last_digit(stored):
    past_run(Past(load_s=1 / 3))

    assert stored("SELECT DISTINCT load_s FROM sample WHERE load_s IS NOT NULL") == [(1 / 3,)]


@only_in_postgresql
def test_a_character_that_postgresql_refuses_costs_no_result(run):
    past_run(Past(error="bad \0 answer"))

    assert "bad \N{REPLACEMENT CHARACTER} answer" in run("show").out


# Its tables


@only_in_postgresql
def test_a_newer_modelknots_upgrades_the_tables_and_an_older_one_refuses_them(run, monkeypatch):
    past_run()
    before = run("show")
    newer = tables.LAYOUT + 1
    with monkeypatch.context() as later:
        later.setattr(tables, "LAYOUT", newer)
        later.setattr(tables, "CHANGES", {newer - 1: ("ALTER TABLE test ADD COLUMN height REAL",)})
        assert run("show") == before
        with opened(Path()) as db:
            db.execute("UPDATE test SET height = 0.1")
            assert db.execute("SELECT height FROM test").fetchall() == [(0.1,)]
            assert db.execute("SELECT number FROM layout").fetchall() == [(newer,)]

    result = run("show")
    assert result.code == 1
    assert result.err == f"error: {place()} was written by a newer ModelKnots\n"


@only_in_postgresql
def test_a_change_that_fails_leaves_the_tables_as_they_were(run, monkeypatch):
    past_run()
    before = run("show")
    with monkeypatch.context() as later:
        later.setattr(tables, "LAYOUT", tables.LAYOUT + 1)
        later.setattr(tables, "CHANGES", {
            tables.LAYOUT - 1: ("ALTER TABLE test DROP COLUMN error", "ALTER TABLE none DROP a")
        })
        result = run("show")
        assert result.code == 1 and "cannot be used for results" in result.err

    assert run("show") == before


@only_in_postgresql
def test_two_that_begin_at_once_make_the_tables_only_once():
    def begin(_: int) -> int:
        with closing(Results(place(), create=True)) as store:
            return len(store.read_all())

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(begin, range(8))) == [0] * 8


@only_in_postgresql
def test_a_schema_of_someone_else_is_left_alone(start):
    with opened(Path()) as db:
        db.execute("CREATE SCHEMA modelknots")
        db.execute("CREATE TABLE modelknots.rope (length INTEGER)")

    result = start()

    assert result.code == 1 and start.asked == 0
    assert result.err == (
        f"error: {place()} is not a database of ModelKnots: its schema modelknots has other "
        "tables\n"
    )


@only_in_postgresql
def test_the_lock_of_a_run_ends_with_its_connection():
    """As when its computer goes off, once the server has noticed that."""
    from modelknots.postgresql import PostgresStorage

    with closing(PostgresStorage(place())) as one, closing(PostgresStorage(place())) as other:
        # So the server asks a silent connection whether it is still there.
        assert one.execute("SHOW tcp_keepalives_idle")[0]["tcp_keepalives_idle"] == "30"
        assert one.lock(12) and one.lock(12)
        assert not other.lock(12) and other.lock(13)
        with opened(Path()) as db:
            assert locked_runs(Path()) == [12, 13]
            db.execute("SELECT pg_terminate_backend(pid) FROM pg_locks WHERE objid = 12 AND "
                       "locktype = 'advisory' AND database = "
                       "(SELECT oid FROM pg_database WHERE datname = current_database())")
        assert any(other.lock(12) or time.sleep(0.05) for _ in range(100))


@only_in_postgresql
def test_what_a_name_locks_ends_with_the_connection_too():
    """The number of a name can be above what PostgreSQL takes for a positive one."""
    from modelknots.postgresql import PostgresStorage

    names = [f"provider {number}" for number in range(8)]
    with closing(PostgresStorage(place())) as one, closing(PostgresStorage(place())) as other:
        assert all(one.lock(name) for name in names)
        assert not any(one.is_locked_by_others(name) for name in names)
        assert all(other.is_locked_by_others(name) for name in names)
        assert not any(other.lock(name) for name in names) and other.lock("provider 9")

        one._db.close()
        assert any(other.lock(names[0]) or time.sleep(0.05) for _ in range(100))
        with pytest.raises(StorageFailed, match="another ModelKnots took over provider 0"):
            one.come_back()
