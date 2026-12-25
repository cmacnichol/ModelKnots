"""Where the tests keep results: in the file of the folder they run in, or in a database when
`MODELKNOTS_TEST_POSTGRES` names a server for them, such as

    postgresql://modelknots:throwaway@127.0.0.1:5432/postgres

Its user has to be allowed to make databases. Each process of the tests makes one and drops it."""

import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from modelknots.config import PostgresConfig

FILE = Path("data/modelknots.db")
SERVER = os.environ.get("MODELKNOTS_TEST_POSTGRES")
PASSWORD_ENV = "MODELKNOTS_TEST_DB_PASSWORD"
DATABASE = f"modelknots_test_{os.getpid()}"

only_in_a_file = pytest.mark.skipif(bool(SERVER), reason="this is about the results file")
only_in_postgresql = pytest.mark.skipif(
    not SERVER, reason="MODELKNOTS_TEST_POSTGRES names no server"
)


def section(**changes: str) -> str:
    """What the config file has for the database."""
    server = urlsplit(SERVER)
    settings = {
        "address": f"{server.hostname}:{server.port}",
        "database": DATABASE,
        "user": server.username,
        "password_env": PASSWORD_ENV,
    } | changes
    return "\npostgresql:\n" + "".join(f"  {name}: {value}\n" for name, value in settings.items())


def place() -> Path | PostgresConfig:
    if not SERVER:
        return FILE
    server = urlsplit(SERVER)
    return PostgresConfig(server.hostname, server.port, DATABASE, server.username, PASSWORD_ENV)


NAME = str(place()) if SERVER else FILE.as_posix()
"""What a message calls it."""


class _Postgres:
    def __init__(self, db) -> None:
        self._db = db

    def execute(self, what, values=()):
        return self._db.execute(what.replace("?", "%s"), values or None)


def on_the_server(database: str):
    import psycopg

    server = urlsplit(SERVER)
    return psycopg.connect(
        host=server.hostname, port=server.port, user=server.username, password=server.password,
        dbname=database, autocommit=True, options="-c search_path=modelknots",
    )


def statements_of_the_readme(what: str) -> str:
    """The SQL there that does this."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    [found] = [each for each in re.findall(r"```sql\n(.*?)```", readme, re.DOTALL) if what in each]
    return found


@contextmanager
def login_for_charts() -> Iterator:
    """A connection of the login that the README makes for a chart program."""
    import psycopg
    from psycopg.conninfo import make_conninfo

    statements = statements_of_the_readme("modelknots_charts")
    # Of its own for each test process, since logins belong to the whole server.
    login, password = f"{DATABASE}_charts", "for-Charts-1234567890"
    for theirs, ours in (
        ("modelknots_charts", login),
        ("DATABASE modelknots", f"DATABASE {DATABASE}"),
        ("'choose one'", f"'{password}'"),
    ):
        assert theirs in statements
        statements = statements.replace(theirs, ours)
    with on_the_server(DATABASE) as owner:
        owner.execute(statements)
        try:
            known = make_conninfo(owner.info.dsn, user=login, password=password, options="")
            with psycopg.connect(known, autocommit=True) as charts:
                yield charts
        finally:
            owner.execute(f"DROP OWNED BY {login}")
            owner.execute(f"DROP ROLE {login}")


def everything(folder: Path) -> str:
    """All that is stored, to look for what must not be in it."""
    if not SERVER:
        return (folder / FILE).read_bytes().decode("latin-1")
    with opened(folder) as db:
        tables = db.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'modelknots'")
        return str([(name, db.execute(f"SELECT * FROM {name}").fetchall()) for name, in tables])


def locked_runs(folder: Path) -> list[int]:
    """Those that every other ModelKnots takes for still going on."""
    if SERVER:
        with opened(folder) as db:
            rows = db.execute(
                "SELECT objid FROM pg_locks WHERE locktype = 'advisory' "
                f"AND classid = {0x4D4B4E54} AND database = "
                "(SELECT oid FROM pg_database WHERE datname = current_database())"
            )
            return sorted(run for run, in rows)
    files = (folder / FILE).parent.glob(f"{FILE.name}-run*")
    return sorted(int(path.name.removeprefix(f"{FILE.name}-run")) for path in files)


@contextmanager
def opened(folder: Path) -> Iterator:
    """The tables themselves, for what no command shows."""
    if SERVER:
        with on_the_server(DATABASE) as db:
            yield _Postgres(db)
    else:
        with closing(sqlite3.connect(folder / FILE, isolation_level=None)) as db:
            yield db
