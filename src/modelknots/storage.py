"""Where the tables with the results are kept. Whatever differs between a file and a database on a
server is in its storage, so the rest knows only one kind of SQL."""

import glob
import shutil
import sqlite3
import zlib
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from pathlib import Path
from typing import Any, Protocol

from modelknots.lock import Lock
from modelknots.problems import Problem

type Locked = int | str
"""What only one ModelKnots at a time has: a run by its number, or anything else by a name."""
ROOM = 10_000_000
"""How many bytes have to be free for a results file before a run. Most runs take far less."""


class NoResults(Problem):
    """There are none yet, and nobody asked to begin."""

    def __init__(self, where: str) -> None:
        super().__init__(f"there are no results in {where} yet")


class StorageFailed(Exception):
    """It could not read or write. This is no `Problem`, because nobody may go on after it as after
    something that only one test had."""

    def __init__(self, what: str, why: object) -> None:
        self.what = what
        self.why = " ".join(str(why).split())
        super().__init__(f"{what} failed ({self.why})")


class StorageAway(StorageFailed):
    """It may be back in a moment. Nobody can tell whether it still did what it was asked for."""


class NumberTaken(StorageFailed):
    """Something else got the number of a new row meanwhile."""

    def __init__(self, what: str, table: str, number: int) -> None:
        super().__init__(what, f"it has another {table} with the number {number}")


class TakenOver(StorageFailed):
    """The storage is there, but a lock ended meanwhile, and someone else had it."""

    def __init__(self, what: str, locked: Locked) -> None:
        did = (
            f"took run {locked} for a stopped one" if isinstance(locked, int)
            else f"took over {locked}"
        )
        super().__init__(what, f"while the connection to it was lost, another ModelKnots {did}")


class Row(Protocol):
    def __getitem__(self, column: str, /) -> Any: ...

    def keys(self) -> Iterable[str]:
        """The names of its columns."""


class Storage(Protocol):
    KIND: str
    """What it has to be, for a message."""
    where: str
    """What a message calls it."""

    def execute(self, statement: str, values: Sequence[object] = ()) -> Sequence[Row]:
        """Each `?` stands for a value. Whatever it changes is kept from now on, unless it is one of
        several that are `all_or_nothing`."""

    def number(self, table: str) -> int | None:
        """One for a new row, so that this can be inserted a second time without harm. None where
        nobody ever has to do that."""

    def insert(self, table: str, number: int | None, values: Mapping[str, object]) -> int:
        """Returns the number of the row."""

    def all_or_nothing(self) -> AbstractContextManager[None]:
        """When something within it fails, everything stays as it was."""

    def one_at_a_time(self) -> AbstractContextManager[None]:
        """All or nothing too, and every other ModelKnots waits here meanwhile."""

    def try_out(self, tables: Sequence[str]) -> None:
        """Whether it can write there. Afterwards, everything is as before."""

    def come_back(self) -> None:
        """Call this after `StorageAway`, before anything else. It has every lock again then, or
        raises why not."""

    def layout(self) -> int | None:
        """None when there are no tables yet."""

    def changing_tables(self) -> AbstractContextManager[None]:
        """One at a time, with what the first table needs."""

    def change_tables(self, statement: str) -> None:
        """One of `tables`."""

    def set_layout(self, layout: int) -> None: ...

    def lock(self, what: Locked) -> bool:
        """Shows every other ModelKnots until `close` that this run is still going on, or is taken
        care of. False when another one has it. Whoever kept it and was stopped has it no more."""

    def is_locked_by_others(self, what: Locked) -> bool:
        """Whether another ModelKnots has this lock. It takes none."""

    def close(self) -> None: ...


class FileStorage:
    KIND = "a results file of ModelKnots"

    def __init__(self, path: Path, *, create: bool) -> None:
        self.where = path.as_posix()
        self._path = path
        self._locks: dict[Locked, Lock] = {}
        if not create and not path.is_file():
            # Connecting would make one.
            raise NoResults(self.where)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, isolation_level=None)
        except (OSError, sqlite3.Error) as error:
            raise StorageFailed("the results file", error) from None
        self._db.row_factory = sqlite3.Row

    def execute(self, statement: str, values: Sequence[object] = ()) -> Sequence[Row]:
        with self._failing():
            return self._db.execute(statement, values).fetchall()

    def number(self, table: str) -> int | None:
        return None

    def insert(self, table: str, number: int | None, values: Mapping[str, object]) -> int:
        if number is not None:
            values = {"id": number, **values}
        [row] = self.execute(f"{insertion(table, values)} RETURNING id", tuple(values.values()))
        stored: int = row["id"]
        return stored

    @contextmanager
    def all_or_nothing(self) -> Iterator[None]:
        self.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.execute("COMMIT")
        except BaseException:
            # SQLite may have done that already, for example when the disk is full.
            if self._db.in_transaction:
                self.execute("ROLLBACK")
            raise

    def try_out(self, tables: Sequence[str]) -> None:
        with suppress(OSError):
            free = shutil.disk_usage(self._path.resolve().parent).free
            if free < ROOM:
                raise StorageFailed(
                    "the results file", f"its disk has only {free / 1e6:.1f} MB left"
                )
        with self.changing_tables():
            # This writes, although it is the same number. An empty file has none, or 0.
            self.set_layout(self.layout() or 0)

    def come_back(self) -> None:
        """Nothing was lost: somebody else was writing for too long."""

    def one_at_a_time(self) -> AbstractContextManager[None]:
        return self.all_or_nothing()

    def layout(self) -> int | None:
        with self._failing():
            layout: int = self._db.execute("PRAGMA user_version").fetchone()[0]
            is_empty = not self._db.execute("SELECT 1 FROM sqlite_master").fetchone()
        return None if layout == 0 and is_empty else layout

    def changing_tables(self) -> AbstractContextManager[None]:
        return self.one_at_a_time()

    def change_tables(self, statement: str) -> None:
        self.execute(statement)

    def set_layout(self, layout: int) -> None:
        self.execute(f"PRAGMA user_version = {layout}")

    def lock(self, what: Locked) -> bool:
        if what not in self._locks:
            with self._failing():
                lock = Lock.take(self._path_of_lock(what))
            if not lock:
                return False
            self._locks[what] = lock
        return True

    def _path_of_lock(self, what: Locked) -> Path:
        """Where SQLite keeps the files it needs beside this one, also when this is a link."""
        path = self._path.resolve()
        ending = f"run{what}" if isinstance(what, int) else f"lock{number_of(what):08x}"
        return path.with_name(f"{path.name}-{ending}")

    def is_locked_by_others(self, what: Locked) -> bool:
        if what in self._locks:
            return False
        with self._failing():
            lock = Lock.take(self._path_of_lock(what))
        if lock:
            lock.release()
        return not lock

    def runs_of_others(self) -> list[int]:
        """Those that another ModelKnots has locked."""
        path = self._path.resolve()
        beginning = f"{path.name}-run"
        files = path.parent.glob(f"{glob.escape(beginning)}*")
        runs = sorted(int(run) for file in files if (run := file.name[len(beginning):]).isdecimal())
        return [run for run in runs if not self.lock(run)]

    def in_memory(self) -> "FileStorage":
        """The same results where nobody else sees them, to be changed while the file stays."""
        copy = FileStorage(Path(":memory:"), create=True)
        copy.where = self.where
        with self._failing():
            self._db.backup(copy._db)
        return copy

    def close(self) -> None:
        for lock in self._locks.values():
            lock.release()
        self._locks.clear()
        self._db.close()

    @contextmanager
    def _failing(self) -> Iterator[None]:
        try:
            yield
        except sqlite3.Error as error:
            # The first byte is the kind of error. The module's own ones have none.
            is_busy = getattr(error, "sqlite_errorcode", 0) & 0xFF == sqlite3.SQLITE_BUSY
            kind = StorageAway if is_busy else StorageFailed
            raise kind("the results file", error) from None


def number_of(name: str) -> int:
    """The same on every computer, from 0 to 2 to the power of 32."""
    return zlib.crc32(name.encode())


def insertion(table: str, columns: Collection[str], rows: int = 1) -> str:
    marks = f"({', '.join('?' * len(columns))})"
    return f"INSERT INTO {table} ({', '.join(columns)}) VALUES {', '.join([marks] * rows)}"
