"""Where the tables with the results are kept. Whatever differs between a file and a database on a
server is in its storage, so the rest knows only one kind of SQL."""

import glob
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Protocol

from modelknots.lock import Lock
from modelknots.problems import Problem


class NoResults(Problem):
    """There are none yet, and nobody asked to begin."""

    def __init__(self, where: str) -> None:
        super().__init__(f"there are no results in {where} yet")


class StorageFailed(Exception):
    """It could not read or write. This is no `Problem`, because nobody may go on after it as after
    something that only one test had."""

    def __init__(self, what: str, why: object) -> None:
        self.why = " ".join(str(why).split())
        super().__init__(f"{what} failed ({self.why})")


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

    def all_or_nothing(self) -> AbstractContextManager[None]:
        """When something within it fails, everything stays as it was."""

    def one_at_a_time(self) -> AbstractContextManager[None]:
        """All or nothing too, and every other ModelKnots waits here meanwhile."""

    def layout(self) -> int | None:
        """None when there are no tables yet."""

    def changing_tables(self) -> AbstractContextManager[None]:
        """One at a time, with what the first table needs."""

    def change_tables(self, statement: str) -> None:
        """One of `tables`."""

    def set_layout(self, layout: int) -> None: ...

    def lock(self, run: int) -> bool:
        """Shows every other ModelKnots until `close` that this run is still going on, or is taken
        care of. False when another one has it. Whoever kept it and was stopped has it no more."""

    def is_locked_by_others(self, run: int) -> bool:
        """Whether another ModelKnots has the lock of this run. It takes none."""

    def close(self) -> None: ...


class FileStorage:
    KIND = "a results file of ModelKnots"

    def __init__(self, path: Path, *, create: bool) -> None:
        self.where = path.as_posix()
        self._path = path
        self._locks: dict[int, Lock] = {}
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

    @contextmanager
    def all_or_nothing(self) -> Iterator[None]:
        self.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.execute("ROLLBACK")
            raise
        self.execute("COMMIT")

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

    def lock(self, run: int) -> bool:
        if run not in self._locks:
            with self._failing():
                lock = Lock.take(self._path_of_lock(run))
            if not lock:
                return False
            self._locks[run] = lock
        return True

    def _path_of_lock(self, run: int) -> Path:
        """Where SQLite keeps the files it needs beside this one, also when this is a link."""
        path = self._path.resolve()
        return path.with_name(f"{path.name}-run{run}")

    def is_locked_by_others(self, run: int) -> bool:
        if run in self._locks:
            return False
        with self._failing():
            lock = Lock.take(self._path_of_lock(run))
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
            raise StorageFailed("the results file", error) from None
