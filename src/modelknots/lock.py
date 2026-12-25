"""What shows other windows that a ModelKnots is still at work. It ends with its process, however
that ends."""

import sqlite3
from contextlib import suppress
from pathlib import Path


class Lock:
    """On an empty file that SQLite takes for a database. So it holds wherever the results file
    itself can be shared: on Windows and Linux, and on another computer's disk as far as that has
    locks at all. The operating system releases it when the process is killed or its computer goes
    off. The number of a process would not do: it stays in the file then, and may be used again."""

    def __init__(self, path: Path, db: sqlite3.Connection) -> None:
        self._path = path
        self._db = db

    @staticmethod
    def take(path: Path) -> "Lock | None":
        """None when someone else has it."""
        db = sqlite3.connect(path, isolation_level=None, timeout=0)
        try:
            # Nothing is ever written, so it needs no file for a journal.
            db.execute("PRAGMA journal_mode = MEMORY")
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.Error as error:
            db.close()
            if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                return None
            raise
        return Lock(path, db)

    def release(self) -> None:
        try:
            # Before the lock ends, so that nobody locks a file that is about to go.
            self._path.unlink(missing_ok=True)
            self._db.close()
        except PermissionError:
            # Windows deletes no file that is open.
            self._db.close()
            with suppress(OSError):
                self._path.unlink(missing_ok=True)
