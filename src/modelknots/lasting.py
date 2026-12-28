"""Storing what a run finds out, although its storage may go away meanwhile. A short interruption is
waited for. After a longer one nothing is stored any more, and the run only remembers what it has,
so that it can still clean up and show it."""

import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from modelknots.problems import Problem
from modelknots.storage import (
    FileStorage,
    Locked,
    NumberTaken,
    Row,
    Storage,
    StorageAway,
    StorageFailed,
)
from modelknots.tables import prepare

AWAY_S = 300
"""How long to wait for a storage that is away. Long enough for a server that starts again. What is
loaded for a test stays loaded meanwhile, and a copied model on the SSD."""
_MINUTES = f"{AWAY_S // 60} minutes"
ASK_S = 2
SLOW_S = 1
"""Whoever interrupts something that takes this long does not want to wait for the storage."""


class LastingStorage:
    """All that a run stores goes into its memory too, in the same tables."""

    def __init__(
        self,
        storage: Storage,
        say: Callable[[str], None] | None,
        check: Callable[[Storage], None],
    ) -> None:
        """Without `say` it is no run, and nothing is waited for or remembered. `check` is called
        when the storage is back and raises a failure if the run cannot go on."""
        self._storage = storage
        self._say = say
        self._check = check
        self._memory: Storage | None = None
        if say:
            self._memory = FileStorage(Path(":memory:"), create=True)
            prepare(self._memory, create=True)
        self.failure: StorageFailed | None = None
        """Why nothing is stored any more. From then on nothing is tried or waited for again."""

    def read(self, statement: str, values: Sequence[object] = ()) -> Sequence[Row]:
        """From memory when the storage has failed, so only what this run has stored."""
        try:
            return self._try(lambda: self._storage.execute(statement, values))
        except StorageFailed:
            if not self._memory:
                raise
            return self._memory.execute(statement, values)

    def begin(self, table: str, values: Mapping[str, object]) -> int:
        """Stores something that begins now, and returns its number. When that fails, it has not
        begun, also not in memory."""
        number = self._insert(table, values)
        if self._memory:
            self._memory.insert(table, number, values)
        return number

    def begin_run(self, values: Mapping[str, object]) -> int:
        """And locks it before anyone else can see it, and take it for a stopped one."""
        number = self._try(lambda: self._storage.number("run"))

        def store() -> int:
            with self._storage.all_or_nothing():
                run = self._storage.insert("run", number, values)
                if not self._storage.lock(run):
                    raise Problem(f"another window has the lock of run {run}")
            return run

        def store_with_another_number() -> int:
            nonlocal number
            while True:
                try:
                    return store()
                except NumberTaken:
                    # By a run of a file, which was just taken over.
                    number = self._storage.number("run")

        run = self._try(store_with_another_number)
        if self._memory:
            self._memory.insert("run", run, values)
        return run

    def add(self, table: str, values: Mapping[str, object]) -> None:
        """Stores something that is there already, so it is remembered whatever happens."""
        if self._memory:
            self._memory.insert(table, None, values)
        self._insert(table, values)

    def number(self, table: str) -> int | None:
        """For an insertion within a `change`. That one raises why there is none."""
        try:
            return self._try(lambda: self._storage.number(table))
        except StorageFailed:
            if not self._memory:
                raise
            return None

    def change(self, do: Callable[[Storage], object], *, stops: bool = True) -> None:
        """Stores all that `do` does, or nothing of it. It is remembered whatever happens. `do` gets
        the storage and may be called several times, which must make no difference. A failure is
        raised unless it `stops` nothing, because the run is cleaning up."""
        def store() -> None:
            with self._storage.all_or_nothing():
                do(self._storage)

        if self._memory:
            do(self._memory)
        try:
            self._try(store)
        except StorageFailed:
            if stops or not self._memory:
                raise
        except KeyboardInterrupt:
            if self._memory and not self.failure:
                # Nothing but the key has stopped it, and nobody would do it again.
                with suppress(StorageFailed):
                    self._try(store)
            raise

    def execute(
        self, statement: str, values: Sequence[object] = (), *, stops: bool = True
    ) -> None:
        self.change(lambda storage: storage.execute(statement, values), stops=stops)

    def once[T](self, do: Callable[[Storage], T]) -> T:
        """For what the next command can make up for. Nothing is waited for or remembered."""
        if self.failure:
            raise self.failure
        return do(self._storage)

    def lock(self, what: Locked) -> bool:
        return self._try(lambda: self._storage.lock(what))

    def is_locked_by_others(self, what: Locked) -> bool:
        return self._try(lambda: self._storage.is_locked_by_others(what))

    def is_at_work_elsewhere(self, run: Locked) -> bool:
        """Whether another ModelKnots is at work on this run or matchup. One that is at work itself
        only reads its own, also when the storage has failed."""
        return not self._memory and self.is_locked_by_others(run)

    def stay(self) -> None:
        """Notices when the storage has gone away, which ends the locks."""
        self._try(lambda: self._storage.execute("SELECT 1"))

    def check(self) -> None:
        self._try(lambda: self._check(self._storage))

    def close(self) -> None:
        self._storage.close()
        if self._memory:
            self._memory.close()

    def _insert(self, table: str, values: Mapping[str, object]) -> int:
        number = self._try(lambda: self._storage.number(table))
        return self._try(lambda: self._storage.insert(table, number, values))

    def _try[T](self, do: Callable[[], T]) -> T:
        """Again and again while the storage is away, so `do` may be called several times."""
        if self.failure:
            raise self.failure
        began = time.monotonic()
        away: StorageAway | None = None
        is_waiting = False
        try:
            while True:
                try:
                    if away:
                        self._storage.come_back()
                        self._check(self._storage)
                    done = do()
                    if self._say and is_waiting:
                        self._say("It is back")
                    return done
                except StorageAway as found:
                    if not self._say:
                        raise
                    # The first time, it may only have closed the connection.
                    if away:
                        if time.monotonic() - began >= AWAY_S:
                            raise StorageFailed(
                                found.what, f"away for {_MINUTES}: {found.why}"
                            ) from None
                        if not is_waiting:
                            self._say(f"Waiting for {found.what}, up to {_MINUTES}: {found.why}")
                        is_waiting = True
                        time.sleep(ASK_S)
                    away = found
        except StorageFailed as failure:
            self.failure = failure
            if self._say:
                self._say(f"Nothing can be stored from now on: {failure}")
            raise
        except KeyboardInterrupt:
            if self._say and (away or time.monotonic() - began >= SLOW_S):
                why = away.why if away else "no answer yet"
                self.failure = StorageFailed(
                    self._storage.where, f"interrupted while ModelKnots waited for it: {why}"
                )
            raise
