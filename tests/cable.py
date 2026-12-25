"""What is between ModelKnots and the server with the database. A test can cut it."""

import socket
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress

LOST, ANSWER_LOST = "lost", "answer lost"
TABLES = ("run", "test", "sample", "copy", "copied")
STATEMENTS = ("BEGIN", "COMMIT", "INSERT", "UPDATE", "SELECT nextval", "SELECT * FROM",
              *(f"SELECT {table}.* FROM" for table in TABLES))
"""How those begin that a run stores or reads something with. Connecting again needs others."""


class Cable:
    def __init__(self, server: tuple[str, int]) -> None:
        self._server = server
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        self._pairs: list[tuple[socket.socket, socket.socket]] = []
        self._dead: set[socket.socket] = set()
        self.is_cut = False
        self.connected = 0
        """How often ModelKnots has connected through it."""
        self.on_statement: Callable[[str], str | None] = lambda statement: None
        """Called with what ModelKnots is about to send. It may say that this gets lost, or that its
        answer does. The connection is lost with it, and only that."""

    def cut(self) -> None:
        """Both sides notice it at once, and nobody can connect."""
        self.is_cut = True
        self.drop()

    def drop(self) -> None:
        """Ends the connections. New ones are possible."""
        for pair in self._pairs:
            for end in pair:
                _close(end)

    def go_silent(self) -> None:
        """Nobody notices: whatever is sent from now on just never arrives. New connections are
        possible."""
        self._dead |= {end for pair in self._pairs for end in pair}

    def mend(self) -> None:
        self.is_cut = False

    def _accept(self) -> None:
        while True:
            try:
                near, _ = self._listener.accept()
            except OSError:
                return
            if self.is_cut:
                near.close()
                continue
            try:
                far = socket.create_connection(self._server)
            except OSError:
                # Windows can run out of ports when many tests run at once.
                near.close()
                continue
            self.connected += 1
            for end in (near, far):
                end.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._pairs.append((near, far))
            lost = threading.Event()
            for one, other in ((near, far), (far, near)):
                threading.Thread(
                    target=self._pass_on, args=(one, other, lost, one is near), daemon=True
                ).start()

    def _pass_on(
        self, one: socket.socket, other: socket.socket, lost: threading.Event, is_near: bool
    ) -> None:
        while True:
            try:
                data = one.recv(65536)
            except OSError:
                data = b""
            if one in self._dead:
                if data:
                    continue
                return
            if is_near and (statement := _statement(data)).startswith(STATEMENTS):
                fate = self.on_statement(statement)
                if fate == LOST or self.is_cut:
                    data = b""
                elif fate == ANSWER_LOST:
                    lost.set()
            elif not is_near and lost.is_set():
                # So the server has done it.
                data = b""
            if not data:
                _close(one)
                _close(other)
                return
            with suppress(OSError):
                other.sendall(data)

    @classmethod
    @contextmanager
    def to(cls, server: tuple[str, int]) -> Iterator["Cable"]:
        cable = cls(server)
        threading.Thread(target=cable._accept, daemon=True).start()
        try:
            yield cable
        finally:
            _close(cable._listener)
            cable.drop()


def _close(end: socket.socket) -> None:
    # Only this wakes whoever is reading from it.
    with suppress(OSError):
        end.shutdown(socket.SHUT_RDWR)
    end.close()


def _statement(message: bytes) -> str:
    """Behind the kind and length of a message, and the empty name that a statement can have."""
    return message[5:].lstrip(b"\0").partition(b"\0")[0].decode(errors="replace")
