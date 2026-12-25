"""A command of ModelKnots in a process of its own. So it can be stopped like one in a window, and
whatever happens to it leaves the service alone."""

import codecs
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress

ASKS = " [y/N] "
"""How each question of the command line ends."""


class Command:
    def __init__(self, arguments: Sequence[str], say: Callable[[str], None]) -> None:
        """`say` gets each line of its output."""
        self._say = say
        self._output: list[str] = [""]
        """Its lines. The last one is not complete yet."""
        self._printed_at = time.monotonic()
        self.is_stopping = False
        """Whether it was asked to stop."""
        self._lock = threading.Lock()
        environment = os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        self._process = subprocess.Popen(
            [sys.executable, "-m", "modelknots", *arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=environment,
            # Ctrl+C in the window of the service would reach it too, and a second one ends the
            # clean-up. The service passes on what it gets.
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            start_new_session=sys.platform != "win32",
        )
        assert self._process.stdin and self._process.stdout
        self._answers, self._printed = self._process.stdin, self._process.stdout
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while read := os.read(self._printed.fileno(), 65536):
            first, *more = decoder.decode(read).replace("\r", "").split("\n")
            with self._lock:
                self._printed_at = time.monotonic()
                self._output[-1] += first
                complete = [self._output[-1], *more][:-1]
                self._output += more
            for line in complete:
                self._say(line)

    @property
    def lines(self) -> list[str]:
        """What it has printed so far."""
        with self._lock:
            return self._output if self._output[-1] else self._output[:-1]

    @property
    def question(self) -> str | None:
        """What it waits for an answer to."""
        with self._lock:
            last = self._output[-1]
        return last.removesuffix(ASKS) if last.endswith(ASKS) and not self.is_over else None

    @property
    def quiet_s(self) -> float:
        """How long it has printed nothing."""
        with self._lock:
            return time.monotonic() - self._printed_at

    def answer(self, agrees: bool) -> None:
        """Does nothing when nothing was asked."""
        with self._lock:
            if not self._output[-1].endswith(ASKS):
                return
            # A terminal would show it and go to the next line.
            word = "y" if agrees else "n"
            line = f"{self._output[-1]}{word}"
            self._output[-1:] = [line, ""]
        self._say(line)
        with suppress(OSError):  # It may have just ended.
            self._answers.write(f"{word}\n".encode())
            self._answers.flush()

    @property
    def is_over(self) -> bool:
        return self._process.poll() is not None and not self._reader.is_alive()

    @property
    def code(self) -> int | None:
        return self._process.returncode if self.is_over else None

    @property
    def error(self) -> str | None:
        """What it says went wrong, if it ended with that."""
        lines = self.lines
        for number in reversed(range(len(lines))):
            if lines[number].startswith("error: "):
                more = [line.strip() for line in lines[number + 1 :] if line.startswith("  ")]
                return " ".join([lines[number].removeprefix("error: "), *more])
        return None

    def stop(self) -> None:
        """As Ctrl+C does. A run then cleans up, which can take minutes. A second time ends that
        too."""
        if self._process.poll() is None:
            self.is_stopping = True
            # Two branches, because a type check on Linux does not know the first one's signal.
            if sys.platform == "win32":
                self._process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                self._process.send_signal(signal.SIGINT)

    def wait(self, seconds: float | None = None) -> bool:
        """Whether it is over by then."""
        self._reader.join(seconds)
        if self._reader.is_alive():
            return False
        self._process.wait()
        return True
