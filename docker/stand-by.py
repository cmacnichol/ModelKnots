"""Keeps a container of ModelKnots running in which nothing happens by itself, so that commands
can be run there with `docker exec`. It has to be the first process of the container.

Docker tells only this process that the container is stopped, and kills the others when it ends. A
run would then leave its model loaded. So it passes that on as Ctrl+C, and waits until all have
ended."""

import os
import signal
import sys
import time
from contextlib import suppress
from pathlib import Path


def commands() -> list[int]:
    """The processes of ModelKnots beside this one."""
    found = []
    for process in Path("/proc").glob("[0-9]*"):
        try:
            words = (process / "cmdline").read_bytes().split(b"\0")
        except OSError:  # It has just ended.
            continue
        if int(process.name) != os.getpid() and any(
            word.endswith(b"/modelknots") for word in words[:2]
        ):
            found.append(int(process.name))
    return found


def stop(*_: object) -> None:
    raise KeyboardInterrupt


if os.getpid() != 1:
    sys.exit("error: this only works as the first process of a container")
signal.signal(signal.SIGTERM, stop)
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # Only once, because a second Ctrl+C would end the clean-up.
    for each in commands():
        with suppress(OSError):  # It may have just ended, and the others still need this one.
            os.kill(each, signal.SIGINT)
while commands():
    time.sleep(0.2)
