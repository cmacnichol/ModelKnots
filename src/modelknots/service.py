"""The ModelKnots that stays at work and starts each job at its set times. There is one for all that
share the results."""

import os
import signal
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, closing, suppress
from datetime import UTC, datetime
from pathlib import Path

from modelknots.command import Command
from modelknots.jobs import Start
from modelknots.problems import Problem
from modelknots.results import Place, Results, this_computer
from modelknots.storage import StorageFailed

LOOK_S = 5
"""How often to look at the clock."""
AGAIN_S = 30
"""When to try again after a start that began no run, for example because the provider was in use.
Also when to look for results that were away."""
ANSWER_S = 600
"""When to take no for the answer to a question that was asked in the web app. No job can start
while it is open."""
STUCK_S = 600
"""After how long without a look at the clock the service counts as stuck. That is far longer than a
look with a database that does not answer, because whoever replaces a stuck service ends its run."""


class Service:
    def __init__(
        self, place: Place, options: Sequence[str], say: Callable[[str], None]
    ) -> None:
        """`options` tell a command where the config file and the results are."""
        self._place = place
        self._options = options
        self._say = say
        self._runner = threading.Lock()
        self._command: Command | None = None
        self.count = 0
        """How many it has started. So it is the number of the last one."""
        self._for: Start | None = None
        """What this command was started for, when it was a set time."""
        self._not_before: dict[int, float] = {}
        """When to try each start again."""
        self._trouble: str | None = None
        self._is_stopping = threading.Event()
        self._looked_at = time.monotonic()

    # What the web app needs

    @property
    def command(self) -> Command | None:
        """The one that is going on, or was the last."""
        return self._command

    @property
    def is_busy(self) -> bool:
        return self._command is not None and not self._command.is_over

    @property
    def is_well(self) -> bool:
        """Whether it still looks at the clock. One that waits for its results or for another
        service does, and one that ends has nothing to look at any more."""
        return self._is_stopping.is_set() or time.monotonic() - self._looked_at < STUCK_S

    def begin(self, command: Sequence[str], names: Sequence[str]) -> Command:
        """What the user starts here. It asks as in a window. The `names` are what the command is
        about, and none of them is taken for an option."""
        with self._runner:
            if self.is_busy:
                raise Problem("something else is going on here. Nothing was started")
            if self._is_stopping.is_set():
                raise Problem("the service is about to end. Nothing was started")
            self._for = None
            return self._run([*command, *self._options, "--", *names])

    def _run(self, arguments: Sequence[str]) -> Command:
        self._command = Command(arguments, self._say)
        self.count += 1
        return self._command

    # What it does by itself

    def work(self) -> None:
        """Until it is interrupted. Then it has the run that is going on clean up."""
        try:
            while True:
                self._looked_at = time.monotonic()
                try:
                    self._work_while_the_results_are_there()
                except StorageFailed as trouble:
                    self._report(str(trouble))
                    time.sleep(AGAIN_S)
        finally:
            self._stop()

    def _work_while_the_results_are_there(self) -> None:
        with closing(Results(self._place, create=True)) as results:
            jobs = results.jobs
            while not jobs.take_charge(this_computer()):
                self._looked_at = time.monotonic()
                seen = jobs.service()
                self._report(
                    f"another service has the jobs{f', on {seen.computer}' if seen else ''}. "
                    "This one waits for it to end"
                )
                self._take_no_for_an_answer()
                time.sleep(LOOK_S)
            self._trouble = None
            self._say(
                f"The service is at work on {this_computer()}, by the time zone "
                f"{datetime.now().astimezone().tzname()}. It has {_counted(len(jobs.all()))}"
            )
            while True:
                self._look(results)
                time.sleep(LOOK_S)

    def _look(self, results: Results) -> None:
        self._looked_at = time.monotonic()
        self._take_no_for_an_answer()
        now = datetime.now(UTC)
        jobs = results.jobs
        jobs.look_at_the_clock(now)
        with self._runner:
            self._see_what_became_of_it(results)
            known = {job.name: job for job in jobs.all()}
            for start in jobs.waiting():
                job = known.get(start.job)
                if self.is_busy and self._for and self._for.id == start.id:
                    continue
                if not job:
                    self._give_up(results, start, "the job was removed")
                elif now >= job.given_up_at(start.due):
                    self._give_up(results, start, start.reason or "it could not begin in time")
                elif not self.is_busy and time.monotonic() >= self._not_before.get(start.id, 0):
                    self._say(f"{_now()}  {start.job} is due")
                    self._for = start
                    self._run(
                        ["job", "start", start.job, "--due", str(start.id), *self._options]
                    )

    def _take_no_for_an_answer(self) -> None:
        command = self._command
        if command and command.question and command.quiet_s > ANSWER_S:
            self._say(f"{_now()}  nobody has answered for {ANSWER_S // 60} minutes. So it is no")
            command.answer(False)

    def _see_what_became_of_it(self, results: Results) -> None:
        if self._for is None or not self._command or not self._command.is_over:
            return
        start, self._for = results.jobs.start(self._for.id), None
        if start.is_waiting:
            why = self._command.error or f"ModelKnots ended with code {self._command.code}"
            results.jobs.set_reason(start, why, gives_up=False)
            self._not_before[start.id] = time.monotonic() + AGAIN_S
        else:
            self._not_before.pop(start.id, None)

    def _give_up(self, results: Results, start: Start, why: str) -> None:
        results.jobs.set_reason(start, why, gives_up=True)
        self._not_before.pop(start.id, None)
        self._say(f"{_now()}  {start.job} is skipped: {why}")

    def _report(self, trouble: str) -> None:
        """Only once, however long it lasts."""
        if trouble != self._trouble:
            self._say(f"{_now()}  {trouble}")
        self._trouble = trouble

    def _stop(self) -> None:
        self._is_stopping.set()
        command = self._command
        if not command or command.is_over:
            return
        self._say("The service ends as soon as the run has cleaned up")
        if not command.is_stopping:
            command.stop()
        while True:
            try:
                while not command.wait(0.5):
                    pass
                return
            except KeyboardInterrupt:
                # Whoever is so impatient ends the clean-up too.
                command.stop()


def _counted(jobs: int) -> str:
    return "no job yet" if not jobs else f"{jobs} job{'s' * (jobs > 1)}"


def _now() -> str:
    return f"{datetime.now():%Y-%m-%d %H:%M}"


def _interrupt(*_: object) -> None:
    raise KeyboardInterrupt


def serve(service: Service, beside: AbstractContextManager[None]) -> None:
    """Returns when it was stopped. `beside` is there as long as the service is, so also while a run
    cleans up."""
    is_first = os.getpid() == 1
    signal.signal(signal.SIGTERM, _interrupt)
    with suppress(KeyboardInterrupt), beside:
        service.work()
    if is_first:
        _end_the_others()


def _end_the_others() -> None:
    """As the first process of a container. Docker tells only that one when the container is
    stopped, and kills the others when it ends. A run that was started there with `docker exec`
    would then leave its model loaded."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # Only once, because a second Ctrl+C would end the clean-up.
    for each in _others():
        with suppress(OSError):  # It may have just ended.
            os.kill(each, signal.SIGINT)
    while _others():
        time.sleep(0.2)


def _others() -> list[int]:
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
