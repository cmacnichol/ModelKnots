"""Having the host to itself for a run, through a Berth that can reserve it. What is known about its
API: HANDOFF.md, "Berth as a provider"."""

import threading
from collections.abc import Callable
from typing import Any

from modelknots.berth import in_words
from modelknots.http import Api
from modelknots.problems import Problem

RESERVATION = "/api/v1/reservation"
HEADER = "X-Berth-Reservation"
HOLDER = "ModelKnots"
"""What Berth tells others about who has the host."""

LASTS_S = 120
"""How long the reservation lasts each time. A ModelKnots that was killed keeps others away for no
longer than this."""
RENEW_S = 30
"""How often to renew it. The other time is for a Berth that does not answer for a while."""
AGAIN_S = 5
"""When to try again when Berth did not answer."""
ANSWER_S = 10

HELD = "the host was reserved for this run, so Berth refused the requests of everybody else"
LOST = (
    "the reservation of the host was over before the end of this test, so a short request of "
    "someone else may have gone unnoticed"
)
UNCLEAR = "nobody could tell whether the host was reserved until the end of this test"


class Reservation:
    """Of the host, for one run. It renews itself, also while the run waits for a load or an answer.
    When it is lost, the run goes on without one and does not take it again: whoever owns the host
    may have ended it.

    Its id is a secret, and it is part of the path here. So no error of these requests is shown."""

    def __init__(self, connect: Callable[[], Api]) -> None:
        """`connect` makes an `Api` with the admin key. One is not for two threads."""
        self._api, self._api_to_renew = connect(), connect()
        self._id: str | None = None
        self._say: Callable[[str], None] = print
        self._is_over = threading.Event()
        """The run needs it no more."""
        self._is_lost = False
        self._lock = threading.Lock()

    def begin(self, say: Callable[[str], None]) -> None:
        """Raises who has the host when somebody else does. `say` may be called at any time until
        the `end`."""
        self._say = say
        self._id, other = self._api.ask(
            RESERVATION,
            {"for": HOLDER, "seconds": LASTS_S},
            _read_new,
            ok=(201, 409),
            within_s=ANSWER_S,
        )
        if other:
            raise Problem(f"the host is reserved for {other}. Nothing was started")
        threading.Thread(target=self._keep, daemon=True).start()

    def end(self) -> None:
        """Can be called again, for example when the first time was interrupted. Then Berth lets
        others in again."""
        if self._id is None:
            return
        self._is_over.set()
        if not self._is_lost:
            try:
                # 404: it is over already.
                self._api.delete(f"{RESERVATION}/{self._id}", ok=(200, 404), within_s=ANSWER_S)
            except Problem:
                self._say(
                    "note: Berth did not answer when the reservation of the host was to end. It "
                    f"ends by itself within {LASTS_S // 60} minutes"
                )
        self._id = None

    @property
    def headers(self) -> dict[str, str]:
        """What a request needs so that Berth does not refuse it."""
        return {HEADER: self._id} if self._id and not self._is_lost else {}

    def note(self) -> str | None:
        """What to know about a test that began after the `begin` and is over now."""
        if self._id is None:
            return None
        # Berth renews only what has lasted without a gap.
        return {True: HELD, False: LOST, None: UNCLEAR}[self._renew(self._api)]

    def _keep(self) -> None:
        wait_s = RENEW_S
        while not self._is_over.wait(wait_s):
            is_held = self._renew(self._api_to_renew)
            if self._is_lost:
                return
            wait_s = AGAIN_S if is_held is None else RENEW_S

    def _renew(self, api: Api) -> bool | None:
        """Whether the host was reserved until now. None when nobody can tell."""
        if self._is_lost:
            return False
        try:
            status, _ = api.ask_which(
                f"{RESERVATION}/{self._id}",
                {"seconds": LASTS_S},
                lambda _: None,
                ok=(200, 404),
                within_s=ANSWER_S,
            )
        except Problem:
            return None
        if status == 404 and not self._is_over.is_set():
            self._lose()
        return status == 200

    def _lose(self) -> None:
        with self._lock:
            if self._is_lost:
                return
            self._is_lost = True
        self._say(
            "note: the host is no longer reserved for this run: the reservation was ended in "
            "Berth, or Berth was started again or out of reach. Others can use the host again. "
            "The run goes on, and its results say so. A resident model that it unloads from now on "
            "stays unloaded"
        )


def _read_new(answer: Any) -> tuple[str | None, str | None]:
    """The id, or who has the host already."""
    if "id" in answer:
        return str(answer["id"]), None
    return None, in_words(answer["reservation"])
