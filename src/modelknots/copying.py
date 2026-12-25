"""Having ModelHarbor copy a model to its serving tier for one test, and take it off again.

For that time the model is assigned to the serving tier. ModelHarbor makes and removes the copies by
itself then, so what matters most is that the model gets back the tier it had."""

import time
from collections.abc import Callable
from datetime import datetime

from modelknots.http import Refused
from modelknots.modelharbor import Goal, Loan, ModelHarbor, Request, Standing
from modelknots.problems import Problem
from modelknots.results import Results

ASK_S = 2
WAIT_S = 300
"""How long to wait for ModelHarbor while nothing gets any further."""
SETTLE_S = 10
"""For how long a request may still be carried out after its answer got lost."""
FOR_THE_TEST = "ModelKnots: on this tier only for a test"
BACK = "ModelKnots: the tier it had before the test"


class CopyForTest:
    def __init__(
        self, harbor: ModelHarbor, results: Results, loan: Loan, say: Callable[[str], None]
    ) -> None:
        self._harbor = harbor
        self._results = results
        self._loan = loan
        self._say = say
        self._copy: int | None = None
        """Its number in the results. None until ModelHarbor is asked."""
        self._note = ""
        """By which to know the request to copy it among others."""
        self._request: Request | None = None
        """That request. None when its answer got lost."""
        self._back: Request | None = None
        """The one to give it its tier back."""
        self._is_put_back = False
        self._has_given_up = False
        self.left: str | None = None
        """What is not as it was before the test, and why, if anything."""

    @property
    def is_asked_for(self) -> bool:
        return self._copy is not None

    @property
    def artifact(self) -> int:
        return self._loan.model.artifact

    @property
    def alias(self) -> str:
        return self._loan.model.alias

    def make(self, test_id: int) -> None:
        """Returns once the copy is verified. Raises a problem when there will be none."""
        # The user may have taken long to answer. What is on the tier by now has to stay there.
        self._loan = loan = self._harbor.library().for_test(self.alias)
        self._note = f"{FOR_THE_TEST}, asked {datetime.now():%Y-%m-%d %H:%M:%S}"
        self._copy = self._results.start_copy(test_id, self._harbor.address, loan)
        self.left = self._still_assigned("the run was stopped before that")
        self._say(
            f"Waiting for ModelHarbor to copy {self.alias} from {loan.model.source} to {loan.tier}"
        )
        try:
            self._request = self._harbor.assign(self.artifact, loan.tier, self._note)
        except Refused:
            # Nothing was changed, so there is nothing to undo.
            self._put_back_is_done()
            self._taken_off_is_done()
            self._copy = None
            raise
        self._wait_for_the_copy()
        self._say(f"Copied {self.alias}")

    def names(self) -> list[str]:
        """What the engine calls it. Empty as long as ModelHarbor has not seen it there."""
        return self._harbor.look().names(self.artifact)

    def _wait_for_the_copy(self) -> None:
        loan, patience, said = self._loan, _Patience(self._say), 0
        while True:
            standing = None
            held_up: str | None = "the copy did not get any further"
            try:
                if self._request and self._request.is_pending:
                    self._request = self._harbor.request(self._request.id)
                if self._request and self._request.is_pending:
                    held_up = "it wants your approval for the copy"
                else:
                    standing = self._harbor.standing(self.artifact, loan.tier, Goal.COPY)
            except Problem as problem:
                held_up = str(problem)
            if self._request and self._request.is_declined:
                raise Problem(
                    f"ModelHarbor did not accept the copy of {self.alias}: {self._request.detail}"
                )
            if standing:
                if standing.is_replaced:
                    raise Problem(
                        f"ModelHarbor replaced {self.alias} by a newer revision while it was copied"
                    )
                if standing.assigned_tier != loan.tier:
                    chosen = standing.assigned_tier or "no tier"
                    raise Problem(f"someone assigned {self.alias} to {chosen} while it was copied")
                if standing.is_verified:
                    return
                if standing.failed:
                    raise Problem(
                        f"ModelHarbor could not copy {self.alias}: {standing.failed}. Have it "
                        "retry that job there before you test the model again"
                    )
                held_up = standing.held_up or held_up
                if standing.share and (tenths := int(standing.share * 10)) > said:
                    said = tenths
                    self._say(f"Copied {standing.share:.0%} of {self.alias}")
            if not patience.lasts(standing, held_up):
                raise Problem(
                    f"ModelHarbor had not copied {self.alias} after {patience}: {held_up}"
                )
            time.sleep(ASK_S)

    def put_back(self) -> None:
        """Gives it back the tier it had, unless someone chose another one meanwhile. When it does
        not succeed, `left` says so. Goes on when it was interrupted, and is done only once."""
        if self._copy is None or self._is_put_back or self._has_given_up:
            return
        loan, patience, began = self._loan, _Patience(self._say), time.monotonic()
        self._say(f"Giving {self.alias} back to {loan.tier_before}")
        while True:
            problem = None
            try:
                if self._is_as_before(time.monotonic() - began):
                    self._put_back_is_done()
                    return
            except Problem as found:
                # Whatever it is, it may be over the next time.
                problem = str(found)
            back = self._back
            if back and back.is_pending:
                problem = "it wants your approval"
                self.left = (
                    f"{self.alias} is still assigned to {loan.tier}. ModelHarbor wants your "
                    f"approval before it gives it back to {loan.tier_before}"
                )
            elif back and back.is_declined:
                self.left = self._still_assigned(f"the request was declined ({back.detail})")
            elif problem:
                self.left = self._still_assigned(problem)
            elif back:
                self.left = self._still_assigned(
                    "ModelHarbor accepted the request, but the model did not get its tier back"
                )
            if (back and back.is_declined) or not patience.lasts(None, problem):
                self._has_given_up = True
                return
            time.sleep(ASK_S)

    def _is_as_before(self, waited_s: float) -> bool:
        """Whether its assigned tier needs nothing any more. Otherwise it asks for that."""
        loan = self._loan
        if not self._request:
            self._request = self._harbor.find_request(self._note)
        if not self._request:
            # Its answer got lost, so it may still be carried out.
            return waited_s >= SETTLE_S
        if self._request.is_pending:
            self._request = self._withdrawn(self._request)
        if self._request.is_declined:
            # It changed nothing. If the model is on that tier now, someone else wants it there.
            return True
        standing = self._harbor.standing(self.artifact, loan.tier, Goal.REMOVE)
        if standing.assigned_tier != loan.tier:
            return True
        if self._back and self._back.is_pending:
            self._back = self._harbor.request(self._back.id)
        else:
            self._back = self._harbor.assign(standing.artifact, loan.tier_before, BACK)
        return False

    def wait_until_taken_off(self) -> None:
        """ModelHarbor does it by itself as soon as the model has its tier back. When it does not
        get to it, `left` says so."""
        if self._copy is None or not self._is_put_back:
            return
        loan, patience = self._loan, _Patience(self._say)
        self._say(f"Waiting for ModelHarbor to take {self.alias} off {loan.tier}")
        while True:
            standing = None
            held_up = "it did not get any further"
            try:
                standing = self._harbor.standing(self.artifact, loan.tier, Goal.REMOVE)
            except Problem as problem:
                held_up = str(problem)
            if standing:
                if not standing.has_copy:
                    self._taken_off_is_done()
                    return
                if reason := self._why_it_stays(standing):
                    self.left = reason
                    return
                held_up = standing.held_up or held_up
            if not patience.lasts(standing, held_up):
                self.left = self._still_there(held_up)
                return
            time.sleep(ASK_S)

    def _why_it_stays(self, standing: Standing) -> str | None:
        tier = self._loan.tier
        if standing.assigned_tier is None:
            return (
                f"{self.alias} stays on {tier}, because someone let ModelHarbor place it by itself "
                "during the run"
            )
        if standing.assigned_tier == tier:
            return f"{self.alias} stays on {tier}, because someone assigned it there"
        if standing.is_replaced:
            return (
                f"{self.alias} is still on {tier}: ModelHarbor has replaced it by a newer revision "
                "meanwhile"
            )
        if standing.failed:
            return (
                f"{self.alias} is still on {tier}, because ModelHarbor could not take it off: "
                f"{standing.failed}. Have it retry that job there"
            )
        return None

    def _withdrawn(self, request: Request) -> Request:
        try:
            return self._harbor.cancel(request.id)
        except Refused:
            # The user has just decided on it.
            return self._harbor.request(request.id)

    def _still_assigned(self, why: str) -> str:
        loan = self._loan
        return (
            f"{self.alias} is still assigned to {loan.tier}. Assign it to {loan.tier_before} in "
            f"ModelHarbor again: {why}"
        )

    def _still_there(self, why: str | None = None) -> str:
        return (
            f"{self.alias} is still on {self._loan.tier}{f': {why}' if why else ''}. ModelHarbor "
            "takes it off by itself as soon as it can"
        )

    def _put_back_is_done(self) -> None:
        assert self._copy is not None
        self._is_put_back = True
        self.left = self._still_there()
        self._results.set_put_back(self._copy)

    def _taken_off_is_done(self) -> None:
        assert self._copy is not None
        self.left = None
        self._results.set_taken_off(self._copy)


class _Patience:
    """Ends when nothing has got any further for `WAIT_S`."""

    def __init__(self, say: Callable[[str], None]) -> None:
        self._say = say
        self._since = time.monotonic()
        self._progress: object = None
        self._said: str | None = None

    def lasts(self, standing: Standing | None, held_up: str | None) -> bool:
        now = time.monotonic()
        if standing and standing.progress not in (None, self._progress):
            self._progress, self._since = standing.progress, now
        if (standing is None or standing.held_up) and held_up not in (None, self._said):
            self._say(f"Waiting for ModelHarbor, up to {minutes(WAIT_S)}: {held_up}")
            self._said = held_up
        return now - self._since < WAIT_S

    def __str__(self) -> str:
        return f"{minutes(WAIT_S)} without progress"


def minutes(seconds: float) -> str:
    count = round(seconds / 60)
    return f"{count} minute{'' if count == 1 else 's'}"
