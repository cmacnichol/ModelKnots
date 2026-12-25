"""Having ModelHarbor copy a model to its serving tier for its tests, and take it off again.

For that time the model is assigned to the serving tier. ModelHarbor makes and removes the copies by
itself then, so what matters most is that the model gets back the tier it had."""

import time
from collections.abc import Callable, Collection, Iterable
from datetime import datetime

from modelknots.choosing import Choice
from modelknots.http import Refused
from modelknots.modelharbor import (
    Copied,
    CopiedModel,
    Goal,
    Loan,
    ModelHarbor,
    Request,
    Standing,
)
from modelknots.problems import Problem
from modelknots.results import Results, StoredCopy

ASK_S = 2
WAIT_S = 300
"""How long to wait for ModelHarbor while nothing gets any further."""
SETTLE_S = 10
"""For how long a request may still be carried out after its answer got lost."""
FIGURES_S = 10
"""How long to go on asking what a copy took. The test does not depend on it."""
FOR_THE_TEST = "ModelKnots: on this tier only for a test"
BACK = "ModelKnots: the tier it had before the test"


def shared_by(choices: Iterable[Choice], copied: Collection[Choice]) -> list[list[Choice]]:
    """The tests of those to be copied that need one copy together: all of a model's, unless another
    model is copied in between. That one may need the space."""
    shared: list[list[Choice]] = []
    for choice in choices:
        if choice not in copied:
            continue
        if shared and shared[-1][0].model == choice.model:
            shared[-1].append(choice)
        else:
            shared.append([choice])
    return shared


class CopyForTest:
    """One copy, for one or more tests of the model."""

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
        self._finished_before: set[int] = set()
        """The copies that ModelHarbor had finished before it was asked for this one."""
        self._asked_at = 0.0
        """When it was, on this computer's clock."""
        self._has_figures = False
        self._is_put_back = False
        self._has_given_up = False
        self._has_waited = False
        """For ModelHarbor to take it off, whether it did or not."""
        self.is_held = False
        """Whether ModelHarbor was asked for it, and nobody has begun to undo that."""
        self.trouble: str | None = None
        """Why there is nothing to test, once ModelHarbor was asked. No later test tries again."""
        self._is_agreed = False
        """The user has agreed to give it its tier back, whoever has assigned it."""
        self._waits_long = True
        """Off when it is not worth waiting for what only the user or the run can change."""
        self.left: str | None = None
        """What is not as it was before the test, and why, if anything."""

    @classmethod
    def of_earlier_run(
        cls,
        harbor: ModelHarbor,
        results: Results,
        stored: StoredCopy,
        request: Request | None,
        say: Callable[[str], None],
        *,
        waits_long: bool,
    ) -> "CopyForTest":
        """One to undo, once the user has agreed to that, or that ModelHarbor only has to take off.
        `request` is the one to copy it, if it was found."""
        copy = cls(harbor, results, stored.loan, say)
        copy._copy, copy._request = stored.id, request
        copy._is_agreed, copy._waits_long = True, waits_long
        copy._is_put_back = stored.is_put_back
        if stored.is_put_back:
            # ModelHarbor takes it off without being asked, so nobody waits for it to begin.
            copy._has_waited, copy.left = True, copy._still_there(None)
        else:
            copy.left = copy._still_assigned("ModelKnots was stopped before that")
        return copy

    def wait_again(self) -> None:
        """Call this when a run unloads everything. It is what a removal may have waited for."""
        self._waits_long, self._has_waited = True, False

    @property
    def artifact(self) -> int:
        return self._loan.model.artifact

    @property
    def alias(self) -> str:
        return self._loan.model.alias

    def provide(self, test_id: int) -> None:
        """Has it copied, unless it was for an earlier test. Returns when the copy is there and
        verified. Raises a problem when there will be none."""
        if self.trouble:
            raise Problem(self.trouble)
        is_first = self._copy is None
        try:
            if is_first:
                self._ask(test_id)
            # The user may have changed something since an earlier test.
            self._wait_for_the_copy("while" if is_first else "since")
        except Problem as problem:
            if self._copy is not None:
                self.trouble = str(problem)
            raise
        if is_first:
            self._say(f"Copied {self.alias}")

    def _ask(self, test_id: int) -> None:
        # The user may have taken long to answer. What is on the tier by now has to stay there.
        self._loan = loan = self._harbor.library().for_test(self.alias)
        self._finished_before = self._harbor.finished_copies()
        asked = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        self._note = f"{FOR_THE_TEST} of {self.alias}, asked {asked}"
        self._copy = self._results.start_copy(test_id, self._harbor.address, loan, self._note)
        self.is_held = True
        self.left = self._still_assigned("the run was stopped before that")
        self._say(
            f"Waiting for ModelHarbor to copy {self.alias} from {loan.model.source} to {loan.tier}"
        )
        self._asked_at = time.monotonic()
        try:
            self._request = self._harbor.assign(self.artifact, loan.tier, self._note)
        except Refused:
            # Nothing was changed, so there is nothing to undo.
            self._results.set_put_back(self._copy)
            self._results.set_taken_off(self._copy)
            self._copy, self.is_held, self.left = None, False, None
            raise

    def names(self) -> list[str]:
        """What the engine calls it. Empty as long as ModelHarbor has not seen it there."""
        return self._harbor.look().names(self.artifact)

    def store_what_it_took(self) -> None:
        """Call this as soon as the engine lists the model. What cannot be told is stored as not
        known. For a later test that shares the copy, nothing is left to do."""
        assert self._copy is not None
        if self._has_figures:
            return
        self._has_figures = True
        elapsed_s = time.monotonic() - self._asked_at
        self._results.set_copied(self._copy, self._copied().within(elapsed_s))

    def _copied(self) -> Copied:
        began = time.monotonic()
        while True:
            try:
                return self._harbor.copied(self._loan, self._finished_before)
            except Problem as problem:
                if time.monotonic() - began >= FIGURES_S:
                    return Copied((CopiedModel(self.alias),), None, None, str(problem))
            time.sleep(ASK_S)

    def _wait_for_the_copy(self, when: str) -> None:
        """`when` is how what others do now stands to the copy: `while` or `since` it was made."""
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
                        f"ModelHarbor replaced {self.alias} by a newer revision {when} it was "
                        "copied"
                    )
                if standing.assigned_tier != loan.tier:
                    chosen = standing.assigned_tier or "no tier"
                    raise Problem(f"someone assigned {self.alias} to {chosen} {when} it was copied")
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
                missing = "had not copied" if when == "while" else "did not confirm the copy of"
                raise Problem(f"ModelHarbor {missing} {self.alias} after {patience}: {held_up}")
            time.sleep(ASK_S)

    def put_back(self) -> None:
        """Gives it back the tier it had, unless someone chose another one meanwhile. When it does
        not succeed, `left` says so. Goes on when it was interrupted, and is done only once."""
        if self._copy is None or self._is_put_back or self._has_given_up:
            return
        self.is_held = False
        loan, patience, began = self._loan, _Patience(self._say), time.monotonic()
        is_refused = False
        self._say(f"Giving {self.alias} back to {loan.tier_before}")
        while True:
            problem, was_refused, is_refused = None, is_refused, False
            try:
                if self._is_as_before(time.monotonic() - began):
                    self._put_back_is_done()
                    return
            except Problem as found:
                # Whatever it is, it may be over the next time.
                problem = str(found)
                is_refused = isinstance(found, Refused) and not self._waits_long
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
            if is_refused:
                # Once more, because it also refuses what someone else has just done.
                goes_on = not was_refused
            else:
                goes_on = not (back and back.is_declined) and patience.lasts(None, problem)
            if not goes_on:
                self._has_given_up = True
                return
            time.sleep(ASK_S)

    def _is_as_before(self, waited_s: float) -> bool:
        """Whether its assigned tier needs nothing any more. Otherwise it asks for that."""
        loan = self._loan
        if not self._request and not self._is_agreed:
            self._request = self._harbor.find_request(self._note)
            if not self._request:
                # Its answer got lost, so it may still be carried out.
                return waited_s >= SETTLE_S
        if self._request and self._request.is_pending:
            self._request = self._withdrawn(self._request)
        if self._request and self._request.is_declined:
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
        self._has_waited = True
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
                if not standing.has_copy and not standing.is_moving:
                    self._taken_off_is_done()
                    return
                if reason := self._why_it_stays(standing):
                    self.left = reason
                    return
                held_up = standing.held_up or held_up
            is_worth_it = self._waits_long or not (standing and standing.held_up)
            if not is_worth_it or not patience.lasts(standing, held_up):
                self.left = self._still_there(held_up)
                return
            time.sleep(ASK_S)

    def wait_while_it_moves(self) -> None:
        """What was given up on may go on later, or only begin then. Raises a problem when it does
        not end."""
        self.look_again()
        if self._is_put_back and not self._has_waited:
            # It got its tier back only now, so ModelHarbor is about to take it off.
            self.wait_until_taken_off()
        patience, is_waiting = _Patience(self._say), False
        while (standing := self.look_again()) and standing.is_moving:
            if not patience.lasts(standing, None):
                raise Problem(
                    f"ModelHarbor was still copying or removing {self.alias} after {patience}"
                )
            if not is_waiting:
                self._say(f"Waiting for ModelHarbor, which is copying or removing {self.alias}")
            is_waiting = True
            time.sleep(ASK_S)

    def has_moved(self) -> bool:
        """Whether ModelHarbor is at work on it again, or was since the last look, as far as it
        tells."""
        standing = self.look_again()
        return bool(standing and (standing.is_moving or not self.left))

    def look_again(self) -> Standing | None:
        """At what was given up on, if anything. It may be done by now."""
        if self._copy is None or self.is_held or not self.left:
            return None
        try:
            # The request first: it may be approved at any moment, and then the tier changes.
            is_over = self._is_put_back or self._request_is_over()
            standing = self._harbor.standing(self.artifact, self._loan.tier, Goal.REMOVE)
        except Problem:
            return None
        if is_over and not self._is_put_back and standing.assigned_tier != self._loan.tier:
            self._put_back_is_done()
        if self._is_put_back and not standing.has_copy and not standing.is_moving:
            self._taken_off_is_done()
        return standing

    def _request_is_over(self) -> bool:
        """Whether the one to copy it can change nothing any more."""
        if not self._request:
            if self._is_agreed:
                return True
            self._request = self._harbor.find_request(self._note)
        elif self._request.is_pending:
            self._request = self._harbor.request(self._request.id)
        return self._request is not None and not self._request.is_pending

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
            now = self._harbor.request(request.id)
            if now.is_pending:
                raise
            # The user has just decided on it.
            return now

    def _still_assigned(self, why: str) -> str:
        loan = self._loan
        if self._request and self._request.is_pending:
            return (
                f"ModelHarbor still has the request to assign {self.alias} to {loan.tier}. "
                f"Withdraw it there: {why}"
            )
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
