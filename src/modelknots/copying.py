"""Having ModelHarbor copy a model to its serving tier for its tests, and take it off again.

For that time the model is assigned to the serving tier. ModelHarbor makes and removes the copies by
itself then, so what matters most is that the model gets back the tier it had.

A model without an assigned tier is to stay without one. It is moved there once, and back again.
ModelHarbor would leave it there, so what matters most is that it accepts the move back. It leaves
what came along there in any case, such as a draft model."""

import time
from collections.abc import Callable, Collection, Iterable
from datetime import datetime

from modelknots import clock
from modelknots.choosing import Choice
from modelknots.http import Refused
from modelknots.modelharbor import (
    Copied,
    CopiedModel,
    Goal,
    Loan,
    ModelHarbor,
    Request,
    Situation,
    Standing,
    by_note,
    gb,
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
BACK_ONCE = "ModelKnots: back from there after the test"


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
        self._was_approved = False
        """Whether that may have begun to have something done."""
        self._back_note = ""
        self._back: Request | None = None
        """The one to give it its tier back, or to move it back."""
        self._wanted_by_others: Request | None = None
        """What someone else has asked for since. That counts."""
        self._not_asked_any_more: dict[int, str] = {}
        """What someone else had asked for, and ModelHarbor withdrew when the model got its tier
        back, by the number of the request."""
        self._finished_before: set[int] = set()
        """The copies that ModelHarbor had finished before it was asked for this one."""
        self._asked_at = 0.0
        """When it was, on this computer's clock."""
        self._has_figures = False
        self._is_put_back = False
        self._has_given_up = False
        self._has_waited = False
        """For ModelHarbor to take it off, whether it did or not."""
        self._is_taken_off = False
        self.is_held = False
        """Whether ModelHarbor was asked for it, and nobody has begun to undo that."""
        self.trouble: str | None = None
        """Why there is nothing to test, once ModelHarbor was asked. No later test tries again."""
        self._is_agreed = False
        """The user has agreed to undo it, whoever has asked for it."""
        self._waits_long = True
        """Off when it is not worth waiting for what only the user or the run can change."""
        self.left: str | None = None
        """What is not as it was before the test, and why, if anything."""
        self._left_along: dict[int, str] = {}
        """The same for each artifact that came along."""
        self._awaited: set[int] = set()
        """Those of them that ModelHarbor may still copy or take off by itself."""
        self._made_room: tuple[str, ...] = ()
        """The other models that ModelHarbor took off for this one."""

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
        back: Request | None = None,
    ) -> "CopyForTest":
        """One to undo, once the user has agreed to that, or that ModelHarbor only has to take off.
        `request` is the one to copy it and `back` the one to move it back, if they were found."""
        copy = cls(harbor, results, stored.loan, say)
        copy._copy, copy._request, copy._back = stored.id, request, back
        copy._was_approved = not (request and request.is_pending)
        copy._is_agreed, copy._waits_long = True, waits_long
        copy._is_put_back = stored.is_put_back
        if stored.is_put_back:
            # ModelHarbor takes it off without being asked, so nobody waits for it to begin.
            copy._has_waited, copy.left = True, copy._still_there(None)
        elif back and back.is_pending:
            copy.left = copy._wants_approval()
        else:
            copy.left = copy._not_back("ModelKnots was stopped before that")
        copy._expect_what_comes_along()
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

    @property
    def all_left(self) -> list[str]:
        """`left`, and the same for all else that this has changed."""
        room = [
            f"{name} is no longer on {self._loan.tier}: ModelHarbor took it off to make room for "
            f"{self.alias}"
            for name in self._made_room
        ]
        return [
            *([self.left] if self.left else ()),
            *self._left_along.values(),
            *room,
            *self._not_asked_any_more.values(),
        ]

    @property
    def may_change(self) -> bool:
        """Whether something was given up on that ModelHarbor may still get to."""
        return self._copy is not None and not self.is_held and self._count_open() > 0

    def _count_open(self) -> int:
        return bool(self.left) + len(self._awaited)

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
        agreed = {(each.name, each.stays) for each in self._loan.model.brings}
        loan = self._harbor.library().for_test(self.alias)
        for each in loan.model.brings:
            if (each.name, each.stays) not in agreed:
                stays = f" and might stay on {loan.tier}" if each.stays else ""
                raise Problem(
                    f"{each.name} would come along with {self.alias}{stays} by now, and the "
                    "question did not say so"
                )
        self._loan = loan
        self._finished_before = self._harbor.finished_copies()
        self._note = self._dated(FOR_THE_TEST)
        self._copy = self._results.start_copy(test_id, self._harbor.address, loan, self._note)
        self.is_held = True
        self.left = self._not_back("the run was stopped before that")
        self._expect_what_comes_along()
        self._say(
            f"Waiting for ModelHarbor to copy {self.alias} from {loan.model.source} to {loan.tier}"
        )
        self._asked_at = clock.now()
        ask = self._harbor.assign if loan.is_assigned else self._harbor.move_once
        try:
            self._request = ask(self.artifact, loan.tier, self._note)
        except Refused:
            self._nothing_was_done()
            raise
        self._was_approved = not self._request.is_pending

    def _expect_what_comes_along(self) -> None:
        brings = self._loan.model.brings
        self._awaited = {each.artifact for each in brings}
        self._left_along = {
            each.artifact: f"{each.name} may still be on {self._loan.tier}: it came along with "
            f"{self.alias}"
            for each in brings
        }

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
        elapsed_s = clock.now() - self._asked_at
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
        patience, said = _Patience(self._say), 0
        while True:
            # A copy can take an hour, and nothing is stored meanwhile.
            self._results.stay()
            situation = None
            held_up: str | None = "the copy did not get any further"
            try:
                if self._request and self._request.is_open:
                    self._request = self._harbor.request(self._request.id)
                if self._request and self._request.is_pending:
                    held_up = "it wants your approval for the copy"
                elif self._request and not self._request.is_declined:
                    self._was_approved = True
                if self._was_approved:
                    situation = self._harbor.situation(self._loan, Goal.COPY)
            except Problem as problem:
                held_up = str(problem)
            if situation:
                if self._is_complete(situation, when):
                    return
                held_up = _held_up(situation) or held_up
                share = situation.model.share
                if share and (tenths := int(share * 10)) > said:
                    said = tenths
                    self._say(f"Copied {share:.0%} of {self.alias}")
            if self._request and self._request.is_declined:
                raise Problem(
                    f"ModelHarbor did not accept the copy of {self.alias}: {self._request.detail}"
                )
            if not patience.lasts(situation, held_up):
                missing = "had not copied" if when == "while" else "did not confirm the copy of"
                raise Problem(f"ModelHarbor {missing} {self.alias} after {patience}: {held_up}")
            time.sleep(ASK_S)

    def _is_complete(self, situation: Situation, when: str) -> bool:
        """Raises a problem when it will not be."""
        loan, model = self._loan, situation.model
        if model.is_replaced:
            raise Problem(
                f"ModelHarbor replaced {self.alias} by a newer revision {when} it was copied"
            )
        if model.assigned_tier != (loan.tier if loan.is_assigned else None):
            chosen = model.assigned_tier or "no tier"
            raise Problem(f"someone assigned {self.alias} to {chosen} {when} it was copied")
        everything = {self.alias: model} | {
            each.name: situation.along[each.artifact] for each in loan.model.brings
        }
        if all(standing.is_verified for standing in everything.values()):
            return True
        for name, standing in everything.items():
            if standing.failed:
                # ModelHarbor may copy the others all the same.
                raise Problem(
                    f"ModelHarbor could not copy {name}: {standing.failed}. Have it retry that job "
                    "there before you test the model again"
                )
            is_over = self._request and self._request.is_done and not loan.is_assigned
            if is_over and not standing.is_there:
                # It was, and nobody has it copied again.
                raise Problem(f"ModelHarbor took {name} off {loan.tier} {when} it was copied")
        if situation.makes_room:
            raise Problem(
                "there is no longer enough room: ModelHarbor would take "
                f"{', '.join(situation.makes_room)} off {loan.tier} for {self.alias}"
            )
        return False

    def put_back(self) -> None:
        """Gives it back the tier it had, or has it moved back, unless someone chose something else
        meanwhile. When it does not succeed, `left` says so. Goes on when it was interrupted, and is
        done only once."""
        if self._copy is None or self._is_put_back or self._has_given_up:
            return
        self.is_held = False
        loan, patience, began = self._loan, _Patience(self._say), time.monotonic()
        is_as_before = self._is_as_before if loan.is_assigned else self._is_moved_back
        is_refused = False
        if loan.is_assigned:
            self._say(f"Giving {self.alias} back to {loan.goes_back_to}")
        else:
            self._say(f"Moving {self.alias} back to {loan.goes_back_to}")
        while True:
            problem, was_refused, is_refused = None, is_refused, False
            try:
                if is_as_before(time.monotonic() - began):
                    if self._copy is not None:
                        self._put_back_is_done()
                    return
            except _CannotBeMoved as reason:
                self.left = str(reason)
                self._has_given_up = True
                return
            except Problem as found:
                # Whatever it is, it may be over the next time.
                problem = str(found)
                is_refused = isinstance(found, Refused) and not self._waits_long
            back = self._back
            if back and back.is_pending:
                problem = "it wants your approval"
                self.left = self._wants_approval()
            elif back and back.is_declined:
                self.left = self._not_back(
                    f"the request was declined ({back.detail})", is_there=True
                )
            elif problem:
                self.left = self._not_back(problem)
            elif back:
                self.left = self._not_back(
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
            withdrawn = {
                each.id: f"ModelHarbor withdrew a request to bring {self.alias} to {each.tier}, "
                f"which waited for your approval, because {self.alias} got its tier back. Ask for "
                "that again if you want it"
                for each in self._harbor.requests()
                if each.is_pending and each.artifact in (self.artifact, standing.artifact)
                and not (each.is_assignment and each.tier == loan.goes_back_to)
            }
            self._back = self._harbor.assign(standing.artifact, loan.goes_back_to, BACK)
            self._not_asked_any_more |= withdrawn
        return False

    def _is_moved_back(self, waited_s: float) -> bool:
        """The same for a model without an assigned tier: whether ModelHarbor has accepted to move
        it back, or need not. It does the rest by itself, but nothing before that."""
        requests = self._harbor.requests()
        self._request = by_note(requests, self._note) or self._request
        if not self._request and not self._is_agreed:
            # Its answer got lost, so it may still be carried out.
            if waited_s < SETTLE_S:
                return False
            self._nothing_was_done()
            return True
        if self._request and self._request.is_declined and not self._was_approved:
            self._nothing_was_done()
            return True
        # From here on it counts as carried out, also when the user approves it at this moment.
        self._was_approved = True
        if self._request and self._request.is_open:
            self._request = self._withdrawn(self._request)
        model = self._harbor.situation(self._loan, Goal.REMOVE).model
        if model.assigned_tier is not None:
            return True
        self._back = by_note(requests, self._back_note) or self._back
        both = (self.artifact, model.artifact)
        mine = [each.id for each in (self._request, self._back) if each]
        # One that is no longer among the latest is older than all of these.
        first = self._request.id if self._request else 0
        self._wanted_by_others = next(
            (
                each for each in requests
                if each.artifact in both and each.id > first and each.id not in mine
                and (each.is_open or each.is_done)
            ),
            None,
        )
        if self._wanted_by_others:
            return True
        if self._back:
            return not (self._back.is_pending or self._back.is_declined)
        if not model.is_there:
            return True
        if not model.can_be_moved:
            if model.is_replaced:
                raise _CannotBeMoved(
                    f"{self._replaced()}. Move that one to {self._loan.goes_back_to} in "
                    "ModelHarbor if it gets there"
                )
            # It refuses that before the copy has begun.
            raise Problem("ModelHarbor was still about to copy it there")
        self._back_note = self._back_note or self._dated(BACK_ONCE)
        self._back = self._harbor.move_once(
            model.artifact, self._loan.goes_back_to, self._back_note
        )
        return not self._back.is_pending

    def wait_until_taken_off(self) -> None:
        """ModelHarbor does it by itself as soon as the model has its tier back, or it has accepted
        to move it back. When it does not get to it, `left` says so."""
        if self._copy is None:
            return
        if self._is_put_back:
            self._has_waited = True
            self._wait_for_the_removal()
        else:
            # What came along may be gone all the same.
            self.look_again()

    def _wait_for_the_removal(self) -> None:
        loan, patience = self._loan, _Patience(self._say)
        self._say(f"Waiting for ModelHarbor to take {self.alias} off {loan.tier}")
        while True:
            situation = None
            held_up = "it did not get any further"
            try:
                if self._back and self._back.is_open and not loan.is_assigned:
                    self._back = self._harbor.request(self._back.id)
                situation = self._harbor.situation(loan, Goal.REMOVE)
            except Problem as problem:
                held_up = str(problem)
            if situation:
                self._take_stock(situation)
                if not self.left:
                    along = [situation.along[artifact] for artifact in self._awaited]
                    if not along or any(each.failed for each in along):
                        return
                elif self._back and self._back.is_done and not loan.is_assigned:
                    self._taken_off_is_done()
                    self.left = (
                        f"{self.alias} is on {loan.tier} again: ModelHarbor took it off after the "
                        "test, and has begun to copy it there once more"
                    )
                    return
                elif reason := self._why_it_stays(situation.model):
                    self.left = reason
                    return
                held_up = _held_up(situation) or held_up
            is_worth_it = self._waits_long or not (situation and _held_up(situation))
            if not is_worth_it or not patience.lasts(situation, held_up):
                if self.left:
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
        while (situation := self.look_again()) and situation.is_moving:
            if not patience.lasts(situation, None):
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
        before = self._count_open()
        situation = self.look_again()
        return bool(situation and (situation.is_moving or self._count_open() < before))

    def look_again(self) -> Situation | None:
        """At what was given up on, if anything. It may be done by now."""
        if not self.may_change:
            return None
        try:
            # The requests first: one may be approved at any moment, and then the rest changes.
            is_over = self._is_put_back or self._request_is_over()
            if self._request and self._request.is_declined and not self._was_approved:
                self._nothing_was_done()
                return None
            if self._back and self._back.is_open:
                self._back = self._harbor.request(self._back.id)
            situation = self._harbor.situation(self._loan, Goal.REMOVE)
        except Problem:
            return None
        if not self._is_put_back and is_over and self._is_back(situation.model):
            self._put_back_is_done()
        self._take_stock(situation)
        if self._is_put_back and self.left and not self._is_taken_off:
            model = situation.model
            self.left = self._why_it_stays(model) or self._still_there(model.held_up)
        return situation

    def _request_is_over(self) -> bool:
        """Whether the one to copy it can change nothing any more."""
        was_pending = self._request is not None and self._request.is_pending
        if not self._request:
            if self._is_agreed:
                return True
            self._request = self._harbor.find_request(self._note)
        elif self._request.is_open:
            self._request = self._harbor.request(self._request.id)
        if not self._request or self._request.is_pending:
            return False
        if was_pending and not self._request.is_declined:
            self._was_approved = True
            self.left = self._not_back("its request was approved only after the test")
        return not self._request.is_open

    def _is_back(self, model: Standing) -> bool:
        """Whether somebody has seen to it, now that the request to copy it is over."""
        if self._loan.is_assigned:
            return model.assigned_tier != self._loan.tier
        is_accepted = self._back and not (self._back.is_pending or self._back.is_declined)
        return bool(is_accepted or model.assigned_tier is not None or not model.is_there)

    def _take_stock(self, situation: Situation) -> None:
        """Of what is still there, and which models had to make room."""
        loan, back = self._loan, self._back
        self._made_room = tuple(
            name for name, has_begun in situation.makes_room.items() if has_begun
        )
        # ModelHarbor may take what came along off after the model, and its request says when that
        # is over. It depends on its version.
        is_over = loan.is_assigned or bool(back and back.is_done)
        is_leaving = bool(back and back.is_open and not (is_over or situation.model.is_there))
        for each in loan.model.brings:
            standing = situation.along[each.artifact]
            self._awaited.discard(each.artifact)
            if not standing.is_there:
                self._left_along.pop(each.artifact, None)
            elif standing.assigned_tier in (None, loan.tier) and not (
                is_leaving and standing.assigned_tier is None
            ):
                size = "" if each.bytes is None else f", {gb(each.bytes)},"
                is_certain = is_over or not situation.model.is_there
                stays = "stays" if is_certain else "may stay"
                why = (
                    f"something that needs it is assigned to {loan.tier}" if standing.assigned_tier
                    else "ModelHarbor places it by itself"
                )
                self._left_along[each.artifact] = (
                    f"{each.name}{size} {stays} on {loan.tier}. It came along with {self.alias}, "
                    f"and {why}"
                )
                if standing.is_coming:
                    # ModelHarbor finishes a copy that it has begun, whatever became of the model.
                    self._awaited.add(each.artifact)
            else:
                self._awaited.add(each.artifact)
                self._left_along[each.artifact] = (
                    self._not_taken_off(each.name, standing.failed) if standing.failed
                    else self._still_there(standing.held_up, each.name)
                )
        if self._is_put_back and not situation.model.is_there:
            self.left = None
            if not self._awaited:
                self._taken_off_is_done()

    def _why_it_stays(self, standing: Standing) -> str | None:
        loan, others = self._loan, self._wanted_by_others
        tier = loan.tier
        if standing.assigned_tier is None and loan.is_assigned:
            return (
                f"{self.alias} stays on {tier}, because someone let ModelHarbor place it by itself "
                "during the run"
            )
        if standing.assigned_tier == tier:
            return f"{self.alias} stays on {tier}, because someone assigned it there"
        if others and others.tier == tier:
            return (
                f"{self.alias} stays on {tier}, because someone asked ModelHarbor for that during "
                "the run"
            )
        if others and others.is_pending:
            return (
                f"{self.alias} is still on {tier}. ModelHarbor wants your approval before it moves "
                f"it to {others.tier}, which someone asked for during the run"
            )
        if standing.is_replaced and loan.is_assigned:
            return self._replaced()
        if standing.failed:
            return self._not_taken_off(self.alias, standing.failed)
        if self._back and self._back.is_declined and standing.assigned_tier is None:
            return self._not_back(
                f"the request for that has ended ({self._back.detail})", is_there=True
            )
        return None

    def _replaced(self) -> str:
        return (
            f"{self.alias} is still on {self._loan.tier}: ModelHarbor has replaced it by a newer "
            "revision meanwhile"
        )

    def _not_taken_off(self, name: str, why: str) -> str:
        return (
            f"{name} is still on {self._loan.tier}, because ModelHarbor could not take it off: "
            f"{why}. Have it retry that job there"
        )

    def _withdrawn(self, request: Request) -> Request:
        try:
            return self._harbor.cancel(request.id)
        except Refused:
            now = self._harbor.request(request.id)
            if now.is_open:
                self._was_approved = not now.is_pending
                raise
            # The user has just decided on it.
            return now

    def _wants_approval(self) -> str:
        """For the way back."""
        loan = self._loan
        still, does = (
            (f"assigned to {loan.tier}", "gives") if loan.is_assigned
            else (f"on {loan.tier}", "moves")
        )
        return (
            f"{self.alias} is still {still}. ModelHarbor wants your approval before it {does} it "
            f"back to {loan.goes_back_to}"
        )

    def _not_back(self, why: str, *, is_there: bool = False) -> str:
        """`is_there` is whether that is certain of one without an assigned tier."""
        loan = self._loan
        if self._request and self._request.is_pending:
            what = (
                f"assign {self.alias} to {loan.tier}" if loan.is_assigned
                else f"move {self.alias} to {loan.tier}"
            )
            return f"ModelHarbor still has the request to {what}. Withdraw it there: {why}"
        if loan.is_assigned:
            return (
                f"{self.alias} is still assigned to {loan.tier}. Assign it to {loan.goes_back_to} "
                f"in ModelHarbor again: {why}"
            )
        still, doubt = ("is still", "") if is_there else ("may still be", " if it is")
        return (
            f"{self.alias} {still} on {loan.tier}. Move it to {loan.goes_back_to} in ModelHarbor"
            f"{doubt}: {why}"
        )

    def _still_there(self, why: str | None = None, name: str | None = None) -> str:
        return (
            f"{name or self.alias} is still on {self._loan.tier}{f': {why}' if why else ''}. "
            "ModelHarbor takes it off by itself as soon as it can"
        )

    def _dated(self, note: str) -> str:
        """So that it is the note of only one request."""
        return f"{note} of {self.alias}, asked {datetime.now():%Y-%m-%d %H:%M:%S}"

    def _nothing_was_done(self) -> None:
        """So nothing has to be undone, and a later test may ask again."""
        self._put_back_is_done()
        self._taken_off_is_done()
        self._left_along, self._awaited = {}, set()
        self._copy = self._request = None
        self.is_held = self._is_put_back = self._is_taken_off = False

    def _put_back_is_done(self) -> None:
        assert self._copy is not None
        self._is_put_back = True
        self.left = self._still_there()
        self._results.set_put_back(self._copy)

    def _taken_off_is_done(self) -> None:
        assert self._copy is not None
        self.left = None
        if not self._is_taken_off:
            self._is_taken_off = True
            self._results.set_taken_off(self._copy)


class _CannotBeMoved(Problem):
    """Its text is what is left."""


def _held_up(situation: Situation) -> str | None:
    return next((each.held_up for each in situation.all if each.held_up), None)


class _Patience:
    """Ends when nothing has got any further for `WAIT_S`."""

    def __init__(self, say: Callable[[str], None]) -> None:
        self._say = say
        self._since = time.monotonic()
        self._progress: object = None
        self._heard: str | None = None
        self._said: str | None = None

    def lasts(self, situation: Situation | None, held_up: str | None) -> bool:
        now = time.monotonic()
        standings = situation.all if situation else ()
        progress = [each.progress for each in standings if each.progress is not None]
        if progress and progress != self._progress:
            self._progress, self._since = progress, now
        if situation and not _held_up(situation):
            held_up = None
        # What is over with ModelHarbor's next pass is not worth a word.
        if held_up and held_up == self._heard != self._said:
            self._say(f"Waiting for ModelHarbor, up to {minutes(WAIT_S)}: {held_up}")
            self._said = held_up
        self._heard = held_up
        return now - self._since < WAIT_S

    def __str__(self) -> str:
        return f"{minutes(WAIT_S)} without progress"


def minutes(seconds: float) -> str:
    count = round(seconds / 60)
    return f"{count} minute{'' if count == 1 else 's'}"
