"""What earlier runs had copied for a test and did not see taken off again, because ModelKnots or
its computer stopped, or because it took too long. The next run names it and offers to undo it."""

from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from modelknots import copying, modelharbor, wording
from modelknots.copying import CopyForTest
from modelknots.modelharbor import Goal, ModelHarbor, Request, Standing, by_note
from modelknots.problems import Problem
from modelknots.providers.base import Provider
from modelknots.results import Results, StoredCopy


@dataclass(frozen=True)
class _Left:
    """What there is to say about one copy."""

    copy: StoredCopy
    """With what ModelHarbor calls the tier by now."""
    lines: tuple[str, ...]
    question: str | None = None
    """None when there is nothing for ModelKnots to do about it."""
    request: Request | None = None
    """The one to copy it, if it was found."""
    is_for_later: bool = False
    """Whether the run has to be over first."""
    names: tuple[str, ...] = ()
    """What the engine calls it. It may begin to list it at any time."""


DISMISS = "Dismiss it?"
"""The only question that undoes nothing."""


class Leftovers:
    def __init__(
        self,
        results: Results | None,
        harbor: ModelHarbor,
        provider: Provider,
        names: Sequence[str],
        say: Callable[[str], None],
        agrees: Callable[[str, StoredCopy], bool],
        *,
        is_fixed: bool,
    ) -> None:
        """`results` are those so far. `names` is what the user named for this run,
        `agrees` asks the user something about a copy, and
        `is_fixed` says that the provider has only one model, which nobody can unload."""
        self._results = results
        self._harbor = harbor
        self._provider = provider
        self._names = names
        self._say = say
        self._agrees = agrees
        self._for_later: list[CopyForTest] = []
        """What the user has agreed to undo after the run."""
        self._given_back: list[CopyForTest] = []
        """What got its tier back before it."""
        self._on_its_way: dict[int, CopyForTest] = {}
        """What an earlier run gave back, or asked to, and ModelHarbor has not taken off yet, by its
        number."""
        self._left_alone: list[CopyForTest] = []
        """What stays as it is, because the user said so or nobody can help it. ModelHarbor may be
        at work on it all the same."""
        self._is_fixed = is_fixed
        self._is_over = False
        self._no_answer: Problem | None = None
        """Why ModelHarbor could not tell. Then it is not asked again for every other copy."""
        self.leaving: set[str] = set()
        """What the engine calls the models that ModelHarbor may take off during this run."""

    def close(self) -> None:
        """Until the results are closed too, no other window sees to the same."""
        for undone in [] if self._is_over else self._for_later:
            self._say_that_it_stays(undone.alias)

    def see_to(self) -> bool:
        """Before the run. Names what is left, and undoes it when the user agrees. Returns whether
        there was anything, because the engine may have changed since."""
        if not self._results:
            return False
        copies = self._results.copies_left()
        for copy in copies:
            if not self._harbor.is_at(copy.modelharbor):
                self._offer_to_dismiss(self._results, copy)
                continue
            try:
                self._see_to(self._results, copy)
            except Problem as problem:
                if not copy.is_put_back:
                    self._show(_nobody_knows(copy, problem))
        return bool(copies)

    @property
    def undone(self) -> list[CopyForTest]:
        """What is to be as before after this run. Each says itself what is left."""
        return [*self._given_back, *self._for_later, *self._on_its_way.values()]

    def during_the_run(self) -> list[CopyForTest]:
        """What ModelHarbor may be at work on while the run is going on. Call it right before."""
        given_back = [undone for undone in self._given_back if undone.may_change]
        for undone in [] if self._is_fixed else given_back:
            # It may have been loaded until now.
            undone.wait_again()
        return [
            *given_back, *self._on_its_way.values(), *self._for_later, *self._left_alone
        ]

    def see_to_the_rest(self) -> None:
        """After the run, however it ended."""
        self._is_over = True
        for undone in self._for_later:
            undone.put_back()
        for undone in self._for_later:
            undone.wait_until_taken_off()

    def _offer_to_dismiss(self, results: Results, copy: StoredCopy) -> None:
        """For one whose ModelHarbor nobody can ask. It would be named at every run otherwise."""
        if copy.is_put_back:
            # The rest was up to that ModelHarbor.
            return
        self._show((
            *_nobody_knows(
                copy,
                Problem(f"the config file does not name the ModelHarbor at {copy.modelharbor}"),
            ),
            "Once you dismiss it, no run names it or offers to undo it any more, even when the "
            "config file names that ModelHarbor again",
        ))
        if self._agrees(DISMISS, copy):
            results.forget_copy(copy.id)
        else:
            self._say_that_it_stays(copy.loan.model.alias)

    def _see_to(self, results: Results, copy: StoredCopy) -> None:
        left = self._look_at(results, copy)
        while left:
            if left.question:
                self._harbor.get_ready_to_change()
            self._show(left.lines)
            if not left.question:
                self.leaving.update(left.names)
                return
            if not self._agrees(left.question, copy):
                self._say_that_it_stays(copy.loan.model.alias)
                self._left_alone.append(self._watched(results, left.copy, left.request))
                return
            # The user may have taken long to answer.
            now = self._look_at(results, copy)
            if now and (now.lines, now.question) == (left.lines, left.question):
                self._undo(results, now)
                return
            left = now

    def _watched(
        self,
        results: Results,
        copy: StoredCopy,
        request: Request | None,
        back: Request | None = None,
    ) -> CopyForTest:
        """`back` is the request to move it back or to give it its tier back."""
        return CopyForTest.of_earlier_run(
            self._harbor, results, copy, request, self._say, waits_long=False, back=back
        )

    def _undo(self, results: Results, left: _Left) -> None:
        # A loaded model stays until the run has unloaded it, so waiting before that is no use.
        undone = CopyForTest.of_earlier_run(
            self._harbor,
            results,
            left.copy,
            left.request,
            self._say,
            waits_long=left.is_for_later and not self._is_fixed,
        )
        if left.is_for_later:
            self._for_later.append(undone)
            return
        self._given_back.append(undone)
        self.leaving.update(left.names)
        try:
            undone.put_back()
            undone.wait_until_taken_off()
        finally:
            for what in undone.all_left:
                self._say(f"note: {what}")

    def _look_at(self, results: Results, copy: StoredCopy) -> _Left | None:
        """None when nothing is left, or when it only waits for ModelHarbor. What needs nothing any
        more is not looked at again. Raises a problem when nobody can tell."""
        loan = copy.loan
        requests = self._requests()
        request = None
        if not copy.is_put_back:
            request = _find(copy, requests)
            if not request and copy.request_note and len(requests) < modelharbor.REQUESTS:
                # It was never sent. But it may be on its way when that was only a moment ago.
                if (datetime.now(UTC) - copy.asked).total_seconds() >= copying.SETTLE_S:
                    results.forget_copy(copy.id)
                return None
            if request and request.is_declined and loan.is_assigned:
                results.forget_copy(copy.id)
                return None
            if request:
                loan = replace(loan, tier=request.tier)
                copy = replace(copy, loan=loan)
            if request and request.is_pending:
                return _Left(copy, _waits(copy), "Withdraw that request?", request)
        if not loan.is_assigned:
            return self._look_at_moved(results, copy, _find(copy, requests), requests)

        standing = self._harbor.standing(loan.model.artifact, loan.tier, Goal.REMOVE)
        if not copy.is_put_back and standing.assigned_tier == loan.tier:
            since = [
                each
                for each in requests
                if each.artifact in (loan.model.artifact, standing.artifact)
                and (not request or each.id > request.id)
            ]
            if copy.request_note and any(each.is_done and each.is_assignment for each in since):
                # ModelHarbor refuses a request for the tier that a model has. So it had another one
                # in between, and this one comes from someone else.
                results.forget_copy(copy.id)
                return None
            return self._assigned(results, copy, standing, request, since)

        if not copy.is_put_back and standing.assigned_tier == loan.tier_before:
            results.set_put_back(copy.id)
        is_newer = standing.is_replaced and standing.has_copy
        if is_newer or standing.assigned_tier != loan.tier_before:
            # Someone has decided about it since.
            results.forget_copy(copy.id)
            return None
        return self._look_at_put_back(results, copy, standing, request)

    def _look_at_put_back(
        self,
        results: Results,
        copy: StoredCopy,
        standing: Standing,
        request: Request | None,
        back: Request | None = None,
    ) -> _Left | None:
        """ModelHarbor does the rest by itself."""
        undone = self._watched(results, replace(copy, is_put_back=True), request, back)
        undone.look_again()
        if not undone.may_change:
            # What came along may be there for good. This is the only time to say so.
            return _Left(copy, tuple(undone.all_left)) if undone.all_left else None
        self._on_its_way[copy.id] = undone
        if not standing.is_there:
            return _Left(copy, tuple(undone.all_left))
        if standing.failed:
            return _Left(copy, _could_not_be_taken_off(copy, standing.failed))
        with suppress(Problem):
            # When nobody can tell what the engine calls it, there is nothing to leave out.
            listed = self._listed(copy, standing)
            if self._tests(copy, listed):
                return _Left(copy, _leaves(copy, "this may be during its test"))
            if listed and not self._names:
                return _Left(copy, _leaves(copy, "this run does not test it"), names=listed)
        return _Left(copy, _waits_for_modelharbor(copy, standing.held_up))

    def _look_at_moved(
        self,
        results: Results,
        copy: StoredCopy,
        request: Request | None,
        requests: list[Request],
    ) -> _Left | None:
        """For one without an assigned tier. ModelHarbor leaves it there until someone asks for
        something else, and the latest such request counts."""
        loan = copy.loan
        situation = self._harbor.situation(loan, Goal.REMOVE)
        model = situation.model
        since = next(
            (
                each
                for each in requests
                if each.artifact in (loan.model.artifact, model.artifact)
                and each.id > (request.id if request else 0)
                and not each.is_declined
            ),
            None,
        )
        if model.assigned_tier is not None:
            results.forget_copy(copy.id)
            return None
        if not since and not model.is_there and not (request and request.is_open):
            if not copy.is_put_back:
                results.set_put_back(copy.id)
            return self._look_at_put_back(results, copy, model, request)
        if since and since.is_pending:
            waits = f"ModelHarbor waits for your approval to move it to {since.tier}"
            watched = self._watched(results, copy, request, since)
            if since.tier == loan.goes_back_to:
                self._on_its_way[copy.id] = watched
            else:
                self._left_alone.append(watched)
            return _Left(copy, (_is_on(copy, model, request), waits))
        if since and since.tier == loan.goes_back_to and (since.is_open or not model.is_there):
            if not copy.is_put_back:
                results.set_put_back(copy.id)
            return self._look_at_put_back(results, copy, model, request, since)
        if since:
            # Whatever is there now, someone has asked for it, or ModelHarbor has copied it again.
            results.forget_copy(copy.id)
            return None

        copy = replace(copy, is_put_back=False)
        lines = [_is_on(copy, model, request)]
        if model.is_replaced and not model.can_be_moved:
            lines.append(
                "ModelHarbor has replaced it by a newer revision since, and moves only that one. "
                f"Move that to {loan.goes_back_to} there if it gets to {loan.tier}"
            )
            self._left_alone.append(self._watched(results, copy, request))
            return _Left(copy, tuple(lines))
        lines.append("It has no assigned tier, so ModelHarbor may leave it there")
        for each in loan.model.brings:
            standing = situation.along[each.artifact]
            if standing.is_there and standing.assigned_tier in (None, loan.tier):
                lines.append(
                    f"{each.name}, {wording.size(each.bytes)}, came along with it and may stay on "
                    f"{loan.tier}"
                )
        if not request or request.is_declined:
            lines.append(f"Say no if you want it on {loan.tier}")
        does = f"Move {loan.model.alias} back to {loan.goes_back_to}"
        return self._ask_about(copy, model, request, lines, does)

    def _requests(self) -> list[Request]:
        if self._no_answer:
            raise self._no_answer
        try:
            return self._harbor.requests()
        except Problem as problem:
            self._no_answer = problem
            raise

    def _assigned(
        self,
        results: Results,
        copy: StoredCopy,
        standing: Standing,
        request: Request | None,
        since: list[Request],
    ) -> _Left:
        """`since` are the requests for this model after the one to copy it."""
        loan = copy.loan
        before = loan.tier_before
        lines = [_is_assigned(copy, is_certain=request is not None)]
        waiting = [each for each in since if each.is_pending]
        back = next((each for each in waiting if each.is_assignment and each.tier == before), None)
        if back:
            lines.append(f"ModelHarbor waits for your approval to assign it to {before} again")
            self._on_its_way[copy.id] = self._watched(results, copy, request, back)
            return _Left(copy, tuple(lines))
        lines.append(
            f"Before that its assigned tier was {before}. Once it is {before} again, ModelHarbor "
            f"takes the model off {loan.tier}"
        )
        for each in waiting:
            lines.append(
                f"ModelHarbor then withdraws the request to bring it to {each.tier}, which waits "
                "for your approval"
            )
        if not request:
            lines.append(f"Say no if you have assigned it to {loan.tier} yourself")
        does = f"Assign {loan.model.alias} to {before} again"
        return self._ask_about(copy, standing, request, lines, does)

    def _ask_about(
        self,
        copy: StoredCopy,
        standing: Standing,
        request: Request | None,
        lines: list[str],
        does: str,
    ) -> _Left:
        """`does` is what ModelKnots offers to do."""
        listed: tuple[str, ...] = ()
        is_for_later = True
        try:
            listed = self._listed(copy, standing)
        except Problem as problem:
            lines.append(
                "It goes back only after this run, because nobody can tell whether the run tests "
                f"it: {problem}"
            )
        else:
            is_for_later = self._tests(copy, listed)
            if is_for_later:
                lines.append("This run tests it, so it goes back only after that")
        return _Left(
            copy,
            tuple(lines),
            f"{does}{' after this run' * is_for_later}?",
            request,
            is_for_later,
            listed,
        )

    def _listed(self, copy: StoredCopy, standing: Standing) -> tuple[str, ...]:
        """What the engine calls it. Raises a problem when nobody can tell."""
        known = self._harbor.look()
        if known.problem:
            raise Problem(known.problem)
        names = {
            name
            for artifact in (copy.loan.model.artifact, standing.artifact)
            for name in known.names(artifact)
        }
        return tuple(model.id for model in self._provider.look().models if model.id in names)

    def _tests(self, copy: StoredCopy, listed: tuple[str, ...]) -> bool:
        """Whether this run does. Not when the engine does not list it: then it would have to be
        copied for that."""
        if not self._names:
            # It is left out then, unless there is no other.
            return bool(listed) and self._is_fixed
        return bool(listed) and any(
            name == model or name.startswith(f"{model}:")
            for name in self._names
            for model in (copy.loan.model.alias, *listed)
        )

    def _show(self, lines: Sequence[str]) -> None:
        self._say(wording.headed("Leftover", lines))

    def _say_that_it_stays(self, alias: str) -> None:
        self._say(f"{alias} stays as it is. The next run asks again")


def _find(copy: StoredCopy, requests: list[Request]) -> Request | None:
    """The request to copy it."""
    found = by_note(requests, copy.request_note)
    return found if found and found.artifact == copy.loan.model.artifact else None


def _what(copy: StoredCopy) -> str:
    return f"{copy.loan.model.alias}, {wording.size(copy.loan.model.bytes)}"


def _when(copy: StoredCopy) -> str:
    return f"({copy.asked.astimezone():%Y-%m-%d %H:%M})"


def _is_assigned(copy: StoredCopy, *, is_certain: bool) -> str:
    said = f"{_what(copy)}, is assigned to {copy.loan.tier}. Run {copy.run}"
    if is_certain:
        return f"{said} had it assigned there for a test {_when(copy)} and did not undo that"
    return (
        f"{said} was about to have it assigned there for a test {_when(copy)}, but nobody can tell "
        "whether it did"
    )


def _is_on(copy: StoredCopy, standing: Standing, request: Request | None) -> str:
    """For one without an assigned tier."""
    if standing.has_copy:
        said = f"{_what(copy)}, is on {copy.loan.tier}"
    else:
        said = f"{_what(copy)}, is about to be copied to {copy.loan.tier}"
    if request and not request.is_declined:
        return (
            f"{said}. Run {copy.run} had it moved there for a test {_when(copy)} and did not undo "
            "that"
        )
    return (
        f"{said}. Run {copy.run} asked ModelHarbor to move it there for a test {_when(copy)}, but "
        "nobody can tell whether it is there because of that"
    )


def _waits(copy: StoredCopy) -> tuple[str, ...]:
    loan = copy.loan
    does = "assign" if loan.is_assigned else "move"
    return (
        f"{_what(copy)}: run {copy.run} asked ModelHarbor to {does} it to {loan.tier} for a test "
        f"{_when(copy)}, and that still waits for your approval",
        f"Its assigned tier was {loan.tier_before} then" if loan.is_assigned
        else "It had no assigned tier then",
    )


def _is_still_on(copy: StoredCopy) -> tuple[str, str]:
    """And what was done about it."""
    loan = copy.loan
    return (
        f"{_what(copy)}, is still on {loan.tier}, for a test of run {copy.run} {_when(copy)}",
        f"Its assigned tier is {loan.tier_before} again" if loan.is_assigned
        else f"ModelHarbor was asked to move it back to {loan.goes_back_to}",
    )


def _could_not_be_taken_off(copy: StoredCopy, why: str) -> tuple[str, ...]:
    still, done = _is_still_on(copy)
    who = "ModelHarbor" if copy.loan.is_assigned else "it"
    return (
        still, f"{done}, but {who} could not take it off: {why}. Have it retry that job there"
    )


def _waits_for_modelharbor(copy: StoredCopy, held_up: str | None) -> tuple[str, ...]:
    still, done = _is_still_on(copy)
    who = "ModelHarbor" if copy.loan.is_assigned else "it"
    why = f" (now: {held_up})" if held_up else ""
    return still, f"{done}, and {who} takes it off by itself as soon as it can{why}"


def _leaves(copy: StoredCopy, so: str) -> tuple[str, ...]:
    return (
        f"{_what(copy)}, is still on {copy.loan.tier}. ModelHarbor takes it off by itself, so {so}",
    )


def _nobody_knows(copy: StoredCopy, problem: Problem) -> tuple[str, ...]:
    nothing = f"Nothing can be done about it now: {problem}"
    if not copy.loan.is_assigned:
        return (
            f"{_what(copy)}, may still be on {copy.loan.tier}. Run {copy.run} was to have it moved "
            f"there for a test {_when(copy)}",
            "It has no assigned tier, so ModelHarbor may leave it there",
            nothing,
        )
    return (
        f"{_what(copy)}, may still be assigned to {copy.loan.tier}. Run {copy.run} was to have it "
        f"assigned there for a test {_when(copy)}",
        f"Before that its assigned tier was {copy.loan.tier_before}",
        nothing,
    )
