"""What a run does about a model without an assigned tier that an earlier run had moved to the SSD
and did not move back, and about what came along with a model. ModelHarbor leaves both there."""

import pytest
import test_leftovers
from fake_modelharbor import NAS, SSD, Artifact, Job, Move
from fake_omlx import Model
from test_leftovers import (
    COPIED,
    COPYING,
    GIVE_BACK,
    GLM,
    PART_OF_IT,
    QWEN,
    SENDING,
    START,
    TESTING,
    WITHDRAW,
    first_line,
    notes,
)

from modelknots import copying, modelharbor

# What pytest is to find here as well.
stop, again, copies = test_leftovers.stop, test_leftovers.again, test_leftovers.copies

GB = 1_000_000_000
DRAFT = "glm-5-draft"
COPYING_WAITS = "it wants your approval for the copy"
MOVE_BACK = "Move glm-5 back to nas? [y/N]"
AFTERWARDS = "Move glm-5 back to nas after this run? [y/N]"
IT_STAYS = "It has no assigned tier, so ModelHarbor may leave it there"
HAD_IT_MOVED = (
    "glm-5, 17.0 GB, is on ssd. Run 1 had it moved there for a test (then) and did not undo that"
)
UNCLEAR = (
    "glm-5, 17.0 GB, is on ssd. Run 1 asked ModelHarbor to move it there for a test (then), but "
    "nobody can tell whether it is there because of that"
)
DRAFT_STAYS = (
    "glm-5-draft, 2.0 GB, stays on ssd. It came along with glm-5, and ModelHarbor places it by "
    "itself"
)


@pytest.fixture
def automatic(glm):
    glm.assigned = None
    return glm


def is_as_before(model) -> bool:
    return model.copies == {NAS: "verified"} and model.assigned is None


def ask(harbor, model, tier) -> Move:
    """Someone else does, or ModelKnots right before it was stopped."""
    status, _ = harbor._ask({"artifact": model.id, "tier": tier, "assign": False, "note": "x"})
    assert status == 201
    return harbor.moves[-1]


# Moving it back


@pytest.mark.parametrize("moment", [PART_OF_IT, COPIED, TESTING])
def test_what_a_stopped_run_had_moved_there_is_moved_back(
    stop, again, start, harbor, automatic, moves, copies, moment
):
    stop(moment)

    result = again()

    assert start.questions == [MOVE_BACK, START]
    assert first_line(result) == HAD_IT_MOVED
    assert result.under("Leftover")[1:] == [IT_STAYS]
    assert result.code == 0 and "3 valid" in result.out
    assert moves() == [(8, SSD), (8, NAS)]
    for _ in range(9):
        harbor._work()
    assert is_as_before(automatic)
    again()
    assert start.questions == [START] and copies() == [(True, True, False)]


def test_a_copy_that_has_not_begun_is_called_off(
    stop, again, start, harbor, automatic, moves, copies
):
    stop(COPIED)
    # As it is when the stop came a little earlier.
    automatic.copies.pop(SSD)
    harbor.moves[0].state = "approved"
    harbor.jobs[:] = [Job(1, "copy", automatic, SSD, "queued", rule="request")]
    harbor.holds = "a transfer window is closed"

    result = again()

    assert start.questions == [MOVE_BACK, START]
    assert first_line(result) == (
        "glm-5, 17.0 GB, is about to be copied to ssd. Run 1 had it moved there for a test (then) "
        "and did not undo that"
    )
    assert harbor.moves[0].state == "cancelled" and moves() == [(8, SSD)]
    assert is_as_before(automatic) and copies() == [(True, True, False)]


def test_so_is_one_that_modelharbor_has_no_job_for_yet(
    stop, again, start, harbor, automatic, moves
):
    stop(COPIED)
    automatic.copies.pop(SSD)
    harbor.moves[0].state = "approved"
    harbor.jobs.clear()
    harbor.blocks["copy"] = "a transfer window is closed"

    result = again()

    assert start.questions == [MOVE_BACK, START]
    assert "is about to be copied to ssd" in first_line(result)
    assert harbor.moves[0].state == "cancelled" and moves() == [(8, SSD)]


def test_on_no_it_stays_there_and_the_next_run_asks_again(
    stop, again, start, automatic, moves, copies
):
    stop(COPIED)

    result = again(answers="ny")

    assert "glm-5 stays as it is. The next run asks again\n" in result.out
    assert automatic.copies[SSD] == "verified" and moves() == [(8, SSD)]
    assert copies() == [(False, False, False)]
    again(answers="nn")
    assert start.questions == [MOVE_BACK, START]


def test_when_this_run_tests_it_it_is_moved_back_only_afterwards(
    stop, again, start, omlx, automatic, moves
):
    stop(TESTING)

    result = again(models=(GLM,))

    assert start.questions == [AFTERWARDS, START]
    assert "This run tests it, so it goes back only after that" in result.under("Leftover")
    assert result.code == 0 and "3 valid" in result.out
    assert moves() == [(8, SSD), (8, NAS)] and is_as_before(automatic) and notes(result) == []


def test_a_loaded_one_is_moved_back_and_gone_before_the_run_loads_another(
    stop, again, omlx, automatic, copies
):
    stop(TESTING)
    omlx.log.clear()

    result = again()

    assert result.code == 0
    log = [line.split(" with ")[0] for line in omlx.log]
    assert log.index("remove glm-5") < log.index(f"load {QWEN}")
    assert is_as_before(automatic) and copies() == [(True, True, False)]


def test_the_move_back_may_wait_for_the_user(
    stop, again, start, harbor, automatic, impatient, copies
):
    stop(COPIED)
    harbor.mode = "propose"

    result = again()

    waiting = (
        "note: glm-5 is still on ssd. ModelHarbor wants your approval before it moves it back to "
        "nas"
    )
    assert start.questions == [MOVE_BACK, START] and notes(result) == [waiting] * 2
    result = again()
    assert start.questions == [START]
    assert result.under("Leftover")[1:] == [
        "ModelHarbor waits for your approval to move it to nas"
    ]
    harbor.approve(harbor.moves[-1])
    again()
    assert start.questions == [START] and is_as_before(automatic)
    assert copies() == [(True, True, False)]


# What the request says


def test_a_move_that_was_never_asked_for_left_nothing(
    stop, again, start, automatic, copies, monkeypatch
):
    stop(COPYING)
    monkeypatch.setattr(copying, "SETTLE_S", 0)

    assert "Leftover" not in again().out
    assert start.questions == [START] and copies() == [(False, False, True)]


def test_a_move_that_arrived_although_the_answer_did_not_is_undone(
    stop, again, start, harbor, automatic, moves
):
    stop(SENDING)
    harbor.asked.append(stop.sent)
    harbor._ask(stop.sent)
    for _ in range(9):
        harbor._work()
    assert SSD in automatic.copies

    again()

    assert start.questions == [MOVE_BACK, START]
    assert moves() == [(8, SSD), (8, NAS)] and is_as_before(automatic)


def test_a_move_that_still_waits_for_approval_is_withdrawn(
    stop, again, start, harbor, automatic, copies, moves
):
    harbor.mode = "propose"
    stop(COPYING_WAITS)

    result = again()

    assert start.questions == [WITHDRAW, START]
    assert first_line(result) == (
        "glm-5, 17.0 GB: run 1 asked ModelHarbor to move it to ssd for a test (then), and that "
        "still waits for your approval"
    )
    assert result.under("Leftover")[1:] == ["It had no assigned tier then"]
    assert harbor.moves[0].state == "cancelled" and moves() == [(8, SSD)]
    assert copies() == [(True, True, False)] and notes(result) == []


def test_a_stop_between_withdrawing_and_moving_back_leaves_a_doubt(
    stop, again, start, harbor, automatic, moves
):
    stop(COPIED)
    harbor.moves[0].state, harbor.moves[0].detail = "cancelled", "cancelled by the user"

    result = again()

    assert start.questions == [MOVE_BACK, START] and first_line(result) == UNCLEAR
    assert result.under("Leftover")[1:] == [IT_STAYS, "Say no if you want it on ssd"]
    assert moves() == [(8, SSD), (8, NAS)] and is_as_before(automatic)


def test_a_move_too_long_ago_to_be_found_is_undone_all_the_same(
    stop, again, start, harbor, automatic, moves, monkeypatch
):
    stop(COPIED)
    monkeypatch.setattr(modelharbor, "REQUESTS", 1)
    harbor.moves.append(Move(2, harbor.artifacts[0], SSD, "of someone else", "done"))

    result = again()

    assert start.questions == [MOVE_BACK, START] and first_line(result) == UNCLEAR
    assert moves() == [(8, SSD), (8, NAS)] and is_as_before(automatic)


def test_a_declined_move_that_did_nothing_is_not_named(
    stop, again, start, harbor, automatic, copies
):
    harbor.mode = "propose"
    stop(COPYING_WAITS)
    harbor.end(harbor.moves[0], "declined", "declined")

    assert "Leftover" not in again().out
    assert start.questions == [START] and copies() == [(True, True, False)]


# What others have done since


def test_what_the_user_has_moved_back_is_not_named(
    stop, again, start, harbor, automatic, copies
):
    stop(COPIED)
    ask(harbor, automatic, NAS)
    for _ in range(9):
        harbor._work()
    assert is_as_before(automatic)

    assert "Leftover" not in again().out
    assert start.questions == [START] and copies() == [(True, True, False)]


def test_a_move_back_that_was_accepted_right_before_the_stop_is_not_repeated(
    stop, again, start, harbor, automatic, moves, copies
):
    stop(TESTING)
    ask(harbor, automatic, NAS)

    result = again(models=(), model=None)

    assert start.questions == [START] and moves() == [(8, SSD)]
    assert result.under("Leftover") == [
        "glm-5, 17.0 GB, is still on ssd. ModelHarbor takes it off by itself, so this run does not "
        "test it"
    ]
    assert is_as_before(automatic) and copies() == [(True, True, False)]


def test_a_move_back_that_ended_without_doing_it_is_asked_for_again(
    stop, again, start, harbor, automatic, moves, copies
):
    stop(COPIED)
    harbor.blocks["remove"] = "the front door has it"
    back = ask(harbor, automatic, NAS)
    again()
    assert copies() == [(True, False, False)]
    harbor.end(back, "cancelled by the user", "its move request was cancelled")
    harbor.blocks.clear()

    again()

    assert start.questions == [MOVE_BACK, START] and moves() == [(8, SSD), (8, NAS)]
    assert is_as_before(automatic) and copies() == [(True, True, False)]


def test_a_removal_that_failed_after_the_move_back_is_named(
    stop, again, start, harbor, automatic
):
    stop(COPIED)
    harbor.fails["remove"] = "the disk is read-only"
    ask(harbor, automatic, NAS)
    for _ in range(9):
        harbor._work()

    result = again()

    assert start.questions == [START]
    assert result.under("Leftover")[1:] == [
        "ModelHarbor was asked to move it back to nas, but it could not take it off: the disk is "
        "read-only. Have it retry that job there"
    ]


@pytest.mark.parametrize("what", ["moved", "assigned"])
def test_what_someone_wants_there_by_now_is_forgotten(
    stop, again, start, harbor, automatic, moves, copies, what
):
    stop(COPIED)
    if what == "assigned":
        automatic.assigned = SSD
    else:
        harbor.moves.append(Move(2, automatic, SSD, "of a front door", "done", assign=False))

    assert "Leftover" not in again().out
    assert start.questions == [START] and moves() == [(8, SSD)] and SSD in automatic.copies
    assert copies() == [(False, False, True)]


def test_what_modelharbor_has_copied_again_by_itself_is_forgotten(
    stop, again, start, harbor, automatic, copies
):
    stop(COPIED)
    ask(harbor, automatic, NAS)
    for _ in range(9):
        harbor._work()
    automatic.copies[SSD] = "verified"

    assert "Leftover" not in again().out
    assert start.questions == [START] and copies() == [(False, False, True)]


def test_a_newer_revision_is_moved_back_when_it_is_there(
    stop, again, start, harbor, automatic, moves
):
    stop(COPIED)
    newer = harbor.update(automatic, on_serving=True)

    again()

    assert start.questions == [MOVE_BACK, START] and moves() == [(8, SSD), (9, NAS)]
    assert newer.copies == {NAS: "verified"}


def test_an_older_revision_is_named_as_long_as_it_is_there(
    stop, again, start, harbor, automatic, moves, copies
):
    stop(COPIED)
    harbor.update(automatic)

    for _ in range(2):
        result = again()

        assert start.questions == [START]
        assert result.under("Leftover")[1:] == [
            "ModelHarbor has replaced it by a newer revision since, and moves only that one. Move "
            "that to nas there if it gets to ssd"
        ]
    automatic.copies.pop(SSD)
    assert "Leftover" not in again().out
    assert moves() == [(8, SSD)] and copies() == [(True, True, False)]


def test_without_an_answer_it_says_what_may_be_left(stop, again, start, harbor, automatic):
    stop(COPIED)
    harbor.answers = (503, b"", {})

    result = again()

    assert start.questions == [START]
    assert first_line(result) == (
        "glm-5, 17.0 GB, may still be on ssd. Run 1 was to have it moved there for a test (then)"
    )
    assert result.under("Leftover")[1] == IT_STAYS
    assert result.under("Leftover")[2].startswith("Nothing can be done about it now: ModelHarbor")


# What came along


def test_a_draft_model_that_stays_is_part_of_the_question_and_named_at_the_end(
    stop, again, start, automatic, draft, copies
):
    stop(COPIED)

    result = again()

    assert start.questions == [MOVE_BACK, START]
    assert result.under("Leftover")[1:] == [
        IT_STAYS, "glm-5-draft, 2.0 GB, came along with it and may stay on ssd"
    ]
    assert notes(result) == [f"note: {DRAFT_STAYS}"] * 2
    assert is_as_before(automatic) and SSD in draft.copies
    assert "Leftover" not in again().out and copies() == [(True, True, False)]


def test_a_draft_model_that_leaves_after_the_model_is_not_named(
    stop, again, harbor, automatic, draft, copies
):
    harbor.takes_drafts_off = True
    stop(COPIED)

    result = again()

    assert is_as_before(automatic) and draft.copies == {NAS: "verified"}
    assert notes(result) == [] and copies() == [(True, True, False)]


@pytest.mark.parametrize("since", ["taken off", "needed by one with a tier"])
def test_a_draft_model_that_does_not_stay_is_no_part_of_the_question(
    stop, again, harbor, automatic, draft, since
):
    stop(COPIED)
    if since == "taken off":
        draft.copies.pop(SSD)
    else:
        harbor.artifacts.append(
            Artifact(10, "other", "someone/other", "2" * 40, copies={NAS: "verified"},
                     assigned=NAS, needs=[DRAFT])
        )
        automatic.needs = []

    assert again().under("Leftover")[1:] == [IT_STAYS]


def test_what_made_room_is_named_only_when_that_was_for_this_copy(
    stop, again, harbor, automatic
):
    """After a stop nobody can tell."""
    stop(COPIED)
    other = Artifact(10, "other", "someone/other", "2" * 40, copies={NAS: "verified"})
    harbor.artifacts.append(other)
    harbor.jobs.append(
        Job(50, "remove", other, SSD, "done", reason="make room on ssd for glm-5")
    )

    assert notes(again()) == []


def test_a_draft_model_that_is_all_that_is_left_is_named_once(
    stop, again, start, harbor, automatic, draft, copies
):
    stop(COPIED)
    ask(harbor, automatic, NAS)
    for _ in range(9):
        harbor._work()

    result = again()

    assert start.questions == [START] and result.under("Leftover") == [DRAFT_STAYS]
    assert "Leftover" not in again().out and copies() == [(True, True, False)]


def test_a_draft_model_goes_with_a_model_that_gets_its_tier_back(
    stop, again, start, glm, draft, copies
):
    stop(COPIED)

    result = again()

    assert start.questions == [GIVE_BACK, START] and notes(result) == []
    assert glm.copies == draft.copies == {NAS: "verified"}
    assert copies() == [(True, True, False)]


def test_a_draft_model_that_could_not_be_taken_off_is_named(
    stop, again, start, harbor, glm, draft, copies
):
    stop(COPIED)
    harbor.fails[f"remove {DRAFT}"] = "the disk is read-only"
    glm.assigned = NAS
    for _ in range(9):
        harbor._work()
    assert SSD not in glm.copies

    result = again()

    assert start.questions == [START] and copies() == [(True, False, False)]
    assert result.under("Leftover") == [
        "glm-5-draft is still on ssd, because ModelHarbor could not take it off: the disk is "
        "read-only. Have it retry that job there"
    ]


def test_a_draft_model_on_its_way_off_disturbs_no_result(
    stop, again, start, harbor, omlx, glm, draft, copies
):
    """The model itself is gone already."""
    stop(COPIED)
    glm.assigned = NAS
    glm.copies.pop(SSD)
    omlx.models = [each for each in omlx.models if each.id != GLM]
    omlx.models.append(Model("another", loaded=True))
    harbor.steps = 6
    running = Job(9, "remove", draft, SSD, "running", rule="policy")
    harbor.jobs.append(running)
    loads = []
    omlx.on_request = lambda path: path.endswith("/load") and loads.append(running.state)

    result = again()

    assert start.questions == [START] and notes(result) == []
    assert result.under("Leftover") == [
        "glm-5-draft is still on ssd. ModelHarbor takes it off by itself as soon as it can"
    ]
    assert result.code == 0 and set(loads) == {"done"}
    assert draft.copies == {NAS: "verified"} and copies() == [(True, True, False)]


def test_a_draft_model_that_is_still_copied_after_a_yes_disturbs_no_result(
    stop, again, start, harbor, automatic, draft, wrongly_valid, copies
):
    """ModelHarbor finishes a copy that it has begun."""
    stop(SENDING)
    harbor._ask(stop.sent)
    harbor.steps = 60
    while draft.copies.get(SSD) != "transferring":
        harbor._work()

    result = again()

    assert start.questions == [MOVE_BACK, START] and wrongly_valid() == []
    assert notes(result) == [f"note: {DRAFT_STAYS}"] * 2
    assert is_as_before(automatic) and copies() == [(True, True, False)]


@pytest.mark.parametrize("what", ["a request of someone else", "a newer revision"])
def test_what_nobody_was_asked_about_disturbs_no_result_either(
    stop, again, start, harbor, automatic, when_it_says, wrongly_valid, what
):
    """The user approves that request during the run, or has the newer revision copied."""
    stop(COPIED)
    harbor.steps = 60
    if what == "a newer revision":
        automatic = harbor.update(automatic)
    else:
        harbor.roles["fast"] = "ready"
        harbor.mode = "propose"
        ask(harbor, automatic, "fast")

    def begin():
        if what == "a newer revision":
            ask(harbor, automatic, SSD)
        else:
            automatic.copies["fast"] = "verified"
            harbor.approve(harbor.moves[-1])
        for _ in range(3):
            harbor._work()

    when_it_says("Sample 1", begin)

    result = again()

    assert start.questions == [START] and "Leftover" in result.out
    assert "3 valid, 1 invalid" in result.out and wrongly_valid() == []
