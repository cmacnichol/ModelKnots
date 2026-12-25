"""`modelknots run <provider> <alias>` for a model without an assigned tier, which ModelHarbor moves
to the SSD once and back again, and for one that brings another along, such as its draft model."""

import json
import time

import pytest
import test_copying
from conftest import to_layout
from fake_modelharbor import NAS, SSD, Artifact, Job, Move
from fake_omlx import Model
from test_copying import ARCHIVE, GB, GLM, QWEN, steps

from modelknots import copying

# What pytest is to find here as well.
copy, interrupt_at = test_copying.copy, test_copying.interrupt_at

DRAFT = "glm-5-draft"
FAST = "fast"
STAYED = (
    "note: glm-5-draft, 2.0 GB, stays on ssd. It came along with glm-5, and ModelHarbor places it "
    "by itself"
)
STILL = "note: glm-5 is still on ssd. ModelHarbor takes it off by itself as soon as it can"


@pytest.fixture
def automatic(glm):
    glm.assigned = None
    return glm


@pytest.fixture
def when(harbor):
    """Does this once, as soon as something is so."""

    def when(is_so, do):
        done = []

        def look(path):
            if not done and is_so(path):
                done.append(path)
                do()

        harbor.on_request = look

    return when


def is_as_before(model) -> bool:
    return model.copies == {NAS: "verified"} and model.assigned is None


def notes(result) -> list[str]:
    return [line for line in result.out.splitlines() if line.startswith("note:")]


# The four kinds


def test_a_model_without_an_assigned_tier_is_moved_there_and_back(
    copy, run, omlx, automatic, moves
):
    result = copy()

    assert result.code == 0, result.err + result.out
    assert steps(omlx)[:5] == [
        "move glm-5 to ssd", "begin to copy glm-5", "copy glm-5", "refresh", f"load {GLM}"
    ]
    assert [step for step in steps(omlx) if "remove" in step or "nas" in step] == [
        "move glm-5 to nas", "begin to remove glm-5", "remove glm-5"
    ]
    assert is_as_before(automatic) and moves() == [(8, SSD), (8, NAS)]
    assert notes(result) == []
    assert result.out.count("Moving glm-5 back to nas") == 1
    assert run("show").line("Origin") == "Origin copied"


@pytest.mark.parametrize("assigned", [None, NAS])
def test_a_draft_model_comes_along(copy, omlx, glm, draft, moves, assigned):
    glm.assigned = assigned

    result = copy()

    assert result.code == 0, result.err + result.out
    copied = [step for step in steps(omlx) if step.startswith("copy")]
    assert copied == [f"copy {DRAFT}", "copy glm-5"]
    assert glm.copies == {NAS: "verified"} and glm.assigned == assigned
    # The other one cannot be asked for by itself.
    assert moves() == [(8, SSD), (8, NAS)]
    if assigned:
        assert draft.copies == {NAS: "verified"} and notes(result) == []
    else:
        assert draft.copies == {NAS: "verified", SSD: "verified"} and notes(result) == [STAYED]


def test_a_draft_model_leaves_after_the_model_when_modelharbor_sees_to_that(
    copy, omlx, harbor, automatic, draft
):
    harbor.takes_drafts_off = True

    result = copy()

    assert result.code == 0, result.err + result.out
    assert steps(omlx)[-4:] == [
        "begin to remove glm-5", "remove glm-5", f"begin to remove {DRAFT}", f"remove {DRAFT}"
    ]
    assert is_as_before(automatic) and draft.copies == {NAS: "verified"}
    assert notes(result) == []


def test_a_draft_model_that_cannot_leave_yet_is_named_with_the_reason(
    copy, harbor, automatic, draft, monkeypatch
):
    monkeypatch.setattr(copying, "WAIT_S", 0.5)
    harbor.takes_drafts_off = True
    harbor.blocks[f"remove {DRAFT}"] = "in use"

    result = copy()

    assert automatic.copies == {NAS: "verified"} and SSD in draft.copies
    assert notes(result) == [
        "note: glm-5-draft is still on ssd: in use. ModelHarbor takes it off by itself as soon as "
        "it can"
    ]


def test_a_draft_model_may_stay_as_long_as_the_model_is_there(
    copy, harbor, automatic, draft, monkeypatch
):
    """Nobody can tell before that which of both ModelHarbor will do."""
    monkeypatch.setattr(copying, "WAIT_S", 0.5)
    harbor.blocks["remove glm-5"] = "in use"

    result = copy()

    assert SSD in automatic.copies and SSD in draft.copies
    assert sorted(notes(result)) == [
        "note: glm-5 is still on ssd: in use. ModelHarbor takes it off by itself as soon as it can",
        "note: glm-5-draft, 2.0 GB, may stay on ssd. It came along with glm-5, and ModelHarbor "
        "places it by itself",
    ]


def test_a_draft_model_stays_with_another_model_there(copy, harbor, automatic, draft):
    """Also with a ModelHarbor that would take it off otherwise."""
    harbor.takes_drafts_off = True
    harbor.artifacts.append(Artifact(
        10, "other", "someone/other", "2" * 40, copies={NAS: "verified"}, needs=[DRAFT]
    ))
    other = harbor.artifacts[-1]
    harbor.on_request = lambda path: (
        other.copies.update({SSD: "verified"}) if SSD in automatic.copies else None
    )

    result = copy()

    assert automatic.copies == {NAS: "verified"} and SSD in draft.copies
    assert notes(result) == [STAYED]


def test_a_draft_model_that_another_automatic_model_needs_stays(copy, harbor, glm, draft):
    """Though it came with an assigned one."""
    harbor.artifacts.append(Artifact(
        10, "other", "someone/other", "2" * 40, copies={NAS: "verified"}, needs=[DRAFT]
    ))

    result = copy()

    assert result.under("Copies")[1] == (
        "glm-5-draft, 2.0 GB, comes along and may stay on ssd afterwards"
    )
    assert SSD in draft.copies and notes(result) == [STAYED]
    assert glm.copies == {NAS: "verified"} and glm.assigned == NAS


@pytest.mark.parametrize("assigned", [None, NAS])
def test_a_draft_model_that_was_there_before_stays_and_is_not_named(
    copy, harbor, glm, draft, assigned
):
    glm.assigned = assigned
    harbor.artifacts[0].needs = [DRAFT]
    draft.copies[SSD] = "verified"

    result = copy()

    assert result.code == 0
    assert draft.copies == {NAS: "verified", SSD: "verified"}
    assert DRAFT not in result.out


# The question


def test_the_question_says_that_it_is_moved_once(copy, harbor, automatic):
    result = copy(answer="n")

    assert result.under("Copies") == [
        "glm-5, 17.0 GB, from nas to ssd, which has room for 433.0 GB",
        "It has no assigned tier in ModelHarbor, so it is moved to ssd once, for the test",
        "Afterwards it is moved back to nas, still without an assigned tier",
    ]
    assert harbor.asked == []


@pytest.mark.parametrize(
    ("assigned", "says"),
    [(None, "may stay on ssd afterwards"), (NAS, "is taken off ssd with it")],
)
def test_the_question_names_what_comes_along(copy, glm, draft, assigned, says):
    glm.assigned = assigned

    lines = copy(answer="n").under("Copies")

    assert lines[1] == f"glm-5-draft, 2.0 GB, comes along and {says}"
    assert len(lines) == 4


def test_what_comes_along_only_after_the_question_ends_it(copy, harbor, glm, draft):
    glm.needs = []

    def answer():
        glm.needs = [DRAFT]
        return "y"

    result = copy(answer=answer)

    assert result.line("Skipped:") == (
        "Skipped: glm-5-draft would come along with glm-5 by now, and the question did not say so"
    )
    assert harbor.asked == []


# What cannot be taken off again


@pytest.mark.parametrize("copies", [{ARCHIVE: "verified"}, {ARCHIVE: "verified", NAS: "partial"}])
def test_without_a_copy_on_a_ready_tier_nothing_is_copied(copy, run, harbor, automatic, copies):
    harbor.roles[ARCHIVE] = "archive"
    automatic.copies = copies
    reason = (
        "it has no assigned tier, and no ready tier has a verified copy, so it could not be taken "
        "off ssd again"
    )

    result = copy()

    assert result.err == f"error: ModelHarbor cannot copy glm-5 for a test: {reason}\n"
    assert harbor.asked == []
    assert run("models", "studio").section("ModelHarbor also has") == [f"glm-5 {reason}"]


def test_that_is_checked_again_after_the_question(copy, harbor, automatic, stored):
    harbor.roles[ARCHIVE] = "archive"
    automatic.copies[ARCHIVE] = "verified"

    def answer():
        del automatic.copies[NAS]
        return "y"

    result = copy(answer=answer)

    assert "no ready tier has a verified copy" in result.line("Skipped:")
    assert harbor.asked == [] and stored("SELECT * FROM copy") == []


def test_it_goes_back_to_the_fastest_ready_tier_that_had_it(copy, harbor, automatic, moves):
    harbor.roles = {SSD: "serving", FAST: "ready", NAS: "ready", ARCHIVE: "archive"}
    automatic.copies = {NAS: "verified", ARCHIVE: "verified"}

    assert copy().code == 0
    assert moves() == [(8, SSD), (8, NAS)]
    assert automatic.copies == {NAS: "verified", ARCHIVE: "verified"}


def test_an_unfinished_copy_on_a_faster_tier_is_not_put_at_risk(copy, harbor, automatic):
    harbor.roles = {SSD: "serving", FAST: "ready", NAS: "ready"}
    automatic.copies = {FAST: "transferring", NAS: "verified"}

    assert copy().err.endswith(
        "its copy on fast is not complete, and ModelHarbor would take that off as well "
        "afterwards\n"
    )
    assert harbor.asked == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"superseded": True, "alias": DRAFT}, "it needs glm-5-draft, which has no verified copy"),
        ({"removed": "removing"}, "it needs glm-5-draft, which was removed from ModelHarbor"),
        ({"copies": {NAS: "verified", SSD: "transferring"}},
         "it needs glm-5-draft, which is on its way to ssd"),
        ({"bytes": 420 * GB}, "it has 437.0 GB with what comes along, and ssd has room for "
                              "433.0 GB"),
    ],
)
def test_a_draft_model_can_keep_it_from_being_copied(
    copy, harbor, automatic, draft, change, reason
):
    for name, value in change.items():
        setattr(draft, name, value)
    if draft.copies.get(SSD):
        harbor.budget = None

    result = copy()

    assert result.err == f"error: ModelHarbor cannot copy glm-5 for a test: {reason}\n"
    assert harbor.asked == []


def test_an_older_draft_model_is_not_used(copy, harbor, automatic, draft):
    """ModelHarbor would not copy the model with it, though it is on the SSD."""
    draft.copies[SSD] = "verified"
    draft.superseded = True
    automatic.needs = [draft.label]

    assert copy().err.endswith(
        f"it needs {draft.label}, which a newer revision has replaced\n"
    )


def test_a_model_that_another_one_needs_is_not_asked_for(copy, harbor, automatic):
    harbor.artifacts.append(Artifact(
        10, "other", "someone/other", "2" * 40, copies={NAS: "verified"}, needs=["glm-5"]
    ))

    assert copy().err.endswith("other needs it, and ModelHarbor moves it only with that one\n")
    assert harbor.asked == []


@pytest.mark.parametrize("assigned", [None, NAS])
def test_a_request_of_someone_else_is_not_replaced(copy, harbor, glm, assigned):
    glm.assigned = assigned
    harbor.mode = "propose"
    harbor._ask({"artifact": 8, "tier": SSD, "assign": bool(assigned), "note": "mine"})

    result = copy()

    assert result.err.endswith(
        "someone has asked ModelHarbor already to move it to ssd, and that is not over\n"
    )
    assert harbor.moves[0].state == "pending" and harbor.asked == []


@pytest.mark.parametrize(("tier", "state"), [(NAS, "pending"), (FAST, "approved")])
def test_nor_is_one_for_another_tier(copy, harbor, automatic, tier, state):
    """The first asks for what is so already. But once it is approved, it may undo what was done
    since."""
    harbor.roles = {SSD: "serving", FAST: "ready", NAS: "ready"}
    harbor.moves.append(Move(1, automatic, tier, "mine", state, assign=False))

    assert copy().err.endswith(
        f"someone has asked ModelHarbor already to move it to {tier}, and that is not over\n"
    )
    assert harbor.asked == []


def test_a_move_back_that_modelharbor_has_yet_to_end_counts_for_nothing(
    copy, harbor, automatic, monkeypatch
):
    """The model is off the SSD. ModelHarbor notices only with its next pass."""
    back = Move(1, automatic, NAS, "of an earlier test", "approved", assign=False)
    harbor.moves.append(back)
    monkeypatch.setattr(harbor, "_settle", lambda: None)

    result = copy()

    assert result.code == 0, result.err
    assert is_as_before(automatic) and notes(result) == []


def test_a_model_that_modelharbor_copies_by_itself_is_left_alone(copy, harbor, automatic):
    automatic.is_wanted, harbor.demand = True, "auto"
    harbor.jobs.append(Job(1, "copy", automatic, SSD, rule="demand"))

    assert copy().err.endswith("cannot copy glm-5 for a test: on its way to ssd\n")
    assert harbor.asked == []


# Room


def test_what_is_on_its_way_there_takes_room_as_well(copy, harbor, automatic):
    other = Artifact(10, "other", "someone/other", "2" * 40, bytes=420 * GB, assigned=SSD,
                     copies={NAS: "verified"})
    harbor.artifacts.append(other)
    harbor.jobs.append(Job(1, "copy", other, SSD))
    harbor.no_agent = "no agent reaches ssd"

    assert copy().err.endswith("it has 17.0 GB, and ssd has room for 13.0 GB\n")


@pytest.fixture
def shrink(harbor, when):
    """The room, once ModelHarbor is asked. A model that it may take off is there then."""
    other = Artifact(10, "other", "someone/other", "2" * 40, bytes=1 * GB)
    harbor.artifacts.append(other)

    def shrink():
        harbor.budget = 38 * GB

    when(lambda path: path == "/api/moves", shrink)
    return other


@pytest.mark.parametrize("assigned", [None, NAS])
def test_other_models_are_not_taken_off_to_make_room(copy, harbor, glm, shrink, assigned):
    glm.assigned = assigned
    harbor.pressure = "auto"
    harbor.others_first = 9

    result = copy()

    assert result.line("Skipped:") == (
        "Skipped: there is no longer enough room: ModelHarbor would take other off ssd for glm-5"
    )
    assert shrink.copies == {SSD: "verified", NAS: "verified"}
    assert glm.copies == {NAS: "verified"} and glm.assigned == assigned
    assert notes(result) == []


def test_one_that_was_taken_off_all_the_same_is_named(copy, harbor, automatic, shrink):
    """ModelHarbor may be faster than the next look at its jobs."""
    harbor.pressure = "auto"
    harbor.steps = 1

    result = copy()

    assert "Skipped: there is no longer enough room" in result.out
    assert shrink.copies == {NAS: "verified"}
    assert notes(result) == [
        "note: other is no longer on ssd: ModelHarbor took it off to make room for glm-5"
    ]


def test_what_once_made_room_for_it_does_not_matter(copy, harbor, automatic):
    other = Artifact(10, "other", "someone/other", "2" * 40, copies={NAS: "verified"})
    harbor.artifacts.append(other)
    harbor.jobs.append(Job(1, "remove", other, SSD, "done", rule="pressure",
                           reason="make room on ssd for glm-5"))

    result = copy()

    assert result.code == 0 and notes(result) == []


def test_too_little_room_is_what_it_waits_for(copy, harbor, automatic, shrink, impatient):
    result = copy()

    assert "progress: not enough room on ssd below the high-water mark" in result.line("Skipped:")
    assert is_as_before(automatic) and shrink.copies == {SSD: "verified", NAS: "verified"}
    assert harbor.moves[0].state == "cancelled" and len(harbor.moves) == 1


def test_a_draft_model_that_fits_without_the_model_is_named(
    copy, harbor, automatic, draft, when, impatient
):
    when(lambda path: path == "/api/moves", lambda: setattr(harbor, "budget", 25 * GB))
    automatic.bytes = 17 * GB

    result = copy()

    assert "Skipped: ModelHarbor had not copied glm-5 after" in result.out
    assert draft.copies == {NAS: "verified", SSD: "verified"} and is_as_before(automatic)
    assert notes(result) == [STAYED]


# A copy that does not come


@pytest.mark.parametrize("assigned", [None, NAS])
def test_a_draft_model_that_fails_ends_the_copy(copy, harbor, glm, draft, assigned):
    """ModelHarbor would copy the model all the same."""
    glm.assigned = assigned
    go_on = harbor._go_on

    def fail(job):
        harbor.fails = {"copy": "the disk is full"} if job.artifact is draft else {}
        go_on(job)

    harbor._go_on = fail

    result = copy()

    assert result.line("Skipped:") == (
        "Skipped: ModelHarbor could not copy glm-5-draft: the disk is full. Have it retry that job "
        "there before you test the model again"
    )
    assert glm.copies == {NAS: "verified"} and glm.assigned == assigned
    assert notes(result) == []


def test_the_test_waits_for_the_draft_model_too(copy, harbor, omlx, glm, draft):
    """ModelHarbor does not always get to it first."""
    blocked = harbor._blocked
    harbor._blocked = lambda action: (
        "older one in use"
        if action.artifact is draft and glm.copies.get(SSD) != "verified" else blocked(action)
    )

    assert copy().code == 0
    order = [steps(omlx).index(step) for step in ("copy glm-5", f"copy {DRAFT}", f"load {GLM}")]
    assert order == sorted(order)


@pytest.mark.parametrize(
    ("trouble", "reason"),
    [
        ({"blocks": {"copy": "older one in use"}}, "older one in use"),
        ({"no_agent": "no agent reaches ssd"}, "no agent reaches ssd"),
        ({"mode": "propose"}, "it wants your approval for the copy"),
        ({"stuck": True}, "the copy did not get any further"),
    ],
)
def test_a_move_that_does_not_get_on_is_given_up(
    copy, harbor, automatic, impatient, trouble, reason
):
    for name, value in trouble.items():
        setattr(harbor, name, value)

    def look(path):
        # Whoever runs the copy may still be at work when it is no longer wanted.
        if path == "/api/moves/1/cancel":
            harbor.stuck = False

    harbor.on_request = look

    result = copy()

    assert result.line("Skipped:") == (
        f"Skipped: ModelHarbor had not copied glm-5 after 0 minutes without progress: {reason}"
    )
    assert is_as_before(automatic) and notes(result) == []
    assert not any(move.is_open for move in harbor.moves)


def test_a_move_that_the_user_declines_is_not_waited_for(copy, harbor, automatic, when, stored):
    harbor.mode = "propose"
    when(lambda path: path == "/api/moves/1",
         lambda: harbor.end(harbor.moves[0], "cancelled by the user", ""))

    result = copy()

    assert result.line("Skipped:") == (
        "Skipped: ModelHarbor did not accept the copy of glm-5: cancelled by the user"
    )
    assert notes(result) == [] and len(harbor.moves) == 1
    [(put_back, taken_off)] = stored("SELECT put_back, taken_off FROM copy")
    assert put_back and taken_off


def test_a_copy_that_came_without_the_declined_move_stays(
    copy, harbor, automatic, when, moves
):
    harbor.mode = "propose"

    def decline():
        harbor.end(harbor.moves[0], "cancelled by the user", "")
        automatic.copies[SSD] = "verified"

    when(lambda path: path == "/api/moves/1", decline)

    result = copy()

    assert "did not accept the copy of glm-5" in result.line("Skipped:")
    assert moves() == [(8, SSD)] and SSD in automatic.copies and notes(result) == []


def test_a_move_that_the_user_cancels_during_the_copy_is_undone(copy, harbor, automatic, when):
    when(lambda path: automatic.copies.get(SSD) == "transferring",
         lambda: harbor.end(harbor.moves[0], "cancelled by the user", ""))

    result = copy()

    assert result.line("Skipped:") == (
        "Skipped: ModelHarbor did not accept the copy of glm-5: cancelled by the user"
    )
    assert is_as_before(automatic) and notes(result) == []


def test_a_modelharbor_that_takes_no_requests_leaves_nothing_to_undo(
    copy, harbor, automatic, draft
):
    harbor.mode = "off"

    result = copy()

    assert "move requests from api are turned off in Settings" in result.line("Skipped:")
    assert notes(result) == [] and len(harbor.asked) == 1


def test_an_approval_that_modelharbor_only_seems_to_want_is_not_asked_for(
    copy, harbor, automatic
):
    """It proposes to copy what was used of late, and turns that into the copy asked for with its
    next pass."""
    automatic.is_wanted = True
    harbor.jobs.append(Job(1, "copy", automatic, SSD, "proposed", rule="demand"))

    result = copy()

    assert result.code == 0 and "approval" not in result.out
    assert automatic.copies == {NAS: "verified"} and notes(result) == []


def test_what_modelharbor_had_wanted_itself_is_waited_for_and_moved_back(
    copy, harbor, automatic, interrupt_at, when
):
    """Cancelling the request does not keep a job from being carried out that was proposed for
    another reason before."""
    automatic.is_wanted = True
    harbor.jobs.append(Job(1, "copy", automatic, SSD, "proposed", rule="demand"))
    [wanted] = harbor.jobs
    harbor.holds = "waiting: older one in use"
    interrupt_at("Waiting for ModelHarbor, up to")
    # At first there is only a queued job, and nothing that could be moved back.
    when(
        lambda path: "artifacts" in path and harbor.moves and not harbor.moves[0].is_open,
        lambda: setattr(harbor, "holds", None),
    )

    result = copy()

    assert wanted.state == "done"
    assert is_as_before(automatic) and notes(result) == []


# Undoing it


@pytest.mark.parametrize(
    "moment",
    ["Waiting for ModelHarbor to copy", "Copied", f"Loading {GLM}", "Sample 2",
     "The engine lists it"],
)
def test_it_is_moved_back_after_ctrl_c(copy, automatic, draft, interrupt_at, moment):
    interrupt_at(moment)

    result = copy()

    assert result.code == 1
    assert is_as_before(automatic)
    assert notes(result) == ([STAYED] if SSD in draft.copies else [])


def test_a_second_ctrl_c_does_not_keep_it_from_being_moved_back(
    copy, automatic, draft, moves, interrupt_at
):
    interrupt_at("Sample 1", "Moving glm-5 back")

    result = copy()

    assert moves() == [(8, SSD), (8, NAS)]
    assert notes(result) == [STILL, STAYED.replace("stays", "may stay")]


@pytest.mark.parametrize("arrives", [True, False])
def test_a_lost_answer_leaves_nothing_there(copy, harbor, automatic, arrives):
    answer = harbor._change

    def lose_the_first(*asked):
        harbor._change = answer
        if arrives:
            answer(*asked)
        return 504, {"detail": "the proxy did not wait for it"}

    harbor._change = lose_the_first

    result = copy()

    assert "Skipped: " in result.out and notes(result) == []
    assert is_as_before(automatic)
    assert not any(move.is_open for move in harbor.moves)


@pytest.mark.parametrize("assigned", [None, NAS])
def test_what_someone_else_has_asked_for_during_the_test_is_named(
    copy, harbor, omlx, glm, moves, assigned
):
    """It waits for the user's approval. An assignment takes its place, and a move is not sent."""
    glm.assigned = assigned
    done = []

    def ask(path):
        if not done and path.endswith("/load"):
            done.append(path)
            harbor.roles[FAST] = "ready"
            harbor.mode = "propose"
            harbor._ask({"artifact": 8, "tier": FAST, "assign": bool(assigned), "note": "mine"})
            harbor.mode = "auto"

    omlx.on_request = ask

    result = copy()

    if assigned:
        assert glm.copies == {NAS: "verified"} and moves() == [(8, SSD), (8, NAS)]
        assert notes(result) == [
            "note: ModelHarbor withdrew a request to bring glm-5 to fast, which waited for your "
            "approval, because glm-5 got its tier back. Ask for that again if you want it"
        ]
    else:
        assert harbor.moves[1].state == "pending" and moves() == [(8, SSD)]
        assert notes(result) == [
            "note: glm-5 is still on ssd. ModelHarbor wants your approval before it moves it to "
            "fast, which someone asked for during the run"
        ]


def test_a_request_for_the_tier_it_gets_anyway_is_not_worth_a_note(copy, harbor, omlx, glm):
    def ask(path):
        if path.endswith("/load"):
            omlx.on_request = None
            harbor.mode = "propose"
            harbor._ask({"artifact": 8, "tier": NAS, "assign": True, "note": "mine"})
            harbor.mode = "auto"

    omlx.on_request = ask

    result = copy()

    assert harbor.moves[1].state == "cancelled" and glm.copies == {NAS: "verified"}
    assert notes(result) == []


def test_a_lost_answer_to_the_way_back_is_looked_up(copy, harbor, automatic, moves):
    answer = harbor._change

    def lose_the_second(*asked):
        done = answer(*asked)
        if len(harbor.asked) == 2:
            harbor._change = answer
            return 504, {"detail": "the proxy did not wait for it"}
        return done

    harbor._change = lose_the_second

    result = copy()

    assert result.code == 0 and notes(result) == []
    assert moves() == [(8, SSD), (8, NAS)] and is_as_before(automatic)


def test_the_way_back_may_want_an_approval(copy, harbor, automatic, impatient, stored):
    harbor.mode = "propose"

    def look(path):
        if path == "/api/moves/1" and harbor.moves[0].state == "pending":
            harbor.approve(harbor.moves[0])

    harbor.on_request = look

    result = copy()

    assert result.code == 0
    assert [move.state for move in harbor.moves] == ["done", "pending"]
    assert notes(result) == [
        "note: glm-5 is still on ssd. ModelHarbor wants your approval before it moves it back to "
        "nas"
    ]
    assert stored("SELECT put_back, taken_off FROM copy") == [(None, None)]


def test_the_user_may_decline_to_have_it_moved_back(copy, harbor, automatic):
    harbor.mode = "propose"

    def look(path):
        waiting = [move for move in harbor.moves if move.state == "pending"]
        if path == "/api/moves/1" and waiting:
            harbor.approve(harbor.moves[0])
        elif len(harbor.moves) == 2 and waiting:
            harbor.end(harbor.moves[1], "cancelled by the user", "")

    harbor.on_request = look

    result = copy()

    assert notes(result) == [
        "note: glm-5 is still on ssd. Move it to nas in ModelHarbor: the request was declined "
        "(cancelled by the user)"
    ]
    assert len(harbor.moves) == 2


@pytest.mark.parametrize("chosen", [SSD, ARCHIVE])
def test_a_tier_that_the_user_assigns_meanwhile_counts(
    copy, harbor, omlx, automatic, moves, chosen
):
    harbor.roles[ARCHIVE] = "archive"
    automatic.copies[ARCHIVE] = "verified"
    omlx.on_chat = lambda number: setattr(automatic, "assigned", chosen)

    result = copy()

    assert moves() == [(8, SSD)] and automatic.assigned == chosen
    if chosen == SSD:
        assert notes(result) == ["note: glm-5 stays on ssd, because someone assigned it there"]
    else:
        assert notes(result) == [] and SSD not in automatic.copies


def test_a_tier_that_the_user_assigns_during_the_copy_ends_it(
    copy, harbor, automatic, when, moves
):
    when(lambda path: automatic.copies.get(SSD) == "transferring",
         lambda: setattr(automatic, "assigned", NAS))

    result = copy()

    assert result.line("Skipped:") == "Skipped: someone assigned glm-5 to nas while it was copied"
    assert moves() == [(8, SSD)]
    assert automatic.copies == {NAS: "verified"} and automatic.assigned == NAS


def test_a_model_that_someone_asks_for_during_the_run_stays(copy, harbor, omlx, automatic):
    """Such as after one of ModelHarbor's rules took it off."""
    def ask(number):
        if number == 1:
            del automatic.copies[SSD]
            harbor._ask({"artifact": 8, "tier": SSD, "assign": False, "note": "mine"})
            automatic.copies[SSD] = "verified"

    omlx.on_chat = ask

    result = copy()

    assert notes(result) == [
        "note: glm-5 stays on ssd, because someone asked ModelHarbor for that during the run"
    ]
    assert len(harbor.moves) == 2 and SSD in automatic.copies


def test_a_model_that_modelharbor_took_off_itself_needs_nothing(
    copy, harbor, omlx, automatic, moves
):
    """Such as with its rules for unused models and for room."""
    def take_off(number):
        if number == 4:
            for model in omlx.models:
                model.loaded = False
            del automatic.copies[SSD]

    omlx.on_chat = take_off

    result = copy()

    assert moves() == [(8, SSD)] and is_as_before(automatic) and notes(result) == []


def test_a_model_that_modelharbor_copies_again_is_named(copy, harbor, automatic, stored):
    harbor.demand = "auto"

    def look(path):
        automatic.is_wanted = SSD in automatic.copies or automatic.is_wanted

    harbor.on_request = look

    result = copy()

    assert notes(result) == [
        "note: glm-5 is on ssd again: ModelHarbor took it off after the test, and has begun to "
        "copy it there once more"
    ]
    [(put_back, taken_off)] = stored("SELECT put_back, taken_off FROM copy")
    assert put_back and taken_off


def test_a_copy_that_modelharbor_only_proposes_is_no_obstacle(copy, harbor, omlx, automatic):
    omlx.on_chat = lambda number: setattr(automatic, "is_wanted", True)

    result = copy()

    assert "approval" not in result.out and notes(result) == []
    assert is_as_before(automatic)
    assert [job.state for job in harbor.jobs if job.rule == "demand"] == ["proposed"]


@pytest.mark.parametrize("on_serving", [True, False])
def test_a_newer_revision_is_moved_back_in_its_place(
    copy, harbor, omlx, automatic, moves, on_serving
):
    newer = []

    def update(number):
        if not newer:
            newer.append(harbor.update(automatic, on_serving=on_serving))

    omlx.on_chat = update

    result = copy()

    if on_serving:
        assert moves() == [(8, SSD), (9, NAS)]
        assert is_as_before(newer[0]) and notes(result) == []
    else:
        assert moves() == [(8, SSD)]
        assert notes(result) == [
            "note: glm-5 is still on ssd: ModelHarbor has replaced it by a newer revision "
            "meanwhile. Move that one to nas in ModelHarbor if it gets there"
        ]


@pytest.mark.parametrize(
    ("trouble", "why"),
    [
        ({"blocks": {"remove": "the front door has it"}}, "the front door has it"),
        ({"fails": {"remove": "a file is locked"}}, "a file is locked"),
    ],
)
def test_the_end_of_the_run_says_what_stayed(copy, harbor, automatic, impatient, trouble, why):
    for name, value in trouble.items():
        setattr(harbor, name, value)

    result = copy()

    assert result.code == 0 and SSD in automatic.copies
    [note] = notes(result)
    assert note.startswith("note: glm-5 is still on ssd") and why in note


def test_after_an_assignment_it_waits_for_the_draft_model_too(
    copy, harbor, glm, draft, impatient, stored
):
    blocked = harbor._blocked
    harbor._blocked = lambda action: (
        "the front door has it" if action.op == "remove" and action.artifact is draft
        else blocked(action)
    )

    result = copy()

    assert glm.copies == {NAS: "verified"} and SSD in draft.copies
    assert notes(result) == [
        "note: glm-5-draft is still on ssd: the front door has it. ModelHarbor takes it off by "
        "itself as soon as it can"
    ]
    [(put_back, taken_off)] = stored("SELECT put_back, taken_off FROM copy")
    assert put_back and not taken_off


def test_a_draft_model_whose_removal_failed_is_not_waited_for(
    copy, harbor, glm, draft, monkeypatch
):
    monkeypatch.setattr(copying, "WAIT_S", 30)
    go_on = harbor._go_on

    def fail(job):
        is_its = job.op == "remove" and job.artifact is draft
        harbor.fails = {"remove": "a file is locked"} if is_its else {}
        go_on(job)

    harbor._go_on = fail
    began = time.monotonic()

    result = copy()

    assert time.monotonic() - began < 25
    assert glm.copies == {NAS: "verified"}
    assert notes(result) == [
        "note: glm-5-draft is still on ssd, because ModelHarbor could not take it off: a file is "
        "locked. Have it retry that job there"
    ]


# What is stored


@pytest.mark.parametrize(("assigned", "stays"), [(None, True), (NAS, False)])
def test_what_is_needed_to_undo_it_is_stored_before_it_is_asked_for(
    copy, harbor, glm, draft, stored, assigned, stays
):
    glm.assigned = assigned
    found = []

    def look(path):
        if path == "/api/moves" and not found:
            found.extend(stored("SELECT tier, tier_before, goes_back_to, brings FROM copy"))

    harbor.on_request = look

    assert copy().code == 0
    [(tier, tier_before, goes_back_to, brings)] = found
    assert (tier, tier_before, goes_back_to) == (SSD, assigned, NAS)
    assert json.loads(brings) == [
        {"artifact": 9, "name": DRAFT, "bytes": 2 * GB, "stays": stays}
    ]


@pytest.mark.parametrize("layout", [8, 9])
def test_older_results_stay_readable(copy, run, glm, tmp_path, stored, layout):
    assert copy().code == 0
    to_layout(layout, tmp_path / "data" / "modelknots.db")

    assert run("show").line("Samples") == "Samples 3 valid"
    kept = stored("SELECT alias, tier_before, goes_back_to, brings FROM copy")
    assert kept == ([("glm-5", NAS, NAS, "[]")] if layout == 9 else [])
    glm.assigned = None
    assert copy().code == 0


def test_only_one_time_moves_are_asked_for(copy, harbor, automatic, draft):
    assert copy().code == 0

    changes = [each for each in harbor.received if each[0] != "GET"]
    assert changes == [("POST", "/api/moves")] * 2
    for sent in harbor.asked:
        assert sent.pop("note").startswith("ModelKnots")
        assert sorted(sent) == ["artifact", "assign", "source", "tier"]
        assert sent["source"] == "api" and sent["assign"] is False


def test_a_model_that_the_engine_lists_needs_no_copy(copy, harbor, omlx, automatic):
    assert copy(models=(QWEN,)).code == 0
    assert harbor.asked == [] and Model(GLM) not in omlx.models


def test_a_modelharbor_that_stays_away_is_reported(
    copy, harbor, omlx, automatic, draft, impatient
):
    def leave(number):
        if number == 4:
            harbor.answers = (503, b"", {})

    omlx.on_chat = leave

    result = copy()

    [model, along] = notes(result)
    assert model.startswith(
        "note: glm-5 may still be on ssd. Move it to nas in ModelHarbor if it is: "
    )
    assert "status 503" in model
    assert along == "note: glm-5-draft may still be on ssd: it came along with glm-5"
    assert copying.WAIT_S < 1
