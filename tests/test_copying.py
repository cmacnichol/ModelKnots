"""`modelknots run <provider> <alias>`: ModelHarbor copies the model to the SSD for its test, and
takes it off again afterwards."""

import sqlite3
from contextlib import closing

import pytest
from conftest import to_layout
from fake_modelharbor import NAS, SSD, Artifact, Job
from fake_omlx import Model

from modelknots import cli, copying, measure, results

QWEN, GLM = "Qwen3-30B-4bit", "GLM-5-4bit"
GB = 1_000_000_000
ARCHIVE = "archive"
TOKEN_ENV, TOKEN = "MODELHARBOR_TEST_TOKEN", "admin-token-of-the-simulated-modelharbor"
TO_THE_SSD = ["assign glm-5 to ssd", "begin to copy glm-5", "copy glm-5"]
YET = "and ModelKnots cannot copy such a model yet"
OFF_AGAIN = ["assign glm-5 to nas", "begin to remove glm-5", "remove glm-5"]


@pytest.fixture
def glm(harbor, omlx):
    """A model that is only on a colder tier. What happens to it and to oMLX is in one log."""
    harbor.omlx, harbor.log = omlx, omlx.log
    harbor.artifacts[0].assigned = SSD
    model = Artifact(
        8, "glm-5", f"someone/{GLM}", "89abcdef" * 5, copies={NAS: "verified"}, assigned=NAS
    )
    harbor.artifacts.append(model)
    return model


@pytest.fixture
def copy(start_with, glm):
    """Runs a test of it."""
    return lambda *more, **how: start_with(*more, **({"models": ("glm-5",)} | how))


@pytest.fixture
def moves(harbor):
    """What was changed in ModelHarbor: the artifact and tier of each request."""
    return lambda: [(sent["artifact"], sent["tier"]) for sent in harbor.asked]


@pytest.fixture
def stored(tmp_path):
    def stored(what: str) -> list[tuple]:
        with closing(sqlite3.connect(tmp_path / "data" / "modelknots.db")) as db:
            return db.execute(what).fetchall()

    return stored


@pytest.fixture
def impatient(monkeypatch):
    monkeypatch.setattr(copying, "WAIT_S", 0.15)


def steps(omlx) -> list[str]:
    """What happened to the files and to oMLX, without the answers."""
    return [line.split(" with ")[0] for line in omlx.log if not line.startswith("chat")]


def is_as_before(glm) -> bool:
    return glm.copies == {NAS: "verified"} and glm.assigned == NAS


def test_a_model_is_copied_tested_and_taken_off_again(copy, run, omlx, glm):
    result = copy()

    assert result.code == 0, result.err + result.out
    assert steps(omlx)[: len(TO_THE_SSD) + 2] == [*TO_THE_SSD, "refresh", f"load {GLM}"]
    assert [step for step in steps(omlx) if step in OFF_AGAIN] == OFF_AGAIN
    assert is_as_before(glm)
    assert "note:" not in result.out
    assert result.out.count("Giving glm-5 back to nas") == 1
    shown = run("show")
    assert shown.line("Model") == f"Model {GLM}, default preset"
    assert shown.line("Origin") == "Origin copied"
    assert shown.line("Samples") == "Samples 3 valid"


def test_the_question_says_what_will_happen(copy, harbor):
    result = copy(answer="n")

    assert result.under("Copies") == [
        "glm-5, 17.0 GB, from nas to ssd, which has room for 433.0 GB",
        "Its assigned tier in ModelHarbor is nas. For the time of the test it is ssd",
        "Afterwards it is nas again, and ModelHarbor takes the model off ssd",
    ]
    assert "  1  glm-5, default preset\n" in result.out
    assert result.line("Artifacts") == "Artifacts all fully known to ModelHarbor"
    assert harbor.asked == []


def test_the_question_says_when_nobody_can_tell_whether_it_fits(copy, harbor, glm):
    harbor.budget = None
    assert copy(answer="n").under("Copies")[0] == (
        "glm-5, 17.0 GB, from nas to ssd. Nobody can tell whether it fits"
    )
    harbor.budget, glm.bytes = 500 * GB, None
    assert copy(answer="n").under("Copies")[0] == (
        "glm-5, size unknown, from nas to ssd. Nobody can tell whether it fits"
    )


def test_a_name_that_the_engine_lists_means_that_model(copy, harbor, glm):
    glm.alias = QWEN

    result = copy(models=(QWEN,))

    assert result.code == 0
    assert harbor.asked == [] and "Copies" not in result.out


def test_the_alias_of_a_model_on_the_ssd_means_that_model(copy, run, harbor):
    result = copy(models=("qwen3-30b", "Phi-5"))

    assert result.code == 0, result.err
    assert harbor.asked == [] and "Copies" not in result.out
    assert f"  1  {QWEN}, default preset\n  2  Phi-5, default preset\n" in result.out


def test_a_run_without_names_copies_nothing(copy, harbor, omlx):
    result = copy(models=(), model=None)

    assert result.code == 0
    assert harbor.asked == [] and "Copies" not in result.out
    assert not any(GLM in line for line in omlx.log)


def test_everything_is_unloaded_before_the_copy(copy, harbor, omlx, glm):
    loaded = []

    def look(path):
        if path == "/api/moves":
            loaded.append([model.id for model in omlx.models if model.loaded])

    harbor.on_request = look

    def answer():
        omlx.models[1].loaded = True
        return "y"

    assert copy(answer=answer).code == 0
    assert loaded[0] == []


def test_what_someone_loads_during_the_copy_does_not_keep_the_engine_from_noticing_it(
    copy, harbor, omlx, glm
):
    """ModelHarbor has it look for new models only while nothing is loaded."""
    def look(path):
        if glm.copies.get(SSD) == "transferring":
            omlx.models[2].loaded = True

    harbor.on_request = look

    result = copy()

    assert result.code == 0 and "3 valid" in result.out
    assert is_as_before(glm)


def test_the_tier_it_had_is_stored_before_modelharbor_is_asked(copy, harbor, stored):
    found = []

    def look(path):
        if path == "/api/moves":
            found.append(stored("SELECT artifact, alias, bytes, tier, tier_before, put_back, "
                                "taken_off FROM copy"))

    harbor.on_request = look

    assert copy().code == 0
    assert found == [[(8, "glm-5", 17 * GB, SSD, NAS, None, None)]] * 2
    [(put_back, taken_off, address)] = stored("SELECT put_back, taken_off, modelharbor FROM copy")
    assert put_back and taken_off and address == harbor.address


def test_only_moves_are_asked_for(copy, harbor, moves):
    assert copy().code == 0

    changes = [each for each in harbor.received if each[0] != "GET"]
    assert changes == [("POST", "/api/moves")] * 2
    assert moves() == [(8, SSD), (8, NAS)]
    for sent in harbor.asked:
        assert sent.pop("note").startswith("ModelKnots")
        assert sorted(sent) == ["artifact", "assign", "source", "tier"]
        assert sent["source"] == "api" and sent["assign"] is True


# The assigned tier afterwards


def test_it_is_put_back_when_the_test_fails(copy, omlx, glm):
    omlx.load_fails[GLM] = (507, "not enough memory")

    result = copy()

    assert result.code == 1
    assert "not enough memory" in result.out
    assert is_as_before(glm)


def test_it_is_put_back_when_the_engine_does_not_list_it(copy, run, harbor, glm, monkeypatch):
    monkeypatch.setattr(measure, "REFRESH_S", 0.2)
    harbor.lists_new = False

    result = copy()

    assert result.code == 1
    assert is_as_before(glm)
    assert run("show").line("Skipped") == (
        "Skipped the engine did not list glm-5 0 minutes after it was copied"
    )


def test_a_model_that_turns_out_to_be_no_chat_model_is_skipped(copy, harbor, omlx, glm):
    def look(path):
        for model in omlx.models:
            if model.id == GLM:
                model.type = "embedding"

    omlx.on_request = look

    result = copy()

    assert result.code == 1
    assert result.line("Skipped:") == f"Skipped: {GLM} cannot be tested: embedding model"
    assert is_as_before(glm)


@pytest.fixture
def interrupt_at(monkeypatch):
    """Ctrl+C as soon as ModelKnots is about to say this, and again at the next of them."""

    def interrupt_at(*texts):
        left = list(texts)
        say = cli._say

        def said(line):
            if left and left[0] in line:
                left.pop(0)
                raise KeyboardInterrupt
            say(line)

        monkeypatch.setattr(cli, "_say", said)

    return interrupt_at


@pytest.mark.parametrize(
    "moment",
    ["Waiting for ModelHarbor to copy", "Copied", "First answer", "Sample 2",
     "The engine lists it"],
)
def test_it_is_put_back_after_ctrl_c(copy, run, omlx, glm, interrupt_at, moment):
    interrupt_at({"First answer": f"Loading {GLM}"}.get(moment, moment))

    result = copy()

    assert result.code == 1
    assert is_as_before(glm)
    assert not any(model.loaded for model in omlx.models)
    assert "interrupted" in run("show").out


def test_a_second_ctrl_c_does_not_keep_the_tier_from_being_put_back(copy, glm, interrupt_at):
    interrupt_at("Sample 1", "Giving glm-5 back")

    result = copy()

    assert glm.assigned == NAS
    assert result.line("note:") == (
        "note: glm-5 is still on ssd. ModelHarbor takes it off by itself as soon as it can"
    )


def test_ctrl_c_while_it_is_taken_off_says_what_is_left(copy, harbor, glm, interrupt_at):
    harbor.blocks["remove"] = "the front door has it"
    interrupt_at("Waiting for ModelHarbor to take glm-5 off")

    result = copy()

    assert glm.assigned == NAS and glm.copies[SSD] == "verified"
    assert result.line("note:") == (
        "note: glm-5 is still on ssd. ModelHarbor takes it off by itself as soon as it can"
    )


@pytest.mark.parametrize("chosen", [ARCHIVE, None])
def test_a_tier_that_the_user_chose_meanwhile_stays(copy, harbor, omlx, glm, moves, chosen):
    harbor.roles[ARCHIVE] = "archive"
    glm.copies[ARCHIVE] = "verified"
    omlx.on_chat = lambda number: setattr(glm, "assigned", chosen)

    result = copy()

    assert glm.assigned == chosen
    assert moves() == [(8, SSD)]
    if chosen:
        assert SSD not in glm.copies and "note:" not in result.out
    else:
        assert result.line("note:") == (
            "note: glm-5 stays on ssd, because someone let ModelHarbor place it by itself during "
            "the run"
        )


def test_a_tier_that_the_user_chose_during_the_copy_ends_it(copy, harbor, glm, moves):
    harbor.roles[ARCHIVE] = "archive"
    harbor.stuck = True

    def look(path):
        if glm.copies.get(SSD) == "transferring":
            glm.assigned, harbor.stuck = ARCHIVE, False
            glm.copies[ARCHIVE] = "verified"

    harbor.on_request = look

    result = copy()

    assert result.line("Skipped:") == (
        "Skipped: someone assigned glm-5 to archive while it was copied"
    )
    assert moves() == [(8, SSD)] and glm.assigned == ARCHIVE and SSD not in glm.copies


def test_a_model_that_got_onto_the_ssd_meanwhile_is_left_alone(copy, harbor, glm):
    def answer():
        glm.copies[SSD] = "verified"
        return "y"

    result = copy(answer=answer)

    assert result.code == 1
    assert result.line("Skipped:") == (
        "Skipped: ModelHarbor cannot copy glm-5 for a test: on ssd, but the engine does not list it"
    )
    assert harbor.asked == [] and glm.copies == {SSD: "verified", NAS: "verified"}


def test_a_model_that_the_engine_got_meanwhile_is_left_alone(copy, harbor, omlx, glm):
    def answer():
        glm.copies[SSD] = "verified"
        omlx.models.append(Model(GLM))
        harbor.engines[0].models.append((GLM, glm.id))
        return "y"

    result = copy(answer=answer)

    assert result.line("Skipped:") == (
        "Skipped: ModelHarbor cannot copy glm-5 for a test: it is on ssd already"
    )
    assert harbor.asked == [] and glm.copies == {SSD: "verified", NAS: "verified"}


def test_a_model_that_left_modelharbor_meanwhile_is_skipped(copy, harbor, glm):
    def answer():
        harbor.artifacts.remove(glm)
        return "y"

    result = copy(answer=answer)

    assert result.line("Skipped:") == (
        "Skipped: ModelHarbor cannot copy glm-5 for a test: it has none of that name any more"
    )
    assert harbor.asked == []


def test_a_model_that_was_there_before_is_never_taken_off(copy, harbor):
    assert copy(models=(QWEN,)).code == 0
    assert harbor.asked == []
    assert harbor.artifacts[0].copies == {SSD: "verified", NAS: "verified"}


def test_a_newer_revision_gets_the_tier_back(copy, harbor, omlx, glm, moves):
    newer = []

    def update(number):
        if not newer:
            newer.append(harbor.update(glm))

    omlx.on_chat = update

    result = copy()

    assert moves() == [(8, SSD), (9, NAS)]
    assert newer[0].assigned == NAS
    assert result.line("note:") == (
        "note: glm-5 is still on ssd: ModelHarbor has replaced it by a newer revision meanwhile"
    )


def test_an_update_during_the_copy_ends_it(copy, harbor, glm, moves):
    def look(path):
        if glm.copies.get(SSD) == "transferring" and not glm.superseded:
            harbor.update(glm)

    harbor.on_request = look

    result = copy()

    assert result.line("Skipped:") == (
        "Skipped: ModelHarbor replaced glm-5 by a newer revision while it was copied"
    )
    assert moves() == [(8, SSD), (9, NAS)]
    assert harbor.artifacts[-1].assigned == NAS


# A ModelHarbor that does not do it


@pytest.mark.parametrize(
    ("trouble", "reason"),
    [
        ({"blocks": {"copy": "not enough room"}}, "not enough room"),
        ({"no_agent": "no agent reaches ssd"}, "no agent reaches ssd"),
        ({"holds": "waiting: only 3.0 GB free on ssd"}, "only 3.0 GB free on ssd"),
        ({"holds": "waiting: older one in use", "others_first": 999}, "older one in use"),
        ({"stuck": True}, "the copy did not get any further"),
        ({"mode": "propose"}, "it wants your approval for the copy"),
    ],
)
def test_a_copy_that_does_not_get_on_is_given_up(
    copy, harbor, glm, impatient, trouble, reason
):
    for name, value in trouble.items():
        setattr(harbor, name, value)

    def look(path):
        # Whoever runs the copy may still be at work when it is no longer wanted.
        if glm.assigned == NAS and glm.copies.get(SSD):
            harbor.stuck = False

    harbor.on_request = look

    result = copy()

    assert result.code == 1
    assert result.line("Skipped:") == (
        f"Skipped: ModelHarbor had not copied glm-5 after 0 minutes without progress: {reason}"
    )
    assert is_as_before(glm)
    assert "note:" not in result.out
    assert all(move.state != "pending" for move in harbor.moves)
    # It does not wait for others to end when that would not help.
    assert harbor.others_first or "others_first" not in trouble


def test_a_slow_copy_is_waited_for_as_long_as_it_gets_on(copy, harbor, glm, monkeypatch):
    monkeypatch.setattr(copying, "WAIT_S", 0.3)
    harbor.steps = 60

    result = copy()

    assert result.code == 0, result.out
    assert "Copied 50% of glm-5" in result.out


@pytest.mark.parametrize("is_busy_itself", [False, True])
def test_a_copy_waits_while_others_are_copied(copy, harbor, glm, monkeypatch, is_busy_itself):
    monkeypatch.setattr(copying, "WAIT_S", 0.3)
    harbor.others_first = harbor.steps = 60
    harbor.is_busy_itself = is_busy_itself

    result = copy()

    assert result.code == 0, result.out
    assert harbor.others_first == 0


def test_a_copy_that_failed_is_not_waited_for(copy, harbor, glm):
    harbor.fails["copy"] = "the disk is full"

    result = copy()

    assert result.line("Skipped:") == (
        "Skipped: ModelHarbor could not copy glm-5: the disk is full. Have it retry that job there "
        "before you test the model again"
    )
    assert is_as_before(glm)


def test_an_old_download_that_failed_does_not_matter(copy, harbor, glm):
    harbor.jobs.append(Job(1, "download", glm, SSD, "failed", detail="the source was away"))

    assert copy().code == 0
    assert is_as_before(glm)


def test_an_approval_may_take_a_while(copy, harbor, glm, impatient):
    harbor.mode = "propose"

    def look(path):
        if path == "/api/moves/1":
            harbor.approve(harbor.moves[0])

    harbor.on_request = look

    result = copy()

    assert result.code == 0 and "3 valid" in result.out
    # It wants one for the way back too, and that request stays for the user.
    assert glm.assigned == SSD and [move.state for move in harbor.moves] == ["done", "pending"]
    assert result.line("note:") == (
        "note: glm-5 is still assigned to ssd. ModelHarbor wants your approval before it gives it "
        "back to nas"
    )


def test_a_request_that_the_user_declines_is_not_waited_for(copy, harbor, glm):
    harbor.mode = "propose"

    def look(path):
        if path == "/api/moves/1":
            harbor.moves[0].state = "cancelled"
            harbor.moves[0].detail = "cancelled by the user"

    harbor.on_request = look

    assert copy().line("Skipped:") == (
        "Skipped: ModelHarbor did not accept the copy of glm-5: cancelled by the user"
    )
    assert is_as_before(glm) and len(harbor.moves) == 1


def test_a_tier_that_the_user_chose_instead_of_approving_stays(copy, harbor, glm, moves, impatient):
    """On ModelHarbor's Library page. The request goes on waiting then."""
    harbor.mode = "propose"

    def look(path):
        if path == "/api/moves/1":
            glm.assigned = SSD

    harbor.on_request = look

    result = copy()

    assert "Skipped: ModelHarbor had not copied glm-5 after" in result.out
    assert moves() == [(8, SSD)] and glm.assigned == SSD
    assert harbor.moves[0].state == "cancelled"


def test_a_request_whose_answer_got_lost_does_not_go_on_waiting(copy, harbor, glm):
    harbor.mode = "propose"
    answer = harbor._change

    def lose_the_first(*asked):
        harbor._change = answer
        answer(*asked)
        return 504, {"detail": "the proxy did not wait for it"}

    harbor._change = lose_the_first

    result = copy()

    assert "Skipped: " in result.out and "note:" not in result.out
    assert [move.state for move in harbor.moves] == ["cancelled"]
    assert is_as_before(glm)


def test_a_request_that_the_user_approves_at_the_last_moment_is_undone(
    copy, harbor, glm, impatient
):
    harbor.mode = "propose"

    def look(path):
        if path == "/api/moves/1/cancel":
            harbor.mode = "auto"
            harbor.approve(harbor.moves[0])

    harbor.on_request = look

    result = copy()

    assert "Skipped: ModelHarbor had not copied glm-5 after" in result.out
    assert is_as_before(glm) and "note:" not in result.out


def test_the_user_may_decline_to_give_it_back(copy, harbor, glm):
    harbor.mode = "propose"

    def look(path):
        if path == "/api/moves/1":
            harbor.approve(harbor.moves[0])
        if path == "/api/moves/2":
            harbor.moves[1].state = "cancelled"
            harbor.moves[1].detail = "cancelled by the user"

    harbor.on_request = look

    result = copy()

    assert result.line("note:") == (
        "note: glm-5 is still assigned to ssd. Assign it to nas in ModelHarbor again: the request "
        "was declined (cancelled by the user)"
    )
    assert len(harbor.moves) == 2


def test_a_modelharbor_that_takes_no_requests_gives_its_reason(copy, harbor, glm, stored):
    harbor.mode = "off"

    result = copy()

    assert "move requests from api are turned off in Settings" in result.line("Skipped:")
    assert is_as_before(glm) and len(harbor.asked) == 1
    assert "note:" not in result.out and "to take glm-5 off" not in result.out
    [(put_back, taken_off)] = stored("SELECT put_back, taken_off FROM copy")
    assert put_back and taken_off


@pytest.mark.parametrize(
    ("trouble", "why"),
    [
        ({"blocks": {"remove": "the front door has it"}}, "the front door has it"),
        ({"fails": {"remove": "a file is locked"}}, "a file is locked"),
    ],
)
def test_the_end_of_the_run_says_what_stayed_on_the_ssd(copy, harbor, glm, impatient, trouble, why):
    for name, value in trouble.items():
        setattr(harbor, name, value)

    result = copy()

    assert result.code == 0
    assert glm.assigned == NAS and SSD in glm.copies
    assert result.line("note:").startswith("note: glm-5 is still on ssd")
    assert why in result.line("note:")


def test_a_lost_answer_does_not_leave_it_assigned(copy, harbor, glm):
    answer = harbor._change

    def lose_the_first(*asked):
        done = answer(*asked)
        harbor._change = answer
        return (502, {"detail": "the proxy lost it"}) if done[0] == 201 else done

    harbor._change = lose_the_first

    result = copy()

    assert "Skipped: " in result.out
    assert is_as_before(glm)


def test_a_request_that_never_arrived_leaves_nothing_to_undo(copy, harbor, glm, moves):
    answer = harbor._change

    def lose_the_first(*_):
        harbor._change = answer
        return 502, {"detail": "the proxy could not reach it"}

    harbor._change = lose_the_first

    result = copy()

    assert "Skipped: " in result.out and "note:" not in result.out
    assert moves() == [] and is_as_before(glm)


def test_a_request_that_is_carried_out_after_its_answer_got_lost_is_undone(
    copy, harbor, glm, monkeypatch
):
    """Such as one that was still on its way at Ctrl+C."""
    monkeypatch.setattr(copying, "SETTLE_S", 1)
    answer, late, looks = harbor._change, [], []

    def postpone_the_first(*asked):
        harbor._change = answer
        late.append(asked)
        return 504, {"detail": "the proxy did not wait for it"}

    def look(path):
        looks.extend(late)
        if late and len(looks) == 6:
            answer(*late.pop())

    harbor._change, harbor.on_request = postpone_the_first, look

    result = copy()

    assert "Skipped: " in result.out and "note:" not in result.out
    assert harbor.log[:1] == ["assign glm-5 to ssd"] and "assign glm-5 to nas" in harbor.log
    assert is_as_before(glm)


def test_a_modelharbor_that_is_away_for_a_moment_is_waited_for(copy, harbor, omlx, glm):
    asked = []

    def leave(number):
        if number == 4:
            harbor.answers = (503, b"", {})

    def come_back(path):
        asked.append(path)
        if harbor.answers and asked.count("/api/jobs?limit=200") > 20:
            harbor.answers = None

    omlx.on_chat, harbor.on_request = leave, come_back

    assert copy().code == 0
    assert is_as_before(glm)


@pytest.mark.parametrize("status", [429, 404, 502])
def test_a_request_that_fails_does_not_end_the_giving_back(copy, harbor, omlx, glm, status):
    asked = []

    def look(path):
        if omlx.chats[3:] and not asked.count(path):
            harbor.answers = (status, b"", {})
        elif harbor.answers:
            harbor.answers = None
        if omlx.chats[3:]:
            asked.append(path)

    harbor.on_request = look

    assert copy().code == 0
    assert is_as_before(glm) and asked


def test_a_modelharbor_that_only_says_that_it_did_it_is_not_flooded(
    copy, harbor, glm, impatient, monkeypatch
):
    monkeypatch.setattr(copying, "ASK_S", 0.05)
    approve = harbor.approve

    def pretend(move):
        if move.tier == SSD:
            approve(move)
        else:
            move.state = "done"

    harbor.approve = pretend

    result = copy()

    assert result.line("note:") == (
        "note: glm-5 is still assigned to ssd. Assign it to nas in ModelHarbor again: ModelHarbor "
        "accepted the request, but the model did not get its tier back"
    )
    assert len(harbor.asked) <= 9


def test_a_modelharbor_that_stays_away_is_reported(copy, harbor, omlx, glm, impatient, stored):
    def leave(number):
        if number == 4:
            harbor.answers = (503, b"", {})

    omlx.on_chat = leave

    result = copy()

    assert glm.assigned == SSD
    note = result.line("note:")
    assert note.startswith(
        "note: glm-5 is still assigned to ssd. Assign it to nas in ModelHarbor again: "
    )
    assert "status 503" in note
    assert stored("SELECT put_back, taken_off FROM copy") == [(None, None)]


@pytest.mark.parametrize("broken", ["end_test", "set_put_back"])
def test_a_results_file_that_fails_keeps_nothing_from_being_undone(
    copy, omlx, glm, monkeypatch, broken
):
    def fail(*_, **__):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(results.Results, broken, fail)

    result = copy()

    assert result.err == "error: the results file failed (database or disk is full)\n"
    assert glm.assigned == NAS and not any(model.loaded for model in omlx.models)
    if broken == "set_put_back":
        assert result.line("note:") == (
            "note: glm-5 is still on ssd. ModelHarbor takes it off by itself as soon as it can"
        )


# The admin token


def test_the_admin_token_goes_only_with_what_changes_something(
    copy, harbor, monkeypatch, tmp_path
):
    harbor.token = TOKEN
    monkeypatch.setenv(TOKEN_ENV, TOKEN)

    result = copy(key_env=TOKEN_ENV)

    assert result.code == 0, result.out
    sent = [headers.get("authorization") for headers in harbor.headers]
    changes = [method != "GET" for method, _ in harbor.received]
    assert sent == [f"Bearer {TOKEN}" if change else None for change in changes]
    assert TOKEN not in result.out + result.err
    assert TOKEN.encode() not in (tmp_path / "data" / "modelknots.db").read_bytes()


@pytest.mark.parametrize(
    ("known", "says"),
    [
        (None, "wants its admin token. Put it in an environment variable, and name that as key_env "
               "under modelharbor in the config file"),
        ("another-token", f"refused the admin token in {TOKEN_ENV}"),
    ],
)
def test_a_missing_or_wrong_token_is_named(copy, harbor, glm, monkeypatch, known, says):
    harbor.token = TOKEN
    if known:
        monkeypatch.setenv(TOKEN_ENV, known)

    result = copy(key_env=TOKEN_ENV if known else None)

    assert result.line("Skipped:").endswith(says)
    assert is_as_before(glm)
    assert not known or known not in result.out


def test_a_variable_without_the_token_is_found_out_before_the_question(copy, harbor, monkeypatch):
    monkeypatch.delenv(TOKEN_ENV, raising=False)

    result = copy(key_env=TOKEN_ENV)

    assert result.code == 1
    assert result.err == (
        f"error: {TOKEN_ENV}, the variable with the key of ModelHarbor, is not set\n"
    )
    assert copy(key_env=TOKEN_ENV, models=(QWEN,)).code == 0  # Nothing is copied for this one.


# What cannot be copied


@pytest.mark.parametrize(
    ("known", "reason"),
    [
        ({"assigned": None}, f"it has no assigned tier, {YET}"),
        ({"assigned": SSD}, "it is assigned to ssd already, so ModelHarbor copies it by itself"),
        ({"needs": ["draft"]}, f"draft comes along with it, {YET}"),
        ({"bytes": 434 * GB}, "it has 434.0 GB, and ssd has room for 433.0 GB"),
        ({"copies": {NAS: "partial"}}, "no verified copy"),
        ({"used_by": ("workload", "chat")}, "it is in use there (workload chat), so its copy would "
                                            "stay on ssd"),
        ({"role": "embedding"}, "embedding model"),
        ({"support": {}}, "not known to work with omlx"),
    ],
)
def test_what_cannot_be_copied_is_refused_before_the_question(copy, harbor, glm, known, reason):
    harbor.artifacts.append(
        Artifact(9, "draft", "someone/draft", "1" * 40, role="draft", copies={NAS: "verified"})
    )
    for name, value in known.items():
        setattr(glm, name, value)

    result = copy()

    assert result.code == 1
    assert result.err == f"error: ModelHarbor cannot copy glm-5 for a test: {reason}\n"
    assert harbor.asked == []


def test_a_model_that_another_engine_has_loaded_can_be_copied(copy, glm):
    glm.used_by = ("loaded", "lm-studio")

    assert copy().code == 0


def test_a_name_that_nobody_knows(copy, harbor):
    assert copy(models=("glm-6",)).err == (
        "error: studio has no model glm-6, and ModelHarbor has none of that name. "
        "`modelknots models studio` lists both\n"
    )


def test_a_model_to_be_copied_is_named_alone(copy, harbor):
    result = copy(models=("glm-5", QWEN))

    assert result.err == (
        "error: name glm-5 alone, because it has to be copied to the SSD first, and a run cannot "
        "do that beside other models yet\n"
    )
    assert copy(models=("glm-5", "glm-5")).code == 0


def test_without_an_answer_from_modelharbor_it_says_so(copy, harbor):
    harbor.answers = (503, b"", {})

    result = copy()

    assert result.err.startswith(
        "error: studio has no model glm-5, and ModelHarbor cannot tell whether it could copy it: "
    )


def test_without_modelharbor_the_message_is_as_before(start):
    assert start(models=("glm-5",)).err == (
        "error: studio has no model glm-5. `modelknots models studio` lists them\n"
    )


def test_older_results_stay_readable(copy, run, tmp_path):
    assert copy(models=(QWEN,)).code == 0
    to_layout(8, tmp_path / "data" / "modelknots.db")

    assert run("show").line("Samples") == "Samples 3 valid"
    assert copy().code == 0
