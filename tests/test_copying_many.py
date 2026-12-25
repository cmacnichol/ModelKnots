"""A run over several models that ModelHarbor has to copy to the SSD. One at a time: copied, tested
and taken off again before the next."""


import pytest
from conftest import Result
from fake_modelharbor import NAS, SSD, Artifact, Job, Move

from modelknots import copying, measure

QWEN, PHI = "Qwen3-30B-4bit", "Phi-5"
GLM, KIMI = "GLM-5-4bit", "Kimi-K3-4bit"
GB = 1_000_000_000
ARCHIVE = "archive"
GLM_MOVES = [(8, SSD), (8, NAS)]
KIMI_MOVES = [(9, SSD), (9, ARCHIVE)]


@pytest.fixture
def glm(glm):
    glm.presets = ("fast", "slow")
    return glm


@pytest.fixture
def kimi(harbor, glm):
    harbor.roles[ARCHIVE] = "archive"
    model = Artifact(
        9, "kimi-k3", f"someone/{KIMI}", "456789ab" * 5, copies={ARCHIVE: "verified"},
        assigned=ARCHIVE,
    )
    harbor.artifacts.append(model)
    return model


@pytest.fixture
def run_of(start_with, glm, kimi, harbor, omlx):
    """Runs a test of these. Nothing that ModelHarbor was asked for may go on while a model is
    loaded or answers, and never may both models be on the SSD."""
    wrong = []

    def look(path):
        moving = [f"{job.op} {job.artifact.alias}" for job in harbor.jobs if job.state == "running"]
        if moving and (path.endswith("/load") or "chat/completions" in path):
            wrong.append(f"{path} during {moving}")
        if SSD in glm.copies and SSD in kimi.copies and not run_of.may_both_be_there:
            wrong.append("both are on the SSD")

    def also_look(service):
        own = service.on_request

        def both(path):
            look(path)
            if own:
                own(path)

        service.on_request = both

    def run_of(*names, **how):
        also_look(omlx)
        also_look(harbor)
        result = start_with(models=names, **how)
        assert wrong == []
        return result

    run_of.may_both_be_there = False
    return run_of


def press_ctrl_c():
    raise KeyboardInterrupt


def loads(omlx) -> list[str]:
    """The models it loaded, in order."""
    return [line.split()[1] for line in omlx.log if line.startswith("load ")]


def skipped(result) -> list[str]:
    return [
        line.removeprefix("Skipped: ")
        for line in result.out.splitlines()
        if line.startswith("Skipped: ")
    ]


def notes(result) -> list[str]:
    return [line for line in result.out.splitlines() if line.startswith("note: ")]


@pytest.fixture
def are_as_before(glm, kimi):
    return lambda: (glm.copies, glm.assigned, kimi.copies, kimi.assigned) == (
        {NAS: "verified"}, NAS, {ARCHIVE: "verified"}, ARCHIVE
    )


ORIGINS = "SELECT model, preset, origin FROM test ORDER BY id"


# One after the other


def test_the_next_model_is_copied_when_the_one_before_is_gone(
    run_of, omlx, moves, stored, are_as_before
):
    result = run_of("glm-5", "kimi-k3")

    assert result.code == 0, result.err + result.out
    assert moves() == GLM_MOVES + KIMI_MOVES
    files = [line for line in omlx.log if line.split()[0] in ("copy", "remove", "load")]
    assert [line.split(" with ")[0] for line in files] == [
        "copy glm-5", f"load {GLM}", "remove glm-5",
        "copy kimi-k3", f"load {KIMI}", "remove kimi-k3",
    ]
    assert are_as_before() and notes(result) == []
    assert stored(ORIGINS) == [(GLM, "default", "copied"), (KIMI, "default", "copied")]
    rows = stored("SELECT test_id, alias, put_back, taken_off FROM copy ORDER BY id")
    assert [row[:2] for row in rows] == [(1, "glm-5"), (2, "kimi-k3")]
    assert all(put_back and taken_off for *_, put_back, taken_off in rows)


def test_models_on_the_ssd_are_tested_between_them_in_the_order_they_are_named(
    run_of, omlx, stored, are_as_before
):
    result = run_of("kimi-k3", "qwen3-30b", "glm-5", PHI)

    assert result.code == 0, result.err + result.out
    assert loads(omlx) == [KIMI, QWEN, GLM, PHI]
    assert [origin for *_, origin in stored(ORIGINS)][:3] == ["copied", "local", "copied"]
    assert are_as_before()


def test_the_space_of_one_model_is_enough(run_of, harbor, are_as_before):
    harbor.budget = 40 * GB  # 36 of them to be used, and 17 are.

    result = run_of("glm-5", "kimi-k3")

    assert result.code == 0, result.out
    assert are_as_before()


def test_the_same_test_named_twice_is_carried_out_once(run_of, omlx, moves):
    assert run_of("glm-5", "glm-5:default", "glm-5").code == 0
    assert loads(omlx) == [GLM] and moves() == GLM_MOVES


# The question


def test_the_question_names_each_model_that_is_copied(run_of, harbor, kimi):
    kimi.bytes = 120 * GB

    result = run_of("glm-5", QWEN, "kimi-k3", answer="n")

    assert [" ".join(line.split()) for line in result.under("Copies")] == [
        "2 models to ssd, one at a time. It has room for 433.0 GB",
        "glm-5 17.0 GB from nas assigned to nas",
        "kimi-k3 120.0 GB from archive assigned to archive",
        "For the time of its tests, each is assigned to ssd in ModelHarbor. Afterwards it gets its "
        "own tier back, and ModelHarbor takes it off ssd before the next one is copied",
    ]
    assert "Skips" not in result.out and "twice" not in result.out
    assert result.line("Artifacts") == "Artifacts all fully known to ModelHarbor"
    assert harbor.asked == []


def test_the_question_says_when_nobody_can_tell_whether_they_fit(run_of, harbor, kimi):
    kimi.bytes = None

    copies = run_of("glm-5", "kimi-k3", answer="n").under("Copies")

    assert " ".join(copies[2].split()) == (
        "kimi-k3 size unknown from archive assigned to archive nobody can tell whether it fits"
    )
    harbor.budget = None
    copies = run_of("glm-5", "kimi-k3", answer="n").under("Copies")
    assert copies[0] == "2 models to ssd, one at a time. Nobody can tell whether they fit"
    assert "nobody can tell" not in "".join(copies[1:])


@pytest.mark.parametrize("names", [("glm-5", QWEN), ("glm-5", QWEN, "glm-5:fast")])
def test_the_question_stays_as_it_was_for_one_model(run_of, names):
    assert run_of(*names, answer="n").under("Copies") == [
        "glm-5, 17.0 GB, from nas to ssd, which has room for 433.0 GB",
        "Its assigned tier in ModelHarbor is nas. For the time of the test it is ssd",
        "Afterwards it is nas again, and ModelHarbor takes the model off ssd",
    ]


@pytest.fixture
def automatic(glm, kimi):
    """Neither has an assigned tier. ModelHarbor moves them to the SSD once, and back again."""
    glm.assigned = kimi.assigned = None
    kimi.copies = {NAS: "verified"}


@pytest.fixture
def draft(harbor, glm):
    """What `glm-5` needs."""
    draft = Artifact(
        10, "glm-5-draft", "someone/GLM-5-draft-4bit", "1" * 40, role="draft", bytes=2 * GB,
        copies={NAS: "verified"},
    )
    harbor.artifacts.append(draft)
    glm.needs = ["glm-5-draft"]
    return draft


def test_the_question_for_models_without_an_assigned_tier(run_of, automatic, draft):
    result = run_of("glm-5", "kimi-k3", answer="n")

    assert [" ".join(line.split()) for line in result.under("Copies")] == [
        "2 models to ssd, one at a time. It has room for 433.0 GB",
        "glm-5 17.0 GB from nas no assigned tier, back to nas",
        "kimi-k3 17.0 GB from nas no assigned tier, back to nas",
        "glm-5-draft, 2.0 GB, comes along with glm-5 and may stay on ssd afterwards",
        "For its tests, each is moved to ssd once. Afterwards it is moved back, still without an "
        "assigned tier, before the next one is copied",
    ]


def test_the_question_when_only_some_have_an_assigned_tier(run_of, automatic, draft, glm):
    glm.assigned = NAS

    result = run_of("glm-5", "kimi-k3", answer="n")

    assert [" ".join(line.split()) for line in result.under("Copies")[1:]] == [
        "glm-5 17.0 GB from nas assigned to nas",
        "kimi-k3 17.0 GB from nas no assigned tier, back to nas",
        "glm-5-draft, 2.0 GB, comes along with glm-5 and is taken off ssd with it",
        "For the time of its tests, one with an assigned tier is assigned to ssd in ModelHarbor. "
        "Afterwards it gets its own tier back, and ModelHarbor takes it off ssd",
        "One without an assigned tier is moved to ssd once, for its tests. Afterwards it is moved "
        "back, still without an assigned tier",
        "Each is gone from ssd before the next one is copied",
    ]


# Models without an assigned tier


def test_each_is_moved_back_before_the_next_is_copied(
    run_of, automatic, moves, omlx, glm, kimi, stored
):
    result = run_of("glm-5", "glm-5:fast", "kimi-k3", "glm-5:slow")

    assert result.code == 0, result.out
    assert [chat["model"] for chat in omlx.chats[::4]] == [
        GLM, f"{GLM}:fast", KIMI, f"{GLM}:slow"
    ]
    # Its own move back does not count as what someone else has asked for.
    assert moves() == GLM_MOVES + [(9, SSD), (9, NAS)] + GLM_MOVES
    assert glm.copies == kimi.copies == {NAS: "verified"}
    assert glm.assigned is None and kimi.assigned is None and notes(result) == []
    assert stored("SELECT test_id FROM copy ORDER BY id") == [(1,), (3,), (4,)]


def test_a_draft_model_that_stays_is_copied_and_named_only_once(
    run_of, automatic, draft, stored, run
):
    result = run_of("glm-5", "kimi-k3", "glm-5:fast")

    assert result.code == 0, result.out
    assert notes(result) == [
        "note: glm-5-draft, 2.0 GB, stays on ssd. It came along with glm-5, and ModelHarbor places "
        "it by itself"
    ]
    assert stored("SELECT copy_id, alias, source_tier FROM copied ORDER BY id") == [
        (1, "glm-5", NAS), (1, "glm-5-draft", NAS), (2, "kimi-k3", NAS), (3, "glm-5", NAS)
    ]
    assert "2.0 GB, from nas (ready tier)" in run("show").out


def test_what_two_copies_have_left_is_named_once(run_of, automatic, draft, when_it_says, stored):
    when_it_says("Test 2", lambda: draft.copies.pop(SSD))

    result = run_of("glm-5", "kimi-k3", "glm-5:fast")

    assert stored("SELECT copy_id FROM copied WHERE alias = 'glm-5-draft'") == [(1,), (3,)]
    assert len(notes(result)) == 1


def test_one_that_modelharbor_took_off_since_is_not_waited_for(
    run_of, automatic, harbor, glm, omlx, when_it_says
):
    """It may take off whatever has no assigned tier, and nobody has it copied again."""
    when_it_says("Test 2", lambda: glm.copies.pop(SSD))

    result = run_of("glm-5", "glm-5:fast", "glm-5:slow", "kimi-k3")

    assert skipped(result) == ["ModelHarbor took glm-5 off ssd since it was copied"] * 2
    assert loads(omlx) == [GLM, KIMI] and notes(result) == []


def test_a_move_that_was_refused_is_asked_for_again(run_of, automatic, harbor, moves, glm):
    harbor.mode = "off"
    answer = harbor._ask

    def refuse_once(sent):
        refused = answer(sent)
        harbor.mode = "auto"
        return refused

    harbor._ask = refuse_once

    result = run_of("glm-5", "glm-5:fast")

    assert len(skipped(result)) == 1 and "turned off in Settings" in skipped(result)[0]
    assert moves() == [(8, SSD), *GLM_MOVES] and glm.copies == {NAS: "verified"}
    assert notes(result) == []


def test_a_move_back_that_the_user_approves_later_is_noticed(
    run_of, automatic, harbor, impatient, omlx, glm, moves, when_it_says, stored, monkeypatch
):
    passes = list(range(8))

    def look(path):
        harbor.mode = "propose" if glm.copies.get(SSD) else "auto"
        is_approved = harbor.moves and harbor.moves[-1].tier == NAS and harbor.moves[-1].is_open
        if is_approved and harbor.moves[-1].state == "approved" and path.startswith("/api/jobs"):
            # ModelHarbor makes no job for the removal at once.
            harbor.blocks = {"remove": "in use: loaded in omlx"} if passes else {}
            passes[:] = passes[1:]

    harbor.on_request = look

    def approve():
        monkeypatch.setattr(copying, "WAIT_S", 5)
        harbor.approve(harbor.moves[-1])

    when_it_says("Test 2", approve)

    result = run_of("glm-5", QWEN)

    assert result.code == 0, result.out
    assert moves() == GLM_MOVES and glm.copies == {NAS: "verified"}
    log = [line.split(" with ")[0] for line in omlx.log]
    assert log.index("remove glm-5") < log.index(f"load {QWEN}")
    assert notes(result) == []
    assert stored("SELECT count(*) FROM copy WHERE put_back IS NULL OR taken_off IS NULL") == [(0,)]


@pytest.mark.parametrize("does", ["take it off", "assign it"])
def test_what_the_user_does_after_declining_the_move_back_is_noticed(
    run_of, automatic, harbor, impatient, glm, when_it_says, stored, does
):
    def look(path):
        harbor.mode = "propose" if glm.copies.get(SSD) else "auto"

    harbor.on_request = look

    def decide():
        harbor.end(harbor.moves[-1], "declined", "declined")
        if does == "assign it":
            glm.assigned = SSD
        else:
            glm.copies.pop(SSD)

    when_it_says("Test 2", decide)

    result = run_of("glm-5", QWEN)

    stays = ["note: glm-5 stays on ssd, because someone assigned it there"]
    assert notes(result) == (stays if does == "assign it" else [])
    assert stored("SELECT count(*) FROM copy WHERE put_back IS NULL") == [(0,)]


def test_a_move_that_the_user_calls_off_later_is_noticed(
    run_of, automatic, harbor, impatient, when_it_says, stored
):
    """ModelKnots could not, and ModelHarbor had not begun it."""
    harbor.blocks["copy glm-5"] = "a transfer window is closed"
    when_it_says("back to nas", lambda: setattr(harbor, "token", "another"))
    when_it_says("Test 2", lambda: harbor.end(harbor.moves[0], "cancelled by the user", ""))

    result = run_of("glm-5", QWEN)

    assert len(skipped(result)) == 1 and notes(result) == []
    assert stored("SELECT count(*) FROM copy WHERE taken_off IS NULL") == [(0,)]


@pytest.mark.parametrize("assigned", [NAS, None])
def test_a_request_that_is_declined_only_after_its_test_has_left_nothing(
    run_of, harbor, impatient, glm, when_it_says, assigned
):
    """Then it is someone else who wants the model there."""
    glm.assigned = assigned
    harbor.mode = "propose"
    when_it_says("back to nas", lambda: setattr(harbor, "token", "another"))

    def decide():
        harbor.end(harbor.moves[0], "declined", "declined")
        glm.copies[SSD] = "verified"
        glm.assigned = assigned and SSD
        harbor.moves.append(Move(2, glm, SSD, "mine", "done", assign=bool(assigned)))

    when_it_says("Test 2", decide)

    assert notes(run_of("glm-5", QWEN)) == [] and glm.copies[SSD] == "verified"


@pytest.mark.parametrize("assigned", [NAS, None])
def test_a_request_that_is_approved_only_after_its_test_is_waited_for_and_named(
    run_of, harbor, impatient, omlx, glm, when_it_says, assigned
):
    """It could not be withdrawn, and then the user approved it."""
    glm.assigned = assigned
    harbor.mode = "propose"
    when_it_says("back to nas", lambda: setattr(harbor, "token", "another"))
    when_it_says("Test 2", lambda: harbor.approve(harbor.moves[0]))

    result = run_of("glm-5", QWEN)

    assert "3 valid" in result.out and glm.copies[SSD] == "verified"
    log = [line.split(" with ")[0] for line in omlx.log]
    assert log.index("copy glm-5") < log.index(f"load {QWEN}")
    still = (
        "is still assigned to ssd. Assign it to nas in ModelHarbor again" if assigned
        else "may still be on ssd. Move it to nas in ModelHarbor if it is"
    )
    assert notes(result) == [
        f"note: glm-5 {still}: its request was approved only after the test"
    ]


# Models that cannot be copied


def test_a_model_that_does_not_fit_is_skipped(
    run_of, run, harbor, kimi, moves, omlx, are_as_before
):
    kimi.bytes = 434 * GB
    # Were it asked for, ModelHarbor would take this one off the SSD for it.
    bystander = Artifact(10, "old", "someone/old", "1" * 40)
    harbor.artifacts.append(bystander)
    harbor.pressure = "auto"
    reason = (
        "ModelHarbor cannot copy kimi-k3 for a test: it has 434.0 GB, and ssd has room for 416.0 GB"
    )

    result = run_of("kimi-k3", "glm-5", QWEN)

    assert result.code == 1
    assert "  1  kimi-k3, default preset, skipped\n  2  glm-5, default preset\n" in result.out
    assert result.under("Skips") == [reason]
    # What is not tested needs no artifact.
    assert result.line("Artifacts") == "Artifacts all fully known to ModelHarbor"
    assert skipped(result) == [reason]
    assert loads(omlx) == [GLM, QWEN] and moves() == GLM_MOVES
    assert bystander.copies == {SSD: "verified", NAS: "verified"}
    assert are_as_before()
    assert reason in run("show").out


def test_no_admin_token_is_needed_for_such_models(run_of, kimi, omlx, monkeypatch):
    monkeypatch.delenv("MODELHARBOR_TEST_TOKEN", raising=False)
    kimi.bytes = 434 * GB

    result = run_of("kimi-k3", QWEN, key_env="MODELHARBOR_TEST_TOKEN")

    assert result.err == "" and loads(omlx) == [QWEN]


def test_with_only_such_models_there_is_nothing_to_test(run_of, harbor, glm, kimi):
    glm.bytes, kimi.assigned = 434 * GB, None

    result = run_of("kimi-k3", "glm-5", "glm-5:fast")

    assert result.code == 1
    assert result.err == (
        "error: ModelHarbor cannot copy kimi-k3 for a test: it has no assigned tier, and no ready "
        "tier has a verified copy, so it could not be taken off ssd again\n"
        "       ModelHarbor cannot copy glm-5 for a test: it has 434.0 GB, and ssd has room for "
        "433.0 GB\n"
    )
    assert harbor.asked == [] and "Start?" not in result.out


@pytest.mark.parametrize("names", [("glm-5", "glm-6"), ("glm-6:fast", "glm-5"), (QWEN, "glm-6")])
def test_a_name_that_nobody_knows_is_an_error_before_the_question(run_of, harbor, names):
    [wrong] = [name for name in names if name.startswith("glm-6")]

    result = run_of(*names)

    assert result.code == 1 and "Provider" not in result.out
    assert result.err == (
        f"error: studio has no model {wrong}, and ModelHarbor has none of that name. "
        "`modelknots models studio` lists both\n"
    )
    assert harbor.asked == []


def test_a_model_that_is_blocked_does_not_keep_the_next_from_its_test(
    run_of, harbor, impatient, omlx, moves, are_as_before
):
    harbor.blocks["copy glm-5"] = "the older revision is in use"

    result = run_of("glm-5", "kimi-k3")

    assert skipped(result) == [
        "ModelHarbor had not copied glm-5 after 0 minutes without progress: the older revision is "
        "in use"
    ]
    assert loads(omlx) == [KIMI] and moves() == GLM_MOVES + KIMI_MOVES
    assert are_as_before()


def test_a_model_that_the_engine_does_not_list_does_not_either(
    run_of, harbor, omlx, moves, monkeypatch, are_as_before
):
    monkeypatch.setattr(measure, "REFRESH_S", 0.3)
    harbor.lists_new = False

    def list_again(path):
        harbor.lists_new = harbor.lists_new or (8, NAS) in moves()

    harbor.on_request = list_again

    result = run_of("glm-5", "glm-5:fast", "kimi-k3")

    reason = "the engine did not list glm-5 0 minutes after it was copied"
    assert skipped(result) == [reason, reason]
    assert result.out.count("Waiting for ModelHarbor to copy glm-5") == 1
    # Nobody waits for the engine a second time.
    assert result.out.index("Giving glm-5 back") < result.out.index("Test 2 of 3")
    assert loads(omlx) == [KIMI] and moves() == GLM_MOVES + KIMI_MOVES
    assert are_as_before()


# Presets


def test_a_preset_can_be_named_too(run_of, omlx, stored, are_as_before):
    result = run_of("glm-5:fast")

    assert result.code == 0, result.err + result.out
    assert "  1  glm-5, fast preset\n" in result.out
    assert {chat["model"] for chat in omlx.chats} == {f"{GLM}:fast"}
    assert stored(ORIGINS) == [(GLM, "fast", "copied")] and are_as_before()


def test_the_preset_of_a_model_on_the_ssd_can_be_named_with_its_alias(run_of, harbor, omlx):
    omlx.models[0].profiles = {"fast": True}

    assert run_of("qwen3-30b:fast").code == 0
    assert {chat["model"] for chat in omlx.chats} == {f"{QWEN}:fast"} and harbor.asked == []


def test_a_preset_that_does_not_exist_is_found_out_after_the_copy(
    run_of, omlx, moves, are_as_before
):
    result = run_of("glm-5:turbo", "kimi-k3")

    assert skipped(result) == [f"{GLM} has no preset turbo. It has: default, fast, slow"]
    assert moves() == GLM_MOVES + KIMI_MOVES and loads(omlx) == [KIMI]
    assert are_as_before()


def test_an_alias_and_a_preset_may_hold_colons(run_of, harbor, glm, kimi, omlx):
    glm.alias, glm.presets, kimi.alias = "glm:5", ("fast:er",), "glm"

    result = run_of("glm:5:fast:er", answer="y")

    assert result.code == 0, result.err + result.out
    assert "  1  glm:5, fast:er preset\n" in result.out
    assert {chat["model"] for chat in omlx.chats} == {f"{GLM}:fast:er"}


def test_the_presets_of_one_model_share_a_copy(run_of, omlx, moves, stored, are_as_before):
    result = run_of("glm-5", "glm-5:turbo", "glm-5:fast", "kimi-k3")

    assert skipped(result) == [f"{GLM} has no preset turbo. It has: default, fast, slow"]
    assert moves() == GLM_MOVES + KIMI_MOVES
    assert stored(ORIGINS) == [
        (GLM, "default", "copied"), (GLM, "turbo", None), (GLM, "fast", "copied"),
        (KIMI, "default", "copied"),
    ]
    assert stored("SELECT test_id, alias FROM copy ORDER BY id") == [(1, "glm-5"), (4, "kimi-k3")]
    assert are_as_before()


def test_a_copy_stays_while_a_model_on_the_ssd_is_tested_in_between(
    run_of, omlx, moves, are_as_before
):
    result = run_of("glm-5", QWEN, "glm-5:fast")

    assert result.code == 0, result.out
    assert [chat["model"] for chat in omlx.chats[::4]] == [GLM, QWEN, f"{GLM}:fast"]
    assert moves() == GLM_MOVES
    assert are_as_before()


def test_a_copy_makes_way_for_another_one_in_between(run_of, omlx, moves, stored, are_as_before):
    result = run_of("glm-5", "kimi-k3", "glm-5:fast")

    assert result.code == 0, result.out
    assert result.under("Copies")[-1] == (
        "glm-5 is copied twice, because the copy of another model comes in between. Name its tests "
        "one after the other to have it copied once"
    )
    assert [chat["model"] for chat in omlx.chats[::4]] == [GLM, KIMI, f"{GLM}:fast"]
    assert moves() == GLM_MOVES + KIMI_MOVES + GLM_MOVES
    assert stored("SELECT test_id, alias FROM copy ORDER BY id") == [
        (1, "glm-5"), (2, "kimi-k3"), (3, "glm-5")
    ]
    assert are_as_before()


def test_what_a_shared_copy_took_is_stored_once(run_of, run, stored, when_it_says):
    took, times = [], "SELECT copy_s, waited_s FROM copy ORDER BY id"
    when_it_says("Test 2 of 3", lambda: took.extend(stored(times)))

    assert run_of("glm-5:fast", "glm-5", "kimi-k3").code == 0

    assert stored("SELECT copy_id, alias FROM copied ORDER BY id") == [(1, "glm-5"), (2, "kimi-k3")]
    assert None not in took[0] and stored(times)[0] == took[0]
    _, fast, default, kimi = run("show").out.split("\nModel ")
    assert "Copied    glm-5, 17.0 GB, from nas (ready tier)" in fast and "\n  Copy  " in fast
    assert f"Copied    for an earlier test of this run, {GLM}, fast preset, so" in default
    assert "\n  Copy  " not in default and "\nWaiting" not in default
    assert "Copied    kimi-k3, " in kimi and "\n  Copy  " in kimi


def test_a_model_that_was_on_the_ssd_points_to_no_copy(run_of, run):
    assert run_of("glm-5", QWEN).code == 0

    _, _, qwen = run("show").out.split("\nModel ")
    assert "Copied" not in qwen


def test_what_it_took_is_known_when_the_first_test_ended_before_the_model_was_listed(
    run_of, run, omlx, stored, when_it_says, monkeypatch
):
    monkeypatch.setattr(measure, "BUSY_S", 0.2)
    [phi] = [model for model in omlx.models if model.id == PHI]

    def busy():
        phi.loaded, phi.running = True, 1

    when_it_says("Copied glm-5", busy)
    when_it_says("Test 2", lambda: setattr(phi, "running", 0))

    result = run_of("glm-5:fast", "glm-5:slow")

    assert len(skipped(result)) == 1 and stored("SELECT copy_id, alias FROM copied") == [
        (1, "glm-5")
    ]
    _, _, slow = run("show").out.split("\nModel ")
    assert "Copied    for an earlier test of this run, glm-5, fast preset, so" in slow


def test_a_preset_points_to_the_copy_that_it_used(run_of, run):
    assert run_of("glm-5", "kimi-k3", "glm-5:fast", "glm-5:slow").code == 0

    slow = run("show").out.split("\nModel ")[-1]
    assert f"Copied    for an earlier test of this run, {GLM}, fast preset, so" in slow


def test_a_skipped_test_shows_the_copy_that_was_made_for_it(run_of, run, stored):
    assert run_of("glm-5:turbo", "glm-5").code == 1

    [(copy_s, waited_s)] = stored("SELECT copy_s, waited_s FROM copy")
    _, skipped_one, next_one = run("show").out.split("\nModel ")
    shown = Result(0, skipped_one, "")
    assert shown.under("Copied") == ["glm-5, 17.0 GB, from nas (ready tier)"]
    speed = f"17.0 GB at {17 / copy_s:,.2f} GB/s"
    assert shown.line("Copy ") == f"Copy {copy_s:.2f} s reported by ModelHarbor, {speed}"
    assert shown.line("Waiting") == f"Waiting {waited_s:.2f} s for the copy"
    assert f"for an earlier test of this run, {GLM}, turbo preset, so" in next_one


def test_a_model_that_is_not_copied_makes_no_copy_go_away(run_of, kimi, moves):
    kimi.bytes = 434 * GB

    result = run_of("glm-5", "kimi-k3", "glm-5:fast")

    assert moves() == GLM_MOVES and len(skipped(result)) == 1
    assert "twice" not in result.out


def test_a_copy_that_failed_is_not_made_again_for_another_preset(
    run_of, harbor, omlx, moves, are_as_before
):
    harbor.fails["copy glm-5"] = "the disk is full"
    tiers = []

    def look(path):
        if path.endswith("/load"):
            tiers.append([each.assigned for each in harbor.artifacts])

    omlx.on_request = look

    result = run_of("glm-5", QWEN, "glm-5:fast")

    assert skipped(result) == [
        "ModelHarbor could not copy glm-5: the disk is full. Have it retry that job there before "
        "you test the model again"
    ] * 2
    assert moves() == GLM_MOVES
    # Or ModelHarbor could begin with it again during this test.
    assert tiers == [[SSD, NAS, ARCHIVE]]
    assert are_as_before()


def test_a_copy_that_was_refused_is_asked_for_again(run_of, harbor, moves, stored, are_as_before):
    harbor.mode = "off"
    say_yes = harbor._ask

    def refuse_once(sent):
        answer = say_yes(sent)
        harbor.mode = "auto"
        return answer

    harbor._ask = refuse_once

    result = run_of("glm-5", "glm-5:fast")

    assert len(skipped(result)) == 1 and "turned off in Settings" in skipped(result)[0]
    assert moves() == [(8, SSD), *GLM_MOVES]
    assert stored("SELECT test_id FROM copy WHERE taken_off IS NOT NULL ORDER BY id") == [
        (1,), (2,)
    ]
    assert are_as_before() and notes(result) == []


@pytest.mark.parametrize("change", ["assigned", "updated"])
def test_a_copy_that_the_user_changed_since_is_not_tested_again(
    run_of, harbor, omlx, glm, change, moves
):
    glm.copies[ARCHIVE] = "verified"

    def change_it(number):
        if number == 5:  # During the test in between.
            if change == "assigned":
                glm.assigned = ARCHIVE
            else:
                harbor.update(glm)

    omlx.on_chat = change_it

    result = run_of("glm-5", QWEN, "glm-5:fast")

    assert skipped(result) == [
        "someone assigned glm-5 to archive since it was copied" if change == "assigned"
        else "ModelHarbor replaced glm-5 by a newer revision since it was copied"
    ]
    assert loads(omlx) == [GLM, QWEN]
    if change == "assigned":
        assert moves() == [(8, SSD)] and glm.assigned == ARCHIVE and SSD not in glm.copies
        assert notes(result) == []
    else:
        assert moves() == [(8, SSD), (10, NAS)] and harbor.artifacts[-1].assigned == NAS


def test_a_modelharbor_that_is_away_at_the_next_preset(run_of, harbor, impatient, when_it_says):
    when_it_says("Test 2", lambda: setattr(harbor, "answers", (503, b"", {})))

    result = run_of("glm-5", "glm-5:fast")

    [reason] = skipped(result)
    assert reason.startswith("ModelHarbor did not confirm the copy of glm-5 after 0 minutes")
    assert "status 503" in reason
    assert notes(result)[0].startswith("note: glm-5 is still assigned to ssd. Assign it to nas")


# A model that cannot be taken off again


def test_the_run_goes_on_and_says_at_its_end_what_stayed(
    run_of, harbor, glm, impatient, omlx, stored
):
    run_of.may_both_be_there = True
    harbor.blocks["remove glm-5"] = "the front door has it"

    result = run_of("glm-5", "kimi-k3", QWEN)

    assert result.code == 0, result.out
    assert loads(omlx) == [GLM, KIMI, QWEN]
    assert glm.assigned == NAS and SSD in glm.copies
    assert notes(result) == [
        "note: glm-5 is still on ssd: the front door has it. ModelHarbor takes it off by itself as "
        "soon as it can"
    ]
    assert result.out.index("Summary") < result.out.index("note: ")
    assert stored("SELECT alias FROM copy WHERE taken_off IS NULL") == [("glm-5",)]


def test_what_stayed_there_leaves_less_room_for_the_next(run_of, harbor, impatient, omlx, moves):
    harbor.budget = 40 * GB
    harbor.blocks["remove glm-5"] = "the front door has it"

    result = run_of("glm-5", "kimi-k3", QWEN)

    assert skipped(result) == [
        "ModelHarbor cannot copy kimi-k3 for a test: it has 17.0 GB, and ssd has room for 2.0 GB"
    ]
    assert moves() == GLM_MOVES and loads(omlx) == [GLM, QWEN]
    assert len(notes(result)) == 1


def test_a_removal_that_does_not_begin_holds_up_the_next_copy(
    run_of, harbor, impatient, omlx, moves
):
    """ModelHarbor hands out no copy to a tier while a removal there is queued."""
    def look(path):
        harbor.no_agent = "no agent reaches ssd" if (8, NAS) in moves() else None

    harbor.on_request = look

    result = run_of("glm-5", "kimi-k3")

    assert loads(omlx) == [GLM] and moves() == GLM_MOVES + KIMI_MOVES
    assert len(skipped(result)) == 1 and "had not copied kimi-k3" in skipped(result)[0]
    assert len(notes(result)) == 1


def test_a_request_that_could_not_be_withdrawn_is_remembered(
    run_of, harbor, impatient, glm, stored, when_it_says
):
    """The user can still approve it, and then the model is assigned to the SSD."""
    harbor.mode = "propose"
    when_it_says("Giving glm-5 back", lambda: setattr(harbor, "token", "another"))

    result = run_of("glm-5", QWEN)

    assert glm.assigned == NAS and [move.state for move in harbor.moves] == ["pending"]
    assert stored("SELECT put_back, taken_off FROM copy") == [(None, None)]
    [note] = notes(result)
    assert note.startswith("note: ModelHarbor still has the request to assign glm-5 to ssd. With")


@pytest.fixture
def late(harbor, impatient, glm):
    """ModelHarbor gets to the removal of the first model only when this is called."""
    harbor.blocks["remove glm-5"] = "the front door has it"

    def late():
        harbor.blocks.clear()
        job = Job(len(harbor.jobs) + 1, "remove", glm, SSD, "running")
        harbor.jobs.append(job)
        harbor.log.append("begin to remove glm-5")

    return late


def test_a_removal_that_begins_later_is_waited_for_before_a_load(
    run_of, when_it_says, omlx, late, glm, stored
):
    when_it_says("Test 2", late)

    result = run_of("glm-5", QWEN)

    assert result.code == 0, result.out
    log = [line.split(" with ")[0] for line in omlx.log]
    assert log.index("remove glm-5") < log.index(f"load {QWEN}")
    assert SSD not in glm.copies
    # It was given up, but there is nothing left to say by now.
    assert notes(result) == []
    assert stored("SELECT count(*) FROM copy WHERE taken_off IS NULL") == [(0,)]


def test_a_removal_after_the_last_test_is_noticed_too(
    run_of, harbor, impatient, glm, when_it_says, stored
):
    harbor.blocks["remove glm-5"] = "the front door has it"
    when_it_says("Making sure that nothing stays loaded", lambda: glm.copies.pop(SSD))

    result = run_of("glm-5", QWEN)

    assert notes(result) == []
    assert stored("SELECT count(*) FROM copy WHERE taken_off IS NULL") == [(0,)]


def test_a_sample_during_a_removal_is_invalid_and_repeated(run_of, run, omlx, late):
    omlx.on_chat = lambda number: late() if number == 6 else None

    result = run_of("glm-5", QWEN)

    assert result.code == 0, result.out
    shown = run("show")
    assert "3 valid, 1 invalid" in shown.out
    assert "invalid, ModelHarbor was copying or removing glm-5 at the same time" in shown.out
    assert notes(result) == []


def test_nor_does_one_count_while_a_draft_model_is_removed(
    run_of, run, omlx, harbor, impatient, glm, draft
):
    """The model itself is gone already."""
    harbor.blocks["remove glm-5-draft"] = "the front door has it"

    def begin(number):
        if number == 6:
            harbor.blocks.clear()
            harbor.jobs.append(Job(len(harbor.jobs) + 1, "remove", draft, SSD, "running"))

    omlx.on_chat = begin

    result = run_of("glm-5", QWEN)

    assert result.code == 0, result.out
    assert "3 valid, 1 invalid" in run("show").out and notes(result) == []
    assert glm.copies == draft.copies == {NAS: "verified"}


def test_a_tier_that_the_user_gives_back_later_is_noticed(
    run_of, harbor, impatient, omlx, glm, moves, when_it_says, stored, monkeypatch
):
    passes = list(range(8))

    def look(path):
        # Only the way back waits for the user.
        harbor.mode = "propose" if glm.copies.get(SSD) else "auto"
        if glm.assigned == NAS and SSD in glm.copies and path.startswith("/api/jobs"):
            # ModelHarbor makes no job for the removal at once.
            harbor.blocks = {"remove": "in use: loaded in omlx"} if passes else {}
            passes[:] = passes[1:]

    harbor.on_request = look

    def approve():
        monkeypatch.setattr(copying, "WAIT_S", 5)
        harbor.approve(harbor.moves[-1])

    when_it_says("Test 2", approve)

    result = run_of("glm-5", QWEN)

    assert result.code == 0, result.out
    assert moves() == GLM_MOVES and glm.assigned == NAS
    log = [line.split(" with ")[0] for line in omlx.log]
    assert log.index("remove glm-5") < log.index(f"load {QWEN}")
    [(put_back, taken_off)] = stored("SELECT put_back, taken_off FROM copy")
    assert put_back and taken_off and notes(result) == []


def test_a_copy_that_begins_when_it_is_no_longer_wanted_is_waited_for(
    run_of, harbor, impatient, moves, omlx, are_as_before
):
    """An agent may take the job right before the model gets its tier back."""
    harbor.blocks["copy glm-5"] = "the older revision is in use"

    def look(path):
        if (8, NAS) in moves() and harbor.blocks:
            harbor.blocks.clear()
            harbor.jobs.append(Job(1, "copy", harbor.artifacts[1], SSD, "running"))

    harbor.on_request = look

    result = run_of("glm-5", QWEN)

    assert loads(omlx) == [QWEN] and "copy glm-5" in omlx.log
    assert are_as_before() and notes(result) == []


def test_so_is_one_that_holds_a_whole_removal(run_of, run, omlx, harbor, late, glm):
    def remove(number):
        if number == 6:
            harbor.blocks.clear()
            del glm.copies[SSD]

    omlx.on_chat = remove

    result = run_of("glm-5", QWEN)

    assert result.code == 0, result.out
    assert "3 valid, 1 invalid" in run("show").out and notes(result) == []


@pytest.mark.parametrize("stays", ["on the tier", "assigned"])
def test_a_model_that_stayed_there_is_not_copied_again(
    run_of, harbor, impatient, omlx, moves, stays
):
    run_of.may_both_be_there = True
    harbor.blocks["remove glm-5"] = "the front door has it"

    def look(path):
        harbor.mode = "propose" if moves() == [(8, SSD)] and stays == "assigned" else "auto"

    harbor.on_request = look

    result = run_of("glm-5", "kimi-k3", "glm-5:fast")

    assert loads(omlx) == [GLM, KIMI]
    assert skipped(result) == [
        "ModelHarbor cannot copy glm-5 for a test: it is on ssd already"
    ]
    assert len(notes(result)) == 1


def test_a_transfer_that_does_not_end_keeps_the_next_from_its_test(
    run_of, harbor, impatient, omlx, stored
):
    def look(path):
        if f"unload {GLM}" in omlx.log and any(job.op == "remove" for job in harbor.jobs):
            harbor.stuck = True

    harbor.on_request = look

    result = run_of("glm-5", QWEN)

    assert loads(omlx) == [GLM]
    assert skipped(result) == [
        "ModelHarbor was still copying or removing glm-5 after 0 minutes without progress"
    ]
    assert len(notes(result)) == 1


# Ctrl+C


@pytest.mark.parametrize(
    ("moment", "tested"),
    [
        ("Copied 33% of glm-5", []),
        ("Sample 2", [GLM]),
        ("Test 2 of 4", [GLM]),
        (f"Loading {QWEN}", [GLM]),
        ("Copied 33% of kimi-k3", [GLM, QWEN, GLM]),
    ],
)
def test_ctrl_c_puts_the_one_in_progress_back_and_copies_none_after_it(
    run_of, run, omlx, when_it_says, moves, are_as_before, moment, tested, stored
):
    when_it_says(moment, press_ctrl_c)

    result = run_of("glm-5", QWEN, "glm-5:fast", "kimi-k3")

    assert result.code == 1
    assert [line.split()[1] for line in omlx.log if line.startswith("load ")] == tested
    assert moves() == (GLM_MOVES + KIMI_MOVES if "kimi" in moment else GLM_MOVES)
    assert are_as_before() and notes(result) == []
    assert not any(model.loaded for model in omlx.models)
    assert stored("SELECT count(*) FROM test") == [(4,)]
    assert "the run was interrupted before this test" in run("show").out or "kimi" in moment


def test_a_second_ctrl_c_does_not_keep_the_tier_from_being_put_back(run_of, glm, when_it_says):
    """The first one hits a test in between, for which the copy only stays."""
    when_it_says("Giving glm-5 back", press_ctrl_c)
    when_it_says(f"Loading {QWEN}", press_ctrl_c)

    result = run_of("glm-5", QWEN, "glm-5:fast")

    assert glm.assigned == NAS
    assert notes(result) == [
        "note: glm-5 is still on ssd. ModelHarbor takes it off by itself as soon as it can"
    ]


def test_two_requests_can_be_told_apart(run_of, harbor):
    """By their notes, when an answer got lost. Two may come within the same second."""
    assert run_of("glm-5", "kimi-k3").code == 0

    to_the_ssd = [sent["note"] for sent in harbor.asked if sent["tier"] == SSD]
    assert ["glm-5" in note for note in to_the_ssd] == [True, False]
    assert ["kimi-k3" in note for note in to_the_ssd] == [False, True]


# What comes along


@pytest.mark.parametrize("assigned", [NAS, None])
def test_what_the_question_did_not_name_comes_along_for_no_preset(
    run_of, harbor, glm, moves, when_it_says, assigned
):
    glm.assigned = assigned

    def needs_another():
        harbor.artifacts.append(Artifact(
            10, "glm-5-draft", "someone/GLM-5-draft-4bit", "1" * 40, role="draft", bytes=2 * GB,
            copies={NAS: "verified"},
        ))
        glm.needs = ["glm-5-draft"]

    when_it_says("Test 1", needs_another)

    result = run_of("glm-5", "glm-5:fast")

    assert len(skipped(result)) == 2 and moves() == []
    assert all("the question did not say so" in reason for reason in skipped(result))


@pytest.mark.parametrize("why", ["called off", "replaced"])
def test_a_draft_model_that_is_still_copied_for_a_model_given_up_disturbs_no_result(
    start_with, automatic, harbor, glm, draft, wrongly_valid, why
):
    """ModelHarbor finishes a copy that it has begun."""
    harbor.steps = 60
    done = []

    def look(path):
        if not done and draft.copies.get(SSD) == "transferring":
            done.append(why)
            if why == "called off":
                harbor.end(harbor.moves[0], "cancelled by the user", "")
            else:
                harbor.update(glm)

    harbor.on_request = look

    result = start_with(models=("glm-5", QWEN))

    assert len(skipped(result)) == 1 and "3 valid" in result.out and wrongly_valid() == []
    assert draft.copies[SSD] == "verified" and "glm-5-draft, 2.0 GB, stays on ssd" in result.out


def test_a_copy_that_is_blocked_is_given_up_whatever_else_modelharbor_copies(
    start_with, harbor, glm, draft, monkeypatch
):
    """The draft model is there by then, so no other transfer is one that it waits for."""
    monkeypatch.setattr(copying, "WAIT_S", 0.3)
    harbor.blocks["copy glm-5"] = "the older revision is in use"
    harbor.agents = 2
    other = Artifact(99, "another", "someone/another", None, bytes=1_000 * GB)
    job, looks = Job(77, "copy", other, NAS, "running"), []

    def look(path):
        if draft.copies.get(SSD) == "verified" and path.startswith("/api/jobs"):
            looks.append(path)
            job.done = len(looks) - 10_000
            harbor.jobs = [each for each in harbor.jobs if each is not job]
            if len(looks) < 400:
                harbor.jobs.append(job)

    harbor.on_request = look

    result = start_with(models=("glm-5",))

    [reason] = skipped(result)
    assert reason.startswith("ModelHarbor had not copied glm-5 after")
    assert reason.endswith("the older revision is in use") and len(looks) < 300
