"""What ModelKnots sees of the whole host through Berth, and that a run goes on when Berth gives no
answer."""

import threading
import time
from dataclasses import replace

import pytest
from conftest import Result, to_layout
from fake_berth import STATE, FakeBerth, Load
from past import past_run
from serving import NOBODY

from modelknots import berth as berth_client
from modelknots import measure
from modelknots.results import Results

QWEN, GEMMA = "Qwen3-30B-4bit", "Gemma-4"
BERTH_KEY = "MODELKNOTS_TEST_BERTH_KEY"
PHI = "phi-4-14b-q4"
PHI_LOADED = f"{PHI} in llama-server, 10.7 GB reserved"
NOTHING = "nothing else loaded"


@pytest.fixture
def berth(monkeypatch):
    with FakeBerth().running() as fake:
        monkeypatch.setenv(BERTH_KEY, fake.key)
        yield fake


@pytest.fixture
def with_berth(studio, berth):
    """The config file, with this Berth on the host of its provider."""
    return f"{studio}    berth:\n      address: {berth.address}\n      key_env: {BERTH_KEY}\n"


def question(result: Result) -> Result:
    """What was shown before the run."""
    return replace(result, out=result.out.partition("\nEverything is unloaded")[0])


# Whether a run starts


@pytest.mark.parametrize("requests", [{"in_flight": 2}, {"phase": "waiting", "queued": 1}])
def test_a_run_does_not_start_while_berth_has_requests(
    start, omlx, run, berth, with_berth, requests
):
    berth.loads = [Load("idle"), Load(PHI, **requests), Load("gemma-3-27b-q4", in_flight=1)]

    result = start(config=with_berth)

    assert result.code == 1
    assert result.err == (
        f"error: Berth has requests in progress or waiting for {PHI}, gemma-3-27b-q4. "
        "Nothing was started\n"
    )
    assert start.asked == 0
    assert omlx.chats == []
    assert "no results" in run("show").err


def test_the_host_is_looked_at_again_when_storing_the_look_took_long(
    start, run, berth, with_berth, monkeypatch
):
    """As when the database was away meanwhile."""
    monkeypatch.setattr(measure, "HOST_CHECK_IS_OLD_S", 0.2)
    berth.loads = [Load(PHI)]
    store, stored = Results.set_host_check, []

    def slowly(self, test, moment, check):
        stored.append(moment)
        store(self, test, moment, check)
        if len(stored) == 1:
            berth.loads = []
            time.sleep(0.3)

    monkeypatch.setattr(Results, "set_host_check", slowly)

    assert start(config=with_berth).code == 0

    assert stored == ["before", "before", "after"]
    assert not any(PHI_LOADED in line for line in run("show").under("Others"))


def test_a_run_does_not_start_when_they_came_while_the_results_were_away(
    start, omlx, run, berth, with_berth, monkeypatch
):
    past_run()
    stay = Results.stay

    def slowly(self):
        stay(self)
        berth.loads = [Load(PHI, in_flight=1)]

    monkeypatch.setattr(Results, "stay", slowly)

    result = start(config=with_berth)

    assert result.code == 1 and omlx.chats == []
    assert f"waiting for {PHI}. Nothing was started" in result.err


def test_a_run_does_not_start_when_they_came_during_the_question(
    start, omlx, run, berth, with_berth
):
    def slowly() -> str:
        berth.loads = [Load(PHI, in_flight=1)]
        return "y"

    result = start(answer=slowly, config=with_berth)

    assert result.code == 1
    assert f"waiting for {PHI}. Nothing was started" in result.err
    assert omlx.chats == []
    assert "no results" in run("show").err


def test_a_run_does_not_start_while_somebody_has_reserved_the_host(
    start, omlx, run, berth, with_berth
):
    berth.reserved_for = "nightly-bench"

    result = start(config=with_berth)

    assert result.code == 1 and start.asked == 0 and omlx.chats == []
    assert result.err.startswith("error: the host is reserved in Berth for nightly-bench until ")
    assert "no results" in run("show").err


def test_the_question_says_what_else_is_loaded(start, berth, with_berth):
    berth.loads = [Load(PHI), Load("gemma-3-27b-q4", measured_bytes=16_000_000_000)]

    result = start(answer="n", config=with_berth)

    assert result.under("Others") == [
        PHI_LOADED,
        "gemma-3-27b-q4 in llama-server, 10.7 GB reserved, 16.0 GB measured",
        "ModelKnots unloads only what studio has loaded",
    ]


def test_the_question_says_that_nothing_else_is(start, berth, with_berth):
    assert start(answer="n", config=with_berth).under("Others") == [NOTHING]


def test_the_question_says_what_the_run_leaves_loaded(start, omlx, berth, with_berth):
    omlx.models[0].loaded = True
    berth.others = {QWEN: 17_000_000_000}

    asked = start(answer="n", config=with_berth)

    assert asked.line("Unloads") == f"Unloads {QWEN}"
    assert asked.under("Others") == [
        f"{QWEN} in omlx, 17.0 GB measured, not loaded by Berth, requests unknown",
        "ModelKnots unloads only what studio has loaded",
    ]


def test_a_berth_that_stops_during_the_question_is_not_passed_over(start, run, berth, with_berth):
    def second_only(number: int) -> None:
        berth.answers = (503, b"{}", "application/json") if number == 2 else None

    berth.on_request = second_only

    result = start(config=with_berth)

    assert result.code == 0
    assert question(result).under("Others") == [NOTHING]
    going_on = result.out.partition("\nEverything is unloaded")[2].partition("\nRun ")[0]
    [said, hint] = replace(result, out=going_on).under("Others")
    assert said.startswith("not checked, because Berth at ")
    assert hint == "The run goes on, and its results will say so"


# What is stored with each test


def test_what_berth_has_loaded_is_shown_before_and_after(start, omlx, run, berth, with_berth):
    def during(number: int) -> None:
        if number == 4:
            berth.loads = [Load(PHI, in_flight=1, queued=2), Load("bge", phase="loading")]

    berth.loads = [Load(PHI)]
    omlx.on_chat = during

    assert start(config=with_berth).code == 0

    assert run("show").under("Others") == [
        f"before: {PHI_LOADED}",
        f"after: {PHI_LOADED}, 3 requests",
        "after: bge in llama-server, 10.7 GB reserved, loading",
    ]


def test_what_stayed_the_same_is_shown_once(start, run, berth, with_berth):
    start(config=with_berth)
    berth.loads = [Load(PHI)]
    start(config=with_berth)

    assert run("show", "1").under("Others") == [f"before and after: {NOTHING}"]
    assert run("show", "2").under("Others") == [f"before and after: {PHI_LOADED}"]


def test_every_test_has_its_own(start, omlx, run, berth, with_berth):
    def during(number: int) -> None:
        if number == 6:
            berth.loads = [Load(PHI)]

    omlx.on_chat = during

    start(models=[QWEN, GEMMA], config=with_berth)

    first, second = run("show").out.split(f"Model     {GEMMA}")
    assert f"Others    before and after: {NOTHING}\n" in first
    assert f"Others    before: {NOTHING}\n          after: {PHI_LOADED}\n" in second


def test_what_berth_did_not_load_is_shown_with_what_it_knows(start, run, berth, with_berth):
    # Also one with the name of the tested model. It may be a second copy, in another engine.
    berth.others = {QWEN: 17_000_000_000, "Old-1": None}

    start(config=with_berth)

    assert run("show").under("Others") == [
        f"before and after: {QWEN} in omlx, 17.0 GB measured, not loaded by Berth, "
        "requests unknown",
        "before and after: Old-1 in omlx, not loaded by Berth, requests unknown",
    ]


def test_a_draft_model_is_named_with_its_model(start, run, berth, with_berth):
    berth.loads = [Load(PHI, draft="phi-4-draft")]

    start(config=with_berth)

    assert run("show").under("Others") == [
        f"before and after: {PHI} with draft phi-4-draft in llama-server, 10.7 GB reserved"
    ]


def test_nothing_is_reserved_for_what_is_not_in_memory(start, omlx, run, berth, with_berth):
    def during(number: int) -> None:
        if number == 4:
            berth.loads = [Load(PHI, phase="waiting", queued=1)]

    omlx.on_chat = during

    start(config=with_berth)

    assert run("show").under("Others") == [
        f"before: {NOTHING}",
        f"after: {PHI} in llama-server, 10.7 GB needed, waiting, 1 request",
    ]


def test_the_host_is_looked_at_again_when_the_load_had_to_wait(
    start, omlx, run, berth, with_berth, monkeypatch
):
    monkeypatch.setattr(measure, "HOST_CHECK_IS_OLD_S", 0.2)
    gemma = omlx.models[1]

    def finish() -> None:
        berth.loads = [Load(PHI)]
        gemma.running = 0

    def during(number: int) -> None:
        if number == 3:  # The one before the load.
            gemma.loaded, gemma.running = True, 1
            threading.Timer(0.5, finish).start()

    berth.on_request = during

    assert start(config=with_berth).code == 0

    assert run("show").under("Others") == [f"before and after: {PHI_LOADED}"]


def test_a_first_answer_that_is_repeated_has_its_own_check(start, omlx, run, berth, with_berth):
    def during(number: int) -> None:
        if number == 1:
            omlx.models[1].loaded = True
            berth.loads = [Load(PHI)]

    omlx.on_chat = during

    start(config=with_berth)

    assert run("show").under("Others") == [f"before and after: {PHI_LOADED}"]


def test_a_host_that_is_reserved_during_the_test_is_noted(start, omlx, run, berth, with_berth):
    def reserve(number: int) -> None:
        berth.reserved_for = "nightly-bench"

    omlx.on_chat = reserve

    start(config=with_berth)

    before, after, reserved = run("show").under("Others")
    assert (before, after) == (f"before: {NOTHING}", f"after: {NOTHING}")
    assert reserved.startswith("after: host reserved in Berth for nightly-bench until ")


def test_an_engine_that_berth_cannot_use_is_named(start, run, berth, with_berth):
    berth.reaches_omlx = False

    result = start(config=with_berth)

    assert question(result).under("Others") == ["what omlx has loaded is unknown to Berth"]
    assert run("show").under("Others") == [
        "before and after: what omlx has loaded is unknown to Berth"
    ]


def test_a_test_that_failed_has_both(start, omlx, run, berth, with_berth):
    omlx.load_fails = {QWEN: (507, "Not enough memory")}
    berth.loads = [Load(PHI)]

    assert start(config=with_berth).code == 1

    assert run("show").under("Others") == [f"before and after: {PHI_LOADED}"]


def test_nothing_comes_between_the_load_and_the_last_sample(start, omlx, berth, with_berth):
    berth.on_request = lambda _: omlx.log.append("berth")

    start(config=with_berth)

    steps = [line.split()[0] for line in omlx.log]
    before_and_after_the_question = ["berth", "berth"]
    assert steps == [
        *before_and_after_the_question, "berth", "load", *["chat"] * 4, "berth", "unload"
    ]


# When Berth does not answer


def not_checked(result, shown) -> str:
    """The reason, when the run went on without a problem and both say so."""
    assert result.code == 0, result.err
    assert shown.line("Samples") == "Samples 3 valid"
    asked, *hint = question(result).under("Others")
    assert hint == ["The run goes on, and its results will say so"]
    assert result.out.count(hint[0]) == 1
    [stored] = shown.under("Others")
    assert stored == f"before and after: {asked}"
    return asked.removeprefix("not checked, because ")


def test_a_berth_that_is_gone(start, run, berth, with_berth):
    result = start(config=with_berth.replace(berth.address, NOBODY))

    reason = not_checked(result, run("show"))
    assert reason == f"Berth at {NOBODY} did not answer (ConnectError)"


def test_a_berth_that_hangs(start, run, berth, with_berth, monkeypatch):
    monkeypatch.setattr(berth_client, "ANSWER_S", 0.2)
    berth.hangs = threading.Event()
    began = time.monotonic()

    result = start(config=with_berth)

    assert time.monotonic() - began < 30  # Four times 10 seconds without the change above.
    assert "did not answer" in not_checked(result, run("show"))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"key": "another"}, "did not accept the key. It has to be Berth's admin key"),
        ({"answers": (200, b"<html>", "text/html")}, "a web page, probably a login"),
        ({"answers": (200, b"{}", "application/json")}, "does not understand"),
        ({"answers": (500, b"", "application/json")}, "status 500"),
        ({"api_version": 2}, "does not understand"),
    ],
)
def test_a_berth_whose_answer_is_of_no_use(start, run, berth, with_berth, change, reason):
    for name, value in change.items():
        setattr(berth, name, value)

    assert reason in not_checked(start(config=with_berth), run("show"))


def test_a_berth_that_stops_during_a_test(start, omlx, run, berth, with_berth):
    def during(number: int) -> None:
        if number == 4:
            berth.answers = (503, b"{}", "application/json")

    omlx.on_chat = during

    assert start(config=with_berth).code == 0

    before, after = run("show").under("Others")
    assert before == f"before: {NOTHING}"
    assert after.startswith("after: not checked, because Berth at ")


def test_a_key_that_is_not_set_is_an_error(start, omlx, berth, with_berth, monkeypatch):
    monkeypatch.delenv(BERTH_KEY)

    result = start(config=with_berth)

    assert result.code == 1
    assert result.err.startswith(f"error: {BERTH_KEY}, the variable with the key of ")
    assert omlx.chats == []


# What it must never do


def test_berth_only_gets_reading_requests(start, berth, with_berth):
    berth.loads = [Load(PHI)]

    start(models=[QWEN, GEMMA], config=with_berth)

    assert set(berth.received) == {("GET", STATE)}


def test_its_key_is_in_no_output_and_no_file(start, run, berth, with_berth, tmp_path):
    berth.answers = (500, f'{{"message": "no {berth.key}"}}'.encode(), "application/json")

    result = start(config=with_berth)

    shown = run("show")
    assert "no (key)" in shown.out
    for text in (result.out, result.err, shown.out):
        assert berth.key not in text
    for path in tmp_path.rglob("*"):
        assert path.is_dir() or berth.key.encode() not in path.read_bytes()


def test_without_berth_nothing_changes(start, run, berth):
    berth.loads = [Load(PHI, in_flight=1)]

    result = start()

    assert result.code == 0
    for text in (result.out, run("show").out):
        assert "Berth" not in text
        assert "\nOthers " not in text
    assert berth.received == []


def test_the_host_and_what_else_is_on_it_have_their_own_heads(start, run, berth, with_berth):
    start(config=with_berth)

    shown = run("show", "--configuration").out

    assert shown.count("\nOthers ") == 1
    assert shown.count("\nHost") == 1


def test_the_berth_of_another_provider_is_not_asked(start, omlx, berth, with_berth):
    berth.loads = [Load(PHI, in_flight=1)]

    result = start(config=with_berth.replace("name: studio", "name: other", 1) + (
        f"  - name: studio\n    type: omlx\n    address: {omlx.address}\n"
        "    key_env: MODELKNOTS_TEST_KEY\n"
    ))

    assert result.code == 0, result.err
    assert berth.received == []


# Older results


def test_older_results_say_nothing_about_the_host(start, run, berth, with_berth, tmp_path):
    start(config=with_berth)
    to_layout(6, tmp_path / "data" / "modelknots.db")

    shown = run("show")

    assert shown.code == 0, shown.err
    assert "\nOthers " not in shown.out
    assert start(config=with_berth).code == 0
