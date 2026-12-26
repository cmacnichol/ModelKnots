"""One run over many models and presets."""

import _thread
import re
import subprocess
import sys
import time
from contextlib import suppress
from threading import Timer

import pytest
from conftest import Result, to_layout
from fake_omlx import Model
from keeping import opened

from modelknots import cli, http, judging, measure

QWEN, GEMMA, PHI = "Qwen3-30B-4bit", "Gemma-4", "Phi-5"
FAST = f"{QWEN}:fast"
EMPTY = "with 0 loaded, 0 bytes"


def whole_tests(*models: str) -> list[str]:
    """What the engine sees of a run over these, one after the other."""
    return [
        entry
        for model in models
        for entry in (f"load {model} {EMPTY}", *[f"chat {model}"] * 4, f"unload {model}")
    ]


def of(shown: Result, test: str) -> Result:
    """The part of the output about this one test."""
    parts = shown.out.partition("\n\nSummary ")[0].split("\n\nModel     ")
    [part] = [part for part in parts if part.startswith(test)]
    return Result(shown.code, f"Model     {part}", shown.err)


def summary(shown: Result) -> list[str]:
    """Its lines with single spaces, without the heads of the columns."""
    first, _, *tests = shown.out[shown.out.index("Summary ") :].splitlines()
    return [" ".join(line.split()) for line in (first, *tests)]


def end_to_end(shown: Result) -> list[str]:
    lines = shown.out[shown.out.index("End to end") :].splitlines()[:4]
    return [" ".join(line.split()) for line in lines]


def seconds(line: str) -> float:
    return float(re.search(r"(\d+\.\d+) s", line)[1])


# Which tests


def test_without_a_choice_it_tests_every_chat_model_with_its_default_preset(
    start, omlx, run, studio, tmp_path
):
    omlx.models[0].profiles = {"fast": True}
    omlx.models += [
        Model("Bge-Small", "embedding"),
        Model("OvisOCR3-8bit"),
        Model("Scans", config_type="glm_ocr"),
        Model("Qwen3-DFlash", helper=True),
    ]

    assert start(model=None).code == 0

    assert omlx.log == whole_tests(QWEN, GEMMA, PHI)
    assert summary(run("show"))[0] == "Summary 3 tested"


def test_what_is_under_skip_in_the_config_file_is_tested_only_when_named(start, omlx, run, studio):
    start(answer="n")
    config = f"{studio}    skip: [{GEMMA}]\n"
    everything = ("run", "studio", "--prompt", "prompt.txt")

    assert run(*everything, config=config).out.count("default preset") == 2
    assert f"1 {GEMMA}, default preset" in " ".join(run(*everything, GEMMA).out.split())


def test_tests_what_is_named_in_that_order_and_each_only_once(start, omlx, run):
    omlx.models[0].profiles = {"fast": True}

    assert start(models=[PHI, FAST, QWEN, f"{PHI}:default", FAST]).code == 0

    lines = re.findall(r"Model     (.+)", run("show").out)
    assert lines == [f"{PHI}, default preset", f"{QWEN}, fast preset", f"{QWEN}, default preset"]


def test_an_ocr_model_is_tested_when_named(start, omlx):
    omlx.models.append(Model("OvisOCR3-8bit"))

    assert start(models=[PHI, "OvisOCR3-8bit"]).code == 0

    assert omlx.log == whole_tests(PHI, "OvisOCR3-8bit")


def test_the_models_may_follow_the_options(start, omlx, run):
    start(answer="n")

    result = run("run", "studio", "--prompt", "prompt.txt", GEMMA, PHI)

    assert result.line("Tests") == "Tests 2, in this order"


def test_a_whole_name_counts_before_a_name_with_a_preset(start, omlx):
    omlx.models = [Model("llama", profiles={"8b": True}), Model("llama:8b", profiles={"x": True})]

    result = start(models=["llama:8b", "llama:8b:x", "llama"], answer="n")

    assert result.line("1") == "1 llama:8b, default preset"
    assert result.line("2") == "2 llama:8b, x preset"
    assert result.line("3") == "3 llama, default preset"


@pytest.mark.parametrize(
    ("name", "why"),
    [
        ("Qwen4", "no model Qwen4"),
        (f"{QWEN}:slow", f"{QWEN} has no preset slow. It has: default, fast"),
        ("Bge-Small", "embedding model"),
        ("Bge-Small:default", "embedding model"),
    ],
)
def test_one_name_that_cannot_be_tested_stops_the_run_before_the_question(
    start, omlx, name, why
):
    omlx.models[0].profiles = {"fast": True, "slow": False}
    omlx.models.append(Model("Bge-Small", "embedding"))

    result = start(models=[PHI, name])

    assert result.code == 1 and why in result.err
    assert start.asked == 0


def test_there_may_be_nothing_to_test(start, omlx):
    omlx.models = [Model("Bge-Small", "embedding")]

    result = start(model=None)

    assert result.code == 1 and "studio has no chat model" in result.err
    assert start.asked == 0


def test_the_question_comes_after_the_tests_in_order_and_what_is_unloaded(start, omlx):
    omlx.models[0].profiles = {"fast": True}
    omlx.models[2].loaded = True

    result = start(models=[GEMMA, FAST], answer="n")

    assert start.asked == 1
    assert result.line("Tests") == "Tests 2, in this order"
    assert result.line("1") == f"1 {GEMMA}, default preset"
    assert result.line("2") == f"2 {QWEN}, fast preset"
    assert result.line("Unloads") == f"Unloads {PHI}"
    assert omlx.log == []


# Others use the provider


def test_nothing_is_unloaded_before_every_request_has_ended(start, omlx, monkeypatch):
    monkeypatch.setattr(measure, "BUSY_S", 30)
    omlx.models[1].loaded = omlx.models[2].loaded = True
    unloaded = []

    def meanwhile() -> str:
        omlx.models[2].running = 1
        omlx.on_request = finishes
        return "y"

    def finishes(path: str) -> None:
        if path == "/admin/api/activity" and omlx.models[2].running:
            unloaded.append(list(omlx.log))
            omlx.models[2].running = len(unloaded) < 5

    result = start(answer=meanwhile)

    assert result.code == 0
    assert unloaded == [[]] * 5
    assert omlx.log == [f"unload {GEMMA}", f"unload {PHI}", *whole_tests(QWEN)]
    assert f"Waiting for {PHI}" in result.out


def test_a_test_is_skipped_when_a_request_does_not_end(
    start, omlx, run, monkeypatch, tmp_path
):
    monkeypatch.setattr(measure, "BUSY_S", 2)
    omlx.models[2].loaded = True
    second = []
    """What the second test has asked for."""

    def meanwhile() -> str:
        omlx.models[2].running = 1
        omlx.on_request = finishes
        return "y"

    def finishes(path: str) -> None:
        # Not after so many seconds: on a slow computer the first test would still be waiting.
        if second or is_first_skipped():
            second.append(path)
        # It has seen by then that it has to wait.
        if second.count("/admin/api/activity") == 2:
            omlx.models[2].running = 0

    def is_first_skipped() -> bool:
        # Before the run is stored, there are no tables.
        with suppress(Exception), opened(tmp_path) as db:
            return bool(db.execute("SELECT 1 FROM test WHERE skip_reason != ''").fetchone())
        return False

    result = start(models=[QWEN, GEMMA], answer=meanwhile)

    assert result.code == 1
    assert omlx.log == [f"unload {PHI}", *whole_tests(GEMMA)]
    shown = run("show")
    skipped = of(shown, QWEN)
    assert skipped.line("Skipped").startswith(f"Skipped {PHI} was still answering a request")
    assert "End to end" not in skipped.out and "Failed" not in skipped.out
    assert summary(shown)[0] == "Summary 1 tested, 1 skipped"
    assert summary(shown)[1].startswith(f"{QWEN}, default preset skipped: {PHI} was still")
    with opened(tmp_path) as db:
        assert db.execute("SELECT error FROM test").fetchall() == [(None,), (None,)]


def test_unloading_has_its_full_time_after_a_long_wait(start, omlx, monkeypatch):
    monkeypatch.setattr(measure, "UNLOAD_S", 1.5)
    omlx.unload_s = 0.5
    omlx.models[1].loaded = True
    began = []

    def meanwhile() -> str:
        omlx.models[1].running = 1
        omlx.on_request = finishes
        return "y"

    def finishes(path: str) -> None:
        began.append(time.monotonic())
        # With the unload it is longer than an unload may take.
        if time.monotonic() - began[0] > 1.2:
            omlx.models[1].running = 0

    assert start(answer=meanwhile).code == 0


def test_nothing_is_unloaded_at_the_end_while_another_model_is_loading(start, omlx):
    # An unload would wait until that is loaded, and then cut off whatever began meanwhile.
    def meanwhile(path: str) -> None:
        if path == "/admin/api/device-info" and len(omlx.chats) == 4:
            omlx.on_request = None
            omlx.someone_loads(PHI, load_s=0.5)
            omlx.someone_asks(QWEN, after_s=0.2, answer_s=0.6)

    omlx.on_request = meanwhile

    assert start().code == 0

    assert sorted(omlx.log[-2:]) == [f"unload {PHI}", f"unload {QWEN}"]


def test_nothing_is_unloaded_during_a_test_while_another_model_is_loading(start, omlx, run):
    def meanwhile(number: int) -> None:
        if number == 1:
            omlx.someone_loads(PHI, load_s=0.5)
            omlx.someone_asks(QWEN, after_s=0.2, answer_s=0.6)

    omlx.on_chat = meanwhile

    assert start().code == 0

    assert not any("while it answers" in entry for entry in omlx.log)
    assert run("show").line("First answer, attempt 1:").startswith("First answer, attempt 1: inv")


def test_what_stays_loaded_beside_a_model_that_goes_on_loading_is_named(start, omlx, monkeypatch):
    monkeypatch.setattr(measure, "BUSY_S", 0.3)

    def meanwhile(path: str) -> None:
        if path == "/admin/api/device-info" and len(omlx.chats) == 4:
            omlx.models[2].loading = True

    omlx.on_request = meanwhile

    note = start().out.splitlines()[-1]

    assert note.startswith("note: ") and QWEN in note and PHI in note


def test_a_load_that_someone_else_began_is_not_taken_for_its_own(start, omlx, run):
    omlx.load_s = 0.5

    def meanwhile(path: str) -> None:
        # The last thing that is read before the load.
        if path == "/health" and ("GET", "/admin/api/device-info") in omlx.received:
            omlx.on_request = None
            omlx.someone_loads(QWEN, load_s=0.3)

    omlx.on_request = meanwhile

    assert start().code == 0

    assert omlx.log[:2] == [f"unload {QWEN}", f"load {QWEN} {EMPTY}"]
    assert seconds(end_to_end(run("show"))[1]) >= 0.5


# When it goes wrong


def test_a_model_that_fails_does_not_stop_the_run(start, omlx, run):
    omlx.load_fails = {GEMMA: (507, "Not enough memory")}

    assert start(model=None).code == 1

    assert omlx.log == [*whole_tests(QWEN), f"load {GEMMA} {EMPTY}", *whole_tests(PHI)]
    shown = run("show")
    assert "Not enough memory" in of(shown, GEMMA).line("Failed")
    assert of(shown, PHI).line("Samples") == "Samples 3 valid"
    first, qwen, gemma, phi = summary(shown)
    assert first == "Summary 2 tested, 1 failed"
    assert re.fullmatch(rf"{QWEN}, default preset [\d.,]+ s 1,000 [\d.,]+ [\d.,]+ 3 valid", qwen)
    assert gemma.startswith(f"{GEMMA}, default preset failed: studio at")
    assert phi.endswith("3 valid")


def test_the_summary_says_when_a_speed_is_not_certain(start, omlx, run):
    omlx.leaves_out = {"prompt_tokens_details"}

    start(models=[QWEN, GEMMA])
    omlx.leaves_out, omlx.stops_at = set(), dict.fromkeys(range(9, 13), 40)
    start(models=[QWEN, GEMMA])

    assert summary(run("show", "1"))[1].endswith("3 unverified")
    assert re.search(r"preset [\d.]+ s - - - 3 invalid$", summary(run("show"))[1])


def test_a_load_that_takes_too_long_is_stopped_and_the_run_goes_on(start, omlx, run, monkeypatch):
    monkeypatch.setattr(http, "WORK_S", 0.4)
    loads = iter([1.2, 0])
    omlx.on_load = lambda: time.sleep(next(loads))

    assert start(models=[QWEN, GEMMA]).code == 1

    shown = run("show")
    failed = of(shown, QWEN).line("Failed")
    assert "took longer than" in failed and failed.endswith("and was stopped")
    assert f"/v1/models/{QWEN}/load" in failed
    # The engine goes on loading. The next test begins when that is over.
    assert omlx.log == [f"load {QWEN} {EMPTY}", f"unload {QWEN}", *whole_tests(GEMMA)]


@pytest.mark.parametrize("silent", [True, False])
def test_an_answer_that_takes_too_long_is_stopped_and_the_run_goes_on(
    start, omlx, run, monkeypatch, silent
):
    # Long enough for the other answers, also on a busy computer. This one would take 4 s or more.
    monkeypatch.setattr(http, "WORK_S", 1.5)

    times = []

    def too_long(number: int) -> None:
        omlx.token_s = 0.015 if number == 2 and not silent else 0
        if number == 2:
            times.append(time.monotonic())
            omlx.on_request = lambda _: times.append(time.monotonic())
            time.sleep(4 if silent else 0)

    omlx.on_chat = too_long

    assert start("--output-tokens", "300", models=[QWEN, GEMMA]).code == 1

    shown = run("show")
    failed = of(shown, QWEN).line("Failed")
    assert "took longer than" in failed and failed.endswith("and was stopped")
    assert of(shown, GEMMA).line("Samples") == "Samples 3 valid"
    assert not any("while it answers" in entry for entry in omlx.log)
    assert 1.4 < times[1] - times[0] < 3.5


def test_a_provider_that_is_away_for_a_moment_costs_only_one_test(
    start, omlx, run, monkeypatch
):
    monkeypatch.setattr(measure, "AWAY_S", 3)
    paths = ("/admin/api/models", "/admin/api/activity", "/v1/models/status", "/health")
    down = dict.fromkeys(paths, (503, b'{"detail": "starting"}'))
    omlx.load_fails = {QWEN: (500, "it broke")}

    def breaks() -> None:
        omlx.answers, omlx.on_load = down, None
        Timer(0.6, omlx.answers.clear).start()

    omlx.on_load = breaks

    result = start(model=None)

    assert "Waiting for the provider to answer" in result.out
    assert summary(run("show"))[0] == "Summary 2 tested, 1 failed"


def test_a_provider_that_does_not_come_back_fails_every_test(start, omlx, run):
    def breaks() -> None:
        omlx.answers = {"/admin/api/models": (503, b'{"detail": "starting"}')}

    omlx.on_load = breaks
    omlx.load_fails = {QWEN: (500, "it broke")}

    result = start(model=None)

    assert result.code == 1
    assert summary(run("show"))[0] == "Summary 3 failed"
    assert "something may still be loaded" in result.out.splitlines()[-1]


def test_the_reason_why_a_model_stays_in_memory_is_stored(start, omlx, run, monkeypatch):
    monkeypatch.setattr(measure, "UNLOAD_S", 0.2)
    omlx.models[2].loaded = True
    omlx.answers = {f"/v1/models/{PHI}/unload": (500, b'{"detail": "Metal is stuck"}')}

    start()

    assert "Metal is stuck" in run("show").line("Failed")


def test_an_interrupt_has_an_effect_while_a_model_is_loading(start, omlx, run):
    # On Windows, nothing else wakes a program that waits for an answer.
    omlx.load_s = 2.5
    noticed = []

    def interrupt() -> None:
        def go() -> None:
            omlx.on_request = lambda _: noticed.append(time.monotonic())
            noticed.append(time.monotonic())
            _thread.interrupt_main()

        Timer(0.2, go).start()

    omlx.on_load = interrupt

    assert start().code == 1

    assert noticed[1] - noticed[0] < 1
    assert run("show").line("Failed") == "Failed interrupted"
    assert not omlx.models[0].loaded


def test_an_interrupt_between_two_tests_loses_none(start, omlx, run, monkeypatch):
    say = cli._say

    def interrupted(line: str) -> None:
        if "Test 2 of 3" in line:
            raise KeyboardInterrupt
        say(line)

    monkeypatch.setattr(cli, "_say", interrupted)

    start(model=None)

    assert summary(run("show"))[0] == "Summary 1 tested, 2 skipped"


def test_an_interrupted_run_keeps_the_finished_tests(start, omlx, run):
    omlx.writes_s = 0.1
    omlx.on_chat = lambda number: _thread.interrupt_main() if number == 6 else None

    assert start(model=None).code == 1

    shown = run("show")
    assert of(shown, QWEN).line("Samples") == "Samples 3 valid"
    assert of(shown, GEMMA).line("Failed") == "Failed interrupted"
    assert of(shown, PHI).line("Skipped") == "Skipped the run was interrupted before this test"
    assert summary(shown)[0] == "Summary 1 tested, 1 failed, 1 skipped"
    assert not any(model.loaded for model in omlx.models)
    assert shown.line("Run").count(",") == 1


def test_a_killed_run_keeps_the_finished_tests_and_says_so(start, omlx, run, tmp_path):
    start(answer="n")  # writes the config file
    command = "import sys; from modelknots.cli import main; sys.exit(main(sys.argv[1:]))"
    process = subprocess.Popen(
        [sys.executable, "-c", command, "run", "studio", "--prompt", "prompt.txt"],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    omlx.on_chat = lambda number: process.kill() if number == 6 else None
    process.communicate(b"y\n", timeout=20)

    shown = run("show")
    assert of(shown, QWEN).line("Samples") == "Samples 3 valid"
    assert summary(shown)[2] == f"{GEMMA}, default preset failed: it never came to an end"
    assert shown.line("Run").endswith(", not ended")


# Presets


@pytest.fixture
def fast(omlx, start):
    """The model with a preset that switches drafting on."""
    model = omlx.models[0]
    model.profiles = {"fast": True}
    model.profile_settings = {
        "fast": {"dflash_enabled": True, "dflash_draft_model": "Qwen3-DFlash"}
    }
    return model


def test_a_preset_is_tested_under_its_exposed_name_and_changes_nothing(start, omlx, run, fast):
    fast.saved = {"max_context_window": 65536}

    assert start(model=FAST).code == 0

    assert {chat["model"] for chat in omlx.chats} == {FAST}
    assert omlx.log == [
        f"chat {FAST}", f"load {QWEN} within a request {EMPTY}", *[f"chat {FAST}"] * 3,
        f"unload {QWEN}",
    ]
    changing = {path for method, path in omlx.received if method != "GET"}
    assert changing == {"/v1/chat/completions", f"/v1/models/{QWEN}/unload"}
    assert fast.saved == {"max_context_window": 65536}
    assert run("show").line("Model") == f"Model {QWEN}, fast preset"
    assert run("show").line("Samples") == "Samples 3 valid"


SHORT = ("--output-tokens", "16")
"""An answer that takes as long as the simulated engine says. With 512 tokens, a busy computer can
take longer to pass them on than the engine to write them. Then another part is the longest."""


def test_its_load_time_is_the_engines_and_marked_as_such(
    start, omlx, run, fast, monkeypatch
):
    # The usual 2% of so short an answer is less than a busy computer may be late. The load would be
    # half of it.
    monkeypatch.setattr(judging, "TOLERANCE", 0.2)
    omlx.reports_loads_over_s, omlx.digits = 0.1, 4
    omlx.load_s, omlx.reads_s, omlx.writes_s = 0.6, 0.2, 0.4

    start(*SHORT, model=FAST)

    shown = run("show")
    total, load, first, writing = end_to_end(shown)
    assert "s longest, reported by oMLX, " in load
    # With the load in it, the first token would take 0.8, and with that the load too.
    assert 0.6 <= seconds(load) < 0.8
    assert 0.2 <= seconds(first) < 0.8
    assert 0.4 <= seconds(writing) < 1
    assert seconds(total) == pytest.approx(
        seconds(load) + seconds(first) + seconds(writing), abs=0.03
    )
    assert first.endswith("s without that load")
    # A speed goes by ModelKnots' own clock only.
    assert shown.line("Prompt tokens/s").startswith("Prompt tokens/s not measured")
    assert "Warning" not in shown.out
    assert len(omlx.chats) == 4


def test_its_load_time_is_not_measured_when_the_engine_does_not_report_it(
    start, omlx, run, fast, monkeypatch
):
    # For the same reason as above.
    monkeypatch.setattr(judging, "TOLERANCE", 0.2)
    omlx.load_s, omlx.reads_s, omlx.writes_s = 0.6, 0.2, 0.4

    start(*SHORT, model=FAST)

    shown = run("show")
    total, load, first, writing = end_to_end(shown)
    assert load == "Load not measured"
    assert first.endswith("s longest, with the load in it")
    # With the load in it twice, they would be 1.4 and 1.8.
    assert 0.8 <= seconds(first) < 1.4
    assert 1.2 <= seconds(total) < 1.8
    assert shown.line("Prompt tokens/s").startswith("Prompt tokens/s not measured")
    first_column = shown.out.splitlines()[-1].split()[4:6]
    assert first_column == ["not", "measured"]
    assert "Warning" not in shown.out


def test_the_configuration_of_a_preset_holds_its_settings_over_the_models(start, omlx, run, fast):
    fast.saved = {"max_context_window": 65536, "lora_adapter": "style", "mtp_enabled": True}
    # An empty text says that the preset leaves it to the model. No adapter is a choice.
    fast.profile_settings["fast"] |= {"max_context_window": "", "lora_adapter": None,
                                      "mtp_enabled": False}

    start(models=[QWEN, FAST])

    default, preset = (of(run("show"), f"{QWEN}, {name}") for name in ("default", "fast"))
    assert default.line("Settings") == (
        "Settings max_context_window 65536, lora_adapter style, mtp_enabled on"
    )
    assert preset.line("Settings") == (
        "Settings max_context_window 65536, dflash_draft_model Qwen3-DFlash, dflash_enabled on"
    )
    assert default.line("Config") != preset.line("Config")


@pytest.mark.parametrize(
    ("change", "verdict"),
    [
        (
            {"profile_settings": {"fast": {"dflash_enabled": True}}},
            "invalid, dflash_draft_model changed from Qwen3-DFlash to not set during the test",
        ),
        (
            {"profiles": {}},
            "unverified, nobody could tell whether the settings stayed the same",
        ),
    ],
)
def test_a_preset_that_is_changed_during_its_test_is_noticed(
    start, omlx, run, fast, change, verdict
):
    def edit(number: int) -> None:
        if number == 4:
            for name, value in change.items():
                setattr(fast, name, value)

    omlx.on_chat = edit

    start(model=FAST)

    assert run("show").line("All:") == f"All: {verdict}"


def test_a_preset_called_default_is_not_the_default_one(start, omlx):
    omlx.models[0].profiles = {"default": True}

    start(models=[f"{QWEN}:profile:default", f"{QWEN}:default"])

    assert [chat["model"] for chat in omlx.chats] == [f"{QWEN}:default"] * 4 + [QWEN] * 4


def test_a_preset_whose_model_someone_else_loaded_first_is_an_error(start, omlx, run, fast):
    def meanwhile(path: str) -> None:
        # The last thing that is read before the load.
        if path == "/health" and ("GET", "/admin/api/device-info") in omlx.received:
            omlx.on_health = lambda: setattr(fast, "loaded", True)

    omlx.on_request = meanwhile

    assert start(model=FAST).code == 1

    assert "loaded by someone else" in run("show").line("Failed")
    assert omlx.chats == []


def test_a_preset_that_was_unloaded_meanwhile_answers_once_without_being_measured(
    start, omlx, run, fast
):
    def unload(path: str) -> None:
        if path == "/admin/api/models" and len(omlx.chats) == 2:
            fast.loaded, omlx.on_request = False, None

    omlx.on_request = unload

    assert start(model=FAST).code == 0

    assert len(omlx.chats) == 5
    assert run("show").line("Samples") == "Samples 3 valid"


def test_a_load_within_a_sample_is_noticed_however_short(start, omlx, run, fast):
    omlx.load_s = 0.2  # oMLX does not report that

    def meanwhile(path: str) -> None:
        # Someone used the model with its default preset between two samples.
        if path == "/admin/api/models" and len(omlx.chats) == 2:
            fast.variant, omlx.on_request = "", None

    omlx.on_request = meanwhile

    assert start(model=FAST).code == 0

    shown = run("show")
    assert shown.line("Samples") == "Samples 3 valid, 1 invalid"
    assert "the engine loaded a model within it" in shown.out


def test_a_preset_that_is_gone_is_not_tested_with_other_settings(start, omlx, run, fast):
    omlx.fallback = QWEN

    def meanwhile() -> str:
        fast.profiles = {}
        return "y"

    assert start(model=FAST, answer=meanwhile).code == 1

    assert run("show").line("Failed") == f"Failed {QWEN} has no preset fast any more"
    assert omlx.chats == []


def test_the_summary_tells_not_measured_from_no_median(start, omlx, run):
    omlx.leaves_out = {"completion_tokens"}

    start(models=[QWEN, GEMMA])

    assert re.search(r"[\d,.]+ not measured 3 unverified$", summary(run("show"))[1])


# What is stored


def test_results_from_before_presets_and_skipped_tests_are_kept(start, run, tmp_path):
    start()
    to_layout(3, tmp_path / "data" / "modelknots.db")

    shown = run("show")

    assert shown.code == 0, shown.err
    assert shown.line("Samples") == "Samples 3 valid"
    assert re.match(r"Load 0\.\d\d s ", shown.line("Load"))
    assert start(models=[QWEN, GEMMA]).code == 0
