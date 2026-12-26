"""`modelknots run <provider> <model>` and `modelknots show`: one model tested and stored."""

import _thread
import re
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fake_omlx import Model
from keeping import NAME, everything

from modelknots import measure

QWEN = "Qwen3-30B-4bit"
COMPLETE = [f"load {QWEN} with 0 loaded, 0 bytes", *[f"chat {QWEN}"] * 4, f"unload {QWEN}"]


def numbers(line: str) -> list[float]:
    return [float(found.replace(",", "")) for found in re.findall(r"\d[\d,]*\.\d+", line)]


def test_loads_the_model_and_takes_a_first_answer_and_three_samples(start, omlx, run):
    result = start()

    assert result.code == 0, result.err
    assert omlx.log == COMPLETE
    shown = run("show")
    assert shown.code == 0
    assert shown.line("Engine") == "Engine oMLX 0.8.9, through studio"
    assert shown.line("Model") == f"Model {QWEN}, default preset"
    assert shown.line("Tokens") == "Tokens 1,000 in, 512 out"
    assert "Median of 3" in shown.out
    assert shown.out in result.out


# Before the start


def test_only_reads_until_the_user_confirms_and_names_what_it_will_unload(start, omlx):
    omlx.models[1].loaded = omlx.models[2].loaded = True

    def look_around() -> str:
        assert {method for method, _ in omlx.received} == {"GET"}
        return "y"

    result = start(answer=look_around)

    assert start.asked == 1
    assert result.line("Unloads") == "Unloads Gemma-4, Phi-5"
    assert omlx.log == ["unload Gemma-4", "unload Phi-5", *COMPLETE]


def end_of_input() -> str:
    raise EOFError


@pytest.mark.parametrize("answer", ["n", "", "what", end_of_input])
def test_without_a_yes_nothing_happens_and_nothing_is_stored(start, omlx, run, answer):
    omlx.models[1].loaded = True

    assert start(answer=answer).code == 1

    assert {method for method, _ in omlx.received} == {"GET"}
    assert "no results" in run("show").err


@pytest.mark.parametrize("busy", [{"loaded": True, "running": 1}, {"loading": True},
                                  {"loaded": True, "waiting": 1},
                                  {"loaded": True, "preparing": True}])
def test_does_not_start_while_a_request_is_active(start, omlx, busy):
    omlx.models[1] = Model("Gemma-4", **busy)

    result = start()

    assert result.code == 1 and "Gemma-4" in result.err
    assert start.asked == 0
    assert omlx.log == []


def test_a_request_that_came_during_the_question_is_not_cut_off(start, omlx, run, monkeypatch):
    monkeypatch.setattr(measure, "BUSY_S", 0.05)

    def meanwhile() -> str:
        omlx.models[1].loaded, omlx.models[1].running = True, 1
        return "y"

    result = start(answer=meanwhile)

    assert result.code == 1
    assert omlx.log == []
    assert "Gemma-4 was still answering a request" in run("show").line("Skipped")


@pytest.mark.parametrize(
    ("model", "why"),
    [("Qwen4", "no model Qwen4"), ("Bge-Small", "embedding model")],
)
def test_a_model_that_cannot_be_tested_is_refused_before_the_question(start, omlx, model, why):
    omlx.models.append(Model("Bge-Small", "embedding"))

    result = start(model=model)

    assert result.code == 1 and why in result.err
    assert start.asked == 0


def test_a_skipped_model_that_can_chat_is_tested_when_named(start, omlx):
    omlx.models.append(Model("Odd OCR #3"))

    assert start(model="Odd OCR #3").line("Model") == "Model Odd OCR #3, default preset"


@pytest.mark.parametrize("content", [None, b"", b" \n", b"\xff\xfe\x00"])
def test_a_prompt_that_cannot_be_used_is_refused_before_the_question(
    start, omlx, tmp_path, content
):
    (tmp_path / "prompt.txt").unlink()
    if content is not None:
        (tmp_path / "prompt.txt").write_bytes(content)

    result = start()

    assert result.code == 1 and "prompt.txt" in result.err
    assert start.asked == 0


def make_foreign(path):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE other (a)")
    db.close()


def make_newer(path):
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 99")
    db.close()


@pytest.mark.parametrize(
    ("make", "why"),
    [
        (lambda path: path.write_bytes(b"not a database, but long enough to look at" * 50), "r.db"),
        (make_foreign, "not a results file"),
        (make_newer, "newer"),
        (lambda path: path.mkdir(), "r.db"),
    ],
)
def test_a_results_file_that_cannot_be_used_stops_the_run_before_anything_is_unloaded(
    start, omlx, tmp_path, make, why
):
    make(tmp_path / "r.db")

    result = start("--results", "r.db")

    assert result.code == 1 and why in result.err
    assert omlx.log == []


# Making room


def test_loads_only_when_the_memory_is_free_again(start, omlx):
    omlx.models[0].loaded = omlx.models[1].loaded = True
    omlx.unload_s = 0.2

    assert start().code == 0

    assert omlx.log == [f"unload {QWEN}", "unload Gemma-4", *COMPLETE]


def test_never_unloads_a_model_that_began_to_answer(start, omlx, run, monkeypatch):
    monkeypatch.setattr(measure, "BUSY_S", 0.05)
    omlx.models[1].loaded = omlx.models[2].loaded = True
    omlx.on_unload = lambda: setattr(omlx.models[2], "running", 1)

    result = start()

    assert result.code == 1
    assert omlx.log == ["unload Gemma-4"]
    assert "Phi-5 was left loaded, because it is answering a request or still loading" in result.out
    assert "Phi-5 was still answering a request" in run("show").line("Skipped")


def test_looks_for_requests_last_before_each_unload(start, omlx):
    omlx.models[1].loaded = omlx.models[2].loaded = True

    assert start().code == 0

    before = [
        earlier
        for earlier, (method, path) in zip(omlx.received, omlx.received[1:], strict=False)
        if path.endswith("/unload")
    ]
    assert before == [("GET", "/admin/api/activity")] * 3


def test_unloads_a_model_again_that_came_back_during_the_final_unloading(
    start, omlx, monkeypatch
):
    monkeypatch.setattr(measure, "ASK_AGAIN_S", 0.05)

    def comes_back(path: str) -> None:
        if path == "/health" and omlx.log == COMPLETE:
            omlx.models[0].loaded = True

    omlx.on_request = comes_back

    result = start()

    assert result.code == 0
    assert omlx.log[: len(COMPLETE) + 1] == [*COMPLETE, f"unload {QWEN}"]
    assert not omlx.models[0].loaded
    assert "note" not in result.out


def test_one_failed_look_does_not_leave_the_model_loaded(start, omlx):
    def fail_once(path: str) -> None:
        omlx.answers.clear()
        if path == "/admin/api/activity" and len(omlx.chats) == 4 and not fail_once.done:
            omlx.answers[path] = (500, b"")
            fail_once.done = True

    fail_once.done = False
    omlx.on_request = fail_once

    assert start().code == 0

    assert fail_once.done
    assert omlx.log == COMPLETE


def test_says_at_the_very_end_what_was_left_loaded(start, omlx, monkeypatch):
    monkeypatch.setattr(measure, "BUSY_S", 0.05)

    def meanwhile() -> None:
        omlx.models[1].loaded, omlx.models[1].running = True, 1

    omlx.on_unload = meanwhile

    result = start()

    assert result.code == 0
    assert "Gemma-4 was left loaded" in result.out.splitlines()[-1]


def test_waits_at_the_end_for_a_model_that_answers_someone_else(start, omlx):
    looks = []

    def meanwhile() -> None:
        omlx.models[1].loaded, omlx.models[1].running = True, 1
        omlx.on_unload, omlx.on_request = None, finishes

    def finishes(path: str) -> None:
        looks.append(path)
        if looks.count("/admin/api/activity") == 3:
            omlx.models[1].running = 0

    omlx.on_unload = meanwhile

    result = start()

    assert result.code == 0
    assert omlx.log == [*COMPLETE, "unload Gemma-4"]
    assert "left loaded" not in result.out


def test_memory_that_does_not_become_free_is_an_error(start, omlx, run, monkeypatch):
    monkeypatch.setattr(measure, "UNLOAD_S", 0.05)
    monkeypatch.setattr(measure, "BUSY_S", 0.05)
    omlx.lingering = 5

    assert start().code == 1

    assert "memory was not free" in run("show").line("Failed")
    assert omlx.log == []


def test_a_model_someone_else_loaded_first_has_no_load_time(start, omlx, run):
    def meanwhile() -> None:
        # After the last look before the load. The second one reads the memory limit.
        if omlx.received.count(("GET", "/health")) == 3:
            omlx.models[0].loaded, omlx.on_health = True, None

    omlx.on_health = meanwhile

    assert start().code == 1

    shown = run("show")
    assert "loaded by someone else" in shown.line("Failed")
    assert shown.line("Load") == "Load -"


# Measuring


def test_times_come_from_its_own_clock_and_add_up_to_end_to_end(start, omlx, run):
    omlx.load_s, omlx.reads_s, omlx.writes_s = 0.6, 0.2, 0.4

    # A busy computer takes long to pass on more tokens, and then the load is not the longest.
    assert start("--output-tokens", "16").code == 0

    shown = run("show")
    end_to_end = shown.out[shown.out.index("End to end") :].splitlines()[:4]
    [total], [load, *_], [first], [writing] = map(numbers, end_to_end)
    # A keepalive comes at once and the first token is reasoning. Neither may shift these.
    assert 0.6 <= load < 0.8
    assert 0.2 <= first < 0.6
    assert 0.4 <= writing < 0.6
    assert total == pytest.approx(load + first + writing, abs=0.05)
    assert ["longest" in line for line in end_to_end] == [False, True, False, False]


def test_finding_the_address_of_a_name_is_in_no_time(start, omlx, studio, run, monkeypatch):
    omlx.load_s = 0.1
    looked_up = socket.getaddrinfo

    def slowly(host, *more, **named):
        if host == "ai-01.example.lan":
            time.sleep(0.5)
            host = "127.0.0.1"
        return looked_up(host, *more, **named)

    monkeypatch.setattr(socket, "getaddrinfo", slowly)

    assert start(config=studio.replace("127.0.0.1", "ai-01.example.lan")).code == 0

    assert 0.1 <= numbers(run("show").line("End to end"))[0] < 0.4


def test_a_name_that_leads_elsewhere_by_now_is_looked_up_again(start, studio, monkeypatch):
    connect = socket.create_connection

    def only_by_name(address, *more, **named):
        if address[0] != "ai-01.example.lan":
            raise ConnectionRefusedError
        return connect(("127.0.0.1", address[1]), *more, **named)

    monkeypatch.setattr(socket, "create_connection", only_by_name)

    assert start(config=studio.replace("127.0.0.1", "ai-01.example.lan")).code == 0


def test_speeds_are_calculated_and_the_engines_own_stand_beside_them(start, omlx, run):
    omlx.reads_s, omlx.writes_s = 0.2, 0.4
    omlx.figures = {"prompt_tokens_per_second": 4321.0, "generation_tokens_per_second": 87.6}

    start()

    shown = run("show")
    prompt = numbers(shown.line("Prompt tokens/s"))
    generation = numbers(shown.line("Generation tokens/s"))
    first = numbers(shown.out.splitlines()[-1])
    # 1,000 tokens in at least 0.2 s, and the 511 after the first in at least 0.4 s. How much longer
    # it takes depends on how busy the computer is.
    assert prompt[:2] == pytest.approx([1_000 / seconds for seconds in first[:2]], rel=0.03)
    assert all(0 < speed <= 5_000 for speed in prompt[:4])
    assert all(0 < speed <= 1_277.5 for speed in generation[:4])
    assert prompt[4] == 4321.0
    assert generation[4] == 87.6


def test_shows_the_first_answer_apart_from_the_median_and_spread(start, omlx, run):
    reading = iter([0.1, 0.5, 0.2, 0])
    omlx.reads_s = 0.8
    omlx.on_chat = lambda number: setattr(omlx, "reads_s", next(reading))
    omlx.figures = {"time_to_first_token": 7.5}

    start()

    line = run("show").out.splitlines()[-1]
    first, middle, lowest, highest, engine = numbers(line)
    assert line.startswith("Time to first token")
    assert first >= 0.8
    assert 0.1 <= lowest < 0.2 <= middle < 0.5 <= highest < 0.8
    assert engine == 7.5


def test_every_answer_reads_the_same_prompt_without_the_cache_at_temperature_0(start, omlx):
    start("--output-tokens", "64")

    assert len(omlx.chats) == 4
    for chat in omlx.chats:
        assert chat["messages"] == [{"role": "user", "content": "It was a dark night.\n"}]
        assert chat["temperature"] == 0
        assert chat["max_tokens"] == 64
        assert chat["ignore_eos"] is True
        assert chat["headers"]["X-oMLX-Cache"] == "off"


# What is stored


def test_the_prompt_has_the_same_fingerprint_with_windows_line_ends(start, run, tmp_path):
    start()
    (tmp_path / "prompt.txt").write_bytes(b"It was a dark night.\r\n")
    start()

    for number in ("1", "2"):
        line = run("show", number).line("Prompt prompt.txt,")
        assert line == "Prompt prompt.txt, 512 tokens out, sha256 3d07b758d688"


def test_the_answers_can_be_read(start, run):
    start("--output-tokens", "3")

    shown = run("show", "--answers")

    assert shown.out.count("r0") == 4
    assert shown.out.count("w1 w2") == 4
    assert "w1 w2" not in run("show").out


def test_an_answer_may_hold_any_character(start, omlx, run):
    omlx.separator = "\u2028\u2029\x85\r é"

    assert start("--output-tokens", "3").code == 0

    assert f"w1{omlx.separator}w2" in run("show", "--answers").out


@pytest.mark.parametrize("number", ["99999999999999999999", "1", "0", "-1", "x"])
def test_numbers_that_cannot_be(start, omlx, run, number):
    with pytest.raises(SystemExit):
        start("--output-tokens", number)
    assert start.asked == 0
    if number != "1":
        with pytest.raises(SystemExit):
            run("show", number)


def test_shows_the_latest_run_or_the_one_with_that_number(start, run):
    start()
    start(model="Gemma-4")

    assert run("show").line("Model") == "Model Gemma-4, default preset"
    assert run("show", "1").line("Model") == f"Model {QWEN}, default preset"
    assert "no run 3" in run("show", "3").err


def test_the_results_file_can_be_elsewhere(start, run):
    start("--results", "other/place.db")

    assert run("show", "--results", "other/place.db").code == 0
    assert f"no results in {NAME}" in run("show").err


# When it goes wrong


@pytest.mark.parametrize(
    ("fails", "why", "speeds"),
    [
        ({"load_fails": {QWEN: (507, "Not enough memory")}}, "Not enough memory", None),
        ({"chat_fails": {1: "before"}}, "Prompt too long", None),
        ({"chat_fails": {1: "during"}}, "Metal ran out of memory for Bearer (key)", None),
        ({"chat_fails": {3: "during"}}, "Metal ran out of memory", "Median of 1"),
        ({"chat_fails": {4: "cut"}}, "broke off", "Median of 2"),
    ],
)
def test_a_failed_test_is_stored_with_its_error_and_the_next_one_works(
    start, omlx, run, fails, why, speeds
):
    for name, value in fails.items():
        setattr(omlx, name, value)

    failed = start()

    assert failed.code == 1 and why in failed.out, failed.err
    shown = run("show")
    assert why in shown.line("Failed")
    assert (speeds in shown.out) if speeds else ("Median" not in shown.out)
    assert not any(model.loaded for model in omlx.models)

    omlx.load_fails, omlx.chat_fails, omlx.log = {}, {}, []
    assert start().code == 0
    assert omlx.log == COMPLETE
    assert why in run("show", "1").line("Failed")


@pytest.mark.parametrize("during", ["load", "answer"])
def test_an_interrupted_test_is_stored_and_everything_is_unloaded(start, omlx, run, during):
    omlx.load_s = omlx.writes_s = 0.1
    if during == "load":
        omlx.on_load = _thread.interrupt_main
    else:
        omlx.on_chat = lambda number: _thread.interrupt_main() if number == 2 else None

    assert start().code == 1

    shown = run("show")
    assert shown.line("Failed") == "Failed interrupted"
    assert ("Median of 0" in shown.out) == (during == "answer")
    assert not any(model.loaded or model.loading for model in omlx.models)


def test_a_test_that_was_killed_keeps_what_it_had(start, omlx, run, studio, tmp_path):
    start(answer="n")  # writes the config file
    command = "import sys; from modelknots.cli import main; sys.exit(main(sys.argv[1:]))"
    process = subprocess.Popen(
        [sys.executable, "-c", command, "run", "studio", QWEN, "--prompt", "prompt.txt"],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )

    def kill(number: int) -> None:
        if number == 3:
            process.kill()
            # Otherwise it may still get this answer and store it.
            process.wait(timeout=20)

    omlx.on_chat = kill
    process.communicate(b"y\n", timeout=20)

    shown = run("show")
    assert shown.line("Failed") == "Failed it never came to an end"
    assert "Median of 1" in shown.out


def test_the_key_is_in_no_file(start, omlx, tmp_path):
    omlx.chat_fails = {2: "during"}
    start()
    omlx.chat_fails = {}
    start()

    assert "Qwen3-30B-4bit" in everything(tmp_path) and omlx.key not in everything(tmp_path)
    for path in filter(Path.is_file, tmp_path.rglob("*")):
        assert omlx.key.encode() not in path.read_bytes()
