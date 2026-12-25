"""How much memory a model takes once it is loaded."""

import sqlite3
from contextlib import closing

import pytest
from conftest import to_layout
from past import Past, failed, past_run, skipped

QWEN = "Qwen3-30B-4bit"
GIB = 1024**3


def stored(tmp_path) -> list[int | None]:
    with closing(sqlite3.connect(tmp_path / "data" / "modelknots.db")) as db:
        return [size for (size,) in db.execute("SELECT memory_used_bytes FROM test ORDER BY id")]


def test_a_result_says_how_much_memory_the_model_used(start, omlx, run, tmp_path):
    omlx.models[0].memory_bytes = 5 * GIB

    assert start().code == 0

    assert run("show").line("Memory") == "Memory 5.0 GiB used by the model after its load"
    assert stored(tmp_path) == [5 * GIB]


def test_an_estimate_is_not_taken_for_a_measurement(start, omlx, run, tmp_path):
    omlx.models[0].memory_bytes = None

    assert start().code == 0

    assert run("show").line("Memory") == "Memory used by the model unknown"
    assert stored(tmp_path) == [None]


def test_an_engine_that_does_not_tell_gives_none(start, omlx, run, tmp_path):
    omlx.models[0].file_bytes = None

    assert start().code == 0

    assert run("show").line("Memory") == "Memory used by the model unknown"
    assert stored(tmp_path) == [None]


def test_the_size_of_the_files_is_known_without_it(start, omlx, run):
    omlx.models[0].tells_memory = False

    assert start().code == 0

    shown = run("show")
    assert shown.line("Memory") == "Memory used by the model unknown"
    assert " 2.0 GB at " in shown.line("Load")


def test_it_is_known_without_the_size_of_the_files(start, omlx, run):
    omlx.models[0].file_bytes = 0

    assert start().code == 0

    assert run("show").line("Memory") == "Memory 2.0 GiB used by the model after its load"


def test_each_model_has_its_own(start, omlx, tmp_path):
    omlx.models[1].memory_bytes = 7 * GIB

    assert start(models=(QWEN, "Gemma-4")).code == 0

    assert stored(tmp_path) == [2 * GIB, 7 * GIB]


def test_a_load_after_which_the_first_answer_failed_has_it_too(start, omlx, run):
    omlx.chat_fails = {1: "during"}

    assert start().code == 1

    assert run("show").line("Memory") == "Memory 2.0 GiB used by the model after its load"


def test_a_load_within_the_first_answer_has_it_too(start, omlx, run):
    omlx.models[0].profiles = {"fast": True}

    assert start(model=f"{QWEN}:fast").code == 0

    assert run("show").line("Memory") == "Memory 2.0 GiB used by the model after its load"


@pytest.mark.parametrize("test", [skipped(), failed(load_s=None, memory_used=None)])
def test_a_test_that_loaded_nothing_says_nothing_about_it(test, run, tmp_path, monkeypatch):
    past_run(test)

    assert not [line for line in run("show").out.splitlines() if line.startswith("Memory")]


def test_both_are_beside_each_other(run):
    past_run()
    past_run(Past(memory_used=4 * GIB))
    past_run(Past(memory_used=None))

    assert run("compare", "1", "2").line("Memory used") == "Memory used 3.0 GiB 4.0 GiB"
    assert run("compare", "1", "3").line("Memory used") == "Memory used 3.0 GiB unknown"


def test_a_result_from_before_this_was_recorded_stays_readable(run, tmp_path):
    past_run()
    to_layout(7, tmp_path / "data" / "modelknots.db")

    assert run("show").line("Memory") == "Memory used by the model unknown"
