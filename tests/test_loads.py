"""How fast a model was loaded, and whether its files came from memory."""

import re
import sqlite3
from contextlib import closing

import pytest
from conftest import to_layout

QWEN, GEMMA = "Qwen3-30B-4bit", "Gemma-4"
SLOW = 0.1
"""GB per second. Every load of the simulated oMLX is faster than such an SSD, however busy the
computer is."""
UNKNOWN = "cannot tell whether from memory"


@pytest.fixture
def with_ssd(studio):
    """The config file, with this read speed of the SSD in GB per second."""
    return lambda speed: f"{studio}    ssd_read_gb_per_s: {speed}\n"


@pytest.fixture(autouse=True)
def half_a_second(omlx):
    """For 2 GB, so a load has at most 4 GB/s, and more than `SLOW` unless it takes 20 seconds."""
    omlx.load_s = 0.5


def numbers(line: str) -> list[float]:
    return [float(number) for number in re.findall(r"\d+\.\d+", line)]


def query(tmp_path, sql: str) -> list[tuple]:
    with closing(sqlite3.connect(tmp_path / "data" / "modelknots.db")) as db:
        return db.execute(sql).fetchall()


# Its size and speed


def test_a_load_has_the_size_of_the_model_and_its_speed(start, run, with_ssd):
    assert start(config=with_ssd(5)).code == 0

    load = run("show").line("Load")

    assert re.fullmatch(
        r"Load \S+ s longest, 2\.0 GB at \S+ GB/s, not loaded when the run began", load
    )
    seconds, size, speed = numbers(load)
    assert seconds >= 0.5
    assert speed == pytest.approx(2 / seconds, rel=0.02)
    assert size == 2


def test_the_speed_is_stored_for_queries(start, run, with_ssd, tmp_path):
    start(config=with_ssd(5))

    [(size, load_s, speed, ssd)] = query(
        tmp_path,
        "SELECT loaded_bytes, sample.load_s, sample.load_bytes_per_s, ssd_bytes_per_s "
        "FROM sample JOIN test ON test.id = test_id JOIN run ON run.id = run_id "
        "WHERE number = 0",
    )
    assert (size, ssd) == (2_000_000_000, 5_000_000_000)
    assert speed == pytest.approx(size / load_s)


def test_a_gguf_file_has_the_size_that_oMLX_reports(start, omlx, run, with_ssd):
    omlx.models[0].gguf = True

    start(config=with_ssd(5))

    assert " 2.0 GB at " in run("show").line("Load")


def test_what_stays_on_the_ssd_does_not_count(start, omlx, run, with_ssd, tmp_path):
    # By its whole size, the load would be faster than the SSD.
    omlx.models[0].offloads_bytes = 1_600_000_000

    start(config=with_ssd(1))

    load = run("show").line("Load")
    assert " 0.4 GB at 0." in load
    assert "from memory" not in load
    [(size,)] = query(tmp_path, "SELECT loaded_bytes FROM test")
    assert size == pytest.approx(400_000_000, abs=2)


def test_a_part_that_is_left_out_never_makes_a_load_look_faster(
    start, omlx, run, with_ssd, tmp_path
):
    # For example the one that sees images.
    omlx.models[0].loads_bytes = 1_900_000_000

    start(config=with_ssd(5))

    [(size,)] = query(tmp_path, "SELECT loaded_bytes FROM test")
    assert 1_890_000_000 < size <= 1_900_000_000


def test_a_load_after_which_the_first_answer_failed_has_size_speed_and_mark(
    start, omlx, run, with_ssd, tmp_path
):
    omlx.chat_fails = {1: "during"}

    assert start(config=with_ssd(SLOW)).code == 1

    load = run("show").line("Load")
    assert " 2.0 GB at " in load
    assert "from memory, since the SSD reads 0.10 GB/s" in load
    [(size, load_s, speed)] = query(
        tmp_path, "SELECT loaded_bytes, load_s, load_bytes_per_s FROM test"
    )
    assert speed == pytest.approx(size / load_s)


def test_a_load_within_the_first_answer_has_size_speed_and_mark(start, omlx, run, with_ssd):
    omlx.models[0].profiles = {"fast": True}
    omlx.reports_loads_over_s, omlx.digits = 0.1, 4

    start(model=f"{QWEN}:fast", config=with_ssd(SLOW))

    load = run("show").line("Load")
    assert "reported by oMLX, 2.0 GB at " in load
    assert "from memory" in load


# From memory


def test_a_load_faster_than_the_ssd_came_from_memory(start, run, with_ssd):
    start(config=with_ssd(SLOW))

    assert run("show").line("Load").endswith(
        " GB/s, from memory, since the SSD reads 0.10 GB/s, not loaded when the run began"
    )


def test_a_result_keeps_the_speed_that_was_set_for_it(start, run, with_ssd):
    start(config=with_ssd(SLOW))
    start(config=with_ssd(5))

    assert "from memory" in run("show", "1").line("Load")
    assert "from memory" not in run("show", "2").line("Load")


def test_without_the_ssds_speed_it_cannot_be_told(start, run):
    start()

    load = run("show").line("Load")
    assert " 2.0 GB at " in load
    assert load.endswith(f"{UNKNOWN}: ssd_read_gb_per_s was not set for studio")


def test_without_the_models_size_it_cannot_be_told(start, omlx, run, with_ssd):
    omlx.models[0].file_bytes = None

    assert start(config=with_ssd(SLOW)).code == 0

    load = run("show").line("Load")
    assert " GB" not in load
    assert load.endswith(f"{UNKNOWN}: the size of the model is unknown")


def test_the_size_is_unknown_when_the_model_is_gone_after_its_load(start, omlx, run, with_ssd):
    def unload(path: str) -> None:
        if omlx.chats and path == "/v1/models/status":
            omlx.models[0].loaded = False

    omlx.chat_fails = {1: "during"}
    omlx.on_request = unload

    start(config=with_ssd(SLOW))

    assert run("show").line("Load").endswith(f"{UNKNOWN}: the size of the model is unknown")


def test_what_happens_to_the_model_after_the_first_answer_does_not_change_its_load(
    start, omlx, run, with_ssd
):
    def load_another_preset(path: str) -> None:
        if len(omlx.chats) == 4:
            omlx.models[0].loads_bytes = None

    omlx.models[0].loads_bytes = 400_000_000
    omlx.on_request = load_another_preset

    start(config=with_ssd(1))

    shown = run("show")
    assert "from memory" not in shown.line("Load")
    assert shown.line("Samples") == "Samples 3 valid"


def test_the_size_is_known_when_the_model_is_gone_at_the_end(start, omlx, run, with_ssd):
    def unload(path: str) -> None:
        if len(omlx.chats) == 4 and path == "/admin/api/global-settings":
            omlx.models[0].loaded = False

    omlx.on_request = unload

    start(config=with_ssd(5))

    assert " 2.0 GB at " in run("show").line("Load")


def test_a_load_that_was_not_measured_gets_no_mark(start, omlx, run, with_ssd):
    omlx.models[0].profiles = {"fast": True}

    start(model=f"{QWEN}:fast", config=with_ssd(SLOW))

    assert run("show").line("Load") == "Load not measured"


def test_a_load_that_failed_gets_no_mark(start, omlx, run, with_ssd):
    omlx.load_fails = {QWEN: (507, "Not enough memory")}

    start(config=with_ssd(SLOW))

    assert run("show").line("Load") == "Load -"


def test_the_summary_marks_an_end_to_end_time_with_a_load_from_memory(
    start, omlx, run, with_ssd
):
    omlx.models[1].file_bytes = 40_000_000

    start(models=[QWEN, GEMMA], config=with_ssd(SLOW))

    summary = run("show").out.partition("\nSummary ")[2].splitlines()
    assert re.search(r"default preset +\d\.\d\d s\* ", summary[2])
    assert re.search(r"default preset +\d\.\d\d s  ", summary[3])
    assert summary[4] == "  * with a load from memory"


def test_the_summary_explains_no_mark_that_it_does_not_use(start, run, with_ssd):
    start(models=[QWEN, GEMMA], config=with_ssd(5))

    assert "*" not in run("show").out


# Loaded before


def test_says_whether_the_model_was_loaded_when_the_run_began(start, omlx, run, with_ssd):
    omlx.models[1].loaded = True

    start(models=[QWEN, GEMMA], config=with_ssd(5))

    ends = [line.rpartition(", ")[2] for line in run("show").out.splitlines() if "GB/s" in line]
    assert ends == ["not loaded when the run began", "loaded when the run began"]


def test_the_run_begins_when_the_user_has_confirmed_it(start, omlx, run, with_ssd):
    def confirm_late() -> str:
        omlx.models[0].loaded = True
        return "y"

    start(answer=confirm_late, config=with_ssd(5))

    assert run("show").line("Load").endswith(", loaded when the run began")
    assert "not loaded" not in run("show").line("Load")


# Older results


def test_older_results_say_that_it_cannot_be_told(start, run, with_ssd, tmp_path):
    start(config=with_ssd(SLOW))
    to_layout(5, tmp_path / "data" / "modelknots.db")

    shown = run("show")

    assert shown.code == 0, shown.err
    assert re.fullmatch(
        rf"Load \S+ s longest, {UNKNOWN}: the size of the model is unknown", shown.line("Load")
    )
    assert start(config=with_ssd(SLOW)).code == 0
