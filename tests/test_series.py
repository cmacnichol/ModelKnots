"""Following one series through time."""

import re
from dataclasses import replace

import pytest
from conftest import Result
from past import (
    GEMMA,
    INVALID,
    NEW,
    OLD,
    QWEN,
    UNVERIFIED,
    Past,
    artifact,
    failed,
    past_run,
    seen,
    skipped,
    with_notes,
    with_settings,
)

from modelknots.configuration import Part
from modelknots.judging import VALID


@pytest.fixture
def series(run):
    def series(test: str = QWEN) -> Result:
        result = run("series", test)
        assert result.code == 0, result.err
        return result

    return series


def rows(shown: Result) -> list[str]:
    """What is in the table, with single spaces: the tests, and the changes between them."""
    lines = shown.out[shown.out.index("\n  Run ") :].strip("\n").splitlines()
    return [re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d", "DATE", " ".join(line.split())) for line in lines]


def runs(shown: Result) -> list[int]:
    return [int(row.split()[0]) for row in rows(shown)[1:] if row[0].isdecimal()]


# What it shows


def test_a_series_shows_its_tests_in_order_of_time(run, series):
    past_run()
    past_run(Past(load_s=2, reading_s=(0.5, 0.25, 0.25, 0.25), prompt_tokens=1_234))

    shown = series()

    assert shown.under("Series") == [f"{QWEN}, default preset, through studio"]
    assert shown.under("Prompt")[0].startswith("night.txt, 512 tokens out, sha256 ")
    assert shown.under("Model") == ["mlx-community/Qwen3-30B-4bit, 4bit"]
    assert rows(shown) == [
        "Run Started tokens tokens/s tokens/s first token Load End to end Samples",
        "1 DATE 1,000 2,000.0 511.0 0.50 s 1.50 s 3.30 s 3 valid",
        "2 DATE 1,234 4,936.0 511.0 0.25 s 2.00 s 3.60 s 3 valid",
    ]


def test_a_load_from_memory_is_left_out_and_the_end_to_end_time_marked(run, series):
    past_run()
    past_run(Past(load_s=0.25))  # 3 GB, at 12 GB per second

    shown = series()

    assert rows(shown)[1:] == [
        "1 DATE 1,000 2,000.0 511.0 0.50 s 1.50 s 3.30 s 3 valid",
        "2 DATE 1,000 2,000.0 511.0 0.50 s from memory 2.05 s* 3 valid",
        "* with a load from memory",
    ]


def test_a_load_that_may_have_come_from_memory_is_named(run, series):
    past_run()
    past_run(ssd_bytes_per_s=None)
    past_run(failed(load_s=1), ssd_bytes_per_s=None)
    past_run(Past(error="it was unloaded", load_s=0.25))
    past_run(Past(loaded_bytes=None))

    shown = series()

    assert shown.under("Unknown") == [
        "whether the load came from memory in runs 2, 5", "decisions of the engine in runs 3, 4"
    ]
    assert "*" not in shown.out


def test_each_change_is_marked_where_it_happened(run, series):
    more = with_settings(model={"max_context_window": 131072})
    past_run()
    past_run(version="0.9.0")
    past_run(Past(artifact=artifact(revision=NEW)), version="0.9.0")
    past_run(Past(artifact=artifact(revision=NEW)), version="0.9.0")
    past_run(Past(artifact=artifact(revision=NEW), configuration=more), version="0.9.0")

    shown = series()

    assert [row for row in rows(shown)[1:] if not row.startswith(("1 ", "2 "))] == [
        "Change: engine version from 0.8.9 to 0.9.0",
        f"Change: revision from {OLD[:12]} to {NEW[:12]}",
        *[row for row in rows(shown) if row.startswith(("3 ", "4 "))],
        "Change: max_context_window from 65536 to 131072",
        rows(shown)[-1],
    ]
    assert runs(shown) == [1, 2, 3, 4, 5]


def test_several_changes_at_once_and_one_that_is_taken_back(run, series):
    past_run()
    past_run(
        Past(configuration=with_settings(host={"chip": "M4 Max"})),
        version="0.9.0", address="http://192.0.2.20:8000",
    )
    past_run()

    found = rows(series())

    assert found[2:5] == [
        "Change: address from http://ai-01.example.lan:8000 to http://192.0.2.20:8000",
        "Change: engine version from 0.8.9 to 0.9.0",
        "Change: chip from M3 Ultra to M4 Max",
    ]
    assert found[7] == "Change: engine version from 0.9.0 to 0.8.9"


def test_a_change_is_found_after_a_test_for_which_it_was_unknown(run, series):
    past_run()
    past_run(Past(artifact=None, configuration=None), version=None)
    past_run(Past(artifact=artifact(revision=NEW)), version="0.9.0")
    past_run(Past(artifact=artifact(revision=NEW)), version="0.9.0")

    shown = series()

    assert [row.startswith("Change") for row in rows(shown)[1:]] == [
        False, False, True, True, False, False
    ]
    assert shown.under("Unknown") == [
        "engine version in run 2",
        "artifact in run 2",
        "configuration in run 2",
    ]


def test_other_models_on_the_host_are_a_change(run, series):
    past_run()
    past_run(Past(host_before=seen(), host_after=seen()))
    past_run(Past(host_before=seen(), host_after=seen("phi-4")))
    past_run(Past(host_before=seen(), host_after=seen(problem="Berth did not answer")))
    past_run(Past(host_before=seen("phi-4"), host_after=seen("phi-4")))

    shown = series()

    changes = [row for row in rows(shown) if row.startswith("Change")]
    assert changes == ["Change: other models on the host from none to phi-4 in llama-server"]
    assert runs(shown) == [1, 2, 3, 4, 5]
    assert shown.under("Unknown") == ["other models on the host in runs 1, 4"]


def test_what_is_never_known_is_said_once(run, series):
    for _ in range(3):
        past_run(Past(artifact=artifact(revision=None)))

    shown = series()

    assert shown.under("Unknown") == ["revision in runs 1, 2, 3"]
    assert "Change" not in shown.out


def test_a_note_is_shown_where_it_begins_and_ends(run, series):
    note = "a part of the model may have been read from the SSD"
    past_run()
    past_run(Past(configuration=with_notes(note)))
    past_run(Past(configuration=with_notes(note)))
    past_run()

    found = rows(series())

    assert [row for row in found if "SSD" in row] == [f"Note: {note}", f"No longer: {note}"]
    assert [found.index(f"Note: {note}"), found.index(f"No longer: {note}")] == [2, 5]


@pytest.mark.parametrize(
    "between",
    [Past(configuration=None), failed(), Past(configuration=replace(
        with_settings(), decided=Part(problem="no answer")
    ))],
    ids=["no configuration", "failed", "not read"],
)
def test_a_note_has_not_ended_where_nobody_could_tell(run, series, between):
    note = "a part of the model may have been read from the SSD"
    past_run(Past(configuration=with_notes(note)))
    past_run(between)
    past_run(Past(configuration=with_notes(note)))
    past_run(between)
    past_run()

    found = [row for row in rows(series()) if "SSD" in row or row[0].isdigit()]

    assert [row.partition(" ")[0] for row in found] == ["Note:", "1", "2", "3", "4", "No", "5"]


def test_tests_that_failed_or_were_skipped_are_listed(run, series):
    past_run()
    past_run(skipped(), version="0.9.0")
    past_run(failed(), version="0.9.0")
    past_run(version="0.9.0")

    shown = series()

    assert rows(shown)[2:5] == [
        "2 DATE skipped: Phi-5 was still in use after 5 minutes",
        "Change: engine version from 0.8.9 to 0.9.0",
        "3 DATE failed: no memory",
    ]
    assert runs(shown) == [1, 2, 3, 4]
    assert shown.under("Unknown") == ["decisions of the engine in run 3"]


def test_invalid_results_have_no_figures_and_unverified_ones_are_marked(run, series):
    past_run(Past(verdicts=(INVALID,) * 4))
    past_run(Past(verdicts=(UNVERIFIED,) * 4))
    past_run(Past(verdicts=(INVALID, VALID, VALID, INVALID)))

    assert rows(series())[1:] == [
        "1 DATE - - - - - - 3 invalid, first answer invalid",
        "2 DATE 1,000 2,000.0 511.0 0.50 s 1.50 s 3.30 s 3 unverified, first answer unverified",
        "3 DATE 1,000 2,000.0 511.0 0.50 s - - 2 valid, 1 invalid, first answer invalid",
    ]


def test_a_load_time_of_the_engine_is_marked_in_the_series(run, series):
    past_run(Past(preset="fast", holds_load=True, load_s=1.25, figures={"load_s": 1.25}))

    assert " 1.25 s by oMLX " in rows(series(f"{QWEN}:fast"))[1]


def test_a_series_fits_into_a_window_of_usual_width(run, series):
    past_run()

    assert max(len(line) for line in series().out.splitlines()) <= 120


# Which tests belong to it


def test_what_the_user_chose_makes_a_series(run, series):
    past_run(Past(), Past(preset="fast"), Past(GEMMA, artifact=None))
    past_run(provider="laptop")
    past_run(prompt="Another text.")
    past_run(output_tokens=256)
    past_run()

    shown = series()

    assert runs(shown) == [1, 5]
    assert shown.under("Left out") == [
        "3 tests of this model and preset with another provider, prompt, output length or name, "
        "in runs 2, 3, 4"
    ]
    assert runs(series(f"{QWEN}:fast")) == [1]
    assert "Left out" not in series(f"{QWEN}:fast").out


def test_a_run_tells_which_series_is_meant(run, series):
    past_run()
    past_run(provider="laptop")
    past_run(prompt="Another text.")

    assert runs(series()) == [3]
    assert runs(series(f"1/{QWEN}")) == [1]
    laptop = series(f"2/{QWEN}")
    assert runs(laptop) == [2]
    assert laptop.under("Series") == [f"{QWEN}, default preset, through laptop"]


def test_a_series_follows_the_model_to_another_name(run, series):
    past_run(Past("Old-name", artifact=None))
    past_run(Past("Old-name"))
    past_run(Past(QWEN))
    past_run(Past(QWEN, artifact=None))

    for name in ("3/" + QWEN, "2/Old-name"):
        shown = series(name)
        assert runs(shown) == [1, 2, 3, 4]
        assert "Change: name in the engine from Old-name to Qwen3-30B-4bit" in rows(shown)


def test_a_name_that_stands_for_other_settings_is_a_choice(run, series):
    past_run(Past("Qwen"), provider_type="llama-server", engine="llama-server")
    past_run(Past("Qwen-one-slot"), provider_type="llama-server", engine="llama-server")
    past_run(Past("Qwen"), provider_type="llama-server", engine="llama-server")

    assert runs(series("Qwen")) == [1, 3]
    assert runs(series("Qwen-one-slot")) == [2]
    compared = run("compare", "1", "2")
    assert compared.line("Only in the first").startswith("Only in the first Qwen, ")
    assert compared.line("Only in the second").startswith("Only in the second Qwen-one-slot, ")
    assert run("compare", "1/Qwen", "2/Qwen-one-slot").code == 0


def test_a_name_in_another_provider_says_nothing_about_this_one(run, series):
    past_run(Past("local-model", artifact=None))
    past_run(Past("local-model"), provider="laptop")
    past_run()

    assert runs(series()) == [3]


def test_another_model_that_had_the_name_is_left_out_and_counted(run, series):
    past_run(Past(artifact=artifact("someone/Qwen3-30B-4bit")))
    past_run()

    assert runs(series()) == [2]
    assert series().under("Left out") == ["1 test of another model under this name, in run 1"]
    assert runs(series(f"1/{QWEN}")) == [1]


@pytest.mark.parametrize("latest", [Past(artifact=None), skipped()])
def test_a_test_of_unknown_source_belongs_to_the_model_that_had_its_name_last(
    run, series, latest
):
    past_run(Past("Old-name", artifact=None))
    past_run(Past("Old-name"), Past(QWEN, artifact=artifact(quantization="8bit")))
    past_run()
    past_run(latest)

    shown = series()

    assert runs(shown) == [1, 2, 3, 4]
    assert shown.under("Model") == ["mlx-community/Qwen3-30B-4bit, 4bit"]
    assert "quantization from" not in shown.out


def test_a_model_whose_source_was_never_known_goes_by_its_name(run, series):
    past_run(Past(artifact=None))
    past_run(Past(artifact=None))

    shown = series()

    assert shown.under("Model") == [f"goes by its name in oMLX, {QWEN}"]
    assert runs(shown) == [1, 2]


def test_a_model_that_a_run_holds_under_two_names_is_in_it_once(run, series):
    smaller = with_settings(model={"max_context_window": 1024})
    copy = Past("A-copy", configuration=smaller, writing_s=(2, 2, 2, 2))
    for _ in range(3):
        past_run(copy, Past(writing_s=(1, 1, 1, 1)))

    for name, speed in ((QWEN, " 511.0 "), ("A-copy", " 255.5 ")):
        shown = series(name)

        assert runs(shown) == [1, 2, 3]
        assert "Change" not in shown.out
        assert shown.under("Left out")[0].startswith("3 tests of this model and preset with ")
        assert [speed in row for row in rows(shown)] == [False, True, True, True]


@pytest.mark.parametrize(
    ("test", "why"),
    [
        ("Qwen4", "no run has a test Qwen4"),
        (f"1/{GEMMA}", f"run 1 has no test {GEMMA}. It has: {QWEN}"),
        (f"9/{QWEN}", "there is no run 9"),
        ("1", "name a test, such as 1/NAME or 1/NAME:PRESET"),
    ],
)
def test_a_series_that_does_not_exist(run, test, why):
    past_run()

    result = run("series", test)

    assert (result.code, result.out) == (1, "")
    assert why in result.err


def test_a_series_of_real_runs(start, omlx, series):
    start()
    omlx.models[0].saved = {"max_context_window": 65536}
    start()

    shown = series()

    assert rows(shown)[2] == "Change: max_context_window from not set to 65536"
    assert shown.under("Unknown") == [
        "artifact in runs 1, 2", "whether the load came from memory in runs 1, 2"
    ]
