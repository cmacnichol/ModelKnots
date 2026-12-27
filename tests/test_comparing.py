"""Comparing two runs or two tests."""

import re
from dataclasses import replace

import pytest
from conftest import Result, to_layout
from keeping import NAME
from past import (
    CONFIGURATION,
    GEMMA,
    INVALID,
    NEW,
    OLD,
    PHI,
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

from modelknots.berth import HostCheck
from modelknots.configuration import Part
from modelknots.judging import VALID

NO_CLEAR_DIFFERENCE = "no clear difference"


@pytest.fixture
def compare(run):
    def compare(first="1", second="2") -> Result:
        result = run("compare", str(first), str(second))
        assert result.code == 0, result.err
        return result

    return compare


def about(shown: Result, test: str) -> Result:
    """The part of the output about this one pair."""
    parts = shown.out.partition("\n\nSummary ")[0].split("\n\nModel     ")
    [part] = [part for part in parts if part.startswith(test)]
    return Result(shown.code, f"Model     {part}", shown.err)


# Faster or slower


def test_a_test_whose_samples_are_all_faster_is_faster(run, compare):
    past_run(Past(reading_s=(0.7, 0.50, 0.52, 0.51), writing_s=(1.1, 1.00, 1.02, 1.01)))
    past_run(Past(reading_s=(0.7, 0.40, 0.42, 0.41), writing_s=(1.1, 1.10, 1.12, 1.11)))

    shown = compare()

    assert shown.line("Prompt tokens/s") == "Prompt tokens/s 1,960.8 2,439.0 24.4% faster"
    assert shown.line("Generation tokens/s") == "Generation tokens/s 505.9 460.4 9.0% slower"
    assert shown.line("Time to first token") == "Time to first token 0.51 s 0.41 s 19.6% faster"
    assert shown.line("1,923.1") == "1,923.1 to 2,000.0 2,381.0 to 2,500.0"


def test_the_order_in_which_the_runs_are_named_counts(run, compare):
    past_run(Past(reading_s=(0.7, 0.50, 0.52, 0.51)))
    past_run(Past(reading_s=(0.7, 0.40, 0.42, 0.41)))

    shown = compare(2, 1)

    assert shown.under("First")[0].startswith("run 2, ")
    assert shown.line("Prompt tokens/s") == "Prompt tokens/s 2,439.0 1,960.8 19.6% slower"
    assert shown.line("Time to first token").endswith("24.4% slower")


@pytest.mark.parametrize("nearest", [0.5, 0.515, 0.52])
def test_samples_that_overlap_or_touch_show_no_clear_difference(run, compare, nearest):
    past_run(Past(reading_s=(0.7, 0.50, 0.51, 0.52)))
    past_run(Past(reading_s=(0.7, 0.90, nearest, 0.80)))

    for shown in (compare(1, 2), compare(2, 1)):
        assert shown.line("Prompt tokens/s").endswith(NO_CLEAR_DIFFERENCE)
        assert shown.line("Time to first token").endswith(NO_CLEAR_DIFFERENCE)


def test_a_very_small_difference_is_not_shown_as_none(run, compare):
    past_run(Past(reading_s=(0.7, 0.5, 0.5, 0.5)))
    past_run(Past(reading_s=(0.7, 0.4999, 0.4999, 0.4999)))

    assert compare().line("Prompt tokens/s").endswith("less than 0.1% faster")


def test_the_first_answers_make_no_difference_to_the_speeds(run, compare):
    past_run(Past(reading_s=(0.1, 0.5, 0.5, 0.5), writing_s=(9, 1, 1, 1)))
    past_run(Past(reading_s=(9, 0.375, 0.375, 0.375), writing_s=(0.1, 1, 1, 1)))

    shown = compare()

    assert shown.line("Prompt tokens/s").endswith("33.3% faster")
    assert shown.line("Generation tokens/s").endswith(NO_CLEAR_DIFFERENCE)
    assert shown.line("Time to first token").endswith("25.0% faster")


def test_two_samples_are_too_few_for_a_verdict(run, compare):
    past_run(Past(verdicts=(VALID, VALID, INVALID, VALID)))
    past_run(Past(reading_s=(0.7, 0.1, 0.1, 0.1)))

    shown = compare()

    assert shown.line("Prompt tokens/s").endswith(
        f"{NO_CLEAR_DIFFERENCE}, too few samples in the first"
    )
    assert shown.line("Samples") == "Samples 2 valid, 1 invalid 3 valid"


def test_unverified_samples_are_compared_and_marked(run, compare):
    past_run()
    past_run(Past(reading_s=(0.7, 0.375, 0.375, 0.375), verdicts=(UNVERIFIED,) * 4))

    shown = compare()

    assert shown.line("Prompt tokens/s").endswith("33.3% faster, unverified")
    assert shown.line("Generation tokens/s").endswith("no clear difference, unverified")
    assert shown.line("Samples") == "Samples 3 valid 3 unverified"
    assert shown.line("First answer") == "First answer valid unverified"


def test_an_invalid_result_is_not_compared(run, compare):
    past_run()
    past_run(Past(reading_s=(0.7, 0.1, 0.1, 0.1), verdicts=(VALID, INVALID, INVALID, INVALID)))

    shown = compare()

    assert shown.line("Not compared") == (
        "Not compared because every sample of the second is invalid. `modelknots show 2` says why"
    )
    assert "tokens/s" not in shown.out


@pytest.mark.parametrize(
    ("test", "why"),
    [
        (failed(), "the first failed: no memory"),
        (skipped(), "the first was skipped: Phi-5 was still in use after 5 minutes"),
        (
            Past(reading_s=(0.7, 0.5), writing_s=(1, 1), verdicts=(VALID, VALID), error="gone"),
            "the first failed: gone",
        ),
    ],
)
def test_a_test_that_failed_or_was_skipped_is_not_compared(run, compare, test, why):
    past_run(test)
    past_run()

    shown = compare()

    assert shown.line("Not compared") == f"Not compared because {why}"
    assert "tokens/s" not in shown.out


def test_what_was_not_measured_has_no_verdict(run, compare):
    past_run(Past(output_tokens=None, verdicts=(UNVERIFIED,) * 4))
    past_run()

    shown = compare()

    assert shown.line("Generation tokens/s") == "Generation tokens/s not measured 511.0"
    assert shown.line("Prompt tokens/s").endswith("no clear difference, unverified")


# What has no verdict


def test_load_and_end_to_end_times_are_shown_without_a_verdict(run, compare):
    past_run(Past(load_s=9))
    past_run(Past(load_s=1))

    shown = compare()

    assert shown.line("Load") == "Load 9.00 s 1.00 s"
    assert shown.line("End to end") == "End to end 10.80 s 2.80 s"


def test_a_load_from_memory_is_left_out_and_the_end_to_end_time_marked(run, compare):
    past_run()
    past_run(Past(load_s=0.25))  # 3 GB, at 12 GB per second

    shown = compare()
    assert shown.line("Load") == "Load 1.50 s from memory"
    assert shown.line("End to end") == (
        "End to end 3.30 s 2.05 s with a load from memory in the second"
    )
    assert "Unknown" not in shown.out

    assert compare(2, 1).line("Load") == "Load from memory 1.50 s"
    assert compare(2, 1).line("End to end").endswith(" with a load from memory in the first")

    past_run(Past(load_s=0.25))
    assert compare(2, 3).line("Load") == "Load from memory from memory"
    assert compare(2, 3).line("End to end").endswith(" with a load from memory in both")


def test_a_load_that_may_have_come_from_memory_is_named(run, compare):
    past_run(ssd_bytes_per_s=None)
    past_run()
    past_run(Past(loaded_bytes=None))
    what = "whether the load came from memory"

    assert compare().line("Load") == "Load 1.50 s 1.50 s"
    assert compare().under("Unknown") == [f"in the first: {what}"]
    assert compare(1, 3).under("Unknown") == [f"in both: {what}"]


def test_a_load_that_was_not_measured_may_have_come_from_memory(run, compare):
    # oMLX does not report a short one, but the end-to-end time holds it.
    past_run()
    past_run(Past(load_s=None, holds_load=True, reading_s=(1.5, 0.5, 0.5, 0.5)))

    shown = compare()

    assert shown.line("Load") == "Load 1.50 s not measured"
    assert shown.under("Unknown") == ["in the second: whether the load came from memory"]


def test_different_speeds_of_the_ssd_are_named(run, compare):
    past_run(ssd_bytes_per_s=1e9)
    past_run(ssd_bytes_per_s=7.4e9)

    shown = compare()

    assert shown.line("Load") == "Load from memory 1.50 s"
    assert shown.under("Differs")[0] == "read speed of the SSD from 1 GB/s to 7.4 GB/s"


def test_another_speed_of_the_ssd_is_not_named_when_it_changes_nothing(run, compare):
    # Each load is at 2 GB/s. No two measurements of an SSD are quite the same.
    past_run(ssd_bytes_per_s=12.5e9)
    past_run(ssd_bytes_per_s=14e9)

    assert compare().under("Differs") == ["nothing that is known"]


def test_the_load_before_an_invalid_first_answer_is_neither_marked_nor_unknown(run, compare):
    past_run()
    past_run(Past(verdicts=(INVALID, VALID, VALID, VALID)), ssd_bytes_per_s=None)
    past_run(Past(verdicts=(INVALID, VALID, VALID, VALID), load_s=0.25))

    for number in (2, 3):
        shown = compare(1, number)
        assert "Unknown" not in shown.out
        assert "from memory" not in shown.out


def test_a_load_time_of_the_engine_is_marked_as_such(run, compare):
    past_run()
    of_preset = {"load_s": None, "holds_load": True, "reading_s": (2.7, 0.5, 0.5, 0.5)}
    past_run(Past(**of_preset | {"load_s": 2.0}, figures={"load_s": 2.0}))
    past_run(Past(**of_preset))

    assert compare().line("Load") == "Load 1.50 s 2.00 s by oMLX"
    assert compare(1, 3).line("Load") == "Load 1.50 s not measured"
    assert compare(1, 3).line("End to end") == "End to end 3.30 s 3.80 s"


def test_times_of_an_invalid_first_answer_are_not_shown(run, compare):
    past_run(Past(verdicts=(INVALID, VALID, VALID, VALID)))
    past_run()

    shown = compare()

    assert shown.line("Load") == "Load - 1.50 s"
    assert shown.line("End to end") == "End to end - 3.30 s"
    assert shown.line("First answer") == "First answer invalid valid"
    assert shown.line("Prompt tokens/s").endswith(NO_CLEAR_DIFFERENCE)


def test_the_number_of_prompt_tokens_is_beside_the_speeds(run, compare):
    past_run()
    past_run(Past(prompt_tokens=1_234))

    lines = [" ".join(line.split()) for line in compare().out.splitlines()]

    at = lines.index("Prompt tokens 1,000 1,234")
    assert lines[at + 1].startswith("Prompt tokens/s ")


def test_the_memory_limit_is_shown(run, compare):
    past_run()
    past_run(Past(memory_limit=88 * 1024**3))
    past_run(Past(memory_limit=None))

    assert compare().line("Memory limit") == "Memory limit 96.0 GiB 88.0 GiB"
    assert compare(1, 3).line("Memory limit") == "Memory limit 96.0 GiB not reported"


# What was different


def test_two_tests_alike(run, compare):
    past_run()
    past_run()

    shown = compare()

    assert shown.under("Differs") == ["nothing that is known"]
    assert "\nUnknown " not in shown.out
    assert "\nSummary " not in shown.out


def test_every_difference_is_named_with_both_values(run, compare):
    past_run()
    past_run(
        Past(
            artifact=artifact(revision=NEW),
            configuration=with_settings(
                model={"dflash_enabled": True},
                decided={"engine_type": "vlm"},
                engine_wide={"scheduler.prefill_priority": "speed"},
                request={"temperature": 0, "min_tokens": 512},
                host={"chip": "M4 Max"},
            ),
        ),
        provider="laptop",
        address="http://192.0.2.20:8000",
        version="0.9.0",
    )

    assert compare().under("Differs") == [
        "provider from studio to laptop",
        "address from http://ai-01.example.lan:8000 to http://192.0.2.20:8000",
        "engine version from 0.8.9 to 0.9.0",
        f"revision from {OLD[:12]} to {NEW[:12]}",
        "max_context_window from 65536 to not set",
        "dflash_enabled from not set to on",
        "engine_type from batched to vlm",
        "scheduler.prefill_priority from context to speed",
        "min_tokens from not set to 512",
        "chip from M3 Ultra to M4 Max",
    ]


def beside(before: HostCheck, after: HostCheck | None = None, **other) -> Past:
    return Past(host_before=before, host_after=after or before, **other)


def test_other_models_on_the_host_are_a_difference(run, compare):
    past_run(beside(seen()))
    past_run(beside(seen("phi-4"), seen("bge", "phi-4")))
    past_run(beside(seen("phi-4"), seen("phi-4", requests=2)))
    past_run(beside(seen("phi-4", phase="waiting", requests=1)))
    what = "other models on the host from"

    assert compare(1, 2).under("Differs") == [
        f"{what} none to bge in llama-server, phi-4 in llama-server"
    ]
    assert compare(3, 1).under("Differs") == [f"{what} phi-4 in llama-server (in use) to none"]
    # Without memory it has no part in the test.
    assert compare(1, 4).under("Differs") == ["nothing that is known"]


def test_the_same_model_loaded_twice_is_a_difference(run, compare):
    past_run(beside(seen("phi-4"), seen("phi-4")))
    past_run(beside(seen("phi-4"), seen("phi-4", "phi-4")))

    assert compare().under("Differs") == [
        "other models on the host from phi-4 in llama-server to 2 x phi-4 in llama-server"
    ]


def test_a_model_whose_use_nobody_knows_is_not_called_idle(run, compare):
    past_run(beside(seen("phi-4")))
    past_run(beside(seen("phi-4", requests=None)))

    assert compare().under("Differs") == [
        "other models on the host from phi-4 in llama-server to phi-4 in llama-server "
        "(use unknown)"
    ]


@pytest.mark.parametrize(
    "second",
    [
        Past(),
        beside(seen(problem="Berth did not answer")),
        beside(seen(), seen(problem="Berth did not answer")),
        beside(seen(unseen=("omlx",))),
        Past(host_before=seen()),
    ],
    ids=["without Berth", "not checked", "not checked after", "not everything seen", "killed"],
)
def test_a_host_that_only_one_test_has_seen_is_unknown_in_the_other(run, compare, second):
    past_run(beside(seen("phi-4")))
    past_run(second)

    shown = compare()

    assert shown.under("Differs") == ["nothing that is known"]
    assert shown.under("Unknown") == ["in the second: other models on the host"]


def test_a_host_that_no_test_has_seen_is_not_mentioned(run, compare):
    past_run()
    past_run()

    assert "host" not in compare().out


def test_a_setting_without_effect_is_no_difference(run, compare):
    past_run()
    pinned = replace(CONFIGURATION, model=Part({"max_context_window": 65536}, {"is_pinned": True}))
    past_run(Past(configuration=pinned))

    assert compare().under("Differs") == ["nothing that is known"]


def test_a_note_that_only_one_of_them_has_is_repeated(run, compare):
    both, one = "not a temperature 0 run", "a part of the model may have been read from the SSD"
    past_run(Past(configuration=with_notes(both)))
    past_run(Past(configuration=with_notes(both, one)))

    shown = compare()

    assert shown.under("Notes") == [f"in the second: {one}"]
    assert shown.under("Differs") == ["nothing that is known"]


def test_what_is_unknown_is_not_taken_for_the_same(run, compare):
    past_run(Past(artifact=None, configuration=None), version=None)
    past_run(
        Past(
            artifact=artifact(revision=None),
            configuration=replace(CONFIGURATION, engine_wide=Part(problem="status 500")),
        ),
        version=None,
    )

    shown = compare()

    assert shown.under("Differs") == ["nothing that is known"]
    assert shown.under("Unknown") == [
        "in both: engine version",
        "in the first: artifact, configuration",
        "in the second: revision, engine-wide settings",
    ]


def test_a_configuration_that_was_not_recorded_is_named_as_a_whole(run, compare):
    past_run(Past(configuration=None))
    past_run()

    assert compare().under("Unknown") == ["in the first: configuration"]


def test_an_artifact_that_is_unknown_is_named_as_a_whole(run, compare):
    past_run(Past(artifact=artifact(None, quantization=None, revision=None)))
    past_run()

    assert compare().under("Unknown") == ["in the first: artifact"]


@pytest.mark.parametrize("test", [failed(), Past(error="it was unloaded")])
def test_what_the_engine_decided_is_unknown_for_a_test_that_failed(run, compare, test):
    # Some of it is known only while the model is loaded, and it may not have been at the end.
    past_run(Past(configuration=with_settings(decided={"drafter_error": "no such file"})))
    past_run(test)

    shown = compare()

    assert "drafter_error" not in shown.out
    assert shown.under("Unknown") == ["in the second: decisions of the engine"]


def test_what_differs_for_every_model_is_said_once(run, compare):
    past_run(Past(), Past(GEMMA, artifact=None))
    past_run(Past(artifact=artifact(revision=NEW)), Past(GEMMA, artifact=None), version="0.9.0")

    shown = compare()

    assert shown.out.count("engine version from 0.8.9 to 0.9.0") == 1
    assert shown.out.index("engine version from") < shown.out.index("\nModel ")
    qwen, gemma = about(shown, QWEN), about(shown, GEMMA)
    assert qwen.under("Differs") == [f"revision from {OLD[:12]} to {NEW[:12]}"]
    assert gemma.under("Differs") == ["nothing else that is known"]
    assert gemma.under("Unknown") == ["in both: artifact"]


# Which tests belong together


def test_tests_are_paired_and_the_others_are_listed(run, compare):
    past_run(Past(), Past(preset="fast"), Past(GEMMA, artifact=None))
    past_run(
        Past(PHI, artifact=None),
        Past(preset="thinking"),
        Past(GEMMA, artifact=None, reading_s=(0.7, 0.375, 0.375, 0.375)),
        Past(),
    )

    shown = compare()

    assert re.findall(r"\nModel     (.+)", shown.out) == [
        f"{QWEN}, default preset", f"{GEMMA}, default preset"
    ]
    model = "(mlx-community/Qwen3-30B-4bit, 4bit)"
    assert shown.under("Only in the first") == [f"{QWEN}, fast preset {model}"]
    assert shown.under("Only in the second") == [
        f"{PHI}, default preset", f"{QWEN}, thinking preset {model}"
    ]
    summary = [" ".join(line.split()) for line in shown.out.partition("\nSummary ")[2].splitlines()]
    assert summary == [
        "2 compared",
        "Prompt tokens/s Generation tokens/s Time to first token Samples",
        f"{QWEN}, default preset {' '.join([NO_CLEAR_DIFFERENCE] * 3)} valid",
        f"{GEMMA}, default preset 33.3% faster {NO_CLEAR_DIFFERENCE} 25.0% faster valid",
    ]


def test_the_summary_marks_what_is_unverified_or_not_compared(run, compare):
    past_run(Past(), Past(GEMMA, artifact=None))
    past_run(Past(verdicts=(UNVERIFIED,) * 4), failed(GEMMA, artifact=None))

    summary = compare().out.partition("\nSummary ")[2].splitlines()

    assert summary[0].strip() == "1 compared, 1 not compared"
    assert summary[2].endswith(" unverified")
    assert summary[3].endswith(" not compared because the second failed: no memory")


def test_the_summary_says_when_there_were_too_few_samples(run, compare):
    past_run(Past(), Past(GEMMA, artifact=None))
    past_run(Past(verdicts=(VALID, VALID, INVALID, INVALID)), Past(GEMMA, artifact=None))

    summary = compare().out.partition("\nSummary ")[2].splitlines()

    assert summary[2].endswith(f"{NO_CLEAR_DIFFERENCE}   too few valid")
    assert summary[3].endswith(f"{NO_CLEAR_DIFFERENCE}   valid")


def test_a_model_is_recognised_by_its_source_under_another_name(run, compare):
    past_run(Past("Qwen-old-name"))
    past_run(Past("Another-copy"), Past(QWEN))

    shown = compare()

    assert shown.under("Differs") == ["name in the engine from Qwen-old-name to Another-copy"]
    assert shown.under("Only in the second")[0].startswith(f"{QWEN}, ")


def test_the_same_name_goes_before_another_name_of_the_same_model(run, compare):
    past_run(Past("Another-copy"), Past(QWEN))
    past_run(Past(QWEN))

    shown = compare()

    assert shown.line("Model") == f"Model {QWEN}, default preset"
    assert shown.under("Differs") == ["nothing that is known"]


@pytest.mark.parametrize(
    "other", [artifact("someone/Qwen3-30B-4bit"), artifact(quantization="8bit")]
)
def test_another_model_under_the_same_name_is_another_model(run, compare, other):
    past_run()
    past_run(Past(artifact=other))

    shown = compare()

    assert "\nModel " not in shown.out
    assert "mlx-community/Qwen3-30B-4bit, 4bit" in shown.under("Only in the first")[0]
    assert f"{other.repository}, {other.quantization}" in shown.under("Only in the second")[0]


@pytest.mark.parametrize("unknown", [None, artifact(None), artifact(quantization=None)])
def test_a_model_whose_source_is_unknown_once_is_recognised_by_its_name(run, compare, unknown):
    past_run(Past(artifact=unknown))
    past_run()

    shown = compare()

    assert shown.line("Model") == f"Model {QWEN}, default preset"
    assert shown.under("Unknown")


@pytest.mark.parametrize("other", [{"prompt": "Another text."}, {"output_tokens": 256}])
def test_tests_with_another_prompt_or_length_are_not_paired(run, compare, other):
    past_run()
    past_run(**other)

    shown = compare()

    assert "\nModel " not in shown.out
    assert shown.under("Only in the first")[0].startswith(QWEN)
    assert shown.under("Only in the second")[0].startswith(QWEN)
    assert shown.under("Prompt")[0].startswith("another prompt or output length, so no ")


def test_a_run_that_never_ended_is_marked(run, compare):
    past_run()
    past_run(ended=False)

    assert re.fullmatch(
        r"run 2, [-\d]+ [:\d]+, not ended, oMLX 0\.8\.9 through studio",
        compare().under("Second")[0],
    )


# Two tests by name


def test_two_presets_of_one_run_can_be_compared(run, compare):
    fast = with_settings(model={"max_context_window": 65536, "dflash_enabled": True})
    past_run(Past(), Past(preset="fast", configuration=fast, reading_s=(0.7, 0.375, 0.375, 0.375)))

    shown = compare(f"1/{QWEN}", f"1/{QWEN}:fast")

    assert shown.under("First")[0].startswith(f"{QWEN}, default preset, run 1, ")
    assert shown.under("Second")[0].startswith(f"{QWEN}, fast preset, run 1, ")
    assert shown.under("Differs") == [
        "preset from default to fast", "dflash_enabled from not set to on"
    ]
    assert shown.line("Prompt tokens/s").endswith("33.3% faster")
    assert "\nOnly in " not in shown.out


def test_a_test_without_a_run_is_the_latest_of_that_name(run, compare):
    past_run(Past(), Past(preset="fast"))
    past_run(Past(reading_s=(0.7, 0.375, 0.375, 0.375)))
    past_run(Past(GEMMA))

    shown = compare(f"{QWEN}:fast", QWEN)

    assert ", run 1, " in shown.under("First")[0]
    assert ", run 2, " in shown.under("Second")[0]


def test_a_whole_name_counts_before_a_name_with_a_preset(run, compare):
    past_run(Past("llama", preset="8b"), Past("llama:8b"), Past("org/llama"))

    shown = compare("1/llama:8b", "1/org/llama")
    assert shown.under("First")[0].startswith("llama:8b, default preset, ")
    assert shown.under("Second")[0].startswith("org/llama, default preset, ")
    assert compare("org/llama", "1/llama:8b:default").under("Second")[0].startswith("llama:8b,")


@pytest.mark.parametrize(
    ("first", "second", "why"),
    [
        ("1", "9", "there is no run 9"),
        ("1", "1", "the same run"),
        (QWEN, f"2/{QWEN}", "the same test"),
        ("1", f"1/{QWEN}", "two runs or two tests"),
        (f"9/{QWEN}", QWEN, "there is no run 9"),
        (f"1/{GEMMA}", QWEN, f"run 1 has no test {GEMMA}. It has: {QWEN}, {QWEN}:fast"),
        (GEMMA, QWEN, f"no run has a test {GEMMA}"),
        (f"1/{QWEN}", f"2/{QWEN}", "another prompt or output length"),
    ],
)
def test_what_cannot_be_compared_is_said(run, first, second, why):
    past_run(Past(), Past(preset="fast"))
    past_run(output_tokens=256)

    result = run("compare", first, second)

    assert result.code == 1
    assert result.err.startswith("error: ") and why in result.err
    assert result.out == ""


@pytest.mark.parametrize("name", ["", "3/", "0", "0/Qwen", "9999999999"])
def test_a_name_that_can_be_no_run_and_no_test(run, name):
    with pytest.raises(SystemExit) as stopped:
        run("compare", name, "1")

    assert stopped.value.code == 2


def test_without_any_results(run):
    result = run("compare", "1", "2")

    assert result.code == 1
    assert f"no results in {NAME} yet" in result.err


# With real runs


def test_two_runs_against_an_engine(start, run, omlx, compare):
    assert start().code == 0
    omlx.version = "0.9.0"
    omlx.models[0].saved = {"max_context_window": 65536}
    assert start().code == 0

    shown = compare()

    assert shown.under("Differs") == [
        "engine version from 0.8.9 to 0.9.0", "max_context_window from not set to 65536"
    ]
    assert shown.under("Unknown") == ["in both: artifact, whether the load came from memory"]
    assert shown.line("Samples") == "Samples 3 valid 3 valid"


def test_a_result_from_before_anything_was_recorded(start, run, compare, tmp_path):
    start()
    to_layout(2, tmp_path / "data" / "modelknots.db")
    start()

    assert compare().under("Unknown") == [
        "in both: artifact, whether the load came from memory",
        "in the first: configuration",
    ]
