"""The configuration of each test: what is stored of it, its fingerprint, and what becomes of a test
during which it changed."""

import _thread
import re

import pytest
from conftest import to_layout
from fake_omlx import SECRETS

QWEN = "Qwen3-30B-4bit"


def fingerprint(run, number: int) -> str:
    return run("show", str(number)).line("Config").split()[2]


# What is stored


def test_the_configuration_is_stored_with_the_test_and_can_be_shown(start, omlx, run):
    omlx.models[0].saved = {
        "dflash_enabled": True, "dflash_draft_model": "Qwen3-30B-DFlash", "enable_thinking": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }

    assert start().code == 0
    omlx.models[0].saved = None

    shown = run("show", "--configuration")
    # Settings of the model
    assert shown.line("dflash_enabled") == "dflash_enabled on"
    assert shown.line("dflash_draft_model") == "dflash_draft_model Qwen3-30B-DFlash"
    assert shown.line("enable_thinking") == "enable_thinking off"
    assert shown.line("chat_template_kwargs") == 'chat_template_kwargs {"reasoning_effort": "low"}'
    # What the engine decided itself
    assert shown.line("engine_type") == "engine_type batched"
    assert shown.line("model_type") == "model_type llm"
    assert shown.line("model_context_length") == "model_context_length 131072"
    # Engine-wide
    assert shown.line("memory.memory_guard_tier") == "memory.memory_guard_tier balanced"
    assert shown.line("scheduler.prefill_priority") == "scheduler.prefill_priority context"
    assert shown.line("cache.hot_cache_max_size") == "cache.hot_cache_max_size 0"
    assert shown.line("sampling.top_p") == "sampling.top_p 0.95"
    assert shown.line("server.burst_decode_mode") == "server.burst_decode_mode balanced"
    # The request
    assert shown.line("temperature") == "temperature 0"
    assert shown.line("ignore_eos") == "ignore_eos on"
    assert shown.line("X-oMLX-Cache") == "X-oMLX-Cache off"
    # The host
    assert shown.line("chip") == "chip M3 Ultra"
    assert shown.line("gpu_cores") == "gpu_cores 80"
    assert shown.line("memory_gb") == "memory_gb 512"
    assert shown.line("Memory limit") == "Memory limit 96.0 GiB before the test"


def test_the_settings_of_the_model_are_in_every_result_and_the_rest_on_request(start, omlx, run):
    omlx.models[0].saved = {"max_context_window": 65536, "dflash_enabled": True}

    result = start()

    shown = run("show")
    assert shown.line("Settings") == "Settings max_context_window 65536, dflash_enabled on"
    assert re.fullmatch(r"Config sha256 [0-9a-f]{12} \(all of it: --configuration\)",
                        shown.line("Config"))
    assert "chip" not in shown.out
    assert shown.out in result.out


def test_no_secret_reaches_the_results_or_the_output(start, omlx, run, tmp_path):
    omlx.models[0].saved = {
        "dflash_enabled": True,
        "description": "ask for text-in-the-description",
        "external_api_key": "text-of-an-unknown-setting",
        "chat_template_kwargs": {"reasoning_effort": "low", "token": "text-for-the-template"},
    }

    result = start()
    shown = run("show", "--configuration", "--answers")

    assert result.code == shown.code == 0
    kept = [path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()]
    kept += [text.encode() for text in (result.out, result.err, shown.out, shown.err)]
    assert any(b"Ultra" in text for text in kept)
    for secret in (*SECRETS.values(), "text-in-the-description", "text-of-an-unknown-setting",
                   "text-for-the-template", omlx.key, "/Users/someone"):
        assert not any(secret.encode() in text for text in kept), secret


def test_nothing_saved_is_something_else_than_could_not_be_read(start, omlx, run):
    start()
    omlx.models[0].saved = {"is_favorite": True}
    start()
    omlx.models[0].saved = "a form nobody knows"
    start()

    assert run("show", "1").line("Settings") == "Settings nothing saved for this model"
    assert run("show", "2").line("Settings") == "Settings none that affects the speed"
    third = run("show", "3")
    assert third.line("Settings").startswith("Settings could not be read: studio at http")
    assert third.line("Config").startswith("Config no fingerprint")
    # What the engine decided is in the same answer and could still be read.
    assert run("show", "3", "--configuration").line("engine_type") == "engine_type batched"


def test_a_test_goes_on_when_the_engine_wide_settings_cannot_be_read(start, omlx, run):
    omlx.answers["/admin/api/global-settings"] = (500, b"")

    assert start().code == 0

    shown = run("show", "--configuration")
    assert shown.line("could not be read:").endswith("global-settings with status 500")
    assert shown.line("Settings") == "Settings nothing saved for this model"
    assert shown.line("Config").startswith("Config no fingerprint")
    assert shown.line("Samples") == "Samples 3 unverified, used because none is valid"
    assert "nobody could tell whether the settings stayed the same" in shown.out


def test_what_the_engine_decides_at_the_load_is_stored(start, omlx, run):
    omlx.models[0].saved = {"dflash_enabled": True}
    omlx.models[0].loads_as = "vlm"
    omlx.models[0].drafter_error = (
        "DFlash is off because its draft model failed to load:\n request 1"
    )

    assert start().code == 0

    shown = run("show", "--configuration")
    assert shown.line("Samples") == "Samples 3 valid"
    assert shown.line("engine_type") == "engine_type vlm"
    assert shown.line("Note") == (
        "Note DFlash is off because its draft model failed to load: request 1"
    )


def test_a_part_of_the_model_on_the_ssd_is_only_a_note(start, omlx, run):
    start()
    omlx.models[0].offload_forced = True
    start()

    # The list goes by the memory that is free at the moment, and the load does not.
    assert fingerprint(run, 1) == fingerprint(run, 2)
    assert run("show", "2").line("Note") == (
        "Note a part of the model may have been read from the SSD during the answers, which is "
        "slower: oMLX reported qwen4_ple_ssd_offload_forced"
    )


def test_the_settings_of_splash_are_stored_for_a_model_it_serves(start, omlx, run):
    start()
    omlx.models[0].saved = {"external_engine": "splash"}
    omlx.chats.clear()
    change_during(omlx, 4, lambda: setattr(
        omlx, "engine_wide", {"integrations": {"splash_kv_format": "bf16"}}
    ))
    start()

    assert "splash" not in run("show", "1", "--configuration").out
    shown = run("show", "2", "--configuration")
    assert shown.line("integrations.splash_kv_format") == "integrations.splash_kv_format int8"
    assert shown.line("All:") == (
        "All: invalid, integrations.splash_kv_format changed from int8 to bf16 during the test"
    )


def test_the_memory_limit_is_the_one_before_the_test_and_may_change(start, omlx, run):
    omlx.on_chat = lambda number: setattr(omlx, "memory_limit", 1024**3)

    assert start().code == 0

    shown = run("show", "--configuration")
    assert shown.line("Memory limit") == "Memory limit 96.0 GiB before the test"
    assert shown.line("Samples") == "Samples 3 valid"


def test_a_missing_memory_limit_is_not_shown_as_zero(start, omlx, run):
    omlx.memory_limit = 0

    start()

    assert run("show", "--configuration").line("Memory limit") == "Memory limit not reported"


# The fingerprint


def test_the_fingerprint_stays_the_same_when_nothing_changed(start, run):
    start()
    start()
    start(model="Gemma-4")

    assert fingerprint(run, 1) == fingerprint(run, 2) == fingerprint(run, 3)


@pytest.mark.parametrize(
    "saved",
    [
        {"dflash_enabled": True},
        {"mtp_enabled": True},
        {"max_context_window": 65536},
        {"enable_thinking": False},
        {"lora_adapter": "adapters/tone"},
        {"force_sampling": True, "temperature": 0.6},
        {"setting_of_a_later_version": True},
        {"text_of_a_later_version": "fast"},
    ],
    ids=lambda saved: next(iter(saved)),
)
def test_a_setting_that_affects_speed_changes_the_fingerprint(start, omlx, run, saved):
    start()
    omlx.models[0].saved = saved
    start()

    assert fingerprint(run, 1) != fingerprint(run, 2)


def test_an_engine_wide_setting_changes_the_fingerprint(start, omlx, run):
    start()
    omlx.engine_wide = {"scheduler": {"prefill_priority": "speed"}}
    start()

    assert fingerprint(run, 1) != fingerprint(run, 2)


@pytest.mark.parametrize(
    "saved",
    [
        {"is_favorite": True},
        {"display_name": "The quick one", "model_alias": "quick", "description": "For chats"},
        {"is_pinned": True, "is_default": True, "is_hidden": True, "ttl_seconds": 600},
        {"dflash_enabled": False, "dflash_block_size": 8, "dflash_draft_quant_enabled": False},
        {"turboquant_kv_bits": 8, "turboquant_skip_last": False},
        {"temperature": 0.6, "max_tokens": 4096},
    ],
    ids=["favourite", "names", "management", "part of what is off", "KV format that is off",
         "what the request says itself"],
)
def test_what_makes_no_difference_leaves_the_fingerprint(start, omlx, run, saved):
    start()
    omlx.models[0].saved = saved
    start()

    assert fingerprint(run, 1) == fingerprint(run, 2)


@pytest.mark.parametrize(
    ("feature", "detail"),
    [
        ("dflash_enabled", {"dflash_draft_quant_enabled": False}),
        # The draft model is quantized unless someone switched that off.
        ("dflash_enabled", {"dflash_draft_quant_weight_bits": 8}),
        ("turboquant_kv_enabled", {"turboquant_skip_last": False}),
        ("qwen35_ane_prefill_enabled", {"qwen35_ane_prefill_gdn": False}),
    ],
)
def test_details_of_a_feature_count_while_it_is_on(start, omlx, run, feature, detail):
    omlx.models[0].saved = {feature: True}
    start()
    omlx.models[0].saved = {feature: True} | detail
    start()

    assert fingerprint(run, 1) != fingerprint(run, 2)
    assert next(iter(detail)) in run("show", "2").line("Settings")


def test_the_engines_temperature_counts_only_when_it_is_used(start, omlx, run):
    for saved in (None, {"force_sampling": True}):
        omlx.models[0].saved = saved
        for temperature in (1.0, 0.7):
            omlx.engine_wide = {"sampling": {"temperature": temperature}}
            start()

    assert fingerprint(run, 1) == fingerprint(run, 2)
    assert fingerprint(run, 3) != fingerprint(run, 4)


def test_a_draft_model_that_failed_counts_and_the_words_of_its_error_do_not(start, omlx, run):
    failed = "DFlash is off because its draft model failed to load: request"
    omlx.models[0].saved = {"dflash_enabled": True}
    for error in (None, f"{failed} 1", f"{failed} 2"):
        omlx.models[0].drafter_error = error
        start()

    assert fingerprint(run, 1) != fingerprint(run, 2) == fingerprint(run, 3)


# A change during the test


def change_during(omlx, number: int, change) -> None:
    omlx.on_chat = lambda current: change() if current == number else None


@pytest.mark.parametrize(
    ("before", "change", "why"),
    [
        (None, {"dflash_enabled": True}, "dflash_enabled changed from not set to on"),
        ({"dflash_enabled": True}, {"dflash_enabled": False},
         "dflash_enabled changed from on to off"),
        ({"text_of_a_later_version": "a"}, {"text_of_a_later_version": "b"},
         "text_of_a_later_version changed from (text, sha256"),
    ],
)
def test_a_setting_that_changed_during_the_test_makes_its_results_invalid(
    start, omlx, run, before, change, why
):
    omlx.models[0].saved = before
    change_during(omlx, 4, lambda: setattr(omlx.models[0], "saved", change))

    result = start()

    assert result.code == 0
    shown = run("show")
    assert shown.line("Samples") == "Samples 3 invalid, so there is no median"
    assert shown.line("All:").startswith(f"All: invalid, {why}")
    assert shown.line("All:").endswith("during the test")
    assert shown.line("End to end").endswith(" s invalid")
    # The configuration the test began with is the one that stays.
    assert ("dflash_enabled on" in shown.line("Settings")) == bool(
        before and before.get("dflash_enabled")
    )


def test_an_engine_wide_setting_that_changed_is_named_too(start, omlx, run):
    change_during(omlx, 2, lambda: setattr(
        omlx, "engine_wide", {"scheduler": {"prefill_priority": "speed"}}
    ))

    start()

    assert run("show").line("All:") == (
        "All: invalid, scheduler.prefill_priority changed from context to speed during the test"
    )


def test_a_change_stands_beside_what_was_already_wrong(start, omlx, run):
    omlx.stops_at = {2: 3}
    change_during(omlx, 4, lambda: setattr(omlx.models[0], "saved", {"mtp_enabled": True}))

    start("--output-tokens", "8")

    assert run("show").line("Sample 1:") == (
        "Sample 1: invalid, 3 tokens came out instead of 8, "
        "mtp_enabled changed from not set to on during the test"
    )


def test_marking_a_model_as_a_favourite_during_the_test_does_no_harm(start, omlx, run):
    change_during(omlx, 2, lambda: setattr(omlx.models[0], "saved", {"is_favorite": True}))

    start()

    assert run("show").line("Samples") == "Samples 3 valid"


def test_a_change_is_noticed_when_the_test_fails(start, omlx, run):
    omlx.chat_fails = {4: "during"}
    change_during(omlx, 3, lambda: setattr(omlx.models[0], "saved", {"mtp_enabled": True}))

    assert start().code == 1

    shown = run("show")
    assert "Metal ran out of memory" in shown.line("Failed")
    assert shown.line("Samples") == "Samples 2 invalid, so there is no median"


def test_samples_are_unverified_when_the_second_reading_is_interrupted(start, omlx, run):
    def interrupt(path: str) -> None:
        if path == "/admin/api/device-info" and len(omlx.chats) == 4:
            omlx.on_request = None
            _thread.interrupt_main()

    omlx.on_request = interrupt

    assert start().code == 1

    shown = run("show")
    assert shown.line("Failed") == "Failed interrupted"
    assert shown.line("All:") == (
        "All: unverified, nobody could tell whether the settings stayed the same"
    )


@pytest.mark.parametrize("end", ["changed", "cannot be read"])
def test_what_the_engine_decided_is_kept_whatever_became_of_the_settings(start, omlx, run, end):
    omlx.models[0].saved = {"dflash_enabled": True}
    omlx.models[0].drafter_error = "DFlash is off because its draft model failed to load: why"
    if end == "changed":
        change_during(omlx, 4, lambda: setattr(omlx.models[0], "saved", None))
    else:
        change_during(omlx, 4, lambda: omlx.answers.update(
            {"/admin/api/global-settings": (500, b"")}
        ))

    start()

    shown = run("show")
    assert shown.line("Note") == "Note DFlash is off because its draft model failed to load: why"
    assert shown.line("Settings") == "Settings dflash_enabled on"
    assert shown.line("Config").startswith("Config sha256")


def test_samples_are_unverified_when_the_settings_cannot_be_read_again(start, omlx, run):
    change_during(omlx, 4, lambda: omlx.answers.update(
        {"/admin/api/global-settings": (500, b"")}
    ))

    assert start().code == 0

    shown = run("show", "--configuration")
    assert shown.line("All:") == (
        "All: unverified, nobody could tell whether the settings stayed the same"
    )
    assert shown.line("scheduler.prefill_priority") == "scheduler.prefill_priority context"


def test_what_the_engine_decided_before_the_load_is_no_substitute(start, omlx, run):
    # It cannot say yet that the draft model failed.
    omlx.models[0].drafter_error = "DFlash is off because its draft model failed to load: why"
    models, looked = "/admin/api/models", []

    def fail_second_reading(path: str) -> None:
        if len(omlx.chats) == 4:
            if path == models and "/admin/api/activity" in looked:
                omlx.answers[models] = (500, b"")
            elif path == "/admin/api/global-settings":
                omlx.answers.pop(models, None)
                omlx.on_request = None
            looked.append(path)

    omlx.on_request = fail_second_reading

    assert start().code == 0

    shown = run("show", "--configuration")
    assert shown.line("could not be read:").endswith("/admin/api/models with status 500")
    assert shown.line("Settings") == "Settings nothing saved for this model"
    assert shown.line("Config").startswith("Config no fingerprint")
    assert shown.line("Samples") == "Samples 3 unverified, used because none is valid"


# The temperature


@pytest.mark.parametrize(
    ("saved", "used"),
    [
        ({"force_sampling": True, "temperature": 0.6}, "0.6"),
        ({"force_sampling": True}, "1"),
        ({"force_sampling": True, "temperature": 0.0}, None),
        ({"temperature": 0.6}, None),
        (None, None),
    ],
    ids=["its own", "the engine's", "its own is 0", "not forced", "nothing saved"],
)
def test_a_result_at_another_temperature_is_marked(start, omlx, run, saved, used):
    omlx.models[0].saved = saved

    start()

    shown = run("show")
    if used:
        assert shown.line("Note") == (
            f"Note not a temperature 0 run: oMLX used its own temperature ({used}), "
            "because force_sampling is on for this model"
        )
    else:
        assert "Note" not in shown.out


def test_an_ocr_model_has_a_temperature_of_0_of_its_own(start, omlx, run):
    omlx.models[0].saved, omlx.models[0].config_type = {"force_sampling": True}, "dots_ocr"

    start()

    assert "Note" not in run("show").out


def test_the_mark_is_there_when_the_engines_temperature_is_not_known(start, omlx, run):
    omlx.models[0].saved = {"force_sampling": True}
    omlx.answers["/admin/api/global-settings"] = (500, b"")

    start()

    assert run("show").line("Note") == (
        "Note not a temperature 0 run: oMLX used its own temperature, "
        "because force_sampling is on for this model"
    )


# Results from before the configuration was recorded


def test_older_results_say_that_it_was_not_recorded(start, run, tmp_path):
    start()
    to_layout(2, tmp_path / "data" / "modelknots.db")

    shown = run("show", "1", "--configuration")

    assert shown.code == 0, shown.err
    assert shown.line("Settings") == "Settings not recorded"
    assert shown.line("Samples") == "Samples 3 valid"
    assert start().code == 0
    assert run("show").line("Settings") == "Settings nothing saved for this model"
