"""`modelknots models <provider>`: what a provider offers."""

import io
import sys

from fake_omlx import Model


def test_lists_a_chat_model_and_the_engine_with_its_version(run, omlx, studio):
    omlx.models = [Model("Qwen3-30B-4bit")]

    result = run("models", "studio", config=studio)

    assert result.code == 0
    assert result.line("Provider") == f"Provider studio at {omlx.address}"
    assert result.line("Engine") == "Engine oMLX 0.8.9"
    assert result.line("Qwen3-30B-4bit") == "Qwen3-30B-4bit default"


def test_presets_are_the_default_and_the_profiles_exposed_as_models(run, omlx, studio):
    omlx.models = [
        Model("Qwen3-30B-4bit", profiles={"fast": True, "private": False, "thinking": True})
    ]

    result = run("models", "studio", config=studio)

    assert result.line("Qwen3-30B-4bit") == "Qwen3-30B-4bit default, fast, thinking"
    assert "private" not in result.out


def test_a_profile_called_default_is_not_the_default_preset(run, omlx, studio):
    omlx.models = [Model("Qwen3-30B-4bit", profiles={"default": True})]

    result = run("models", "studio", config=studio)

    assert result.line("Qwen3-30B-4bit") == "Qwen3-30B-4bit default, profile:default"


def test_a_name_the_console_cannot_show_does_not_stop_the_list(run, omlx, studio, monkeypatch):
    omlx.models = [Model("通义-7B"), Model("Qwen3-30B-4bit")]
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)

    assert run("models", "studio", config=studio).code == 0

    console.flush()
    printed = console.buffer.getvalue().decode("cp1252")
    assert "-7B" in printed and "Qwen3-30B-4bit" in printed


def test_models_that_do_not_chat_are_skipped_with_the_reason(run, omlx, studio):
    omlx.models = [
        Model("Qwen3-30B-4bit"),
        Model("Gemma-4-Vision", type="vlm", config_type="gemma4"),
        Model("Bge-Small", type="embedding", config_type="bert"),
        Model("Qwen3-Rerank", type="reranker"),
        Model("Whisper-Large", type="audio_stt", config_type="whisper"),
        Model("Qwen3-DFlash", helper=True),
        Model("Paddle-VL", type="vlm", config_type="paddleocr_vl"),
        Model("Something-New", type="hologram"),
    ]

    result = run("models", "studio", config=studio)

    chat, skipped = result.out.split("Skipped")
    assert "Qwen3-30B-4bit" in chat and "Gemma-4-Vision" in chat
    assert "Qwen3-30B-4bit" not in skipped and "Gemma-4-Vision" not in skipped
    assert result.line("Bge-Small") == "Bge-Small embedding model"
    assert result.line("Qwen3-Rerank") == "Qwen3-Rerank reranking model"
    assert result.line("Whisper-Large") == "Whisper-Large speech model"
    assert result.line("Qwen3-DFlash") == "Qwen3-DFlash draft model"
    assert result.line("Paddle-VL") == "Paddle-VL OCR model"
    assert result.line("Something-New") == "Something-New hologram model"


def test_ocr_and_image_models_the_engine_takes_for_chat_models_are_told_by_name(run, omlx, studio):
    omlx.models = [
        Model("OvisOCR3-mlx-8bit", type="vlm", config_type="ovis"),
        Model("Qwen-Image-Turbo-8bit"),
        Model("flux2-klein-4b-8bit"),
        Model("Imagine-7B"),
        Model("Mediocre-7B"),
        Model("Influx-7B"),
    ]

    result = run("models", "studio", config=studio)

    assert result.line("OvisOCR3-mlx-8bit") == "OvisOCR3-mlx-8bit OCR model, by its name"
    assert result.line("Qwen-Image-Turbo-8bit") == "Qwen-Image-Turbo-8bit image model, by its name"
    assert result.line("flux2-klein-4b-8bit") == "flux2-klein-4b-8bit image model, by its name"
    for name in ("Imagine-7B", "Mediocre-7B", "Influx-7B"):
        assert result.line(name) == f"{name} default"


def test_the_user_can_name_models_to_skip(run, omlx, studio):
    omlx.models = [Model("Qwen3-30B-4bit"), Model("Huge-Model"), Model("Bge-Small", "embedding")]

    result = run(
        "models", "studio", config=studio + "    skip: [Huge-Model, Bge-Small, Hgue-Model]\n"
    )

    assert result.line("Huge-Model") == "Huge-Model named under skip in the config file"
    assert result.line("Bge-Small") == "Bge-Small embedding model"
    assert result.line("Qwen3-30B-4bit") == "Qwen3-30B-4bit default"
    assert result.line("note: skip") == "note: skip names Hgue-Model, which studio does not have"


def test_shows_what_is_loaded_whatever_kind_of_model_it_is(run, omlx, studio):
    omlx.models = [
        Model("Qwen3-30B-4bit", loaded=True),
        Model("Gemma-4", loading=True),
        Model("Bge-Small", "embedding", loaded=True),
        Model("Idle-Model"),
    ]

    result = run("models", "studio", config=studio)

    assert result.line("Loaded") == "Loaded Qwen3-30B-4bit, Gemma-4 (still loading), Bge-Small"


def test_the_built_in_document_converter_is_not_a_loaded_model(run, omlx, studio):
    omlx.models = [Model("Qwen3-30B-4bit")]
    omlx.markitdown = True

    result = run("models", "studio", config=studio)

    assert result.line("Loaded") == "Loaded nothing"
    assert result.line("markitdown") == "markitdown built-in tool, not a model"


def test_shows_the_active_requests_by_model(run, omlx, studio):
    omlx.models = [
        Model("Qwen3-30B-4bit", loaded=True, running=1, waiting=2),
        Model("Gemma-4", loaded=True, running=1),
        Model("Idle-Model", loaded=True),
    ]

    result = run("models", "studio", config=studio)

    assert result.line("Active") == (
        "Active Qwen3-30B-4bit (1 running, 2 waiting), Gemma-4 (1 running, 0 waiting)"
    )


def test_shows_a_request_that_is_still_being_prepared(run, omlx, studio):
    omlx.models = [Model("Qwen3-30B-4bit", loaded=True, preparing=True)]

    result = run("models", "studio", config=studio)

    assert result.line("Active") == "Active Qwen3-30B-4bit (preparing a request)"


def test_says_when_no_request_is_active(run, omlx, studio):
    omlx.models = [Model("Qwen3-30B-4bit", loaded=True)]

    assert run("models", "studio", config=studio).line("Active") == "Active no requests"


def test_a_provider_without_chat_models_says_so(run, omlx, studio):
    omlx.models = [Model("Bge-Small", "embedding")]

    result = run("models", "studio", config=studio)

    assert result.code == 0
    assert "Chat models\n  none" in result.out


def test_an_engine_that_does_not_tell_its_version(run, omlx, studio):
    omlx.version = None

    assert run("models", "studio", config=studio).line("Engine") == "Engine oMLX, version unknown"


def test_sends_only_reading_requests(run, omlx, studio):
    omlx.models = [
        Model("Qwen3-30B-4bit", loaded=True, running=1, profiles={"fast": True}),
        Model("Bge-Small", "embedding"),
    ]

    run("models", "studio", config=studio)

    assert sorted(omlx.received) == [
        ("GET", "/admin/api/activity"),
        ("GET", "/admin/api/models"),
        ("GET", "/openapi.json"),
        ("GET", "/v1/models/status"),
    ]
