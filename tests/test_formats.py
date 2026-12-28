"""The format of each model: where it comes from, and what a comparison says about it."""

from dataclasses import replace

import pytest
from conftest import KEY_ENV
from fake_front_door import MLX_SERVE, OMLX, Entry, FakeFrontDoor
from fake_llama_server import FakeLlamaServer
from fake_llama_server import Model as LlamaModel
from fake_omlx import Model
from past import QWEN, Past, artifact, past_run

from modelknots import tables
from modelknots.modelharbor import Artifact

ADMIN_KEY_ENV = "MODELKNOTS_TEST_ADMIN_KEY"
UNKNOWN = Artifact(unknown_because="ModelHarbor is not configured")
FORMATS = "SELECT format FROM test ORDER BY id"


# Where it comes from


@pytest.mark.parametrize(
    ("model", "format"),
    [
        (Model(QWEN), "mlx"),
        (Model(QWEN, gguf=True), "gguf"),
        # Its name proves nothing.
        (Model("Qwen3-GGUF"), "mlx"),
        (Model("Qwen3-4B-MLX-4bit", tells_format=False), None),
    ],
)
def test_omlx_tells_the_format(start, run, omlx, stored, model, format):
    omlx.models = [model]

    result = start(models=(model.id,))

    assert result.code == 0, result.err
    assert stored(FORMATS) == [(format,)]
    shown = run("show")
    if format:
        assert shown.line("Format") == f"Format {format}"
    else:
        assert "\nFormat " not in shown.out


def test_llama_server_has_only_gguf(start, run, stored, monkeypatch):
    with FakeLlamaServer().running() as llama:
        monkeypatch.setenv(KEY_ENV, llama.key)
        llama.models = [LlamaModel(QWEN)]
        config = (
            f"\nproviders:\n  - name: studio\n    type: llama-server\n"
            f"    address: {llama.address}\n    key_env: {KEY_ENV}\n"
        )

        assert start(config=config).code == 0

    assert stored(FORMATS) == [("gguf",)]


def test_berth_tells_the_format_also_behind_a_workload(start, stored, monkeypatch):
    with FakeFrontDoor().running() as door:
        monkeypatch.setenv(KEY_ENV, door.inference_key)
        monkeypatch.setenv(ADMIN_KEY_ENV, door.admin_key)
        door.models = [Entry("a"), Entry("b", engine=OMLX), Entry("c", engine=MLX_SERVE)]
        door.workloads = [Entry("coding", "a")]
        config = (
            f"\nproviders:\n  - name: studio\n    type: berth\n    address: {door.address}\n"
            f"    key_env: {KEY_ENV}\n    admin_key_env: {ADMIN_KEY_ENV}\n"
        )

        result = start(config=config, models=("a", "a:coding", "b", "c"))

    assert result.code == 0, result.err
    assert stored(FORMATS) == [("gguf",), ("gguf",), ("mlx",), ("mlx",)]


def test_with_modelharbor_both_say_the_same(start_with, run, stored):
    assert start_with().code == 0

    shown = run("show")
    assert shown.line("Alias") == "Alias qwen3-30b, mlx format"
    assert "\nFormat " not in shown.out and "\nNote " not in shown.out
    assert stored(FORMATS) == [("mlx",)]


def test_without_a_word_of_the_provider_that_of_modelharbor_counts(start_with, omlx, stored):
    omlx.models = [replace(model, tells_format=False) for model in omlx.models]

    assert start_with().code == 0

    assert stored(FORMATS) == [("mlx",)]


def test_when_they_disagree_the_provider_counts_and_a_note_says_so(start_with, run, omlx, stored):
    omlx.models = [replace(model, gguf=True) for model in omlx.models]

    assert start_with().code == 0

    shown = run("show")
    assert shown.line("Alias") == "Alias qwen3-30b, gguf format"
    assert shown.line("Note") == (
        "Note the provider has it in gguf format, and ModelHarbor in mlx format"
    )
    assert stored(FORMATS) == [("gguf",)]
    # It is still the same artifact, before the load and after it.
    assert shown.line("Origin") == "Origin local"


# What a comparison says


def test_two_formats_are_compared_and_named(run):
    past_run(Past(artifact=replace(UNKNOWN, format="mlx")))
    past_run(
        Past("Qwen3-Q4", artifact=replace(UNKNOWN, format="gguf")),
        provider="pc", provider_type="llama-server", engine="llama-server",
    )

    shown = run("compare", f"1/{QWEN}", "2/Qwen3-Q4")

    assert shown.code == 0, shown.err
    assert "format from mlx to gguf" in shown.under("Differs")
    assert shown.line("Generation tokens/s")


def test_the_web_app_names_them_too(app):
    past_run(Past(artifact=replace(UNKNOWN, format="mlx")))
    past_run(Past(artifact=replace(UNKNOWN, format="gguf")))

    page = app().get("/compare?with=1&with=2")

    assert page.code == 200
    assert "format from mlx to gguf" in page.text


@pytest.mark.parametrize("formats", [(None, "mlx"), ("mlx", None), (None, None), ("mlx", "mlx")])
def test_nothing_is_said_about_a_format_that_is_the_same_or_unknown(run, formats):
    for format in formats:
        past_run(Past(artifact=replace(UNKNOWN, format=format)))

    shown = run("compare", "1", "2")

    assert shown.code == 0, shown.err
    assert "format" not in shown.out


def test_a_format_that_becomes_known_is_no_change_in_a_series(run):
    past_run(Past(artifact=replace(UNKNOWN, format=None)))
    past_run(Past(artifact=replace(UNKNOWN, format="mlx")))
    past_run(Past(artifact=artifact()))

    shown = run("series", QWEN)

    assert shown.code == 0, shown.err
    assert "format" not in shown.out


def test_the_tables_are_those_of_1_0_0():
    assert tables.LAYOUT == 14
