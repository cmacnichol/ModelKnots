"""The same commands through a provider of type `llama-server`, against a simulated one."""

import json
import re
import threading
import time

import pytest
from conftest import KEY_ENV
from fake_llama_server import FakeLlamaServer, Model
from keeping import everything, opened
from serving import NOBODY

from modelknots import http, measure
from modelknots.providers import llama_server

QWEN = "Qwen3-4B"
GEMMA = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
COMPLETE = [f"load {QWEN} with 0 running", *[f"chat {QWEN}"] * 4, f"unload {QWEN}"]


@pytest.fixture
def llama(monkeypatch):
    with FakeLlamaServer().running() as fake:
        monkeypatch.setenv(KEY_ENV, fake.key)
        fake.models = [Model(QWEN), Model(GEMMA)]
        yield fake


@pytest.fixture
def config(llama):
    return f"""
providers:
  - name: studio
    type: llama-server
    address: {llama.address}
    key_env: {KEY_ENV}
"""


@pytest.fixture
def run_test(start, config, llama):
    """Runs a test of `Qwen3-4B`, or of what is named, and answers the question with yes."""
    return lambda *models, **more: start(models=models or (QWEN,), **{"config": config} | more)


# What it offers


def test_lists_the_models_and_the_engine_with_its_build(run, llama, config):
    result = run("models", "studio", config=config)

    assert result.code == 0, result.err
    assert result.line("Provider") == f"Provider studio at {llama.address}"
    assert result.line("Engine") == "Engine llama-server b10099-1a064ab09"
    assert result.line("Loaded") == "Loaded nothing"
    assert result.line("Active") == "Active no requests"
    assert result.line(QWEN) == f"{QWEN} default"
    assert result.line(GEMMA) == f"{GEMMA} default"


def test_listing_shows_what_is_loaded_and_in_use_and_loads_nothing(run, llama, config):
    llama.models = [Model(QWEN, status="loaded", running=2), Model("Phi-5", status="loading"),
                    Model("Naps", status="sleeping"), Model(GEMMA)]

    result = run("models", "studio", config=config)

    assert result.line("Loaded") == f"Loaded {QWEN}, Phi-5 (still loading), Naps"
    assert result.line("Active") == f"Active {QWEN} (2 running)"
    assert llama.log == [], "it loaded a model or woke one up"
    assert {method for method, _ in llama.received} == {"GET"}


# A run


def test_a_run_loads_the_model_answers_four_times_and_unloads_it(run_test, llama, run):
    result = run_test()

    assert result.code == 0, result.out + result.err
    assert llama.log == COMPLETE
    shown = run("show")
    assert shown.line("Engine") == "Engine llama-server b10099-1a064ab09, through studio"
    assert shown.line("Model") == f"Model {QWEN}, default preset"
    assert shown.line("Tokens") == "Tokens 1,000 in, 512 out"
    assert shown.line("Cache") == "Cache kept out with cache_prompt: false"
    assert shown.line("Samples") == "Samples 3 valid"


def test_the_load_lasts_until_the_model_is_ready(run_test, llama):
    llama.load_s = 0.4

    result = run_test()

    [load] = re.findall(r"Load +(\d+\.\d+) s", result.out)
    assert 0.4 <= float(load) < 0.6


def test_a_name_with_a_colon_is_a_model_and_not_a_preset(run_test, llama):
    result = run_test(GEMMA)

    assert result.line("Model") == f"Model {GEMMA}, default preset"
    assert llama.log[1] == f"chat {GEMMA}"


def test_a_model_that_cannot_be_loaded_is_a_failed_test_and_the_run_goes_on(run_test, llama):
    llama.fails_to_load = {GEMMA: 1}

    result = run_test(GEMMA, QWEN)

    assert result.code == 1
    assert result.line("Failed: ") == (
        f"Failed: studio could not load {GEMMA}: its process ended with exit code 1. The log of "
        "llama-server says why"
    )
    assert llama.log[1:] == COMPLETE


def test_a_load_that_takes_too_long_is_stopped(run_test, llama, monkeypatch):
    monkeypatch.setattr(llama_server, "WORK_S", 0.2)
    llama.load_s = 0.6

    result = run_test()

    assert result.code == 1
    assert f"{QWEN} was still loading after 0 minutes and was stopped" in result.out
    assert llama.log == [COMPLETE[0], f"unload {QWEN} while it loads"]


def test_a_model_that_someone_unloads_while_it_loads_is_a_failed_test(run_test, llama):
    llama.load_s = 0.3
    llama.on_load = lambda: threading.Timer(0.1, llama.stop, [QWEN]).start()

    result = run_test()

    assert result.line("Failed: ") == f"Failed: {QWEN} was unloaded while it was loading"


def test_an_answer_never_loads_the_model(run_test, llama):
    # It would hold the time of the load, and nothing would say so.
    llama.before_chat = lambda number: llama.stop(QWEN) if number == 3 else None

    result = run_test()

    assert not [entry for entry in llama.log if "within a request" in entry]
    assert result.line("Failed: ").endswith("with an error: model is not loaded (status 400)")


def test_waits_until_the_process_of_an_unloaded_model_has_ended(run_test, llama, run):
    llama.models[1].status = "loaded"
    llama.exit_s = 0.2

    result = run_test()

    assert llama.log[:2] == [f"unload {GEMMA}", COMPLETE[0]]
    assert "Waiting" not in result.out


def test_the_engines_own_times_are_shown_and_checked(run_test, llama):
    llama.timings = {"prompt_ms": 500.0, "prompt_per_second": 2_000.0,
                     "predicted_ms": 1_000.0, "predicted_per_second": 512.0}

    result = run_test()

    assert result.line("Prompt tokens/s").endswith(" 2,000.0")
    assert result.line("Generation tokens/s").endswith(" 512.0")
    assert result.out.splitlines()[-1].endswith(" 0.50 s")
    warned = [line for line in result.out.splitlines() if line.startswith("Warning")]
    assert [line.split(" differs from llama-server's own")[0] for line in warned] == [
        "Warning   time to first token", "Warning   generation", "Warning   total time"
    ]


# What is stored with it


def test_the_size_of_the_model_tells_how_fast_it_was_read(run_test, llama, config):
    llama.load_s = 0.2
    with_ssd = config + "    ssd_read_gb_per_s: 7.4\n"

    result = run_test(config=with_ssd)

    assert result.line("Load").startswith("Load 0.2")
    assert re.search(r"5\.0 GB at [12]\d\.\d\d GB/s, from memory", result.line("Load"))


def test_it_does_not_tell_how_much_memory_a_model_uses(run_test, run):
    assert run_test().code == 0

    assert run("show").line("Memory") == "Memory used by the model unknown"


def test_a_load_without_a_warm_up_has_no_size(run_test, llama):
    # Then the files are read only as the answers need them.
    llama.models[0].arguments = ("--no-warmup",)

    assert "the size of the model is unknown" in run_test().line("Load")


def test_the_configuration_is_what_it_was_started_with_and_what_came_of_it(run_test, llama, run):
    llama.models[0].arguments = (
        "--ctx-size", "32768", "--n-gpu-layers", "99", "--parallel", "-1", "--no-mmap",
        "--flash-attn", "auto", "--threads", "8", "--rope-scale", "1.50",
        "--model-draft", "/home/someone/models/draft/small.gguf", "--offline",
        "--temperature", "0.5", "--sleep-idle-seconds", "600",
    )

    result = run_test()

    assert result.line("Settings") == (
        "Settings ctx-size 32768, n-gpu-layers 99, parallel -1, mmap off, flash-attn auto, "
        "threads 8, rope-scale 1.5, model-draft small.gguf, model Qwen3-4B.gguf"
    )
    assert re.fullmatch(r"Config sha256 [0-9a-f]{12} \(.*", result.line("Config"))
    shown = run("show", "--configuration")
    assert shown.section("Saved for the model")[-1] == (
        "Without effect: offline on, temperature 0.5, sleep-idle-seconds 600"
    )
    assert shown.section("What llama-server decided") == [
        "n_ctx 32768",
        "total_slots 4",
        "model_ftype Q4_K - Medium",
        "chat_template (text, sha256 25b4e1abbf24)",
        "seed 4294967295",
        "top_k 40",
        "top_p 0.95",
        "min_p 0.05",
        "repeat_penalty 1",
        "dry_multiplier 0",
        "chat_format Content-only",
        'samplers ["penalties", "top_k", "top_p", "min_p", "temperature"]',
        "speculative.types none",
        "backend_sampling off",
        "Without effect: temperature 0.8, max_tokens -1, n_predict -1, ignore_eos off, stream off",
    ]
    assert shown.section("Engine-wide settings") == [
        "Without effect: role router, max_instances 4, models_autoload on"
    ]
    assert shown.section("Request") == ["temperature 0", "cache_prompt off", "ignore_eos on"]
    assert shown.section("Host") == ["could not be read: llama-server does not report it"]


def test_options_that_say_no_in_their_name_and_those_of_the_log(run_test, llama):
    llama.models[0].arguments = (
        "--no-host", "--log-colors", "on", "--log-timestamps", "--no-webui",
    )

    result = run_test()

    assert result.line("Settings") == "Settings no-host on, model Qwen3-4B.gguf"


def test_of_what_goes_into_the_template_only_known_texts_are_stored(run_test, llama, run):
    said = {"enable_thinking": False, "reasoning_effort": "low", "user_name": "Someone"}
    for number, kwargs in enumerate((json.dumps(said), "Someone")):
        llama.models[0].arguments = ("--chat-template-kwargs", kwargs)

        shown = run_test().line("Settings")

        assert "Someone" not in shown
        assert ("reasoning_effort" in shown and "low" in shown) == (number == 0)
        assert "(text, sha256 " in shown


def test_folders_and_unknown_texts_are_not_stored_in_clear(run_test, llama, tmp_path):
    llama.models[0].arguments = (
        "--api-key", "sk-one-key", "--hf-token", "hf_another-key", "--mmproj",
        "C:\\Users\\someone\\vision.gguf", "--lora", "/home/someone/a.gguf,/home/someone/b.gguf",
        "--model-url", "https://ai-01.example.lan/file.gguf?token=third-key", "--offline",
    )

    result = run_test()

    assert "mmproj vision.gguf, lora a.gguf,b.gguf" in result.line("Settings")
    stored = everything(tmp_path)
    assert "vision.gguf" in stored
    for secret in ("someone", "sk-one-key", "hf_another-key", "third-key", "example.lan"):
        assert secret not in stored, secret


def test_a_model_that_was_started_with_other_arguments_during_the_test(run_test, llama):
    def change(number: int) -> None:
        if number == 4:
            llama.models[0].arguments = ("--ctx-size", "8192", "--n-gpu-layers", "99")

    llama.on_chat = change

    result = run_test()

    assert result.line("Samples") == "Samples 3 invalid, so there is no median"
    assert "ctx-size changed from 32768 to 8192 during the test" in result.out


# What others do


def test_does_not_start_while_a_model_answers(start, run_test, llama):
    llama.models[1] = Model(GEMMA, status="loaded", running=1)

    result = run_test()

    assert result.code == 1 and GEMMA in result.err
    assert start.asked == 0 and llama.log == []


def test_a_model_is_unloaded_only_when_it_answers_nobody(run_test, llama):
    # Unloading would cut the answer off.
    llama.models[1].status = "loaded"
    llama.on_chat = lambda number: llama.someone_asks(GEMMA, after_s=0, answer_s=0.3)

    run_test()

    assert f"unload {GEMMA}" in llama.log
    assert not [entry for entry in llama.log if "while" in entry]


def test_a_sample_beside_another_answer_is_invalid(run_test, llama):
    llama.on_chat = lambda number: (
        llama.someone_asks(QWEN, after_s=0, answer_s=0.1) if number == 3 else None
    )

    result = run_test()

    assert result.line("Sample 2, attempt 1:") == (
        f"Sample 2, attempt 1: invalid, {QWEN} was answering another request at the same time"
    )
    assert len(llama.chats) == 5


# Sleeping


def test_a_sleeping_model_is_unloaded_like_any_other(run_test, llama):
    llama.models[1].status = "sleeping"

    result = run_test()

    assert result.line("Unloads") == f"Unloads {GEMMA}"
    assert llama.log == [f"unload {GEMMA}", *COMPLETE]


def test_a_model_that_fell_asleep_is_loaded_anew_before_the_next_sample(run_test, llama):
    # The answer that wakes it would hold the time of a load.
    def fall_asleep(number: int) -> None:
        if number == 2:
            llama.models[0].falls_asleep = True

    llama.on_chat = fall_asleep

    result = run_test()

    assert not [entry for entry in llama.log if entry.startswith("wake")]
    assert llama.log == [
        *COMPLETE[:3], f"unload {QWEN}", COMPLETE[0], *[f"chat {QWEN}"] * 3, f"unload {QWEN}"
    ]
    assert result.line("Samples") == "Samples 3 valid"


# Drafting


@pytest.mark.parametrize(
    "arguments", [("--spec-type", "draft-simple,ngram-mod"), ("--spec-default",)]
)
def test_samples_that_may_be_drafted_from_an_earlier_answer_are_unverified(
    run_test, llama, arguments
):
    llama.models[0].arguments = arguments

    result = run_test()

    assert result.code == 0, result.out
    assert result.line("Samples") == "Samples 3 unverified, used because none is valid"
    assert result.line("Sample 1:") == (
        "Sample 1: unverified, it was drafted, and nobody could tell whether from an earlier "
        "answer to the same prompt"
    )
    # It was drafted too, but only from itself.
    assert "First answer: unverified" not in result.out


def test_what_a_draft_model_drafts_is_valid(run_test, llama):
    llama.models[0].arguments = (
        "--model-draft", "/home/someone/models/small.gguf", "--spec-type", "draft-simple",
    )

    assert run_test().line("Samples") == "Samples 3 valid"


# What cannot be tested


def test_what_is_no_chat_model_is_skipped_with_the_reason(run, llama, config):
    llama.models = [
        Model(QWEN),
        Model("Vectors", arguments=("--embeddings", "--n-gpu-layers", "99")),
        Model("Sorter", arguments=("--reranking",)),
        Model("Judge", writes=("decisions",)),
        Model("Speaker", writes=("text", "audio")),
        Model("nomic-embed-text-v1.5"),
        Model("embeddinggemma-300M"),
        Model("text-embeddings-x"),
        Model("bge-reranker-v2-m3"),
        Model("deepseek-ocr"),
        Model("Embers-7B"),
        Model("Half", status="downloading"),
        Model("Rest", status="incomplete"),
        Model("default", has_file=False),
    ]

    result = run("models", "studio", config=config)

    assert [line.split()[0] for line in result.section("Chat models")] == [
        QWEN, "Speaker", "Embers-7B"
    ]
    assert result.section("Skipped") == [
        "Vectors embedding model",
        "Sorter reranking model",
        "Judge writes decisions and no text",
        "nomic-embed-text-v1.5 embedding model, by its name",
        "embeddinggemma-300M embedding model, by its name",
        "text-embeddings-x embedding model, by its name",
        "bge-reranker-v2-m3 reranking model, by its name",
        "deepseek-ocr OCR model, by its name",
        "Half its download is not complete",
        "Rest its download is not complete",
        "default no model file is set for it",
    ]


def test_a_model_that_hides_its_slots_is_not_tested(run_test, start, llama):
    # Nobody could tell whether it answers someone, so it could not be unloaded either.
    llama.models[0].arguments = ("--no-slots",)

    result = run_test()

    assert result.err == (
        f"error: {QWEN} cannot be tested: it is started with --no-slots, so nobody can tell "
        "whether it is in use\n"
    )
    assert start.asked == 0 and llama.log == []


def test_does_not_start_while_a_loaded_model_hides_its_slots(run_test, start, llama, run, config):
    llama.models[1] = Model(GEMMA, status="loaded", arguments=("--no-slots",))

    result = run_test()

    assert result.code == 1
    assert result.err == (
        f"error: {GEMMA} is answering a request or loading, or nobody can tell. "
        "Nothing was started\n"
    )
    assert start.asked == 0 and llama.log == []
    listed = run("models", "studio", config=config)
    assert listed.code == 0, listed.err
    assert listed.line("Active") == f"Active {GEMMA} (nobody can tell whether it is in use)"


def test_a_model_that_hides_its_slots_is_not_unloaded_during_a_run(run_test, llama, monkeypatch):
    monkeypatch.setattr(measure, "BUSY_S", 0.2)
    llama.models[1].arguments = ("--no-slots",)

    def someone_loads(number: int) -> None:
        if number == 2:
            llama.models[1].status = "loaded"

    llama.on_chat = someone_loads

    result = run_test()

    assert result.code == 1
    assert "disturbed: " in result.out and f"{GEMMA} was in memory or in use" in result.out
    assert llama.log == [*COMPLETE[:3], f"unload {QWEN}"]
    assert f"{GEMMA} was left loaded" in result.out + result.err


@pytest.mark.parametrize(
    "arguments",
    [("--hf-repo", "someone/some-model-GGUF"), ("--model-url", "http://192.0.2.1/some.gguf"),
     ("--gpt-oss-20b-default",)],
)
def test_a_model_that_may_be_downloaded_first_is_not_tested(run_test, start, llama, arguments):
    # The time of its load would hold the download, and nobody was asked about one.
    llama.models[0] = Model(QWEN, arguments=arguments, has_file=False)

    result = run_test()

    assert result.err == (
        f"error: {QWEN} cannot be tested: llama-server may download it first, unless it is "
        "started with --offline\n"
    )
    assert start.asked == 0 and llama.log == []

    llama.models[0].arguments += ("--offline",)
    assert run_test().code == 0


# The connection


def test_a_wrong_key_is_named_although_the_list_of_models_needs_none(run, config, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "wrong")

    result = run("models", "studio", config=config)

    assert result.code == 1
    assert f"refused the key in {KEY_ENV}" in result.err


def test_a_missing_key_is_named(run, llama):
    config = f"""
providers:
  - name: studio
    type: llama-server
    address: {llama.address}
"""
    result = run("models", "studio", config=config)

    assert "wants a key, and key_env is not set" in result.err


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_a_connection_that_is_closed_when_it_is_used_again_does_no_harm(run_test, llama, method):
    llama.closes_at = method

    result = run_test()

    assert result.code == 0, result.out + result.err
    assert llama.log == COMPLETE
    assert result.line("Samples") == "Samples 3 valid"


def test_another_service_at_the_address_is_an_error(run, llama, config):
    llama.answers["/props"] = (200, b'{"some": "thing"}')

    result = run("models", "studio", config=config)

    assert result.code == 1
    assert "Check the address and the type" in result.err


# One fixed model

FILE = f"{QWEN}.gguf"
"""Such a model is called by the path of its file, and the folder is nobody's business."""


@pytest.fixture
def fixed(llama):
    llama.is_router = False
    llama.models = [Model(QWEN, status="loaded")]
    return llama


def test_no_copy_would_help_a_fixed_model(run, config, fixed):
    listed = run("models", "studio", config=f"{config}\nmodelharbor:\n  address: {NOBODY}\n")

    assert listed.code == 0
    assert listed.line("note:") == (
        "note: what ModelHarbor could copy is not listed: studio serves only the model it was "
        "started with"
    )


def test_a_fixed_model_goes_by_the_name_of_its_file(run, fixed, config):
    result = run("models", "studio", config=config)

    assert result.code == 0, result.err
    assert result.line("Engine") == "Engine llama-server b10099-1a064ab09"
    assert result.line("Loaded") == f"Loaded {FILE}"
    assert result.line(FILE) == f"{FILE} default"
    assert "someone" not in result.out


@pytest.mark.parametrize(
    ("path", "name"),
    [("/home/someone/blobs/sha256-0f1e2d", "sha256-0f1e2d"),
     (r"C:\Users\someone\Qwen.GGUF", "Qwen.GGUF"), ("models/Qwen.GGUF", "Qwen.GGUF"),
     ("someone/an-alias", "someone/an-alias")],
)
def test_the_folder_of_a_fixed_model_is_never_shown(run, fixed, config, path, name):
    fixed.models[0].file = path

    assert run("models", "studio", config=config).line("Loaded") == f"Loaded {name}"


def test_drafting_of_a_fixed_model_may_come_from_an_earlier_answer(run_test, fixed):
    # It does not say what it drafts with.
    fixed.models[0].arguments = ("--spec-type", "ngram-mod")

    result = run_test(FILE)

    assert result.line("Samples") == "Samples 3 unverified, used because none is valid"
    assert result.line("All:").startswith("All: unverified, it was drafted")


def test_a_first_answer_of_a_fixed_model_that_fails_has_no_load(run_test, fixed, run, tmp_path):
    fixed.answers["/v1/chat/completions"] = (500, b"{}")

    assert run_test(FILE).code == 1
    with opened(tmp_path) as db:
        assert db.execute("SELECT load_s FROM test").fetchall() == [(None,)]


def test_a_fixed_model_may_take_long_to_wake_up(run_test, fixed, monkeypatch):
    monkeypatch.setattr(http, "ANSWER_S", 0.3)
    fixed.models[0].status = "sleeping"
    fixed.load_s = 0.6

    result = run_test(FILE)

    assert result.code == 0, result.out


def test_the_load_of_a_fixed_model_is_not_measured_and_neither_is_end_to_end(
    run_test, fixed, run, tmp_path
):
    result = run_test(FILE)

    assert result.code == 0, result.out + result.err
    assert fixed.log == [f"chat {QWEN}"] * 4
    shown = run("show")
    assert shown.line("End to end") == "End to end not measured"
    assert shown.line("Load") == "Load not measured"
    assert re.fullmatch(r"Time to first token 0\.\d\d s", " ".join(
        next(line for line in shown.out.splitlines() if "Time to first token  " in line).split()
    ))
    assert shown.line("Samples") == "Samples 3 valid"
    with opened(tmp_path) as db:
        assert db.execute("SELECT DISTINCT load_s FROM sample").fetchall() == [(None,)]
        assert db.execute("SELECT load_s FROM test").fetchall() == [(None,)]


def test_the_question_says_that_a_fixed_model_stays_loaded(run_test, fixed):
    result = run_test(FILE)

    assert result.line("Unloads") == "Unloads nothing, because studio serves only this model"
    assert (
        "The model stays loaded, so its load and the end-to-end time are not measured."
        in result.out
    )
    assert "Everything is unloaded" not in result.out
    assert "nothing stays loaded" not in result.out
    assert "Loading" not in result.out


def test_does_not_start_while_the_fixed_model_answers(run_test, start, fixed):
    fixed.models[0].running = 1

    assert FILE in run_test(FILE).err
    assert start.asked == 0


def test_waits_for_another_answer_of_the_fixed_model(run_test, fixed):
    fixed.on_chat = lambda number: (
        fixed.someone_asks(QWEN, after_s=0, answer_s=0.2) if number == 2 else None
    )

    result = run_test(FILE)

    assert result.code == 0, result.out
    assert result.line("Sample 1, attempt 1:").startswith("Sample 1, attempt 1: invalid")
    assert result.line("Samples") == "Samples 3 valid, 1 invalid"


def test_a_fixed_model_that_sleeps_is_awake_before_it_is_measured(run_test, fixed):
    def fall_asleep(number: int) -> None:
        if number == 2:
            fixed.models[0].falls_asleep = True

    fixed.models[0].status = "sleeping"
    fixed.on_chat = fall_asleep

    result = run_test(FILE)

    chat, wake = f"chat {QWEN}", f"wake {QWEN}"
    assert fixed.log == [wake, chat, chat, wake, chat, chat, chat]
    assert f"Loading {FILE} again, because it was no longer in memory" in result.out
    assert result.line("Samples") == "Samples 3 valid"
    assert result.line("Load") == "Load not measured"


def test_what_a_fixed_model_was_started_with_is_unknown(run_test, fixed, run):
    result = run_test(FILE)

    assert result.line("Settings") == (
        "Settings n_ctx 32768, total_slots 4, model_ftype Q4_K - Medium, "
        "chat_template (text, sha256 25b4e1abbf24)"
    )
    assert result.line("Config").startswith("Config no fingerprint")
    shown = run("show", "--configuration")
    assert shown.section("What llama-server decided") == [
        "could not be read: llama-server tells what a model is started with only in router mode"
    ]
    engine_wide = shown.section("Engine-wide settings")
    assert "top_p 0.95" in engine_wide
    assert engine_wide[-1].endswith("stream off, role one fixed model")


def test_comparing_tests_of_a_fixed_model_says_what_was_not_measured(run_test, fixed, run):
    run_test(FILE)
    run_test(FILE)

    compared = run("compare", "1", "2")

    assert compared.line("Load") == "Load not measured not measured"
    assert compared.line("End to end") == "End to end not measured not measured"
    assert "came from memory" not in compared.out
    assert compared.line("Unknown") == "Unknown in both: artifact, decisions of the engine, host"
    series = run("series", FILE).line("2")
    assert series.endswith("not measured not measured 3 valid")


def test_its_own_request_that_the_server_still_counts_disturbs_no_sample(
    run_test, fixed, monkeypatch
):
    monkeypatch.setattr(measure, "ENDING_S", 0.4)
    stream = fixed._stream

    def end_slowly(*arguments):
        stream(*arguments)
        time.sleep(0.1)

    fixed._stream = end_slowly

    assert run_test(FILE).line("Samples") == "Samples 3 valid"
