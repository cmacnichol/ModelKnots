"""The same commands through a provider of type `berth`, against a simulated one."""

import _thread
import json
import re
import threading
import time
from datetime import datetime, timedelta

import httpx
import pytest
from conftest import KEY_ENV
from fake_front_door import (
    COMMIT,
    MLX_SERVE,
    OMLX,
    Entry,
    FakeFrontDoor,
)
from fake_modelharbor import NAS, Artifact, FakeModelHarbor
from keeping import everything, place

from modelknots import service, storage
from modelknots.providers import berth as provider
from modelknots.providers import reserving
from modelknots.results import Results

QWEN, GEMMA, PHI = "qwen3-30b-4bit", "gemma-4-12b", "phi-5-q4"
ADMIN_KEY_ENV = "MODELKNOTS_TEST_ADMIN_KEY"
COMPLETE = [f"load {PHI} with 0 in memory", *[f"chat {PHI}"] * 4, f"unload {PHI}"]


@pytest.fixture
def door(monkeypatch):
    """One with a model for each of its engines, and a workload for the first."""
    with FakeFrontDoor().running() as fake:
        monkeypatch.setenv(KEY_ENV, fake.inference_key)
        monkeypatch.setenv(ADMIN_KEY_ENV, fake.admin_key)
        fake.models = [
            Entry(PHI),
            Entry(QWEN, engine=OMLX, context_length=None),
            Entry(GEMMA, engine=MLX_SERVE),
        ]
        fake.workloads = [Entry("coding", PHI, options={"threads": 8})]
        yield fake


@pytest.fixture
def config(door):
    return f"""
providers:
  - name: studio
    type: berth
    address: {door.address}
    key_env: {KEY_ENV}
    admin_key_env: {ADMIN_KEY_ENV}
"""


@pytest.fixture
def run_test(start, config):
    """Runs a test of `phi-5-q4`, or of what is named, and answers the question with yes."""
    return lambda *models, **more: start(models=models or (PHI,), **{"config": config} | more)


@pytest.fixture
def of_catalog(door):
    """Its models come from a ModelHarbor, which knows them all."""
    artifacts = []
    for number, model in enumerate(door.models, 1):
        model.revision = f"{model.name}@{COMMIT}"
        artifacts.append(Artifact(number, model.name, f"someone/{model.name}", COMMIT))
    with FakeModelHarbor([], artifacts).running() as harbor:
        yield harbor


@pytest.fixture
def with_catalog(config, of_catalog):
    return f"{config}\nmodelharbor:\n  address: {of_catalog.address}\n"


# What it offers


def test_lists_every_alias_with_its_workloads_as_presets(run, door, config):
    door.workloads += [Entry("summaries", PHI), Entry("chat", QWEN, engine=OMLX)]

    result = run("models", "studio", config=config)

    assert result.code == 0, result.err
    assert result.line("Provider") == f"Provider studio at {door.address}"
    assert result.line("Engine") == "Engine engines behind Berth 0.4.0"
    assert result.line("Loaded") == "Loaded nothing"
    assert result.line("Active") == "Active no requests"
    assert result.section("Chat models") == [
        f"{PHI} default, coding, summaries", f"{QWEN} default, chat", f"{GEMMA} default"
    ]
    assert "Skipped" not in result.out


def test_listing_only_reads_and_gives_each_key_to_its_own_part(run, door, config):
    run("models", "studio", config=config)

    assert door.log == [] and {method for method, _, _ in door.received} == {"GET"}
    for _, path, key in door.received:
        assert key == (door.admin_key if path.startswith("/api/") else door.inference_key), path


def test_what_cannot_be_tested_is_listed_with_the_reason(run, door, config):
    door.models += [
        Entry("vectors", task="embeddings"),
        Entry("minilm-l6"),
        Entry("bge-reranker-v2"),
        Entry("moved", reasons=["files.model: moved.gguf not found"]),
        Entry("flux-schnell"),
    ]
    door.workloads += [
        Entry("search", "minilm-l6", task="embeddings"),
        Entry("sorting", "bge-reranker-v2", task="rerank"),
        Entry("pictures", "flux-schnell", engine=MLX_SERVE, task="images"),
        Entry("old-chat", "removed", reasons=["there is no model with the alias removed"]),
        Entry("huge", PHI, reasons=["needs 76.55 GB", "it can never fit"]),
    ]

    result = run("models", "studio", config=config)

    assert result.section("Chat models")[0] == f"{PHI} default, coding"
    assert result.section("Skipped") == [
        "vectors embedding model",
        "minilm-l6 embedding model, by its workloads",
        "bge-reranker-v2 reranking model, by its name",
        "moved files.model: moved.gguf not found",
        "flux-schnell image model, by its name",
        "minilm-l6:search embedding model",
        "bge-reranker-v2:sorting reranking model",
        "flux-schnell:pictures image model",
        "removed:old-chat there is no model with the alias removed",
        f"{PHI}:huge needs 76.55 GB; it can never fit",
    ]


@pytest.mark.parametrize(
    ("named", "why"),
    [
        (f"{PHI}:huge", f"{PHI}:huge cannot be tested: it can never fit"),
        ("vectors", "vectors cannot be tested: embedding model"),
        (f"{PHI}:nothing", f"{PHI} has no preset nothing. It has: default, coding"),
    ],
)
def test_naming_what_cannot_be_tested_says_why(start, run_test, door, named, why):
    door.models.append(Entry("vectors", task="embeddings"))
    door.workloads.append(Entry("huge", PHI, reasons=["it can never fit"]))

    result = run_test(named)

    assert result.code == 1 and why in result.err
    assert start.asked == 0 and door.log == []


def test_a_workload_can_be_tested_when_the_alias_itself_cannot(run, run_test, door, config):
    door.models.append(Entry("wide", reasons=["it can never fit"]))
    door.workloads.append(Entry("narrow", "wide"))

    listed = run("models", "studio", config=config)

    assert listed.section("Skipped") == [
        "wide it can never fit. It can be tested as wide:narrow"
    ]
    assert run_test("wide:narrow").code == 0


def test_a_workload_with_the_name_of_an_alias_hides_that(run, run_test, door, config):
    door.models[2].is_served = door.models[1].is_served = False
    door.workloads += [Entry(QWEN, QWEN, options={"threads": 4}), Entry(GEMMA, PHI)]

    listed = run("models", "studio", config=config)

    # A request with that name gets the settings of the workload.
    assert listed.section("Chat models") == [f"{PHI} default, coding, {GEMMA}", f"{QWEN} default"]
    assert listed.section("Skipped") == [
        f"{GEMMA} its name is also that of a workload, which leads to {PHI}"
    ]
    assert "options.threads 4" in run_test(QWEN).line("Settings")


def test_a_workload_named_default_is_another_preset(run, run_test, door, config):
    door.workloads = [Entry("default", PHI, options={"threads": 4})]

    listed = run("models", "studio", config=config)

    assert listed.line(PHI) == f"{PHI} default, workload:default"
    assert "threads" not in run_test().line("Settings")
    assert "options.threads 4" in run_test(f"{PHI}:workload:default").line("Settings")


def test_listing_shows_what_is_loaded_and_in_use(run, door, config):
    door.put(PHI, in_flight=2, queued=1)
    door.put("coding", "unloading")
    door.put(QWEN, "waiting", queued=1)
    door.others = ["smollm3-3b"]

    result = run("models", "studio", config=config)

    another = f"{PHI} (another load, {door.loads[1].id[:8]})"
    assert result.line("Loaded") == f"Loaded {PHI}, {QWEN} (still loading), {another}"
    assert result.line("Active") == (
        f"Active {PHI} (2 running, 1 waiting), {QWEN} (0 running, 1 waiting), "
        "smollm3-3b (in omlx, not loaded by Berth) (nobody can tell whether it is in use)"
    )
    assert result.section("Skipped") == [f"{another} a second load of the same model"]


def test_a_loaded_model_that_berth_no_longer_lists(run, door, config):
    door.put(GEMMA)
    door.models.pop()

    result = run("models", "studio", config=config)

    assert result.line("Loaded") == f"Loaded {GEMMA}"
    assert result.section("Skipped") == [f"{GEMMA} loaded, but not in Berth's list of models"]


# The keys and the answers


@pytest.mark.parametrize(
    ("variable", "kind"), [(ADMIN_KEY_ENV, "an admin"), (KEY_ENV, "an inference")]
)
def test_a_wrong_key_is_named_before_anything_is_unloaded(
    start, run_test, door, monkeypatch, variable, kind
):
    door.put(QWEN)
    # Each opens only its own part, so the wrong one of the two is a likely mistake.
    monkeypatch.setenv(ADMIN_KEY_ENV, door.admin_key)
    monkeypatch.setenv(KEY_ENV, door.inference_key)
    monkeypatch.setenv(variable, door.inference_key if kind == "an admin" else door.admin_key)

    result = run_test()

    assert result.code == 1 and start.asked == 0 and door.log == []
    assert f"refused the key in {variable}. It has to be {kind} key of Berth" in result.err


@pytest.mark.parametrize("variable", [ADMIN_KEY_ENV, KEY_ENV])
def test_a_key_that_is_not_set_is_named(run, door, config, monkeypatch, variable):
    monkeypatch.delenv(variable)
    kind = "admin key" if variable == ADMIN_KEY_ENV else "key"

    result = run("models", "studio", config=config)

    assert f"{variable}, the variable with the {kind} of 'studio', is not set" in result.err


def test_another_version_of_the_api_is_not_guessed_at(run, door, config):
    door.api_version = 2

    result = run("models", "studio", config=config)

    assert result.code == 1
    assert "something ModelKnots does not understand. It knows version 1 of" in result.err


# A run


def test_a_run_loads_the_model_answers_four_times_and_unloads_it(run_test, door, run, tmp_path):
    result = run_test()

    assert result.code == 0, result.out + result.err
    assert door.log == COMPLETE
    shown = run("show")
    assert shown.line("Engine") == "Engine engines behind Berth 0.4.0, through studio"
    assert shown.line("Model") == f"Model {PHI}, default preset"
    assert shown.line("Tokens") == "Tokens 1,000 in, 512 out"
    assert shown.line("Samples") == "Samples 3 valid"
    stored = everything(tmp_path)
    assert door.admin_key not in stored and door.inference_key not in stored


def test_a_preset_asks_for_its_workload(run_test, door):
    result = run_test(f"{PHI}:coding")

    assert result.code == 0, result.out
    assert door.log == [entry.replace(PHI, "coding") for entry in COMPLETE]
    assert result.line("Model") == f"Model {PHI}, coding preset"


def test_without_a_name_every_model_is_tested_with_its_default_preset(run_test, door, start,
                                                                      config):
    door.models.append(Entry("vectors", task="embeddings"))

    start(model=None, config=config)

    assert [entry.split()[1] for entry in door.log if entry.startswith("load")] == [
        PHI, QWEN, GEMMA
    ]


def test_the_load_lasts_until_the_model_is_ready(run_test, door):
    door.load_s = 0.4

    result = run_test()

    [load] = re.findall(r"Load +(\d+\.\d+) s", result.out)
    assert 0.4 <= float(load) < 0.65


def test_each_engine_gets_the_switch_it_understands(run_test, door):
    result = run_test(PHI, QWEN, GEMMA)

    assert result.code == 0, result.out
    assert result.out.count("Cache     kept out with cache_prompt: false") == 1
    assert result.out.count("Cache     kept out with X-oMLX-Cache: off") == 1
    assert result.out.count("Cache     kept out with a unique first line") == 1
    of_llama, of_omlx, of_other = door.chats[0], door.chats[4], door.chats[8]
    assert of_llama["cache_prompt"] is False and "X-oMLX-Cache" not in of_llama["headers"]
    assert of_omlx["headers"]["X-oMLX-Cache"] == "off" and "cache_prompt" not in of_omlx
    assert of_other["messages"][0]["content"].endswith("\nIt was a dark night.\n")
    assert "cache_prompt" not in of_other and "X-oMLX-Cache" not in of_other["headers"]
    assert all(chat["temperature"] == 0 and chat["ignore_eos"] is True for chat in door.chats)


def test_the_engines_own_figures_are_shown(run_test, door):
    of_llama, of_omlx = run_test(PHI), run_test(QWEN)

    assert of_llama.line("Generation tokens/s").endswith(" 64.0")
    assert of_omlx.line("Generation tokens/s").endswith(" 128.0")


def test_an_engine_that_does_not_count_cached_tokens(run_test, door):
    door.leaves_out = ("prompt_tokens_details",)

    result = run_test()

    assert result.line("Samples") == "Samples 3 unverified, used because none is valid"
    assert "the provider does not say how many tokens were cached" in result.out


@pytest.mark.parametrize(
    ("draft", "state"), [("phi-5-draft", "valid"), (None, "unverified, used because none is valid")]
)
def test_only_what_a_draft_model_drafts_is_known_to_be_new(run_test, door, draft, state):
    door.drafted, door.models[0].draft = 15, draft

    assert run_test().line("Samples") == f"Samples 3 {state}"


def test_an_engine_that_does_not_say_what_it_drafts(run_test, door):
    result = run_test(GEMMA)

    assert result.line("Samples") == "Samples 3 unverified, used because none is valid"
    assert "First answer: unverified" not in result.out


# What goes wrong


def test_a_model_that_cannot_be_loaded_is_a_failed_test_and_the_run_goes_on(run_test, door):
    door.fails_to_load = {GEMMA: "the engine ended with exit code 3"}

    result = run_test(GEMMA, PHI)

    assert result.code == 1
    assert result.line("Failed: ") == (
        f"Failed: Berth could not load {GEMMA}: the engine ended with exit code 3"
    )
    assert door.log[1:] == COMPLETE


def test_a_model_that_is_gone_while_it_loads(run_test, door):
    door.load_s = 0.3
    door.on_command = lambda: threading.Timer(0.1, door.drop, [PHI]).start()

    assert run_test().line("Failed: ") == f"Failed: {PHI} was unloaded while it was loading"


def test_a_model_that_someone_else_loads_at_the_same_moment(run_test, door):
    door.on_command = lambda: door.put(PHI, "loading")

    result = run_test()

    assert f"{PHI} was loaded by someone else at the same moment" in result.line("Failed: ")
    assert not [entry for entry in door.log if entry.startswith("cancel")]


def test_a_load_that_berth_does_not_begin_is_taken_back(run_test, door):
    # It would wait without a limit, and the time is not the model's.
    door.held_in, door.waits_s = "waiting", provider.WAIT_S

    result = run_test()

    assert result.line("Failed: ") == (
        f"Failed: Berth had not begun to load {PHI} after 10 s: there is no room in memory"
    )
    assert door.log == [COMPLETE[0], f"cancel {PHI}"]


def test_a_load_that_is_interrupted_before_it_begins_is_taken_back(run_test, door):
    door.held_in = "waiting"

    def interrupt() -> None:
        if door.log:
            door.on_state = None
            _thread.interrupt_main()

    door.on_state = interrupt

    run_test()

    assert door.log == [COMPLETE[0], f"cancel {PHI}"]


def test_a_load_that_takes_too_long(run_test, door, monkeypatch):
    monkeypatch.setattr(provider, "WORK_S", 0.2)
    door.load_s = 0.6

    result = run_test()

    assert f"{PHI} was still loading after 0 minutes" in result.line("Failed: ")
    # It cannot be taken back any more, so the run waits for it.
    assert door.log == [COMPLETE[0], f"unload {PHI}"]


def test_a_workload_that_leads_elsewhere_by_now(run_test, door):
    def change() -> None:
        door.workloads[0].alias = GEMMA

    door.on_command = change

    result = run_test(f"{PHI}:coding")

    assert result.line("Failed: ") == (
        f"Failed: coding leads to {GEMMA} by now, and not to {PHI}"
    )
    assert door.chats == [] and door.loads == []


@pytest.mark.parametrize(
    ("alias", "why"),
    [
        (GEMMA, f"{GEMMA} answered, and not {PHI}"),
        ("", f"nobody can tell whether {PHI} answered, because the answer has no Berth-Alias"),
    ],
)
def test_an_answer_of_another_model_is_not_taken(run_test, door, alias, why):
    door.says_alias = alias

    assert run_test().line("Failed: ") == f"Failed: {why}"


# What others do


def test_does_not_start_while_a_model_answers(start, run_test, door):
    door.put(GEMMA, in_flight=1)

    result = run_test()

    assert result.code == 1 and f"{GEMMA} is answering a request" in result.err
    assert start.asked == 0 and door.log == []


def test_does_not_start_beside_a_model_that_berth_did_not_load(start, run_test, door):
    # Berth unloads it once nobody uses it, and does not say whether anybody does.
    door.others = ["smollm3-3b"]

    result = run_test()

    assert result.code == 1 and start.asked == 0 and door.log == []
    assert "smollm3-3b (in omlx, not loaded by Berth)" in result.err
    assert "or nobody can tell" in result.err


def test_unloads_what_was_loaded_even_when_it_is_resident(run_test, door):
    door.models[1].resident = True
    door.exit_s = 0.2
    door.put(QWEN)
    door.put("coding")

    result = run_test()

    assert result.line("Unloads") == f"Unloads {PHI}, {QWEN}"
    assert door.log == ["unload coding", f"unload {QWEN}", *COMPLETE]


def test_a_sample_beside_another_answer_is_invalid(run_test, door):
    door.on_chat = lambda number: (
        door.someone_asks(door.loads[0], after_s=0, answer_s=0.1) if number == 3 else None
    )

    result = run_test()

    assert result.line("Sample 2, attempt 1:") == (
        f"Sample 2, attempt 1: invalid, {PHI} was answering another request at the same time"
    )
    assert len(door.chats) == 5


def test_a_sample_beside_the_same_model_with_other_settings_is_invalid(run_test, door):
    door.on_chat = lambda number: door.put("coding") if number == 3 else None

    result = run_test()

    assert "invalid, the engine loaded a model within it" in result.line("Sample 2, attempt 1:")
    assert "unload coding" in door.log
    assert result.line("Samples") == "Samples 3 valid, 1 invalid"


def test_an_answer_that_had_to_load_the_model_is_no_sample(run_test, door):
    # Berth does so by itself, and nothing in the answer says it.
    door.before_chat = lambda number: door.drop(PHI) if number == 3 else None

    result = run_test()

    assert f"load {PHI} with 0 in memory within a request" in door.log
    assert result.line("Sample 2, attempt 1:") == (
        "Sample 2, attempt 1: invalid, the engine loaded a model within it"
    )


def test_an_engine_that_berth_cannot_look_into(run, run_test, door, config):
    door.reaches_omlx = False

    listed, result = run("models", "studio", config=config), run_test()

    assert listed.line("Unseen") == "Unseen nobody can tell now what omlx has in memory"
    assert result.line("Unseen").endswith("Until someone can, no sample is valid")
    assert result.code == 0 and result.line("Samples").startswith("Samples 3 unverified")
    assert "nobody could tell what omlx had in memory" in result.out


# Having the host to itself


RESERVED = "reserve for 120 s"
HELD, LOST, UNCLEAR = (f"Note {note}" for note in (
    reserving.HELD, reserving.LOST, reserving.UNCLEAR
))


@pytest.fixture
def newer(door, monkeypatch):
    """A Berth that can reserve its host. The reservation is short, so that it needs renewing."""
    door.can_reserve = True

    def lasts(seconds: float) -> None:
        monkeypatch.setattr(reserving, "LASTS_S", seconds)
        monkeypatch.setattr(reserving, "RENEW_S", seconds / 5)
        monkeypatch.setattr(reserving, "AGAIN_S", seconds / 10)

    door.lasts = lasts
    return door


def ids_sent(door) -> list[str | None]:
    return [chat["headers"].get("X-Berth-Reservation") for chat in door.chats]


def test_an_older_berth_is_tested_without_a_reservation(run_test, door):
    result = run_test()

    assert not [path for _, path, _ in door.received if "reservation" in path]
    assert ids_sent(door) == [None] * 4
    assert "Reserves" not in result.out and "reserved" not in result.out
    assert "Nothing is loaded again." in result.out


def test_a_run_has_the_host_to_itself_from_the_yes_to_the_end(run_test, newer, run, tmp_path):
    newer.put(GEMMA)

    result = run_test(answer=lambda: "n" if newer.log else "y")

    assert newer.log == [RESERVED, f"unload {GEMMA}", *COMPLETE, "not reserved"]
    assert ids_sent(newer) == newer.ids * 4
    assert result.line("Reserves") == (
        "Reserves the host. Berth refuses the requests of everybody else until the run ends"
    )
    assert result.line("Note") == HELD
    assert result.line("Samples").startswith("Samples 3 valid")
    # Whoever knows the id has the reservation.
    [id] = newer.ids
    assert id not in result.out + result.err + run("show", "--configuration").out
    assert id not in everything(tmp_path) and "X-Berth" not in everything(tmp_path)


def test_nothing_is_reserved_after_a_no(run_test, newer):
    assert run_test(answer="n").code == 1
    assert newer.log == [] and newer.ids == []


def test_a_resident_model_comes_back_after_the_run(run_test, newer):
    newer.models[1].resident = True
    newer.put(QWEN)

    result = run_test()

    assert "at the end. Berth then loads its resident models again." in result.out
    assert newer.log == [
        RESERVED, f"unload {QWEN}", *COMPLETE, "not reserved", f"load {QWEN} with 0 in memory"
    ]
    assert result.line("Samples").startswith("Samples 3 valid")


def test_the_requests_of_others_are_refused_meanwhile(run_test, newer):
    others = []

    def ask(number: int) -> None:
        others.append(httpx.post(
            f"{newer.address}/v1/chat/completions",
            json={"model": GEMMA},
            headers={"Authorization": f"Bearer {newer.inference_key}"},
        ))

    newer.on_chat = ask

    result = run_test()

    assert [answer.status_code for answer in others] == [503] * 4
    assert newer.log.count("refused") == 4 and f"load {GEMMA}" not in "".join(newer.log)
    assert result.line("Samples").startswith("Samples 3 valid")


def test_a_reservation_makes_no_other_doubt_go_away(run_test, newer):
    # Someone may use the oMLX without Berth, or change its settings.
    assert run_test(QWEN).line("Samples").startswith("Samples 3 unverified")


@pytest.mark.parametrize("since", ["before", "during the question"])
def test_does_not_start_while_somebody_else_has_the_host(start, run_test, newer, run, since):
    def reserve() -> str:
        newer.reserve_for("nightly-bench", 600)
        return "y"

    if since == "before":
        reserve()
    newer.put(GEMMA)

    result = run_test(answer=reserve)

    assert result.code == 1 and start.asked == (since != "before")
    [until] = re.fullmatch(
        r"error: the host is reserved for nightly-bench until (\d\d:\d\d), or longer if that is "
        r"renewed\. Nothing was started\n",
        result.err,
    ).groups()
    assert until in [
        f"{datetime.now() + timedelta(minutes=10, seconds=late):%H:%M}" for late in (0, -30)
    ]
    # It stays the other one's.
    assert newer.log == [] and newer.reserved.holder == "nightly-bench" and newer.renewals == 0
    assert "Tests " not in run("show").out


def test_listing_says_who_has_the_host(run, newer, config):
    assert "Reserved" not in run("models", "studio", config=config).out
    newer.reserve_for("nightly-bench", 600)

    result = run("models", "studio", config=config)

    assert result.line("Reserved").startswith("Reserved for nightly-bench until ")


def test_the_reservation_lasts_through_a_long_load_and_a_long_answer(run_test, newer):
    newer.lasts(0.4)
    newer.load_s = 1
    newer.on_chat = lambda number: time.sleep(1) if number == 2 else None

    result = run_test()

    assert newer.log == ["reserve for 0.4 s", *COMPLETE, "not reserved"]
    assert newer.renewals >= 8
    assert result.line("Note") == HELD
    asked = len(newer.received)
    time.sleep(0.3)
    assert len(newer.received) == asked


def test_a_berth_that_does_not_answer_for_a_moment_loses_no_reservation(run_test, newer):
    newer.lasts(1)

    def wait(number: int) -> None:
        if number == 2:
            newer.renews = False
            time.sleep(0.5)
            newer.renews = True
            time.sleep(1)

    newer.on_chat = wait

    result = run_test()

    assert result.line("Note") == HELD and "note:" not in result.out


def test_the_host_is_given_back_before_the_report(run_test, newer, monkeypatch):
    read, reserved = Results.read, []

    def slowly(self, run):
        reserved.append(newer.reserved)
        return read(self, run)

    monkeypatch.setattr(Results, "read", slowly)

    run_test()

    assert reserved == [None]


def test_a_reservation_that_is_over_when_everything_is_unloaded_is_not_missed(run_test, newer):
    def end() -> None:
        if newer.log[-1:] == [COMPLETE[-1]]:
            newer.on_state = None
            newer.end_reservation()

    newer.on_state = end

    result = run_test()

    assert result.line("Note") == HELD and "note:" not in result.out


def test_a_reservation_that_the_owner_ends_is_missed_and_not_taken_again(run_test, newer, run):
    newer.lasts(0.2)
    newer.models[1].resident = True
    newer.put(QWEN)

    def end(number: int) -> None:
        if number == 3:
            newer.end_reservation()
            time.sleep(0.2)

    newer.on_chat = end

    result = run_test(PHI, GEMMA)

    assert len(newer.ids) == 1 and newer.log.count("not reserved") == 1
    said = "note: the host is no longer reserved for this run"
    assert result.out.count(said) == 1
    assert result.out.index("Sample 2 of 3") < result.out.index(said)
    # Its resident model is there again, which others may use now.
    assert result.line("Sample 2, attempt 1:").startswith(
        "Sample 2, attempt 1: invalid, the engine loaded a model within it"
    )
    assert f"unload {QWEN}" in newer.log[newer.log.index("not reserved") :]
    assert ids_sent(newer) == newer.ids * 3 + [None] * 6
    # From then on it is as with a Berth that cannot reserve.
    notes = [" ".join(line.split()) for line in result.out.splitlines() if "Note  " in line]
    assert notes == [LOST] * 2
    assert result.out.count("3 valid") == 2 and result.code == 0


def test_a_reservation_that_runs_out_is_noticed_as_soon_as_berth_answers(run_test, newer):
    newer.lasts(0.3)
    newer.renews = False

    def wait(number: int) -> None:
        if number == 2:
            time.sleep(0.6)
            newer.renews = True

    newer.on_chat = wait

    result = run_test()

    assert "the host is no longer reserved for this run" in result.out
    assert result.line("Note") == LOST and newer.ids[1:] == []


def test_a_berth_that_answers_no_renewal_leaves_a_doubt(run_test, newer):
    newer.renews = False

    result = run_test()

    assert result.line("Note") == UNCLEAR
    assert "It ends by itself within 2 minutes" in result.line("note:")
    assert newer.ids[0] not in result.out + result.err
    # It may still be there.
    assert ids_sent(newer) == newer.ids * 4


def test_others_who_reserve_the_host_after_a_loss_are_named(run_test, newer):
    def give_away(number: int) -> None:
        if number == 2:
            newer.end_reservation()
            newer.reserve_for("nightly-bench")

    newer.on_chat = give_away

    result = run_test()

    assert "The host is reserved for nightly-bench." in result.line("Failed: ")
    assert newer.reserved.holder == "nightly-bench" and newer.log[-1] == f"unload {PHI}"


@pytest.mark.parametrize("times", [1, 2])
def test_ctrl_c_ends_the_reservation_too(run_test, newer, times):
    newer.exit_s = 0.3

    def again() -> None:
        if newer.log[-1] == f"unload {PHI}":
            newer.on_state = None
            _thread.interrupt_main()

    def interrupt(number: int) -> None:
        if number == 2:
            newer.on_state = again if times == 2 else None
            _thread.interrupt_main()

    newer.on_chat = interrupt

    result = run_test()

    assert result.code == 1
    assert newer.log == [RESERVED, COMPLETE[0], *[f"chat {PHI}"] * 2, COMPLETE[-1], "not reserved"]


def test_a_run_that_cannot_be_stored_gives_the_host_back(run_test, newer, monkeypatch):
    def fail(*_: object) -> None:
        raise storage.StorageFailed("the results file", "it is full")

    monkeypatch.setattr(Results, "start_run", fail)

    result = run_test()

    assert result.code == 1 and "it is full" in result.err
    assert newer.log == [RESERVED, "not reserved"]


def test_a_run_that_the_service_or_the_web_app_stops_gives_the_host_back(newer, run, config):
    run("models", "studio", config=config)
    is_under_way = threading.Event()
    newer.on_chat = lambda number: (is_under_way.set(), time.sleep(1))
    at_work = service.Service(place(), [], print)
    command = at_work.begin(["run", "--prompt=three-men-in-a-boat"], ["studio", PHI])
    try:
        deadline = time.monotonic() + 30
        while not command.question and time.monotonic() < deadline:
            time.sleep(0.02)
        command.answer(True)
        assert is_under_way.wait(30)
        command.stop()
        assert command.wait(60)
    finally:
        command.stop()

    assert newer.log == [RESERVED, COMPLETE[0], COMPLETE[1], COMPLETE[-1], "not reserved"]


# What is stored with it


def test_the_memory_used_is_what_berth_measured_when_the_model_was_loaded(run_test, door):
    door.measured = (9 * 1024**3, "now")

    def grow(number: int) -> None:
        door.loads[0].measured = (12_000_000_000, "now")

    door.on_chat = grow

    # Never what is reserved for it, and not what the prompt has added.
    assert run_test().line("Memory") == "Memory 9.0 GiB used by the model after its load"


def test_the_memory_used_may_be_known_only_later_when_it_is_from_the_load(run_test, door):
    def notice(number: int) -> None:
        door.loads[0].measured = (17 * 1024**3, "load")

    door.on_chat = notice

    assert run_test(QWEN).line("Memory") == "Memory 17.0 GiB used by the model after its load"


def test_without_a_measurement_the_memory_used_is_unknown(run_test, door):
    def grow(number: int) -> None:
        door.loads[0].measured = (12_000_000_000, "now")

    door.on_chat = grow

    result = run_test()

    assert result.line("Memory") == "Memory used by the model unknown"
    assert "the size of the model is unknown" in result.line("Load")


def test_the_configuration_names_the_engine_and_what_berth_gives_it(run_test, door, run):
    door.models[0].draft = "phi-5-draft"
    door.models[0].options = {
        "threads": 8, "flash-attn": "on", "mlock": True, "grammar": "a secret text",
        "chat-template-kwargs": json.dumps({"enable_thinking": False}), "timeout": 60,
    }

    result = run_test()

    assert result.line("Settings").startswith(
        "Settings engine gguf-engine, context_length 16384, parallel 1, drafting on, "
        "draft phi-5-draft, options.threads 8, options.flash-attn on, options.mlock on, "
        "options.grammar (text, sha256 "
    )
    assert "secret" not in result.out
    # Neither its version nor its command is known, and those may differ the next time.
    assert result.line("Config").startswith("Config no fingerprint")
    shown = run("show", "--configuration")
    assert shown.section("Saved for the model")[-1] == (
        "Without effect: task chat, engine_from host, idle_unload_s 900, resident off, "
        "options.timeout 60"
    )
    assert shown.section("What engines behind Berth decided") == [
        "could not be read: Berth does not tell the version of the engine, or what it was started "
        "with besides"
    ]
    assert shown.section("Engine-wide settings") == ["nothing"]
    assert shown.section("Request") == ["temperature 0", "cache_prompt off", "ignore_eos on"]
    # The budget with the pool of its oMLX.
    assert shown.line("Memory limit").startswith("Memory limit 102.4 GiB")


def test_nobody_can_tell_whether_the_settings_of_an_omlx_stay_the_same(run_test, door):
    result = run_test(QWEN)

    assert result.line("Samples") == "Samples 3 unverified, used because none is valid"
    assert "nobody could tell whether the settings stayed the same" in result.out


def test_settings_that_are_changed_during_the_test(run_test, door):
    def change(number: int) -> None:
        door.models[0].context_length = 8192

    door.on_chat = change

    result = run_test()

    assert "context_length changed from 16384 to 8192 during the test" in result.out


def test_what_to_know_about_the_load(run_test, door):
    door.waits_s, door.cut_to = 3.2, 2048

    notes = [line for line in run_test().out.splitlines() if line.startswith("Note")]

    assert notes == [
        "Note      the load holds 3.2 s in which Berth had not begun it yet: it waited for room or "
        "made the files ready",
        "Note      the engine has cut the context length to 2,048",
    ]


# With ModelHarbor


def test_the_artifact_is_the_one_whose_revision_berth_names(run_test, door, with_catalog):
    result = run_test(config=with_catalog)

    assert result.code == 0, result.out
    assert result.line("Artifacts") == "Artifacts all fully known to ModelHarbor"
    assert result.line("Artifact") == f"Artifact someone/{PHI}, 4bit, revision {COMMIT}"
    assert result.line("Origin") == "Origin local"


def test_the_files_that_are_loaded_count_and_not_those_of_the_next_load(
    run_test, door, of_catalog, with_catalog
):
    newer = "f" * 40

    def update(number: int) -> None:
        # The files in memory stay the older ones.
        door.models[0].revision = f"{PHI}@{newer}"

    door.on_chat = update
    of_catalog.artifacts.append(Artifact(9, PHI, f"someone/{PHI}", newer))

    assert run_test(config=with_catalog).line("Artifact").endswith(COMMIT)


@pytest.mark.parametrize(
    ("revision", "why"),
    [
        (None, "Berth does not have its files from ModelHarbor"),
        (f"{PHI}@{'f' * 40}", f"ModelHarbor has no revision {PHI}@{'f' * 40}"),
        (
            f"{PHI}@lock-{'a' * 64}",
            "it is a local artifact in ModelHarbor, without a revision to know it by",
        ),
    ],
)
def test_an_artifact_that_cannot_be_told_for_certain_is_unknown(
    run_test, door, with_catalog, revision, why
):
    door.models[0].revision = revision

    result = run_test(config=with_catalog)

    assert result.code == 0, result.out
    assert result.line("Artifact") == (
        f"Artifact unknown, so the model goes by its name in engines behind Berth: {why}"
    )


@pytest.mark.parametrize("is_draft", [False, True])
def test_a_model_that_would_be_copied_first_is_not_tested(
    run, run_test, door, config, is_draft
):
    phi = door.models[0]
    phi.revision = f"{PHI}@{COMMIT}"
    if is_draft:
        phi.draft, phi.drafts = "phi-5-draft", {"phi-5-draft": False}
    else:
        phi.on_serving_tier = False
    door.workloads = []

    listed, result = run("models", "studio", config=config), run_test()

    whose = "the files of its draft model" if is_draft else "its files"
    why = f"{whose} are not on the SSD, so Berth would have them copied first"
    assert listed.section("Skipped") == [f"{PHI} {why}"]
    assert result.code == 1 and f"{PHI} cannot be tested: {why}" in result.err
    assert door.log == []


def test_a_copy_that_begins_with_the_load_is_not_counted_as_one(run_test, door, with_catalog):
    # Berth's list said that the files were there.
    door.copies = True

    result = run_test(config=with_catalog)

    assert result.line("Failed: ") == (
        f"Failed: Berth has the files of {PHI} copied to the SSD first, which is no part of a "
        "load. Test it once they are there"
    )
    assert door.log == [COMPLETE[0], f"cancel {PHI}"]


def test_no_model_is_copied_for_a_test_through_berth(run, run_test, door, of_catalog,
                                                     with_catalog):
    of_catalog.artifacts.append(
        Artifact(9, "glm-5", "someone/GLM-5-4bit", COMMIT, copies={NAS: "verified"})
    )

    listed, result = run("models", "studio", config=with_catalog), run_test(
        "glm-5", config=with_catalog
    )

    why = "ModelKnots has no model copied for a test through Berth"
    assert listed.out.endswith(f"note: what ModelHarbor could copy is not listed: {why}\n")
    assert result.code == 1 and "studio has no model glm-5" in result.err and why in result.err
    assert of_catalog.asked == [] and door.log == []
