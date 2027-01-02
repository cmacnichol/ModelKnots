"""One model through several engines, with one question before all of it."""

import json
import re
from contextlib import closing
from pathlib import Path

import pytest
from conftest import to_layout_anywhere
from fake_front_door import OMLX, Entry, FakeFrontDoor
from fake_llama_server import FakeLlamaServer
from fake_llama_server import Model as LlamaModel
from keeping import only_in_postgresql, opened, place
from past import NEW, QWEN, Past, artifact, failed, past_run, skipped

from modelknots import measure, results, tables
from modelknots.choosing import Choice
from modelknots.config import ProviderConfig
from modelknots.matchup import order
from modelknots.prompt import Prompt
from modelknots.providers.base import Snapshot
from modelknots.results import Results, Side, Turn

GGUF = "Qwen3-30B-Q4"
ADMIN_KEY_ENV = "MODELKNOTS_TEST_ADMIN_KEY"
LLAMA_KEY_ENV = "MODELKNOTS_TEST_LLAMA_KEY"
DOOR_KEY_ENV = "MODELKNOTS_TEST_DOOR_KEY"
RUNS = "SELECT matchup_id, matchup_round, matchup_side, provider FROM run ORDER BY id"
STUDIO, PC = ("studio", QWEN), ("pc", GGUF)


@pytest.fixture
def llama(monkeypatch):
    with FakeLlamaServer().running() as fake:
        monkeypatch.setenv(LLAMA_KEY_ENV, fake.key)
        fake.models = [LlamaModel(GGUF), LlamaModel("Other")]
        yield fake


@pytest.fixture
def door(monkeypatch):
    with FakeFrontDoor().running() as fake:
        monkeypatch.setenv(DOOR_KEY_ENV, fake.inference_key)
        monkeypatch.setenv(ADMIN_KEY_ENV, fake.admin_key)
        fake.models = [Entry("a"), Entry("b", engine=OMLX)]
        yield fake


@pytest.fixture
def both(studio, llama):
    return (
        f"{studio}  - name: pc\n    type: llama-server\n    address: {llama.address}\n"
        f"    key_env: {LLAMA_KEY_ENV}\n"
    )


@pytest.fixture
def with_door(door):
    return lambda before="\nproviders:\n": (
        f"{before}  - name: front\n    type: berth\n    address: {door.address}\n"
        f"    key_env: {DOOR_KEY_ENV}\n    admin_key_env: {ADMIN_KEY_ENV}\n"
    )


@pytest.fixture
def hold(start, run, monkeypatch, both):
    """Holds these sides against each other, and keeps the questions in `questions`."""

    def hold(*sides, more=(), answer="y", config=both):
        hold.questions = []

        def reply(question):
            hold.questions.append(question.strip())
            return answer() if callable(answer) else answer

        monkeypatch.setattr("builtins.input", reply)
        named = [word for side in sides or (STUDIO, PC) for word in ("--side", *side)]
        return run("matchup", "run", *named, "--prompt", "prompt.txt", *more, config=config)

    return hold


def rounds(result) -> list[str]:
    """The table of the rounds in the report, with single spaces."""
    lines = [" ".join(line.split()) for line in result.out.splitlines()]
    at = max(n for n, line in enumerate(lines) if line.startswith("Round Side Run"))
    return [line for line in lines[at + 1:] if re.match(r"\d+ \d+ ", line)]


# How it runs


def test_each_round_begins_with_the_next_side():
    assert list(order(3, 4)) == [
        (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (2, 1), (3, 3), (3, 1), (3, 2),
        (4, 1), (4, 2), (4, 3),
    ]


def test_two_direct_providers_are_tested_in_two_rounds(hold, omlx, llama, stored):
    result = hold()

    assert result.code == 0, result.err + result.out
    assert hold.questions == ["Start? [y/N]"]
    assert stored(RUNS) == [
        (1, 1, 1, "studio"), (1, 1, 2, "pc"), (1, 2, 2, "pc"), (1, 2, 1, "studio"),
    ]
    assert stored("SELECT count(*) FROM test") == [(4,)]
    assert len(omlx.chats) == len(llama.chats) == 8
    assert not [model for model in omlx.models if model.loaded]
    assert all(model.status == "unloaded" for model in llama.models)


def test_nothing_else_is_in_memory_while_a_side_is_tested(hold, omlx, llama):
    """Neither what was there before, nor what the side before it has left."""
    omlx.models[1].loaded = True
    llama.models[1].status = "loaded"
    beside = []
    omlx.on_chat = lambda _: beside.extend(m.id for m in llama.models if m.status != "unloaded")
    llama.on_chat = lambda _: beside.extend(m.id for m in omlx.models if m.loaded)

    result = hold()

    assert result.code == 0, result.err + result.out
    assert beside == []
    # Each is named before the question.
    assert result.under("Unloads") == ["studio: Gemma-4", "pc: Other"]


def test_two_sides_of_one_provider(hold, omlx, stored):
    result = hold(STUDIO, ("studio", "Gemma-4"), more=("--rounds", "1"))

    assert result.code == 0, result.err + result.out
    assert result.under("Unloads") == ["studio: nothing, no model is loaded"]
    assert stored("SELECT model FROM test ORDER BY id") == [(QWEN,), ("Gemma-4",)]


def test_through_one_berth(hold, door, with_door, stored):
    door.can_reserve = True

    result = hold(("front", "a"), ("front", "b"), config=with_door())

    assert result.code == 0, result.err + result.out
    assert stored("SELECT model FROM test ORDER BY id") == [("a",), ("b",), ("b",), ("a",)]
    # One reservation for all of it.
    assert len(door.ids) == 1 and door.reserved is None
    assert door.loads == []


def test_through_a_berth_and_a_direct_provider(hold, door, with_door, studio):
    result = hold(("front", "a"), STUDIO, config=with_door(studio))

    assert result.code == 0, result.err + result.out
    [warning] = result.under("Warning")
    assert "studio could be on the same host as front" in warning
    assert "Berth unloads what it did not load" in warning


def test_three_sides_and_other_rounds(hold, stored):
    result = hold(STUDIO, PC, ("studio", "Gemma-4"), more=("--rounds", "3"))

    assert result.code == 0, result.err + result.out
    assert [row[2] for row in stored(RUNS)] == [1, 2, 3, 2, 3, 1, 3, 1, 2]
    assert result.under("Order") == [
        "round 1: side 1, then 2, then 3",
        "round 2: side 2, then 3, then 1",
        "round 3: side 3, then 1, then 2",
    ]


def test_a_no_changes_nothing(hold, omlx, llama, run):
    omlx.models[1].loaded = True

    result = hold(answer="n")

    assert result.code == 1 and "Nothing was started." in result.out
    assert omlx.models[1].loaded and omlx.chats == llama.chats == []
    assert "error" in run("matchup", "show").err


def test_a_no_stores_nothing_beside_earlier_results(hold, run, stored):
    past_run()

    assert hold(answer="n").code == 1

    assert stored("SELECT count(*) FROM run") == [(1,)]
    assert run("matchup", "show").err == "error: there is no matchup yet\n"


# What stops it before the question


@pytest.mark.parametrize(
    ("sides", "why"),
    [
        ((STUDIO,), "at least two sides"),
        ((STUDIO, STUDIO), f"two sides are the same: {QWEN}, default preset, through studio"),
        ((STUDIO, ("pc", "Nobody")), "pc has no model Nobody"),
        ((STUDIO, ("pc", f"{GGUF}:fast")), "has no preset fast"),
        ((STUDIO, ("laptop", GGUF)), "there is no provider 'laptop'"),
    ],
)
def test_what_cannot_be_held_against_each_other(hold, omlx, llama, sides, why):
    result = hold(*sides)

    assert result.code == 1 and why in result.err, result.err
    assert hold.questions == [] and omlx.chats == llama.chats == []


def test_two_names_of_one_address_are_one_engine(hold, studio, omlx):
    twice = studio + studio.split("providers:\n")[1].replace("name: studio", "name: again")

    result = hold(STUDIO, ("again", "Gemma-4"), config=twice)

    assert result.code == 1 and "studio and again have the same address" in result.err


def test_a_provider_in_use_stops_it(hold, llama):
    llama.models[1].status, llama.models[1].running = "loaded", 1

    result = hold()

    assert result.code == 1 and "Other is answering a request" in result.err
    assert hold.questions == []


def test_a_model_that_would_have_to_be_copied_is_refused(hold, both, harbor, glm):
    config = both.replace(
        "    type: omlx\n", "    type: omlx\n    modelharbor_engine: host-1/omlx\n"
    ) + f"\nmodelharbor:\n  address: {harbor.address}\n"

    result = hold(("studio", "glm-5"), PC, config=config)

    assert result.code == 1 and hold.questions == []
    assert "ModelHarbor would have to copy glm-5 to the SSD first" in result.err
    assert harbor.asked == []


def test_modelharbor_names_the_build_of_a_side(hold, both, harbor, run, omlx):
    """Its own name for a model that the engine lists will do."""
    config = both.replace(
        "    type: omlx\n", "    type: omlx\n    modelharbor_engine: host-1/omlx\n"
    ) + f"\nmodelharbor:\n  address: {harbor.address}\n"

    result = hold(("studio", "qwen3-30b"), PC, config=config)

    assert result.code == 0, result.err + result.out
    assert result.line("Artifacts").startswith("Artifacts side 2: ")
    assert "Build     mlx-community/Qwen3-30B-4bit, 4bit, revision 0123456789abcdef" in result.out
    assert f"Side 1    {QWEN}, default preset, through studio" in result.out
    assert harbor.asked == []


# One at a time


def test_another_run_on_any_of_its_providers_is_refused(hold, run, llama, both, monkeypatch):
    tried = []

    def try_it(number):
        if number == 2:
            with closing(Results(place(), create=False)) as other:
                for name in ("studio", "pc"):
                    setup = ProviderConfig(
                        name, "omlx", "http://x.example.lan", None, (), None, None, None
                    )
                    with pytest.raises(Exception) as refused:
                        other.have_to_ourselves(setup)
                    tried.append(str(refused.value))
                shown.append(other.read_matchup(None))

    shown = []
    llama.on_chat = try_it

    assert hold(more=("--rounds", "1")).code == 0

    assert len(tried) == 2
    for name, why in zip(("studio", "pc"), tried, strict=True):
        assert re.fullmatch(
            rf"{name} is part of matchup 1, which has been going on since \d\d:\d\d. "
            "Nothing was started", why
        )
    assert shown[0].is_going_on and not shown[0].ended


def test_it_is_refused_while_a_provider_is_being_tested(hold, omlx, llama):
    past_run()
    setup = ProviderConfig("pc", "llama-server", llama.address, None, (), None, None, None)
    with closing(Results(place(), create=True)) as other:
        other.have_to_ourselves(setup)

        result = hold()

    assert result.code == 1 and "another ModelKnots is testing pc" in result.err
    assert hold.questions == [] and omlx.chats == []


# What goes wrong on the way


def test_a_side_that_fails_leaves_the_others_running(hold, llama, stored):
    llama.fails_to_load = {GGUF: 1}

    result = hold()

    assert result.code == 1
    assert [outcome is None for outcome, in stored("SELECT error FROM test ORDER BY id")] == [
        True, False, False, True,
    ]
    assert result.line("Tested in 2").startswith("Tested in 2 of 2 rounds")
    assert result.line("Tested in 0") == "Tested in 0 of 2 rounds, 2 failed"
    shown = rounds(result)
    assert shown[1].startswith("1 2 2 failed: ") and shown[2].startswith("2 2 3 failed: ")


def test_a_side_is_skipped_while_another_one_is_in_use(hold, llama, monkeypatch):
    """After as long as a run waits today."""
    monkeypatch.setattr(measure, "BUSY_S", 0.2)

    def someone_asks():
        llama.models[1].status, llama.models[1].running = "loaded", 1
        return "y"

    result = hold(answer=someone_asks, more=("--rounds", "1"))

    assert result.code == 1
    assert rounds(result)[0].startswith("1 1 1 skipped: pc: Other was still answering")


def test_an_engine_that_is_gone_costs_the_others_only_their_certainty(hold, llama, stored):
    """It may have crashed. Then nobody can tell what it has in memory."""

    def crash():
        llama.answers = {
            path: (500, b"") for path in ("/models", "/v1/models", "/props", "/slots", "/health")
        }
        return "y"

    result = hold(more=("--rounds", "1"), answer=lambda: "y")
    assert result.code == 0
    llama.on_chat = lambda _: crash()

    result = hold(PC, STUDIO, more=("--rounds", "1"))

    assert result.code == 1
    assert "nobody could tell what pc had in memory" in result.out
    states = stored(
        "SELECT DISTINCT sample.state FROM sample JOIN test ON test.id = sample.test_id "
        "JOIN run ON run.id = test.run_id WHERE run.matchup_id = 2 AND run.provider = 'studio'"
    )
    assert states == [("unverified",)]


@pytest.mark.parametrize("engine", ["omlx", "llama"])
def test_ctrl_c_ends_all_of_it_and_empties_every_provider(hold, omlx, llama, engine, run):
    fake = {"omlx": omlx, "llama": llama}[engine]

    def interrupt(_):
        import _thread

        _thread.interrupt_main()

    fake.on_chat = interrupt

    result = hold()

    assert result.code == 1
    assert not [model for model in omlx.models if model.loaded]
    assert all(model.status == "unloaded" for model in llama.models)
    assert len(omlx.chats) + len(llama.chats) < 10
    shown = run("matchup", "show")
    assert ", interrupted" in shown.line("Matchup")
    assert rounds(shown)[-1] == "2 1 - not tested, because the matchup was interrupted"
    assert "failed: interrupted" in shown.out


def test_a_fixed_llama_server_is_warned_about(hold, llama):
    llama.is_router = False
    llama.models = [LlamaModel(GGUF, status="loaded")]

    result = hold(STUDIO, ("pc", f"{GGUF}.gguf"))

    assert result.code == 0, result.err + result.out
    assert result.under("Unloads")[-1] == "pc: nothing, because it cannot"
    assert "pc serves only the model it was started with and cannot unload it" in result.out
    assert "pc could not unload its model, so that held memory" in result.out
    assert llama.models[0].status == "loaded"


# Sides on different hosts


@pytest.fixture
def on(both):
    """The config file with these hosts for `studio` and `pc`."""

    def on(studio, pc):
        config = both
        for kind, host in (("omlx", studio), ("llama-server", pc)):
            if host:
                line = f"    type: {kind}\n"
                config = config.replace(line, f"{line}    host: {host}\n")
        return config

    return on


def test_what_is_in_use_on_another_host_does_not_matter(hold, on, llama, stored, monkeypatch):
    monkeypatch.setattr(measure, "BUSY_S", 0.2)

    def someone_asks():
        llama.models[1].status, llama.models[1].running = "loaded", 1
        return "y"

    result = hold(config=on("mac", "box"), answer=someone_asks, more=("--rounds", "1"))

    assert result.code == 1
    shown = rounds(result)
    assert "skipped" not in shown[0] and shown[1].startswith("1 2 2 skipped: Other was still")
    assert stored("SELECT DISTINCT state FROM sample") == [("valid",)]


def test_a_model_on_another_host_stays_until_its_own_turn(hold, on, omlx, llama):
    llama.models[1].status = "loaded"
    beside = []
    omlx.on_chat = lambda _: beside.append(llama.models[1].status)

    result = hold(config=on("mac", "box"), more=("--rounds", "1"))

    assert result.code == 0, result.err + result.out
    assert beside == ["loaded"] * 4
    assert llama.models[1].status == "unloaded"
    assert "before each test on its host and at the end" in result.out


def test_another_host_that_is_gone_costs_the_others_nothing(hold, on, llama, stored):
    def crash(_):
        llama.answers = {
            path: (500, b"") for path in ("/models", "/v1/models", "/props", "/slots", "/health")
        }

    llama.on_chat = crash

    result = hold(PC, STUDIO, config=on("mac", "box"), more=("--rounds", "1"))

    assert result.code == 1 and "nobody could tell what pc had" not in result.out
    assert stored(
        "SELECT DISTINCT sample.state FROM sample JOIN test ON test.id = sample.test_id "
        "JOIN run ON run.id = test.run_id WHERE run.provider = 'studio'"
    ) == [("valid",)]


@pytest.mark.parametrize("hosts", [("mac", None), ("mac", "mac"), ("mac", "MAC"), (None, None)])
def test_sides_that_can_share_a_host_still_wait_for_each_other(hold, on, omlx, llama, hosts):
    llama.models[1].status = "loaded"
    beside = []
    omlx.on_chat = lambda _: beside.append(llama.models[1].status)

    result = hold(config=on(*hosts), more=("--rounds", "1"))

    assert result.code == 0, result.err + result.out
    assert set(beside) == {"unloaded"}
    assert "different hosts" not in result.out and "on its host" not in result.out


def test_the_plan_and_the_report_name_the_hosts(hold, on, run):
    result = hold(config=on("mac", "box"), more=("--rounds", "1"))

    assert result.code == 0, result.err + result.out
    assert result.out.count("the sides are on different hosts, mac and box") == 2
    assert "pc and studio" not in result.out
    # Both of the simulated engines are at 127.0.0.1.
    assert "studio and pc have other hosts set, but the same computer" in result.out
    shown = run("matchup", "show").out
    assert "Host      mac\n          chip M3 Ultra, gpu_cores 80, memory_gb 512\n" in shown
    assert "Host      box\n" in shown


def test_a_side_without_a_host_among_others_is_named(hold, on, omlx):
    address = omlx.address.replace("127.0.0.1", "localhost")
    config = on("mac", "box") + (
        f"  - name: third\n    type: omlx\n    address: {address}\n"
        "    key_env: MODELKNOTS_TEST_KEY\n"
    )

    result = hold(STUDIO, PC, ("third", "Gemma-4"), config=config, answer="n")

    assert "no host is set for third, so it counts as being on the host of every" in result.out


def test_a_fixed_model_holds_no_memory_on_another_host(hold, on, llama):
    llama.is_router = False
    llama.models = [LlamaModel(GGUF, status="loaded")]

    result = hold(STUDIO, ("pc", f"{GGUF}.gguf"), config=on("mac", "box"))

    assert result.code == 0, result.err + result.out
    assert "holds memory" not in result.out and "held memory" not in result.out


@pytest.mark.parametrize(("host", "is_warned"), [("mac", True), ("box", False)])
def test_a_direct_provider_on_another_host_than_berth(
    hold, door, with_door, studio, host, is_warned
):
    line = "    type: omlx\n"
    config = with_door(studio.replace(line, f"{line}    host: {host}\n"))
    config = config.replace("    type: berth\n", "    type: berth\n    host: mac\n")

    result = hold(("front", "a"), STUDIO, config=config, answer="n")

    assert ("could be on the same host as front" in result.out) == is_warned


def test_another_host_has_a_file_cache_of_its_own(run):
    past_matchup(
        (1, 1, Past()), (1, 2, Past()), (1, 3, Past()), sides=3, count=1,
        hosts=("mac", "box", "Mac"),
    )

    shown = rounds(run("matchup", "show"))

    assert "file cache" not in shown[0] and "file cache" not in shown[1]
    assert shown[2].endswith("another side has read the same files before")


def test_a_matchup_from_before_there_were_hosts_is_shown_as_it_was(run, stored):
    past_matchup((1, 1, Past()), (1, 2, Past()), count=1)
    before = run("matchup", "show")
    with opened(Path()) as db:
        [(sides,)] = db.execute("SELECT sides FROM matchup").fetchall()
        older = json.dumps([
            {name: value for name, value in side.items() if name != "host"}
            for side in json.loads(sides)
        ])
        db.execute(f"UPDATE matchup SET sides = '{older}'")
    to_layout_anywhere(15)

    assert run("matchup", "show") == before and before.code == 0


# What is shown


def past_matchup(*turns, sides=2, count=2, ended=True, where=None, hosts=(None,) * 3):
    """Stores one whose runs have these tests: for each its round, its side and the test."""
    setups = [
        ProviderConfig(name, "omlx", f"http://{name}.example.lan", None, (), None, 7.4e9, None)
        for name in ("studio", "pc", "laptop")[:sides]
    ]
    text = Prompt("night.txt", "It was a dark night.\n")
    with closing(Results(where or place(), create=True)) as store:
        number = store.start_matchup(
            [
                Side(each.name, each.address, Choice(QWEN, "default"), host)
                for each, host in zip(setups, hosts, strict=False)
            ],
            count, text, 512,
        )
        for of_round, side, test in turns:
            run = store.start_run(
                setups[side - 1], Snapshot("oMLX", "0.8.9", (), ()), text, 512,
                turn=Turn(number, of_round, side),
            )
            test.write(store, run)
            store.end_run(run)
        if ended:
            store.end_matchup(number)
    return number


OTHER_FILES = artifact("someone/Qwen3-GGUF", format="gguf", quantization="Q4", revision=NEW)


def test_medians_and_ranges_are_of_all_rounds(run):
    slow = Past(writing_s=(1.1, 2.0, 2.0, 2.0), artifact=OTHER_FILES)
    past_matchup((1, 1, Past()), (1, 2, slow), (2, 2, slow), (2, 1, Past(writing_s=(1, 1, 2, 4))))

    shown = run("matchup", "show", "1")

    assert shown.code == 0, shown.err
    speeds = [
        " ".join(line.split()) for line in shown.out.splitlines()
        if line.startswith("Generation tokens/s")
    ]
    # 511 tokens in 1, 1, 1 and then in 1, 2 and 4 seconds.
    assert speeds == [
        "Generation tokens/s 511.0 127.8 to 511.0", "Generation tokens/s 255.5 255.5 to 255.5",
    ]
    assert "Median of 6" in shown.out
    assert f"someone/Qwen3-GGUF, Q4, revision {NEW}, gguf format" in shown.out


def test_every_load_that_can_come_from_the_file_cache_is_named(run):
    """In the first round only when another side may have read the same files."""
    past_matchup(
        (1, 1, Past()), (1, 2, Past(artifact=OTHER_FILES)), (1, 3, Past()),
        (2, 2, Past(artifact=OTHER_FILES)), (2, 3, Past()), (2, 1, Past()),
        sides=3,
    )

    shown = rounds(run("matchup", "show"))

    cached = "the load can come from the file cache: "
    assert cached not in shown[0] and cached not in shown[1]
    assert shown[2].endswith(f"{cached}another side has read the same files before")
    assert all(line.endswith(f"{cached}after the first round") for line in shown[3:])


@pytest.mark.parametrize(
    ("first", "said"),
    [
        (Past(artifact=artifact(None, revision=None)), "nobody can tell whether another side"),
        (skipped(), ""),
        (failed(), "another side has read the same files before"),
    ],
)
def test_what_another_side_has_read_is_not_always_known(run, first, said):
    past_matchup((1, 1, first), (1, 2, Past()), count=1)

    line = rounds(run("matchup", "show"))[1]

    assert said in line and ("file cache" in line) == bool(said)


def test_one_that_broke_off_says_so(run):
    past_matchup((1, 1, Past()), ended=False)

    shown = run("matchup", "show")

    assert ", broke off" in shown.line("Matchup")
    assert rounds(shown)[1] == "1 2 - not tested, because the matchup broke off"


def test_there_is_none_of_that_number(run):
    past_matchup((1, 1, Past()))

    assert run("matchup", "show", "7").err == "error: there is no matchup 7\n"


def test_show_and_compare_take_its_runs_like_any_other(run):
    past_matchup((1, 1, Past()), (1, 2, Past()), count=1)

    assert run("show", "2").line("Matchup") == "Matchup 1, round 1, side 2"
    assert run("compare", "1", "2").code == 0
    assert run("compare", f"1/{QWEN}", f"2/{QWEN}").code == 0


# Where they are left out


def test_they_are_in_no_series_and_in_no_figures(run, charted, app):
    past_run()
    before = run("series", QWEN)
    past_matchup((1, 1, Past()), (1, 2, Past()), count=1)

    assert run("series", QWEN) == before
    assert [row.run for row in charted()] == [1]
    refused = run("series", f"2/{QWEN}")
    assert refused.code == 1 and "run 2 is part of matchup 1, so it is in no series" in refused.err
    client = app().client
    assert len(client.get("/api/latest").json()["results"]) == 1
    # Their requests have reached the engine.
    assert len(client.get("/api/tests", params={"days": 30}).json()["tests"]) == 3


def test_no_command_calculates_the_figures_again_because_of_them(run, monkeypatch):
    past_run()
    run("show")
    past_matchup((1, 1, Past()), (1, 2, Past()), count=1)

    def again(*_):
        raise AssertionError("calculated again")

    monkeypatch.setattr(Results, "set_figures", again)
    assert run("show").err == ""


def test_the_web_app_shows_which_runs_are_of_a_matchup(app):
    past_matchup((1, 1, Past()))
    browser = app()

    assert "Matchup 1" in browser.get("/runs").text
    page = browser.get("/runs/1").text
    assert "Matchup 1, round 1, side 1" in page and 'href="/series?' not in page


# The tables


@pytest.mark.parametrize("layout", [14, 15])
def test_older_results_stay_as_they_are(run, stored, layout):
    past_run()
    past_run(Past(), Past("Gemma-4"))
    commands = (("show", "1"), ("show", "2"), ("series", QWEN), ("compare", "1", "2"))
    columns = "id, started, provider, address, note, ssd_measured"
    before = [run(*command) for command in commands]
    rows = [stored(f"SELECT {columns} FROM run ORDER BY id")]
    rows += [stored(f"SELECT * FROM {name} ORDER BY id") for name in ("test", "sample")]
    figures = stored("SELECT * FROM figures ORDER BY test_id")
    to_layout_anywhere(layout)

    assert [run(*command) for command in commands] == before

    assert rows == [
        stored(f"SELECT {columns} FROM run ORDER BY id"),
        *(stored(f"SELECT * FROM {name} ORDER BY id") for name in ("test", "sample")),
    ]
    assert stored("SELECT * FROM figures ORDER BY test_id") == figures
    assert stored("SELECT count(*) FROM matchup") == [(0,)]
    assert past_matchup((1, 1, Past())) == 1
    assert tables.LAYOUT == 16


@only_in_postgresql
def test_take_over_brings_them_along_under_new_numbers(run, monkeypatch):
    mine = Path("mine.db")
    past_matchup((1, 1, Past()))
    # Otherwise the first of them could be taken for that one.
    monkeypatch.setattr(results, "now", lambda: "2026-12-20T12:00:00+00:00")
    past_run(where=mine)
    past_matchup((1, 1, Past()), (1, 2, Past()), count=1, where=mine)

    taken = run("take-over", str(mine), config="providers: []\n")

    assert taken.code == 0, taken.err
    assert taken.under("Taken") == ["runs 1 to 3, as runs 2 to 4", "matchup 1, as matchup 2"]
    with opened(Path()) as db:
        assert db.execute("SELECT id, matchup_id FROM run ORDER BY id").fetchall() == [
            (1, 1), (2, None), (3, 2), (4, 2),
        ]
    shown = run("matchup", "show", "2")
    assert len(rounds(shown)) == 2 and "not tested" not in shown.out
    # Again, it adds nothing.
    assert run("take-over", str(mine)).under("Taken") == ["nothing"]
