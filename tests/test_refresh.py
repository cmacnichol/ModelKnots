"""After files change on the serving tier, ModelHarbor has oMLX look for new models. That unloads
everything, so a run keeps it away from its loads."""

import pytest
from fake_modelharbor import Engine

from modelknots import cli, measure

QWEN, GEMMA, PHI = "Qwen3-30B-4bit", "Gemma-4", "Phi-5"
WAITING = "Waiting for ModelHarbor to refresh the engine, up to 0 minutes"  # 3 s in these tests.


class Agent:
    """ModelHarbor's agent. Like the real one, it refreshes oMLX only while nothing is loaded. Here
    it looks whenever ModelKnots asks ModelHarbor about the engines, and `needs` that many looks."""

    def __init__(self, harbor, omlx) -> None:
        self.engine, self.omlx = harbor.engines[0], omlx
        self.needs = 1
        self.looks = 0
        harbor.on_request = self.look

    def look(self, path: str) -> None:
        if path != "/api/engines" or not self.engine.awaits_refresh:
            return
        if any(model.loaded or model.running for model in self.omlx.models):
            return
        self.looks += 1
        if self.looks >= self.needs:
            self.omlx.log.append("refresh")
            self.engine.awaits_refresh = False
            self.looks = 0

    def files_change(self, *_) -> None:
        self.engine.awaits_refresh = True


@pytest.fixture
def agent(harbor, omlx):
    return Agent(harbor, omlx)


def steps(omlx) -> list[str]:
    """What happened to oMLX, without the answers."""
    return [line.split(" with ")[0] for line in omlx.log if not line.startswith("chat")]


def test_a_test_begins_after_the_refresh(start_with, run, omlx, agent):
    agent.files_change()
    agent.needs = 5

    result = start_with()

    assert result.code == 0, result.err
    assert steps(omlx) == ["refresh", f"load {QWEN}", f"unload {QWEN}"]
    assert result.out.count(WAITING) == 1
    assert run("show").line("Samples") == "Samples 3 valid"


def test_without_a_refresh_nothing_is_said_about_it(start_with, omlx, agent):
    assert "refresh" not in start_with().out


def test_files_that_change_during_a_test_delay_the_next_one(start_with, run, omlx, agent):
    omlx.on_chat = lambda number: agent.files_change() if number == 2 else None
    agent.needs = 3

    assert start_with(models=(QWEN, GEMMA)).code == 0

    assert steps(omlx) == [
        f"load {QWEN}", f"unload {QWEN}", "refresh", f"load {GEMMA}", f"unload {GEMMA}",
    ]


def test_files_that_change_right_before_the_load_delay_it(start_with, harbor, omlx, agent):
    def look(path: str) -> None:
        agent.look(path)
        # The last thing ModelKnots reads about the model before it loads it.
        if path == "/api/catalog/artifacts" and harbor.received.count(("GET", path)) == 2:
            agent.files_change()

    harbor.on_request = look
    agent.needs = 3

    assert start_with().code == 0

    assert steps(omlx) == ["refresh", f"load {QWEN}", f"unload {QWEN}"]


def test_a_model_that_has_to_be_loaded_again_waits_too(start_with, omlx, agent):
    def evict(number: int) -> None:
        if number == 2:
            omlx.models[0].loaded = False
            agent.files_change()

    omlx.on_chat = evict
    agent.needs = 3

    result = start_with()

    assert f"Loading {QWEN} again" in result.out
    assert steps(omlx)[:3] == [f"load {QWEN}", "refresh", f"load {QWEN}"]


def test_a_first_answer_that_is_repeated_waits_too(start_with, omlx, agent):
    def disturb(number: int) -> None:
        if number == 1:
            omlx.models[1].loaded = True
            agent.files_change()

    omlx.on_chat = disturb
    agent.needs = 3

    result = start_with()

    assert "disturbed: " in result.out
    assert steps(omlx)[-3:] == ["refresh", f"load {QWEN}", f"unload {QWEN}"]


def test_a_model_that_someone_loads_meanwhile_does_not_hold_up_the_refresh(
    start_with, harbor, omlx, agent
):
    def look(path: str) -> None:
        if agent.looks == 2 and not omlx.log:
            omlx.models[2].loaded = True
        agent.look(path)

    harbor.on_request = look
    agent.files_change()
    agent.needs = 5

    result = start_with()

    assert result.code == 0
    assert steps(omlx) == [f"unload {PHI}", "refresh", f"load {QWEN}", f"unload {QWEN}"]
    assert result.out.count(WAITING) == 1


def test_a_model_that_someone_loads_while_modelharbor_is_asked_is_unloaded_first(
    start_with, harbor, omlx
):
    def someone_loads(path: str) -> None:
        # Also at the last question before the load.
        omlx.models[2].loaded = not any(line.startswith("load") for line in omlx.log)

    harbor.on_request = someone_loads

    result = start_with()

    assert result.code == 0
    assert f"load {QWEN} with 0 loaded, 0 bytes" in omlx.log
    assert "disturbed" not in result.out


def test_a_refresh_that_does_not_come_skips_the_test(start_with, run, omlx, agent, monkeypatch):
    monkeypatch.setattr(measure, "REFRESH_S", 0.1)
    agent.files_change()
    agent.needs = 10_000

    result = start_with(models=(QWEN, GEMMA))

    assert result.code == 1
    assert steps(omlx) == []
    shown = run("show")
    reason = "ModelHarbor had not refreshed the engine after 0 minutes of waiting"
    assert shown.out.count(f"Skipped   {reason}") == 2


def test_a_test_that_was_under_way_fails_when_the_refresh_does_not_come(
    start_with, run, omlx, agent, monkeypatch
):
    monkeypatch.setattr(measure, "REFRESH_S", 0.1)

    def evict(number: int) -> None:
        if number == 2:
            omlx.models[0].loaded = False
            agent.files_change()

    omlx.on_chat = evict
    agent.needs = 10_000

    assert start_with().code == 1

    assert run("show").line("Failed").startswith("Failed ModelHarbor had not refreshed the engine")


@pytest.mark.parametrize(
    "known",
    [
        {"front_door": "berth"},  # Only the front door refreshes such an engine.
        {"status": "stale"},  # An agent that does not report does not refresh either.
        {"status": "not reachable"},
    ],
)
def test_a_refresh_that_cannot_come_is_not_waited_for(start_with, omlx, agent, known):
    for name, value in known.items():
        setattr(agent.engine, name, value)
    agent.files_change()
    agent.needs = 10_000

    result = start_with()

    assert result.code == 0
    assert "refresh" not in result.out
    assert steps(omlx) == [f"load {QWEN}", f"unload {QWEN}"]


def test_a_modelharbor_that_is_gone_meanwhile_refreshes_nothing(start_with, harbor, omlx, agent):
    def look(path: str) -> None:
        agent.look(path)
        if agent.looks == 3:
            harbor.answers = (503, b"", {})

    harbor.on_request = look
    agent.files_change()
    agent.needs = 10_000

    result = start_with()

    assert result.code == 0
    assert WAITING in result.out
    assert steps(omlx) == [f"load {QWEN}", f"unload {QWEN}"]


def test_the_refresh_of_another_engine_is_not_waited_for(start_with, harbor, omlx, agent):
    harbor.engines.append(Engine(url="http://192.0.2.7:8000", awaits_refresh=True))

    assert "refresh" not in start_with().out


def test_it_can_be_interrupted(start_with, run, omlx, agent, monkeypatch):
    agent.files_change()
    agent.needs = 10_000

    def interrupted(line: str) -> None:
        if line == WAITING:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_say", interrupted)

    result = start_with(models=(QWEN, GEMMA))

    assert result.code == 1
    assert steps(omlx) == []
    assert run("show").line("Failed") == "Failed interrupted"


def test_it_only_reads(start_with, harbor, agent):
    agent.files_change()
    agent.needs = 5

    start_with()

    assert {method for method, _ in harbor.received} == {"GET"}
