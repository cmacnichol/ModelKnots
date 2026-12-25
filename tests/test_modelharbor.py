"""What ModelHarbor adds to each result, and that nothing depends on it."""

import socket
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest
from conftest import to_layout
from fake_modelharbor import NAS, SSD, Artifact, Engine, FakeModelHarbor

from modelknots import http, modelharbor
from modelknots.results import Results

QWEN, GEMMA = "Qwen3-30B-4bit", "Gemma-4"
REVISION = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def harbor(omlx):
    """One that watches the simulated oMLX and knows its first model."""
    engine = Engine([(QWEN, 7)], url=omlx.address)
    artifact = Artifact(7, "qwen3-30b", "mlx-community/Qwen3-30B-4bit", REVISION)
    with FakeModelHarbor([engine], [artifact]).running() as fake:
        yield fake


@pytest.fixture
def start_with(start, harbor, studio):
    """Runs a test with this ModelHarbor, and its first engine, in the config file."""

    def start_with(*more, named="host-1/omlx", **how):
        name = f"    modelharbor_engine: {named}\n" if named else ""
        config = f"{studio}{name}\nmodelharbor:\n  address: {harbor.address}\n"
        return start(*more, config=config, **how)

    return start_with


def test_a_result_names_what_exactly_was_tested(start_with, run):
    result = start_with()

    assert result.code == 0, result.err
    shown = run("show")
    assert shown.line("Artifact") == (
        f"Artifact mlx-community/Qwen3-30B-4bit, 4bit, revision {REVISION}"
    )
    assert shown.line("Alias") == "Alias qwen3-30b, mlx format"
    assert shown.line("Origin") == "Origin local"


def unknown(result, shown) -> str:
    """The reason, when the run went on without a problem and stored nothing else about the
    model."""
    assert result.code == 0, result.err
    assert shown.line("Samples") == "Samples 3 valid"
    assert shown.line("Origin") == "Origin unknown"
    assert "\nAlias " not in shown.out
    said = "Artifact unknown, so the model goes by its name in oMLX: "
    assert shown.line("Artifact").startswith(said)
    return shown.line("Artifact").removeprefix(said)


def test_without_modelharbor_a_run_works_as_before(start, run, harbor):
    assert unknown(start(), run("show")) == "ModelHarbor is not configured"
    assert harbor.received == []


def test_a_modelharbor_that_is_gone(start, run, studio, monkeypatch):
    monkeypatch.setattr(http, "CONNECT_S", 0.1)
    with FakeModelHarbor().running() as gone:
        address = gone.address

    result = start(config=f"{studio}\nmodelharbor:\n  address: {address}\n")

    reason = unknown(result, run("show"))
    assert reason.startswith(f"ModelHarbor at {address} did not answer (Connect")


def test_a_modelharbor_that_hangs(start_with, run, harbor, monkeypatch):
    monkeypatch.setattr(modelharbor, "ANSWER_S", 0.2)
    harbor.hangs = threading.Event()
    began = time.monotonic()

    result = start_with()

    assert time.monotonic() - began < 5
    assert "did not answer" in unknown(result, run("show"))


LOGIN = b"<!doctype html><title>Sign in</title>"
SECRET = "state-Secret-of-the-login"


@pytest.mark.parametrize(
    "answer",
    [
        (401, b'{"detail": "Unauthorized"}', {}),
        (403, LOGIN, {"Content-Type": "text/html"}),
        (302, b"", {"Location": f"https://login.example.lan/?state={SECRET}"}),
        (307, b"", {"Location": "/login"}),
        (200, LOGIN, {"Content-Type": "text/html; charset=utf-8"}),
    ],
)
def test_a_modelharbor_behind_a_login(start_with, run, harbor, answer):
    harbor.answers = answer

    reason = unknown(start_with(), run("show"))

    assert reason.startswith(f"ModelHarbor at {harbor.address} ") and "login" in reason
    assert "Secret" not in reason
    assert {path for _, path in harbor.received} == {"/api/engines"}


@pytest.mark.parametrize(
    "answer",
    [
        (500, b"broken", {}),
        (404, b'{"detail": "Not Found"}', {}),
        (200, b"", {}),
        (200, b"[]", {}),
        (200, b'{"hosts": [{"engines": [{"name": "omlx"}]}]}', {}),
        (200, b'{"hosts": [{"host": "host-1", "engines": [{"name": ["omlx"]}]}]}', {}),
    ],
)
def test_something_that_is_not_modelharbor(start_with, run, harbor, answer):
    harbor.answers = answer

    reason = unknown(start_with(), run("show"))

    assert reason.startswith(f"ModelHarbor at {harbor.address} answered /api/engines with ")


# Which engine it is


@pytest.fixture
def start_by_name(start, harbor, omlx, studio, monkeypatch):
    """Runs a test with the simulated oMLX under this host name."""
    usual = socket.getaddrinfo

    def start_by_name(name):
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, *more, **how: usual(
                "127.0.0.1" if host == name else host, *more, **how
            ),
        )
        config = studio.replace(omlx.address, f"http://{name}:{omlx.port}")
        return start(config=f"{config}\nmodelharbor:\n  address: {harbor.address}\n")

    return start_by_name


def test_an_engine_is_recognised_by_the_address_that_modelharbors_agent_uses(
    start_by_name, run, harbor, omlx
):
    harbor.engines = [Engine([(QWEN, 7)], url=f"http://AI-01.example.lan:{omlx.port}/v1")]

    assert start_by_name("ai-01.example.lan").code == 0

    assert run("show").line("Alias") == "Alias qwen3-30b, mlx format"


def test_an_engine_is_recognised_by_the_address_that_clients_use(
    start_by_name, run, harbor, omlx
):
    clients_use = f"http://ai-01.example.lan:{omlx.port}/v1"
    harbor.engines = [Engine([(QWEN, 7)], url=omlx.address, client_url=clients_use)]

    assert start_by_name("ai-01.example.lan").code == 0

    assert run("show").line("Alias") == "Alias qwen3-30b, mlx format"


@pytest.mark.parametrize("name", ["localhost", "127.0.0.1"])
def test_every_computer_calls_itself_localhost_so_that_tells_nothing(
    start_by_name, run, harbor, omlx, name
):
    here = f"http://{name}:{omlx.port}"
    harbor.engines = [Engine([(QWEN, 7)], url=here, client_url=here)]

    assert unknown(start_by_name(name), run("show")) == (
        f"ModelHarbor lists no engine at {here}. If it is one of these, name it as "
        "modelharbor_engine in the config file: host-1/omlx"
    )


def test_an_engine_on_another_computer_is_not_taken_for_this_one(
    start_by_name, run, harbor, omlx
):
    harbor.engines = [
        Engine([(QWEN, 7)], url=omlx.address, client_url="http://192.0.2.10:8000"),
        # Another one on the same computer.
        Engine([(QWEN, 7)], url="http://ai-01.example.lan:1", type="llama-swap"),
        Engine([(QWEN, 7)], url="http://[not-an-address", client_url="::", type="lm-studio"),
    ]

    assert unknown(start_by_name("ai-01.example.lan"), run("show")) == (
        f"ModelHarbor lists no engine at http://ai-01.example.lan:{omlx.port}. If it is one of "
        "these, name it as modelharbor_engine in the config file: host-1/omlx, host-2/llama-swap, "
        "host-3/lm-studio"
    )


def test_two_engines_at_one_address_tell_nothing(start_by_name, run, harbor, omlx):
    address = f"http://ai-01.example.lan:{omlx.port}"
    # A proxy may lead to several. One of them does not know the model, and is the one tested.
    harbor.engines = [
        Engine([], client_url=f"{address}/studio", status="stale"),
        Engine([(QWEN, 7)], client_url=f"{address}/other"),
    ]

    assert unknown(start_by_name("ai-01.example.lan"), run("show")) == (
        f"ModelHarbor lists more than one engine at {address}. Name the right one as "
        "modelharbor_engine in the config file: host-1/omlx, host-2/omlx"
    )


def test_the_engine_named_in_the_config_file_counts_whatever_its_address(
    start_with, run, harbor, omlx
):
    harbor.artifacts.append(Artifact(8, "another", "mlx-community/Another", "e" * 40))
    harbor.engines = [
        Engine([(QWEN, 8)], url="http://192.0.2.10:8000"),
        Engine([(QWEN, 7)], url="http://192.0.2.11:8000"),
    ]

    assert start_with(named="host-2/omlx").code == 0

    assert run("show").line("Alias") == "Alias qwen3-30b, mlx format"


def test_an_engine_that_modelharbor_does_not_list(start_with, run):
    assert unknown(start_with(named="host-9/omlx"), run("show")) == (
        "ModelHarbor lists no engine host-9/omlx. It lists: host-1/omlx"
    )


@pytest.mark.parametrize("status", ["not reachable", "stale", "not reported", "needs upgrade"])
def test_an_old_report_about_the_engine_is_not_used(start_with, run, harbor, status):
    harbor.engines[0].status = status

    assert unknown(start_with(), run("show")) == (
        f"ModelHarbor has no current report about this engine ({status})"
    )


def test_a_modelharbor_that_asks_to_wait_blames_no_key(start_with, run, harbor):
    harbor.answers = (429, b"", {})

    assert unknown(start_with(), run("show")) == (
        f"ModelHarbor at {harbor.address} asks to wait before trying again"
    )


# What counts as known


@pytest.mark.parametrize("models", [[], [("Another-Model", 7)], [(QWEN, None)], [(QWEN, 99)]])
def test_a_model_that_modelharbor_does_not_know(start_with, run, harbor, models):
    harbor.engines[0].models = models

    assert unknown(start_with(), run("show")) == "ModelHarbor does not know this model"


@pytest.mark.parametrize("second", [8, None])
def test_a_name_that_leads_to_more_than_one_artifact(start_with, run, harbor, second):
    harbor.artifacts.append(Artifact(8, "another", "mlx-community/Another", "e" * 40))
    harbor.engines[0].models = [(QWEN, 7), (QWEN, second)]

    assert unknown(start_with(), run("show")) == "ModelHarbor takes it for more than one artifact"


@pytest.mark.parametrize(
    "copies",
    [
        {SSD: "partial", NAS: "verified"},
        {SSD: "transferring", NAS: "verified"},
        {SSD: "missing"},
        {NAS: "verified"},
        {},
    ],
)
def test_files_that_modelharbor_has_not_verified_have_no_known_revision(
    start_with, run, harbor, copies
):
    harbor.artifacts[0].copies = copies

    assert unknown(start_with(), run("show")) == (
        "ModelHarbor has no verified copy of qwen3-30b on its serving tier"
    )


def test_a_modelharbor_without_a_serving_tier(start_with, run, harbor):
    harbor.roles = {SSD: "ready", NAS: "archive"}

    assert "no verified copy" in unknown(start_with(), run("show"))


def test_an_older_revision_on_the_serving_tier_keeps_its_own_name(start_with, run, harbor):
    harbor.artifacts[0].superseded = True
    harbor.artifacts.append(
        Artifact(8, "qwen3-30b", "mlx-community/Qwen3-30B-4bit", "f" * 40, copies={NAS: "verified"})
    )

    start_with()

    assert run("show").line("Artifact").endswith(f"revision {REVISION}")


def test_a_model_without_a_stated_quantization(start_with, run, harbor):
    harbor.artifacts[0].quantization = None

    assert start_with().code == 0

    shown = run("show")
    assert shown.line("Artifact") == (
        f"Artifact mlx-community/Qwen3-30B-4bit, unknown quantization, revision {REVISION}"
    )
    assert shown.line("Origin") == "Origin local"
    assert shown.line("Note") == (
        "Note it goes by its name in oMLX: ModelHarbor does not state its quantization"
    )


def test_a_model_of_ones_own_has_no_source(start_with, run, harbor):
    harbor.artifacts = [Artifact(7, "my-model", "local/my-model", None)]

    assert start_with().code == 0

    shown = run("show")
    assert shown.line("Artifact") == "Artifact unknown repository, 4bit, unknown revision"
    assert shown.line("Alias") == "Alias my-model, mlx format"
    assert shown.line("Origin") == "Origin local"
    assert shown.line("Note") == (
        "Note it goes by its name in oMLX: it is a local artifact in ModelHarbor, without a source"
    )


# What changes with time


def lines_about(shown, model=QWEN) -> list[str]:
    """What the result of this model says about where it came from."""
    result = shown.out.split(f"Model     {model},")[1].split("Settings")[0]
    return [" ".join(line.split()) for line in result.splitlines()[1:]]


def test_it_stays_with_the_result_whatever_modelharbor_does_later(
    start_with, start, run, harbor, studio
):
    start_with()
    before = run("show", "1").out
    harbor.artifacts = [Artifact(9, "renamed", "someone/else", "f" * 40)]
    start_with()
    start()

    assert run("show", "1", config=studio).out == before
    assert REVISION in before
    assert "someone/else" not in run("show", "2").out


def replaced(harbor):
    """ModelHarbor puts newer files in the place of the first model's. Its agent has not looked at
    the engine since."""
    harbor.artifacts[0].superseded = True
    harbor.artifacts[0].copies = {NAS: "verified"}
    harbor.artifacts.append(Artifact(8, "qwen3-30b", "mlx-community/Qwen3-30B-4bit", "f" * 40))


def updated(harbor):
    """The same, and the agent has looked."""
    replaced(harbor)
    harbor.engines[0].models[0] = (QWEN, 8)


def test_a_model_updated_during_the_run_gets_its_new_revision(start_with, run, harbor, omlx):
    harbor.artifacts.append(Artifact(5, "gemma4", "mlx-community/Gemma-4", "e" * 40, "8bit"))
    harbor.engines[0].models.append((GEMMA, 5))
    # While the model tested first answers, the other one is in nobody's memory.
    omlx.on_chat = lambda number: updated(harbor) if number == 1 else None

    assert start_with(models=[GEMMA, QWEN]).code == 0

    shown = run("show")
    assert lines_about(shown, GEMMA) == [
        f"Artifact mlx-community/Gemma-4, 8bit, revision {'e' * 40}",
        "Alias gemma4, mlx format",
        "Origin local",
    ]
    assert lines_about(shown, QWEN) == [
        f"Artifact mlx-community/Qwen3-30B-4bit, 4bit, revision {'f' * 40}",
        "Alias qwen3-30b, mlx format",
        "Origin unknown",
        "Note it was not on ModelHarbor's serving tier when the run began",
    ]


def test_files_replaced_right_before_the_load(start_with, run, harbor, omlx):
    omlx.on_load = lambda: replaced(harbor)

    assert unknown(start_with(), run("show")) == (
        "ModelHarbor has no verified copy of qwen3-30b on its serving tier"
    )


def test_files_replaced_during_a_test(start_with, run, harbor, omlx):
    omlx.on_chat = lambda number: updated(harbor) if number == 2 else None

    assert unknown(start_with(), run("show")) == (
        "ModelHarbor took it for another artifact before the load than at the end of the test"
    )


def test_files_replaced_during_a_test_that_fails(start_with, run, harbor, omlx):
    omlx.on_load = lambda: updated(harbor)
    omlx.chat_fails[1] = "before"

    assert start_with().code == 1

    assert "another artifact before the load" in run("show").line("Artifact")


def test_a_modelharbor_that_starts_during_the_run(start_with, run, harbor, omlx):
    harbor.answers = (503, b"", {})
    omlx.on_load = lambda: setattr(harbor, "answers", None)

    assert start_with().code == 0

    shown = run("show")
    assert shown.line("Artifact").endswith(f"4bit, revision {REVISION}")
    assert shown.line("Origin") == "Origin unknown"
    assert shown.line("Note") == (
        f"Note when the run began, ModelHarbor at {harbor.address} answered /api/engines with "
        "status 503"
    )


def test_a_modelharbor_that_stops_during_a_test(start_with, run, harbor, omlx):
    omlx.on_load = lambda: setattr(harbor, "answers", (503, b"", {}))

    assert start_with().code == 0

    assert run("show").line("Origin") == "Origin local"


def test_modelharbor_is_not_asked_during_an_answer_or_between_load_and_answer(
    start_with, harbor, omlx
):
    harbor.on_request = lambda _: omlx.log.append("modelharbor")

    start_with()

    steps = [line.split()[0] for line in omlx.log]
    look = ["modelharbor"] * 3
    assert steps == [*look, *look, "load", "chat", "chat", "chat", "chat", *look, "unload"]


def test_only_reading_requests_go_to_modelharbor_and_nothing_private(start_with, harbor, omlx):
    start_with()

    assert set(harbor.received) == {
        ("GET", "/api/engines"),
        ("GET", "/api/tiers"),
        ("GET", "/api/catalog/artifacts"),
    }
    sent = [value for headers in harbor.headers for value in headers.values()]
    assert not any(omlx.key in value for value in sent)
    assert all("authorization" not in headers for headers in harbor.headers)


def test_it_is_stored_before_the_first_answer(start_with, omlx):
    # So that it is there even if ModelKnots is ended by force.
    stored = []

    def look(_):
        with closing(Results(Path("data/modelknots.db"), create=False)) as store:
            stored.append(store.read(None).tests[0].artifact)

    omlx.on_chat = look
    start_with()

    assert [artifact.revision for artifact in stored] == [REVISION] * 4


def test_a_model_that_fails_is_named_too(start_with, run, omlx):
    omlx.load_fails[QWEN] = (507, "Not enough memory")

    assert start_with().code == 1

    shown = run("show")
    assert "Not enough memory" in shown.line("Failed")
    assert shown.line("Artifact").endswith(REVISION)


def test_results_from_before_modelharbor_was_asked_are_kept(start, run, tmp_path):
    start()
    to_layout(4, tmp_path / "data" / "modelknots.db")

    shown = run("show")

    assert shown.code == 0, shown.err
    assert shown.line("Artifact") == "Artifact not recorded"
    assert shown.line("Samples") == "Samples 3 valid"
    assert start().code == 0
    assert run("show").line("Artifact").endswith("ModelHarbor is not configured")


# What is said before the run


def test_before_the_run_it_says_that_every_artifact_is_known(start_with):
    result = start_with(answer="n")

    assert result.line("Artifacts") == "Artifacts all fully known to ModelHarbor"
    assert "later" not in result.out


def test_before_the_run_it_names_every_model_with_a_gap(start_with, harbor):
    result = start_with(models=[QWEN, GEMMA, "Phi-5"], answer="n")

    assert result.line("Artifacts") == "Artifacts 1 of 3 fully known to ModelHarbor"
    assert result.line("Gemma-4:") == "Gemma-4: ModelHarbor does not know this model"
    assert result.line("Phi-5:") == "Phi-5: ModelHarbor does not know this model"
    assert "What is unknown now cannot be added to the results later" in result.out


def test_before_the_run_it_says_once_why_nothing_is_known(start_with, harbor):
    harbor.answers = (401, b"", {})

    result = start_with(models=[QWEN, GEMMA], answer="n")

    assert result.line("Artifacts") == (
        f"Artifacts unknown: ModelHarbor at {harbor.address} asks for a login"
    )
    assert result.out.count("asks for a login") == 1
    assert "What is unknown now cannot be added to the results later" in result.out


def test_without_modelharbor_nothing_is_said_about_artifacts(start):
    assert "Artifacts" not in start(answer="n").out
