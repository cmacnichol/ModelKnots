"""`modelknots` against a real `llama-server`. Skipped unless both are set:

MODELKNOTS_TEST_LLAMA_SERVER   the path of the `llama-server` program
MODELKNOTS_TEST_GGUF           the path of a GGUF file with a chat model; a small one is enough

What was seen, and with which version: HANDOFF.md, "llama-server".
"""

import json
import os
import re
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from modelknots import clock

PROGRAM = os.environ.get("MODELKNOTS_TEST_LLAMA_SERVER")
MODEL = os.environ.get("MODELKNOTS_TEST_GGUF")
KEY, KEY_ENV = "key-of-the-real-one", "MODELKNOTS_TEST_KEY"
OUT = ("--output-tokens", "32", "--prompt", "prompt.txt")

pytestmark = pytest.mark.skipif(
    not (PROGRAM and MODEL),
    reason="MODELKNOTS_TEST_LLAMA_SERVER and MODELKNOTS_TEST_GGUF are not set",
)


class Real:
    def __init__(self, port: int) -> None:
        self.address = f"http://127.0.0.1:{port}"
        self.http = httpx.Client(
            base_url=self.address, headers={"Authorization": f"Bearer {KEY}"}, timeout=120
        )

    def states(self) -> dict[str, str]:
        listed = self.http.get("/models").json()["data"]
        return {entry["id"]: entry["status"]["value"] for entry in listed}

    def load(self, name: str, until: str = "loaded") -> None:
        self.http.post("/models/load", json={"model": name}).raise_for_status()
        ends = time.monotonic() + 60
        while self.states()[name] != until:
            assert time.monotonic() < ends, f"{name} is {self.states()[name]}"
            time.sleep(0.1)

    @contextmanager
    def busy(self, name: str) -> Iterator[Iterator[str]]:
        """While it answers someone else. Yields the lines of that answer."""
        body = {"model": name, "messages": [{"role": "user", "content": "Count."}],
                "max_tokens": 1_500, "ignore_eos": True, "stream": True}
        with self.http.stream("POST", "/v1/chat/completions", json=body) as answer:
            # Kept, because httpx ends the answer as soon as nobody holds its lines.
            lines = answer.iter_lines()
            next(lines)
            yield lines


@contextmanager
def running(folder: Path, *arguments: str) -> Iterator[Real]:
    assert PROGRAM
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    # Not the models that are in the user's own cache.
    own = os.environ | {"LLAMA_CACHE": str(folder), "HF_HOME": str(folder), "LLAMA_API_KEY": KEY}
    command = [PROGRAM, *arguments, "--host", "127.0.0.1", "--port", str(port), "--offline"]
    with (folder / "llama-server.log").open("wb") as log:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=own
        )
    try:
        real = Real(port)
        until = time.monotonic() + 120
        while not _is_up(real):
            assert process.poll() is None and time.monotonic() < until, "it did not start"
            time.sleep(0.1)
        yield real
    finally:
        process.terminate()
        process.wait(30)


def _is_up(real: Real) -> bool:
    try:
        return real.http.get("/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


@pytest.fixture(scope="module")
def router(tmp_path_factory):
    folder = tmp_path_factory.mktemp("router")
    usual = f"model = {MODEL}\nctx-size = 4096\n"
    (folder / "models.ini").write_text(
        f"version = 1\n[one]\n{usual}[two]\n{usual}parallel = 1\n"
        f"[naps]\n{usual}sleep-idle-seconds = 1\n[hidden]\n{usual}slots = false\n"
        f"[drafts]\n{usual}spec-type = ngram-mod\n[broken]\nmodel = nowhere.gguf\n",
        encoding="utf-8",
    )
    with running(folder, "--models-preset", str(folder / "models.ini")) as real:
        yield real


@pytest.fixture
def modelknots(run, monkeypatch, tmp_path):
    """Runs the command with this real one as its one provider, `real`, and answers with yes."""
    monkeypatch.setenv(KEY_ENV, KEY)
    monkeypatch.setattr("builtins.input", lambda question: "y")
    words = "The river ran on past the mill and the old lock and nobody spoke. " * 60
    (tmp_path / "prompt.txt").write_text(f"{words}\nGo on with this text.\n", encoding="utf-8")

    def modelknots(real: Real, command: str, *more: str):
        config = (f"providers:\n  - name: real\n    type: llama-server\n"
                  f"    address: {real.address}\n    key_env: {KEY_ENV}\n")
        return run(command, "real", *more, config=config)

    return modelknots


def seconds(line: str) -> float:
    return float(re.findall(r"(\d+\.\d+) s", line)[0])


def test_listing_loads_nothing(router, modelknots):
    result = modelknots(router, "models")

    assert result.code == 0, result.err
    assert re.fullmatch(r"Engine llama-server b\d+-[0-9a-f]+", result.line("Engine"))
    assert result.line("one") == "one default"
    assert "--no-slots" in result.line("hidden")
    assert set(router.states().values()) == {"unloaded"}


def test_a_run_with_two_models(router, modelknots, run):
    result = modelknots(router, "run", "one", "two", *OUT)

    assert result.code == 0, result.out + result.err
    assert set(router.states().values()) == {"unloaded"}
    assert result.out.count("Samples   3 valid") == 2
    assert result.out.count(" in, 32 out") == 2
    assert result.out.count("GB at ") == 2
    assert "ctx-size 4096" in result.out
    changed = run("compare", "1/one", "1/two")
    assert "parallel from not set to 1" in changed.out


def test_the_load_time_is_that_of_the_server(router, modelknots):
    began: dict[str, float] = {}
    took: list[float] = []

    def follow() -> None:
        with router.http.stream("GET", "/models/sse") as events:
            ready.set()
            for line in events.iter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line.removeprefix("data:"))
                status = (event.get("data") or {}).get("status")
                began.setdefault(status, clock.now())
                if status == "loaded":
                    took.append(began["loaded"] - began["loading"])
                    return

    ready = threading.Event()
    thread = threading.Thread(target=follow, daemon=True)
    thread.start()
    assert ready.wait(10)

    result = modelknots(router, "run", "one", *OUT)

    thread.join(10)
    assert seconds(result.line("Load")) == pytest.approx(took[0], abs=0.1)


def test_a_model_that_cannot_be_loaded(router, modelknots):
    result = modelknots(router, "run", "broken", *OUT)

    assert result.code == 1
    assert "real could not load broken: its process ended with exit code 1" in result.out


def test_nothing_is_cut_off(router, modelknots):
    router.load("two")

    with router.busy("two") as lines:
        result = modelknots(router, "run", "one", *OUT)
        for _ in range(100):
            assert not next(lines).startswith("data: [DONE]")

    assert result.code == 1
    assert "two is answering a request or loading. Nothing was started" in result.err
    assert router.states()["two"] == "loaded"


def test_a_sleeping_model_is_not_woken_up(router, modelknots):
    router.load("naps", until="sleeping")

    assert "naps" in modelknots(router, "models").line("Loaded")
    assert router.states()["naps"] == "sleeping"

    assert modelknots(router, "run", "one", *OUT).code == 0
    assert set(router.states().values()) == {"unloaded"}


def test_drafting_from_an_earlier_answer(router, modelknots):
    result = modelknots(router, "run", "drafts", "--output-tokens", "200", "--prompt", "prompt.txt")

    assert "spec-type ngram-mod" in result.line("Settings")
    assert result.line("Samples") == "Samples 3 unverified, used because none is valid"
    assert "First answer: unverified" not in result.out


def test_a_hidden_model_counts_as_in_use(router, modelknots):
    router.load("hidden")

    listed = modelknots(router, "models").line("Active")
    refused = modelknots(router, "run", "one", *OUT)

    router.http.post("/models/unload", json={"model": "hidden"}).raise_for_status()
    assert listed == "Active hidden (nobody can tell whether it is in use)"
    assert refused.code == 1 and "Nothing was started" in refused.err


def test_a_fixed_model(modelknots, tmp_path_factory):
    folder = tmp_path_factory.mktemp("fixed")
    with running(folder, "--model", str(MODEL), "--ctx-size", "4096", "--parallel", "1") as real:
        result = modelknots(real, "run", *OUT)

    assert result.code == 0, result.out + result.err
    assert result.line("Model") == f"Model {Path(str(MODEL)).name}, default preset"
    assert result.line("Load") == "Load not measured"
    assert result.line("End to end") == "End to end not measured"
    assert result.line("Samples") == "Samples 3 valid"
