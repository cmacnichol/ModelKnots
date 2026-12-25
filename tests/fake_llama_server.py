"""A `llama-server` without models: the endpoints ModelKnots uses, answering as b10099 was seen to
do. Tests change what it holds and how it behaves."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import parse_qs, urlsplit

from serving import serving

PROGRAM = "/home/someone/llama.cpp/llama-server"
FOLDER = "/home/someone/models"
"""The user's own folders, which nobody else may see."""
TEMPLATE = "{% for message in messages %}{{ message.content }}{% endfor %}"

SAMPLING: dict[str, Any] = {
    "seed": 4294967295,
    "temperature": 0.800000011920929,
    "top_k": 40,
    "top_p": 0.949999988079071,
    "min_p": 0.05000000074505806,
    "repeat_penalty": 1.0,
    "dry_multiplier": 0.0,
    "max_tokens": -1,
    "n_predict": -1,
    "ignore_eos": False,
    "stream": False,
    "chat_format": "Content-only",
    "samplers": ["penalties", "top_k", "top_p", "min_p", "temperature"],
    "speculative.types": "none",
    "generation_prompt": "",
    "lora": [],
    "backend_sampling": False,
}
"""Some of what it reports as `default_generation_settings.params`."""


@dataclass
class Model:
    id: str
    arguments: tuple[str, ...] = ("--ctx-size", "32768", "--n-gpu-layers", "99")
    """What it is started with, beside what every model gets."""
    file: str = ""
    """Its path, made of its name unless given."""
    has_file: bool = True
    status: str = "unloaded"
    """As it says it: also `loading`, `loaded` or `sleeping`."""
    running: int = 0
    exit_code: int | None = None
    """What its process ended with, if not with 0."""
    writes: tuple[str, ...] = ("text",)
    """What comes out of it. Only newer versions read this from the file."""
    size: int = 5_000_000_000
    slots: int = 4
    falls_asleep: bool = False
    """As soon as it has answered."""
    ending: bool = False
    """Its process was asked to end, and has not yet."""

    def __post_init__(self) -> None:
        self.file = self.file or f"{FOLDER}/{self.id.replace(':', '-')}.gguf"

    @property
    def drafts(self) -> bool:
        """Whether it guesses some tokens of each answer."""
        return bool({"--model-draft", "--spec-default", "--spec-type"} & set(self.arguments))

    @property
    def is_running(self) -> bool:
        return self.status in ("loading", "loaded", "sleeping")

    @property
    def is_ready(self) -> bool:
        return self.status in ("loaded", "sleeping")

    @property
    def shows_slots(self) -> bool:
        return "--no-slots" not in self.arguments

    def info(self) -> dict[str, Any]:
        """What its own process says about it."""
        meta = {"n_ctx": 32768, "n_ctx_train": 40960, "n_params": 9_000_000_000,
                "size": self.size, "ftype": "Q4_K - Medium"}
        return {"object": "model", "owned_by": "llamacpp", "aliases": [], "meta": meta}

    def listed(self) -> dict[str, Any]:
        """How the router lists it."""
        status: dict[str, Any] = {"value": self.status, "args": [
            PROGRAM, "--host", "127.0.0.1", *self.arguments, "--port", "0", "--alias", self.id,
            *(["--model", self.file] if self.has_file else []),
        ]}
        if self.status == "unloaded" and self.exit_code:
            status |= {"exit_code": self.exit_code, "failed": True}
        entry = {"id": self.id, "object": "model", "status": status, "architecture": {
            "input_modalities": ["text"], "output_modalities": list(self.writes),
        }}
        return self.info() | entry if self.is_ready else entry


@dataclass
class FakeLlamaServer:
    key: str = "llama-key"
    models: list[Model] = field(default_factory=list)
    is_router: bool = True
    """Else it was started with the first of its models, and serves only that one."""
    build: str | None = "b10099-1a064ab09"
    load_s: float = 0
    exit_s: float = 0
    """How long a process still takes to end after the unload was answered. Until then its model is
    listed as before, and the call for its slots is not answered."""
    fails_to_load: dict[str, int] = field(default_factory=dict)
    """The exit code by the name of the model."""
    read_s: float = 0.01
    generate_s: float = 0.02
    prompt_tokens: int = 1_000
    timings: dict[str, float] = field(default_factory=dict)
    """Its own times and speeds where they should differ from what it really takes."""
    ends_itself_after: int = 7
    """How many tokens an answer has when nothing forbids that it ends."""
    received: list[tuple[str, str]] = field(default_factory=list)
    """The method and the path of every request, with what is behind its question mark."""
    chats: list[dict[str, Any]] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    """Loads, unloads, chats and wake-ups in order."""
    prompts: list[str] = field(default_factory=list)
    """What is in its prompt cache."""
    before_chat: Callable[[int], None] | None = None
    """Called with the number of the request, from 1, when it arrives."""
    on_chat: Callable[[int], None] | None = None
    """The same when its first token is out."""
    on_load: Callable[[], None] | None = None
    answers: dict[str, tuple[int, bytes]] = field(default_factory=dict)
    """What to answer to a path instead."""
    closes_at: str = ""
    """At a request with this method on a connection that was used before, it closes that instead of
    answering. Any server may do so at the moment when the next request arrives."""
    used: set[tuple[str, int]] = field(default_factory=set)
    """The client's end of every connection so far."""
    port: int = 0

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @contextmanager
    def running(self) -> Iterator["FakeLlamaServer"]:
        with serving(self._answer) as self.port:
            yield self

    def someone_asks(self, name: str, after_s: float, answer_s: float) -> None:
        """Another client asks a model that is loaded."""
        model = self._model(name)
        assert model

        def go() -> None:
            time.sleep(after_s)
            model.running += 1
            time.sleep(answer_s)
            model.running -= 1

        threading.Thread(target=go, daemon=True).start()

    def stop(self, name: str) -> None:
        """Someone else ends its process."""
        model = self._model(name)
        assert model
        model.status = "unloaded"

    def _answer(self, request: BaseHTTPRequestHandler) -> None:
        was_used = request.client_address in self.used
        self.used.add(request.client_address)
        if was_used and request.command == self.closes_at:
            request.close_connection = True
            return
        self.received.append((request.command, request.path))
        url = urlsplit(request.path)
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        length = int(request.headers.get("Content-Length") or 0)
        sent = json.loads(request.rfile.read(length)) if length else {}
        is_public = url.path in ("/health", "/models")
        if not is_public and request.headers.get("Authorization") != f"Bearer {self.key}":
            status, body = _error(401, "Invalid API Key")
        elif url.path in self.answers:
            return _send(request, *self.answers[url.path])
        elif request.command == "POST" and url.path == "/v1/chat/completions":
            loads = query.get("autoload", "true") == "true"
            if said := self._chat(request, sent, loads=loads):
                status, body = said
            else:
                return
        else:
            status, body = self._respond(request.command, url.path, query, sent)
        _send(request, status, json.dumps(body).encode())

    def _respond(
        self, method: str, path: str, query: dict[str, str], sent: dict[str, Any]
    ) -> tuple[int, Any]:
        if (method, path) == ("GET", "/models"):
            if self.is_router:
                return 200, {"object": "list", "data": [model.listed() for model in self.models]}
            only = self.models[0]
            return 200, {"object": "list", "data": [{"id": only.file} | only.info()]}
        if self.is_router and method == "POST":
            model = self._model(sent.get("model", ""))
            if model is None:
                return _error(404, "File Not Found")
            if path == "/models/load":
                return self._load(model)
            if path == "/models/unload":
                return self._unload(model)
        if method == "GET" and path in ("/props", "/slots"):
            if self.is_router and not query.get("model"):
                if path == "/props":
                    return 200, {"role": "router", "max_instances": 4, "models_autoload": True,
                                 "model_path": "none", "build_info": self.build}
                return _error(400, "model name is missing from the request")
            found, said = self._reach(query.get("model", ""), query.get("autoload") != "false")
            if found:
                return self._props(found) if path == "/props" else self._slots(found)
            return said
        return _error(404, "File Not Found")

    def _model(self, name: str) -> Model | None:
        return next((model for model in self.models if model.id == name), None)

    def _reach(self, name: str, loads: bool) -> tuple[Model | None, tuple[int, Any]]:
        """The model that a request is for, or what to say when it does not come to it."""
        if not self.is_router:
            return self.models[0], (200, {})
        model = self._model(name)
        if model is None:
            return None, _error(404, f"model '{name}' not found")
        if not model.is_ready:
            if not loads:
                return None, _error(400, "model is not loaded")
            self.log.append(f"load {name} within a request")
            model.status = "loaded"
        return model, (200, {})

    def _props(self, model: Model) -> tuple[int, Any]:
        return 200, {
            "default_generation_settings": {"params": SAMPLING, "n_ctx": 32768},
            "total_slots": model.slots,
            "model_alias": model.id,
            "model_ftype": "Q4_K - Medium",
            "model_path": model.file,
            "endpoint_slots": model.shows_slots,
            "chat_template": TEMPLATE,
            "build_info": self.build,
            "is_sleeping": model.status == "sleeping",
        }

    def _slots(self, model: Model) -> tuple[int, Any]:
        if model.ending:
            time.sleep(self.exit_s)
            return _error(500, "proxy error: Could not establish connection")
        if not model.shows_slots:
            return _error(501, "This server does not support slots endpoint. Start it with "
                               "`--slots`")
        self._wake(model)
        busy = min(model.running, model.slots)
        return 200, [{"id": id, "n_ctx": 32768, "is_processing": id < busy}
                     for id in range(model.slots)]

    def _wake(self, model: Model) -> None:
        if model.status == "sleeping":
            self.log.append(f"wake {model.id}")
            time.sleep(self.load_s)
            model.status = "loaded"

    def _load(self, model: Model) -> tuple[int, Any]:
        if model.is_running:
            return _error(400, "model is already running")
        self.log.append(f"load {model.id} with {sum(m.is_running for m in self.models)} running")
        model.status, model.exit_code = "loading", None
        if self.on_load:
            self.on_load()

        def go() -> None:
            time.sleep(self.load_s)
            if model.status != "loading":
                return
            model.exit_code = self.fails_to_load.get(model.id)
            model.status = "unloaded" if model.exit_code else "loaded"

        threading.Thread(target=go, daemon=True).start()
        return 200, {"success": True}

    def _unload(self, model: Model) -> tuple[int, Any]:
        if not model.is_running:
            return _error(400, "model is not running")
        cut = " while it answers" if model.running else ""
        self.log.append(f"unload {model.id}{' while it loads' * (model.status == 'loading')}{cut}")

        model.ending = True

        def go() -> None:
            time.sleep(self.exit_s)
            model.status, model.ending = "unloaded", False

        threading.Thread(target=go, daemon=True).start()
        return 200, {"success": True}

    def _chat(
        self, request: BaseHTTPRequestHandler, sent: dict[str, Any], *, loads: bool
    ) -> tuple[int, Any] | None:
        """What to say when there is no stream."""
        self.chats.append(sent)
        number = len(self.chats)
        if self.before_chat:
            self.before_chat(number)
        model, said = self._reach(sent["model"], loads)
        if model is None:
            return said
        self.log.append(f"chat {model.id}")
        self._wake(model)
        model.running += 1
        try:
            self._stream(request, sent, number, model.drafts)
        finally:
            model.running -= 1
            if model.falls_asleep:
                model.status, model.falls_asleep = "sleeping", False
        return None

    def _stream(
        self, request: BaseHTTPRequestHandler, sent: dict[str, Any], number: int, drafts: bool
    ) -> None:
        prompt = sent["messages"][0]["content"]
        cached = 0
        if sent.get("cache_prompt", True):
            # All but the last token, which it always reads again.
            cached = (self.prompt_tokens - 1) if prompt in self.prompts else 0
            self.prompts.append(prompt)
        asked = sent["max_tokens"]
        count = asked if sent.get("ignore_eos") else min(asked, self.ends_itself_after)

        def send(choices: list[dict[str, Any]], **more: Any) -> None:
            chunk = {"object": "chat.completion.chunk", "choices": choices} | more
            request.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            request.wfile.flush()

        def part(finish: str | None = None, **delta: Any) -> dict[str, Any]:
            return {"index": 0, "delta": delta, "finish_reason": finish}

        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.send_header("Connection", "close")
        request.end_headers()
        began = time.perf_counter()
        send([part(role="assistant", content=None)])
        time.sleep(self.read_s)
        first = time.perf_counter()
        send([part(content="It was")])
        if self.on_chat:
            self.on_chat(number)
        time.sleep(self.generate_s)
        send([part(content=" a dark night.")])
        ended = time.perf_counter()
        send([part("length" if count == asked else "stop")])
        read = self.prompt_tokens - cached
        usage = {"completion_tokens": count, "prompt_tokens": self.prompt_tokens,
                 "total_tokens": self.prompt_tokens + count,
                 "prompt_tokens_details": {"cached_tokens": cached}}
        prompt_ms, predicted_ms = (first - began) * 1e3, (ended - first) * 1e3
        timings = {"cache_n": cached, "prompt_n": read, "prompt_ms": prompt_ms,
                   "prompt_per_second": read / prompt_ms * 1e3, "predicted_n": count,
                   "predicted_ms": predicted_ms,
                   "predicted_per_second": count / predicted_ms * 1e3}
        if drafts:
            timings |= {"draft_n": 15, "draft_n_accepted": 15}
        send([], usage=usage, timings=timings | self.timings)
        request.wfile.write(b"data: [DONE]\n\n")
        request.close_connection = True


def _error(status: int, message: str) -> tuple[int, Any]:
    return status, {"error": {"code": status, "message": message, "type": "some_error"}}


def _send(request: BaseHTTPRequestHandler, status: int, body: bytes) -> None:
    request.send_response(status)
    request.send_header("Content-Type", "application/json; charset=utf-8")
    request.send_header("Content-Length", str(len(body)))
    request.end_headers()
    request.wfile.write(body)
