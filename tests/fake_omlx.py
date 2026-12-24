"""An oMLX without models: the endpoints ModelKnots uses, answering as the source of 0.8.9 does.
Tests change what it holds and how it behaves."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from os.path import commonprefix
from socketserver import ThreadingTCPServer
from typing import Any
from urllib.parse import unquote

MARKITDOWN = {
    "id": "markitdown",
    "loaded": True,
    "is_loading": False,
    "engine_type": "markitdown",
    "model_type": "markitdown",
    "config_model_type": "markitdown",
    "source_type": "builtin",
    "virtual": True,
}
"""Its built-in document converter. It says it is loaded, and nothing of it is in memory."""


@dataclass
class Model:
    id: str
    type: str = "llm"
    config_type: str = "qwen3"
    loaded: bool = False
    loading: bool = False
    running: int = 0
    waiting: int = 0
    preparing: bool = False
    """In use by a request that has not been counted yet, while its prompt is made ready."""
    helper: bool = False
    """A draft model by its files, or one that another model's settings name as its draft."""
    size: int = 1_000
    """What it adds to the model memory in use."""
    profiles: dict[str, bool] = field(default_factory=dict)
    """The saved profiles by name, and whether each is exposed as a model."""

    def listed(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": self.id,
            "display_name": self.id,
            "loaded": self.loaded,
            "is_loading": self.loading,
            "is_helper": self.helper,
            "is_dflash_draft": False,
            "model_type": self.type,
            "engine_type": "batched" if self.type == "llm" else self.type,
            "config_model_type": self.config_type,
        }
        entry["exposed_profiles"] = [
            {
                "name": name,
                "display_name": name.title(),
                "api_name": name,
                "expose_as_model": True,
                "model_id": f"{self.id}:{name}",
                "settings": {},
            }
            for name, exposed in self.profiles.items()
            if exposed
        ]
        return entry


@dataclass
class FakeOmlx:
    key: str = "main-key-of-the-simulated-omlx"
    version: str | None = "0.8.9"
    models: list[Model] = field(default_factory=list)
    markitdown: bool = False
    answers: dict[str, tuple[int, bytes]] = field(default_factory=dict)
    """For a path, the status and body it gives instead of its own answer."""
    hangs: threading.Event | None = None
    """While set to an event, nothing is answered until the event is."""
    received: list[tuple[str, str]] = field(default_factory=list)
    """The method and path of every request."""
    on_request: Callable[[str], None] | None = None
    """Called with the path of every request, before it is answered."""
    load_s: float = 0
    load_fails: tuple[int, str] | None = None
    unload_s: float = 0
    """How long a model stays in memory after it was asked to go. It answers 202 at once."""
    lingering: int = 0
    """Memory still in use while no model is loaded any more, until `unload_s` is over."""
    reads_s: float = 0
    """How long it reads the prompt. A keepalive goes out before."""
    writes_s: float = 0
    """How long it takes for all tokens after the first."""
    prompt_tokens: int = 1_000
    separator: str = " "
    """What follows each token of the answer."""
    reasoning_tokens: int = 1
    """How many of the tokens are reasoning, which come first."""
    figures: dict[str, float] = field(default_factory=dict)
    """Its own figures where they should differ from the times it really takes."""
    digits: int = 2
    """How far it rounds the times it reports."""
    ignores_switch: bool = False
    """Uses its prompt cache although a request says not to."""
    stops_at: dict[int, int] = field(default_factory=dict)
    """For the number of a request, how many tokens come out whatever it asked for."""
    leaves_out: set[str] = field(default_factory=set)
    """Fields missing in `usage`, or `usage` itself."""
    lingers_s: float = 0
    """How long a model stays in use after its answer is out. The request is not counted then."""
    on_health: Callable[[], None] | None = None
    """Called after it has said what is in memory."""
    on_unload: Callable[[], None] | None = None
    on_load: Callable[[], None] | None = None
    on_chat: Callable[[int], None] | None = None
    """Called with the number of the request, from 1, when its first token is out."""
    chat_fails: dict[int, str] = field(default_factory=dict)
    """For the number of a request, `before` it streams, `during` it, or `cut` off."""
    chats: list[dict[str, Any]] = field(default_factory=list)
    """The body of every chat request, with its headers under `headers`."""
    log: list[str] = field(default_factory=list)
    """Loads, unloads and chats in order, with what was in memory at a load."""
    port: int = 0
    prompts: list[str] = field(default_factory=list)
    """What is in its prompt cache."""

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @contextmanager
    def running(self) -> Iterator["FakeOmlx"]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def handle_one_request(self) -> None:
                try:
                    super().handle_one_request()
                except ConnectionError:
                    self.close_connection = True

            def __getattr__(self, name: str) -> Any:
                if name.startswith("do_"):
                    return lambda: fake._answer(self)
                raise AttributeError(name)

            def log_message(self, *_: Any) -> None:
                pass

        # Not HTTPServer: it looks up the host's name, which can take seconds.
        class Server(ThreadingTCPServer):
            daemon_threads = True
            block_on_close = False

        with Server(("127.0.0.1", 0), Handler) as server:
            self.port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            thread.start()
            try:
                yield self
            finally:
                if self.hangs:
                    self.hangs.set()
                server.shutdown()
                thread.join()

    def _answer(self, request: BaseHTTPRequestHandler) -> None:
        path = unquote(request.path.partition("?")[0])
        self.received.append((request.command, path))
        length = int(request.headers.get("Content-Length") or 0)
        sent = json.loads(request.rfile.read(length)) if length else {}
        if self.on_request:
            self.on_request(path)
        if self.hangs:
            self.hangs.wait()
        if request.command == "POST" and path == "/v1/chat/completions":
            return self._chat(request, sent)
        status, body = self._respond(request, path)
        request.send_response(status)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)

    def _respond(self, request: BaseHTTPRequestHandler, path: str) -> tuple[int, bytes]:
        if path in self.answers:
            return self.answers[path]
        if path == "/openapi.json":
            info = {"title": "oMLX API"} | ({"version": self.version} if self.version else {})
            return 200, json.dumps({"openapi": "3.1.0", "info": info}).encode()
        if request.headers.get("Authorization") != f"Bearer {self.key}":
            return 401, b'{"detail": "Invalid API key"}'
        if path == "/admin/api/models":
            listed = [model.listed() for model in self.models]
            return 200, json.dumps(
                {"models": listed + ([MARKITDOWN] if self.markitdown else [])}
            ).encode()
        if path == "/admin/api/activity":
            return 200, json.dumps({"active_models": self._activity()}).encode()
        if path == "/health":
            pool = self._pool()
            if self.on_health:
                self.on_health()
            return 200, json.dumps({"status": "healthy", "engine_pool": pool}).encode()
        if request.command == "POST" and path.startswith("/v1/models/"):
            name, _, action = path.removeprefix("/v1/models/").rpartition("/")
            model = next((model for model in self.models if model.id == name), None)
            if model is None:
                return 404, json.dumps({"detail": f"Model not found: {name}"}).encode()
            if action in ("load", "unload"):
                status, message = self._load(model) if action == "load" else self._unload(model)
                return status, json.dumps({"detail": message, "message": message}).encode()
        return 404, b'{"detail": "Not Found"}'

    def _idle(self, model: Model) -> float | None:
        if not model.loaded:
            return None
        return 0.0 if model.running or model.waiting or model.preparing else 0.01

    def _pool(self) -> dict[str, int]:
        loaded = [model for model in self.models if model.loaded]
        memory = sum(model.size for model in loaded) + self.lingering
        return {"loaded_count": len(loaded), "current_model_memory": memory}

    def _load(self, model: Model) -> tuple[int, str]:
        pool = self._pool()
        in_use = f"{pool['loaded_count']} loaded, {pool['current_model_memory']} bytes"
        self.log.append(f"load {model.id} with {in_use}")
        if model.loaded:
            return 200, f"Already loaded: {model.id}"
        model.loading = True
        if self.on_load:
            self.on_load()
        time.sleep(self.load_s)
        model.loading = False
        if self.load_fails:
            return self.load_fails
        model.loaded = True
        return 200, f"Loaded {model.id}"

    def _unload(self, model: Model) -> tuple[int, str]:
        self.log.append(f"unload {model.id}{' while it answers' if model.running else ''}")
        if self.on_unload:
            self.on_unload()
        if model.loading:
            return 409, f"Model still loading: {model.id}"
        if not model.loaded:
            return 400, f"Model not loaded: {model.id}"
        if not self.unload_s:
            model.loaded = False
            return 200, "ok"

        def go() -> None:
            time.sleep(self.unload_s / 2)
            self.lingering, model.loaded = model.size, False
            time.sleep(self.unload_s / 2)
            self.lingering = 0

        threading.Thread(target=go, daemon=True).start()
        return 202, "Aborting active requests before unloading"

    def _cached(self, prompt: str, switched_off: bool) -> int:
        """Whole blocks of 256 tokens from the beginning, like the real one."""
        if switched_off and not self.ignores_switch:
            return 0
        known = max((len(commonprefix([prompt, old])) for old in self.prompts), default=0)
        self.prompts.append(prompt)
        return int(self.prompt_tokens * known / len(prompt)) // 256 * 256

    def _chat(self, request: BaseHTTPRequestHandler, sent: dict[str, Any]) -> None:
        self.chats.append(sent | {"headers": dict(request.headers)})
        number = len(self.chats)
        self.log.append(f"chat {sent['model']}")
        fails = self.chat_fails.get(number)
        model = next(model for model in self.models if model.id == sent["model"])
        if fails == "before" or request.headers.get("Authorization") != f"Bearer {self.key}":
            body = b'{"error": {"message": "Prompt too long", "code": "context_length_exceeded"}}'
            request.send_response(400)
            request.send_header("Content-Length", str(len(body)))
            request.end_headers()
            request.wfile.write(body)
            return
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.send_header("Connection", "close")
        request.end_headers()
        request.close_connection = True

        def send(**chunk: Any) -> None:
            # Like pydantic, which it uses, this leaves every character as it is.
            data = json.dumps({"id": "c"} | chunk, ensure_ascii=False)
            request.wfile.write(f"data: {data}\n\n".encode())

        def delta(finish: str | None = None, **text: str) -> None:
            send(choices=[{"index": 0, "delta": text, "finish_reason": finish}])

        cached = self._cached(
            sent["messages"][0]["content"], request.headers.get("X-oMLX-Cache") == "off"
        )
        model.running += 1
        counted = True
        began = time.perf_counter()
        try:
            request.wfile.write(b": keep-alive\n\n")
            delta(role="assistant", content="")  # a keepalive, not a token
            delta(role="assistant")
            time.sleep(self.reads_s)
            first = time.perf_counter() - began
            count = self.stops_at.get(number, sent["max_tokens"])
            for token in range(count):
                reasons = token < self.reasoning_tokens
                kind = "reasoning_content" if reasons else "content"
                delta(**{kind: f"{'r' if reasons else 'w'}{token}{self.separator}"})
                if token == 0:
                    if self.on_chat:
                        self.on_chat(number)
                    time.sleep(self.writes_s)
                if fails and token == 1:
                    if fails == "during":
                        message = f"Metal ran out of memory\nfor Bearer {self.key}"
                        send(error={"message": message, "type": "server_error"})
                        request.wfile.write(b"data: [DONE]\n\n")
                    return
            delta(finish="length")
            total = time.perf_counter() - began
            usage = {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": count,
                "prompt_tokens_details": {"cached_tokens": cached},
                "time_to_first_token": round(first, self.digits),
                "total_time": round(total, self.digits),
            } | self.figures
            # It takes a request out of the count before it says that the answer is complete.
            model.running -= 1
            counted = False
            if self.lingers_s:
                model.preparing = True
            if "usage" not in self.leaves_out:
                kept = {name: usage[name] for name in usage if name not in self.leaves_out}
                send(choices=[], usage=kept)
            request.wfile.write(b"data: [DONE]\n\n")
            if self.lingers_s:
                time.sleep(self.lingers_s)
                model.preparing = False
        except ConnectionError:
            pass  # the client has left
        finally:
            model.running -= counted

    def _activity(self) -> dict[str, Any]:
        in_memory = [model for model in self.models if model.loaded or model.loading]
        return {
            "models": [
                {
                    "id": model.id,
                    # It counts none for a model that is still loading, even the one it loads for.
                    "active_requests": model.running if model.loaded else 0,
                    "waiting_requests": model.waiting if model.loaded else 0,
                    # Exactly 0 while anything uses the model, and else the time since then.
                    "idle_seconds": self._idle(model),
                }
                for model in in_memory
            ],
            "total_active_requests": sum(m.running for m in in_memory if m.loaded),
            "total_waiting_requests": sum(m.waiting for m in in_memory if m.loaded),
        }
