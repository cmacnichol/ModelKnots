"""An oMLX without models: the endpoints ModelKnots uses, answering as the source of 0.8.9 does.
Tests change what it holds and how it behaves."""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer
from typing import Any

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
    helper: bool = False
    """A draft model by its files, or one that another model's settings name as its draft."""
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
    port: int = 0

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
        path = request.path.partition("?")[0]
        self.received.append((request.command, path))
        if self.hangs:
            self.hangs.wait()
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
        return 404, b'{"detail": "Not Found"}'

    def _activity(self) -> dict[str, Any]:
        in_memory = [model for model in self.models if model.loaded or model.loading]
        return {
            "models": [
                {
                    "id": model.id,
                    # It counts none for a model that is still loading, even the one it loads for.
                    "active_requests": model.running if model.loaded else 0,
                    "waiting_requests": model.waiting if model.loaded else 0,
                }
                for model in in_memory
            ],
            "total_active_requests": sum(m.running for m in in_memory if m.loaded),
            "total_waiting_requests": sum(m.waiting for m in in_memory if m.loaded),
        }
