"""A Berth without engines: the one endpoint ModelKnots reads. Its answer has the form that a real
Berth of 095eec1 gave on 2026-12-24. Tests change what it has loaded and how it behaves."""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any

from serving import serving

STATE = "/api/v1/state"


@dataclass
class Load:
    alias: str
    engine: str = "llama-server"
    size_bytes: int = 10_700_000_000
    """What Berth reserves for it."""
    measured_bytes: int | None = None
    phase: str = "loaded"
    in_flight: int = 0
    queued: int = 0
    draft: str | None = None

    def listed(self) -> dict[str, Any]:
        measured = self.measured_bytes
        return {
            "id": f"{self.alias}-1",
            "names": [self.alias, "quick-answers"],
            "alias": self.alias,
            "engine": self.engine,
            "draft": self.draft,
            "dependencies": {},
            "revisions": {},
            "phase": self.phase,
            "preparing": None,
            "waits_for": "the model is waiting for room" if self.phase == "waiting" else None,
            "draining": None,
            "outdated": False,
            "resident": False,
            "size_bytes": self.size_bytes,
            "size_stated": False,
            "measured": None if measured is None else {"bytes": measured, "when": "now"},
            "context_length": 16384,
            "context_cut_to": None,
            "in_flight": self.in_flight,
            "queued": self.queued,
            "last_request_at": "2026-12-24T21:37:05+00:00",
        }


@dataclass
class FakeBerth:
    loads: list[Load] = field(default_factory=list)
    others: dict[str, int | None] = field(default_factory=dict)
    """The models in its oMLX that it did not load, each with its measured bytes."""
    reaches_omlx: bool = True
    key: str = "the-admin-key-of-berth"
    api_version: int = 1
    reserved_for: str | None = None
    """Who has the host to themselves. An older Berth says nothing about it, as this one does
    without."""
    answers: tuple[int, bytes, str] | None = None
    """The status, body and type it gives instead of its own answer."""
    hangs: threading.Event | None = None
    """While set to an event, nothing is answered until the event is."""
    on_request: Callable[[int], None] | None = None
    """Called with the number of every request, before it is answered."""
    received: list[tuple[str, str]] = field(default_factory=list)
    """The method and path of every request."""
    port: int = 0

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @contextmanager
    def running(self) -> Iterator["FakeBerth"]:
        with serving(self._answer) as self.port:
            try:
                yield self
            finally:
                if self.hangs:
                    self.hangs.set()

    def _answer(self, request: BaseHTTPRequestHandler) -> None:
        self.received.append((request.command, request.path))
        if self.on_request:
            self.on_request(len(self.received))
        if self.hangs:
            self.hangs.wait()
        status, body, kind = self.answers or self._own_answer(request)
        request.send_response(status)
        request.send_header("Content-Type", kind)
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)

    def _own_answer(self, request: BaseHTTPRequestHandler) -> tuple[int, bytes, str]:
        if request.headers["Authorization"] != f"Bearer {self.key}":
            return 401, _error("A valid key is needed: Authorization: Bearer <key>."), JSON
        if (request.command, request.path) != ("GET", STATE):
            return 404, _error("There is no such endpoint."), JSON
        return 200, json.dumps(self._state()).encode(), JSON

    def _state(self) -> dict[str, Any]:
        return {
            "host": "ai-01",
            "api_version": self.api_version,
            "version": "b4caea41f6172db0",
            "memory": [],
            "memory_maxima": [],
            "host_memory": {"total_bytes": None, "available_bytes": None, "keep_free_bytes": None},
            "workloads": [],
            "loads": [load.listed() for load in self.loads],
            "rejected": {},
            "failed": {},
            "engines": [
                {
                    "name": "omlx",
                    "answers": self.reaches_omlx,
                    "waits_for": None if self.reaches_omlx else "the engine does not answer",
                    "problems": [],
                    "others": [
                        {"model": model, "measured_bytes": size}
                        for model, size in self.others.items()
                    ],
                }
            ],
            "catalog": None,
        } | ({"reservation": self._reservation()} if self.reserved_for else {})

    def _reservation(self) -> dict[str, Any]:
        until = "2026-12-24T21:37:05+00:00"
        return {"for": self.reserved_for, "until": until, "seconds_left": 90}


JSON = "application/json; charset=utf-8"


def _error(message: str) -> bytes:
    return json.dumps({"error": {"message": message, "type": "x", "code": None}}).encode()
