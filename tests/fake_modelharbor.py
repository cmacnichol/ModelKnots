"""A ModelHarbor without files: the endpoints ModelKnots reads, answering as the source of c0ced68
does. Tests change what it knows and how it behaves."""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any

from serving import serving

SSD, NAS = "ssd", "nas"


@dataclass
class Artifact:
    id: int
    alias: str
    repo: str
    revision: str | None
    quantization: str | None = "4bit"
    format: str = "mlx"
    superseded: bool = False
    copies: dict[str, str] = field(default_factory=lambda: {SSD: "verified", NAS: "verified"})
    """The state of its copy on each tier that has one."""

    def listed(self) -> dict[str, Any]:
        short = (self.revision or "?")[:8]
        return {
            "id": self.id,
            "alias": self.alias,
            "label": f"{self.alias}@{short}" if self.superseded else self.alias,
            "superseded": self.superseded,
            "folder": f"hf/{self.repo}",
            "repo": self.repo,
            "revision": self.revision,
            "format": self.format,
            "quantization": self.quantization,
            "total_bytes": 17_000_000_000,
            "copies": [
                {"tier": tier, "state": state, "path": f"/{tier}/hf/{self.repo}"}
                for tier, state in self.copies.items()
            ],
            "note": "a note of the owner",
        }


@dataclass
class Engine:
    models: list[tuple[str, int | None]] = field(default_factory=list)
    """The engine's name for each model it lists, and the artifact ModelHarbor takes it for."""
    url: str | None = None
    """Where ModelHarbor's agent reads it."""
    client_url: str | None = None
    """Where clients reach it, when its owner has said so."""
    status: str = "reachable"
    type: str = "omlx"
    awaits_refresh: bool = False
    """Files on the serving tier changed, and its agent has not had it look for new models yet."""
    front_door: str | None = None

    def listed(self) -> dict[str, Any]:
        return {
            "name": self.type,
            "type": self.type,
            "status": self.status,
            "url": self.url,
            "client_url": self.client_url,
            "front_door": self.front_door,
            "pending_refresh": (
                {"engine_id": 1, "change": "9f2c41d07ab35e68", "approved": False}
                if self.awaits_refresh and self.type == "omlx" and not self.front_door
                else None
            ),
            "models": [
                {"model": name, "artifact_id": artifact, "loaded": False, "busy": False}
                for name, artifact in self.models
            ],
        }


@dataclass
class FakeModelHarbor:
    engines: list[Engine] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    roles: dict[str, str] = field(default_factory=lambda: {SSD: "serving", NAS: "ready"})
    """The role of each tier."""
    answers: tuple[int, bytes, dict[str, str]] | None = None
    """The status, body and headers it gives to every request instead of its own answers."""
    hangs: threading.Event | None = None
    """While set to an event, nothing is answered until the event is."""
    on_request: Callable[[str], None] | None = None
    """Called with the path of every request, before it is answered."""
    received: list[tuple[str, str]] = field(default_factory=list)
    """The method and path of every request."""
    headers: list[dict[str, str]] = field(default_factory=list)
    port: int = 0

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @contextmanager
    def running(self) -> Iterator["FakeModelHarbor"]:
        with serving(self._answer) as self.port:
            try:
                yield self
            finally:
                if self.hangs:
                    self.hangs.set()

    def _answer(self, request: BaseHTTPRequestHandler) -> None:
        self.received.append((request.command, request.path))
        self.headers.append({name.lower(): value for name, value in request.headers.items()})
        if self.on_request:
            self.on_request(request.path)
        if self.hangs:
            self.hangs.wait()
        status, body, headers = self.answers or self._own_answer(request)
        request.send_response(status)
        for name, value in headers.items():
            request.send_header(name, value)
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)

    def _own_answer(self, request: BaseHTTPRequestHandler) -> tuple[int, bytes, dict[str, str]]:
        known: dict[tuple[str, str], Any] = {
            ("GET", "/api/engines"): {
                "hosts": [
                    {"agent_id": number, "host": f"host-{number}", "engines": [engine.listed()]}
                    for number, engine in enumerate(self.engines, 1)
                ],
                "unwatched": None,
                "engine_interval_s": 15.0,
                "stale_after_s": 45.0,
            },
            ("GET", "/api/catalog/artifacts"): [each.listed() for each in self.artifacts],
            ("GET", "/api/tiers"): [
                {"id": number, "name": name, "level": number, "role": role}
                for number, (name, role) in enumerate(self.roles.items(), 1)
            ],
        }
        found = known.get((request.command, request.path))
        body = json.dumps({"detail": "Not Found"} if found is None else found).encode()
        return 404 if found is None else 200, body, {"Content-Type": "application/json"}
