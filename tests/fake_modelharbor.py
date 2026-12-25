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
    bytes: int | None = 17_000_000_000
    support: dict[str, str] = field(default_factory=lambda: {"omlx": "compatible"})
    """Whether it works with an engine type. The others are unknown."""
    role: str = "target"
    model_type: str = "unknown"
    needs: list[str] = field(default_factory=list)
    """The labels of what is copied along, such as its draft model."""
    removed: str | None = None

    @property
    def label(self) -> str:
        return f"{self.alias}@{(self.revision or '?')[:8]}" if self.superseded else self.alias

    def listed(self) -> dict[str, Any]:
        types = dict.fromkeys(("llama-server", "omlx", "splash", "lm-studio"), "unknown")
        return {
            "id": self.id,
            "alias": self.alias,
            "label": self.label,
            "superseded": self.superseded,
            "folder": f"hf/{self.repo}",
            "repo": self.repo,
            "revision": self.revision,
            "format": self.format,
            "quantization": self.quantization,
            "total_bytes": self.bytes,
            "role": self.role,
            "model_type": self.model_type,
            "dependencies": self.needs,
            "removed": self.removed,
            "engine_support": [
                {"type": name, "state": state, "last_seen": None, "works": False}
                for name, state in (types | self.support).items()
            ],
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
    """The role of each tier, the fastest first."""
    budget: int | None = 500_000_000_000
    """Of the serving tier. ModelHarbor fills it up to `high_water`."""
    high_water: float = 0.9
    free: int | None = None
    """On the disk of the serving tier, as an agent reports it."""
    free_is_old: bool = False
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
                {"id": number, "name": name, "level": number, "role": role} | self._space(name)
                for number, (name, role) in enumerate(self.roles.items(), 1)
            ],
        }
        found = known.get((request.command, request.path))
        body = json.dumps({"detail": "Not Found"} if found is None else found).encode()
        return 404 if found is None else 200, body, {"Content-Type": "application/json"}

    def _space(self, tier: str) -> dict[str, Any]:
        used = sum(each.bytes or 0 for each in self.artifacts if tier in each.copies)
        is_serving = self.roles[tier] == "serving"
        return {
            "budget_bytes": self.budget if is_serving else None,
            "high_water": self.high_water,
            "used_bytes": used,
            "reported_free": self.free if is_serving else None,
            "space_stale": self.free_is_old,
        }
