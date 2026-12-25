"""A ModelHarbor without files: the endpoints ModelKnots uses, answering as the source of c0ced68
and, for moves and jobs, of 75c9978 does. Tests change what it knows and how it behaves."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler
from typing import Any

from fake_omlx import FakeOmlx
from fake_omlx import Model as OmlxModel
from serving import serving

SSD, NAS = "ssd", "nas"
_BEGAN = time.perf_counter()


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
    assigned: str | None = None
    """The tier it is assigned to. None when ModelHarbor places it by itself."""
    superseded_by: str | None = None
    used_by: tuple[str, str] | None = None
    """What keeps it in use, as its kind and name, such as a workload of a front door."""
    presets: tuple[str, ...] = ()
    """The profiles that an oMLX has for it, all of them exposed as models."""

    @property
    def name(self) -> str:
        """What the engine calls it."""
        return self.repo.rpartition("/")[2]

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
            "assigned_tier": self.assigned,
            "superseded_by": self.superseded_by,
            "in_use": (
                [{"kind": self.used_by[0], "name": self.used_by[1]}] if self.used_by else []
            ),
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
class Move:
    """What someone asked for."""

    id: int
    artifact: Artifact
    tier: str
    note: str | None
    state: str = "pending"
    detail: str | None = None
    assign: bool = True
    """Off for a one-time move. A front door can ask for one of an assigned model too, to that tier,
    and gets the model's draft with it."""

    def listed(self) -> dict[str, Any]:
        waits = "waits for the user's approval"
        return {
            "id": self.id,
            "artifact": self.artifact.label,
            "artifact_id": self.artifact.id,
            "tier": self.tier,
            "source": "api",
            "assign": self.assign,
            "remove_hotter": False,
            "state": self.state,
            "note": self.note,
            "detail": self.detail,
            "phase": self.state,
            "reason": waits if self.state == "pending" else self.detail,
            "progress": None,
        }


@dataclass
class Job:
    id: int
    op: str
    artifact: Artifact
    tier: str
    state: str = "queued"
    done: int = 0
    """How much of the work, in steps."""
    detail: str | None = None
    waits_for: str | None = None
    source: str | None = None
    """The tier that a copy comes from."""
    attempts: int = 0
    """How often an agent has taken it up."""
    started: datetime | None = None
    """When an agent first did. It stays when the job is released or tried again."""
    finished: datetime | None = None

    def listed(self, steps: int) -> dict[str, Any]:
        total = self.artifact.bytes or 0
        return {
            "id": self.id,
            "op": self.op,
            "artifact": self.artifact.label,
            "artifact_id": self.artifact.id,
            "tier": self.tier,
            "source_tier": self.source,
            "state": self.state,
            "rule": "pinned" if self.op == "copy" else "policy",
            "reason": f"assigned to {self.artifact.assigned}",
            "detail": self.detail,
            "bytes_total": total,
            "bytes_done": total * self.done // steps,
            "attempts": self.attempts,
            "started": _as_json(self.started),
            "finished": _as_json(self.finished),
            "waits_for": self.waits_for,
        }


def _as_json(moment: datetime | None) -> str | None:
    return moment.isoformat().replace("+00:00", "Z") if moment else None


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
    omlx: FakeOmlx | None = None
    """What its agent watches. A pending refresh takes place while nothing is loaded there."""
    lists_new: bool = True
    """Off when that oMLX does not notice new files even then."""
    token: str | None = None
    """Its admin token. Everything but reading needs it."""
    mode: str = "auto"
    """What it does with a request: `auto`, `propose` for one the user has to approve, or `off`."""
    moves: list[Move] = field(default_factory=list)
    jobs: list[Job] = field(default_factory=list)
    steps: int = 3
    """How many passes a transfer takes. It makes one whenever someone asks for its jobs."""
    blocks: dict[str, str] = field(default_factory=dict)
    """Why it does not begin to `copy` or `remove`, or to `remove glm-5` for one model only."""
    fails: dict[str, str] = field(default_factory=dict)
    """Why the job for that fails."""
    makes_room: bool = False
    """The user has set its `pressure` rule to automatic. Then a copy that does not fit pushes
    models without an assigned tier off the serving tier, also when it comes from an assignment."""
    no_agent: str | None = None
    holds: str | None = None
    """Why it does not hand out a job that it has queued."""
    others_first: int = 0
    """How many passes the transfers of other models take before it begins a new one."""
    is_busy_itself: bool = False
    """Whether it does those transfers with its own agent. Until they end it makes no new jobs."""
    stuck: bool = False
    """Its running jobs do not get any further."""
    agents: int = 1
    """How many jobs run at the same time. Each agent runs one."""
    releases: int = 0
    """How often an agent stops within a copy, so that the job is taken up again from its start."""
    route: str | None = None
    """The only tier that its agents can copy from, when it is not the fastest with a copy."""
    clock_is_off: timedelta = timedelta(days=3)
    """How far its clock is ahead of the one of this computer."""
    asked: list[dict[str, Any]] = field(default_factory=list)
    """The body of every request for a move."""
    log: list[str] = field(default_factory=list)
    """What it did with files and assignments, in order."""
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
        length = int(request.headers.get("Content-Length") or 0)
        sent = json.loads(request.rfile.read(length)) if length else {}
        if self.hangs:
            self.hangs.wait()
        status, body, headers = self.answers or self._own_answer(request, sent)
        request.send_response(status)
        for name, value in headers.items():
            request.send_header(name, value)
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)

    def _own_answer(
        self, request: BaseHTTPRequestHandler, sent: dict[str, Any]
    ) -> tuple[int, bytes, dict[str, str]]:
        path, _, query = request.path.partition("?")
        latest = int(query.removeprefix("limit=") or 30)
        if request.command != "GET":
            status, answer = self._change(request, path, sent)
            return status, json.dumps(answer).encode(), {"Content-Type": "application/json"}
        if path == "/api/engines":
            self._refresh()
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
            ("GET", "/api/jobs"): {
                "jobs": [job.listed(self.steps) for job in reversed(self._all_jobs())],
                "waiting": self._waiting(),
                "warnings": [],
                "local_agent": None,
            },
            **{
                ("GET", f"/api/moves/{move.id}"): move.listed() for move in self.moves
            },
            ("GET", "/api/moves"): [move.listed() for move in reversed(self.moves[-latest:])],
            ("GET", "/api/catalog/artifacts"): [each.listed() for each in self.artifacts],
            ("GET", "/api/tiers"): [
                {"id": number, "name": name, "level": number, "role": role} | self._space(name)
                for number, (name, role) in enumerate(self.roles.items(), 1)
            ],
        }
        found = known.get((request.command, path))
        body = json.dumps({"detail": "Not Found"} if found is None else found).encode()
        if path == "/api/jobs":
            # Afterwards, so whoever asks right after a request does not find a job for it yet.
            self._work()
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

    @property
    def serving(self) -> str:
        return next((tier for tier, role in self.roles.items() if role == "serving"), "")

    def _change(
        self, request: BaseHTTPRequestHandler, path: str, sent: dict[str, Any]
    ) -> tuple[int, Any]:
        if self.token and request.headers.get("Authorization") != f"Bearer {self.token}":
            return 401, {"detail": "this needs the admin token"}
        if path == "/api/moves":
            self.asked.append(sent)
            return self._ask(sent)
        for move in self.moves:
            if path == f"/api/moves/{move.id}/cancel":
                if move.state != "pending":
                    return 409, {"detail": f"a {move.state} request cannot be cancelled"}
                move.state, move.detail = "cancelled", "cancelled by the user"
                return 200, move.listed()
        return 404, {"detail": "Not Found"}

    def _ask(self, sent: dict[str, Any]) -> tuple[int, Any]:
        """It does not check whether it knows the fields, so tests look at them."""
        if self.mode == "off":
            return 403, {"detail": "move requests from api are turned off in Settings"}
        [artifact] = [each for each in self.artifacts if each.id == sent["artifact"]]
        if artifact.superseded:
            return 409, {"detail": f"{artifact.label} is superseded by a newer revision"}
        if artifact.assigned == sent["tier"]:
            return 409, {"detail": f"{artifact.alias} is already assigned to {sent['tier']}"}
        assert sent["assign"] is True and sent["tier"] in self.roles
        for other in self.moves:
            if other.artifact is artifact and other.state == "pending":
                other.state, other.detail = "cancelled", "replaced by a newer request"
        move = Move(len(self.moves) + 1, artifact, sent["tier"], sent.get("note"))
        self.moves.append(move)
        if self.mode == "auto":
            self.approve(move)
        return 201, move.listed()

    def approve(self, move: Move) -> None:
        move.artifact.assigned = move.tier
        move.state, move.detail = "done", f"assigned to {move.tier}"
        self.log.append(f"assign {move.artifact.alias} to {move.tier}")

    def update(self, artifact: Artifact) -> Artifact:
        """A newer revision takes its place, with the same assignment."""
        newer = replace(artifact, id=max(each.id for each in self.artifacts) + 1,
                        revision="fedcba9876543210" * 2 + "fedcba98", copies={NAS: "verified"})
        self.artifacts.append(newer)
        artifact.superseded, artifact.superseded_by = True, newer.label
        return newer

    def _lacks_room(self, artifact: Artifact) -> bool:
        """For a copy to the serving tier. What is still being removed takes up its space."""
        if self.budget is None or self.serving in artifact.copies:
            return False
        used = self._space(self.serving)["used_bytes"]
        return used + (artifact.bytes or 0) > int(self.budget * self.high_water)

    def now(self) -> datetime:
        since = timedelta(seconds=time.perf_counter() - _BEGAN)
        return datetime(2026, 12, 25, tzinfo=UTC) + since + self.clock_is_off

    def _wanted(self) -> Iterator[tuple[str, Artifact]]:
        needed = {
            label
            for artifact in self.artifacts
            if artifact.assigned == self.serving and not artifact.superseded
            for label in artifact.needs
        }
        lacking = [
            each for each in self.artifacts
            if each.assigned == self.serving and not each.superseded and self._lacks_room(each)
        ]
        # What a model needs travels first.
        for artifact in sorted(self.artifacts, key=lambda each: each.label not in needed):
            is_needed = artifact.label in needed
            if lacking and self.makes_room and artifact.assigned is None and not is_needed:
                if self.serving in artifact.copies:
                    yield "remove", artifact
                continue
            on_serving = artifact.copies.get(self.serving)
            if artifact.superseded or (artifact.assigned is None and not is_needed):
                continue
            if artifact.assigned == self.serving or is_needed:
                if on_serving != "verified":
                    yield "copy", artifact
            elif on_serving and artifact.copies.get(artifact.assigned) == "verified":
                yield "remove", artifact

    def _blocked(self, op: str, artifact: Artifact) -> str | None:
        if reason := self.blocks.get(f"{op} {artifact.alias}") or self.blocks.get(op):
            return reason
        if op == "copy" and self._lacks_room(artifact):
            return (
                f"not enough room on {self.serving} below the high-water mark; a promotion removes "
                "other models to make room only while the pressure rule is automatic and its time "
                "window is open"
            )
        models = self.omlx.models if self.omlx and op == "remove" else []
        is_loaded = any(model.id == artifact.name and model.loaded for model in models)
        return "in use" if is_loaded else None

    def _waiting(self) -> list[dict[str, Any]]:
        return [
            {"op": op, "artifact": artifact.label, "tier": self.serving, "reason": reason}
            for op, artifact in self._wanted()
            if (reason := self._blocked(op, artifact))
        ]

    def _all_jobs(self) -> list[Job]:
        if not self.others_first:
            return self.jobs
        other = Artifact(99, "another", "someone/another", None, bytes=1_000)
        done = self.steps - self.others_first
        return [Job(99, "copy", other, NAS, "running", done), *self.jobs]

    def _work(self) -> None:
        """One pass. A running job goes on whether or not it is still wanted, as in the real one."""
        wanted = list(self._wanted())
        self.others_first = max(self.others_first - 1, 0)
        if self.others_first and self.is_busy_itself:
            return
        for job in self.jobs:
            if job.state == "proposed" and (job.op, job.artifact) in wanted:
                job.state = "queued"  # The assignment approves what a rule had proposed.
            elif job.state == "queued" and (job.op, job.artifact) not in wanted:
                job.state, job.detail = "cancelled", "no longer needed, or blocked by a guard"
                job.finished = self.now()
            elif job.state == "queued":
                job.waits_for, job.detail = self.no_agent, self.holds or self._makes_room_for(job)
                running = sum(other.state == "running" for other in self.jobs)
                is_held = job.waits_for or job.detail or self.others_first
                if not is_held and running < self.agents:
                    self._begin(job)
            elif job.state == "running" and not self.stuck:
                self._go_on(job)
        for op, artifact in list(self._wanted()):
            before = [job for job in self.jobs if job.artifact is artifact]
            is_running = any(job.state == "running" for job in before)
            last = [job.state for job in before if job.op == op][-1:]
            # The user has a failed one tried again, nobody else.
            if not (is_running or last in (["queued"], ["failed"]) or self._blocked(op, artifact)):
                source = self._source(artifact) if op == "copy" else None
                number = len(self.jobs) + 1
                self.jobs.append(Job(number, op, artifact, self.serving, source=source))

    def _source(self, artifact: Artifact) -> str | None:
        colder = [tier for tier in self.roles if tier != self.serving]
        return self.route or next(
            (tier for tier in colder if artifact.copies.get(tier) == "verified"), None
        )

    def _makes_room_for(self, job: Job) -> str | None:
        """A copy waits for every removal on its tier, whether or not it needs that room."""
        is_removing = any(
            other.op == "remove" and other.artifact is not job.artifact
            and other.state in ("queued", "running")
            for other in self.jobs
        )
        waits = job.op == "copy" and is_removing
        return f"waiting: making room on {job.tier}" if waits else None

    def _begin(self, job: Job) -> None:
        job.state, job.detail = "running", None
        job.started = job.started if job.attempts else self.now()
        job.attempts, job.done, job.finished = job.attempts + 1, 0, None
        self.log.append(f"begin to {job.op} {job.artifact.alias}")
        if job.op == "copy":
            job.artifact.copies[job.tier] = "transferring"

    def _go_on(self, job: Job) -> None:
        job.done += 1
        if job.op == "copy" and self.releases:
            self.releases -= 1
            job.state, job.detail = "queued", "waiting: the agent stopped"
            del job.artifact.copies[job.tier]
            return
        if reason := self.fails.get(f"{job.op} {job.artifact.alias}") or self.fails.get(job.op):
            job.state, job.detail = "failed", reason
            job.finished = self.now()
            if job.op == "copy":
                del job.artifact.copies[job.tier]
        elif job.done >= self.steps:
            job.state, job.detail, job.finished = "done", None, self.now()
            if job.op == "copy":
                job.artifact.copies[job.tier] = "verified"
            else:
                del job.artifact.copies[job.tier]
                self._lose_track_of(job.artifact)
            self.log.append(f"{job.op} {job.artifact.alias}")
            for engine in self.engines:
                engine.awaits_refresh = True

    def _lose_track_of(self, artifact: Artifact) -> None:
        """It knows by the copies which artifact a model of an engine is."""
        for engine in self.engines:
            engine.models = [
                (name, None if number == artifact.id else number) for name, number in engine.models
            ]

    def _refresh(self) -> None:
        """Only while nothing is loaded. Then oMLX lists what is on the serving tier."""
        omlx, engine = self.omlx, self.engines[0] if self.engines else None
        if not omlx or not engine or not engine.awaits_refresh:
            return
        if any(model.loaded or model.loading or model.running for model in omlx.models):
            return
        engine.awaits_refresh = False
        self.log.append("refresh")
        listed = {name for name, _ in engine.models}
        there = [each for each in self.artifacts if each.copies.get(self.serving) == "verified"]
        for artifact in self.artifacts:
            if artifact in there and artifact.name not in listed and self.lists_new:
                presets = dict.fromkeys(artifact.presets, True)
                omlx.models.append(OmlxModel(artifact.name, profiles=presets))
                engine.models.append((artifact.name, artifact.id))
            if artifact.name in listed and artifact.name not in [each.name for each in there]:
                omlx.models = [model for model in omlx.models if model.id != artifact.name]
                engine.models = [each for each in engine.models if each[0] != artifact.name]
