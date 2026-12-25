"""A Berth as a provider, with engines that are part of it: the endpoints ModelKnots uses, answering
as a real Berth of a733aca was seen to do. With `can_reserve` it is a newer one, which can reserve
its host. Tests change what it holds and how it behaves."""

import json
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any
from uuid import uuid4

from serving import serving

OMLX, LLAMA_SERVER, MLX_SERVE = "omlx", "gguf-engine", "mlx-serve"
"""What the owner of the host called the engines. The second shows that it need not be the type."""
FORMATS = {OMLX: "mlx", LLAMA_SERVER: "gguf", MLX_SERVE: "mlx"}
COMMIT = "0123456789abcdef0123456789abcdef01234567"


@dataclass
class Entry:
    """A model, or a workload that leads to one."""

    name: str
    alias: str = ""
    """Of the model that a workload leads to. A model has none."""
    engine: str = LLAMA_SERVER
    task: str = "chat"
    draft: str | None = None
    options: dict[str, Any] = field(default_factory=dict)
    context_length: int | None = 16384
    reasons: list[str] = field(default_factory=list)
    """Why it cannot be served."""
    is_served: bool = True
    """Else a model has the name of a workload."""
    revision: str | None = None
    """With the catalog, that of a model."""
    on_serving_tier: bool = True
    drafts: dict[str, bool] = field(default_factory=dict)
    """With the catalog: those a model has, and whether each is on the serving tier."""
    resident: bool = False

    def served(self) -> dict[str, Any] | None:
        if self.reasons or not self.is_served:
            return None
        return {
            "engine": self.engine,
            "engine_from": "host",
            "next_engine": None,
            "task": self.task,
            "context_length": self.context_length,
            "parallel": 1,
            "drafting": self.draft is not None,
            "draft": self.draft,
            "gpu_layers": None,
            "idle_unload_s": 900,
            "resident": self.resident,
            "options": self.options,
            "size_bytes": 12_827_483_648,
            "size_stated": False,
        }

    def listed(self) -> dict[str, Any]:
        entry: dict[str, Any] = {"reasons": self.reasons, "served": self.served()}
        if self.alias:
            return {"alias": self.alias, "profile": {}, "switches_with": []} | entry
        if not self.revision:
            files = {"model": f"/home/someone/models/{self.name}"}
            return {"format": FORMATS[self.engine], "files": files, "drafts": {}} | entry
        return entry | {
            "format": FORMATS[self.engine],
            "revision": self.revision,
            "size_bytes": 8_900_000_000,
            "on_serving_tier": self.on_serving_tier,
            "drafts": {name: {"on_serving_tier": there} for name, there in self.drafts.items()},
        }


@dataclass
class Load:
    entry: Entry
    phase: str = "loaded"
    in_flight: int = 0
    queued: int = 0
    draining: str | None = None
    measured: tuple[int, str] | None = None
    """The bytes, and when they were measured."""
    revision: str | None = None
    copied_bytes: int | None = None
    """While the catalog copies its files."""
    waited_s: float = 0
    cut_to: int | None = None
    id: str = field(default_factory=lambda: uuid4().hex)

    @property
    def alias(self) -> str:
        return self.entry.alias or self.entry.name

    def listed(self) -> dict[str, Any]:
        is_preparing, measured = self.phase == "preparing", self.measured
        return {
            "id": self.id,
            "names": [self.entry.name],
            "alias": self.alias,
            "engine": self.entry.engine,
            "draft": self.entry.draft,
            "dependencies": {},
            "revisions": {"model": self.revision} if self.revision else {},
            "phase": self.phase,
            "preparing": {
                "done_bytes": self.copied_bytes,
                "total_bytes": None if self.copied_bytes is None else 8_900_000_000,
                "problem": None,
            }
            if is_preparing
            else None,
            "waits_for": "there is no room in memory" if self.phase == "waiting" else None,
            "by_command": self.phase in ("preparing", "waiting"),
            "times": {
                "preparing_s": self.waited_s if is_preparing else None,
                "waiting_s": None if is_preparing else self.waited_s,
                "loading_s": 0.0 if self.phase in ("loading", "loaded") else None,
            },
            "draining": self.draining,
            "outdated": False,
            "resident": self.entry.resident,
            "size_bytes": 12_827_483_648,
            "size_stated": False,
            "measured": measured and {"bytes": measured[0], "when": measured[1]},
            "context_length": self.entry.context_length,
            "context_cut_to": self.cut_to,
            "in_flight": self.in_flight,
            "queued": self.queued,
            "last_request_at": None,
        }


@dataclass
class Reserved:
    holder: str
    until: float
    id: str = field(default_factory=lambda: secrets.token_urlsafe(24))

    def listed(self) -> dict[str, Any]:
        # The time of day is that of a clock that is wrong.
        left = max(0, round(self.until - time.monotonic()))
        return {"for": self.holder, "until": "2001-01-01T00:00:00+00:00", "seconds_left": left}


@dataclass
class FakeFrontDoor:
    admin_key: str = "the-admin-key-of-berth"
    inference_key: str = "an-inference-key-of-berth"
    models: list[Entry] = field(default_factory=list)
    workloads: list[Entry] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)
    others: list[str] = field(default_factory=list)
    """The models in its oMLX that it did not load."""
    reaches_omlx: bool = True
    api_version: int = 1
    load_s: float = 0
    exit_s: float = 0
    held_in: str = ""
    """The phase that every load stays in: `preparing`, `waiting` or `loading`."""
    copies: bool = False
    """The catalog has to copy the files of every model first."""
    waits_s: float = 0
    """What it says that a load has waited."""
    fails_to_load: dict[str, str] = field(default_factory=dict)
    """The reason by the name in the request."""
    measured: tuple[int, str] | None = None
    """What it has measured of a load as soon as that is done."""
    cut_to: int | None = None
    prompt_tokens: int = 1_000
    ends_itself_after: int = 7
    """How many tokens an answer has when nothing forbids that it ends."""
    leaves_out: tuple[str, ...] = ()
    """Fields missing in `usage`."""
    drafted: int = 0
    """How many tokens of an answer its `llama-server` has drafted."""
    says_alias: str | None = None
    """What its answers have as `Berth-Alias` instead. Nothing when it is empty."""
    can_reserve: bool = False
    """An older one cannot, and then its state says nothing about it."""
    reserved: Reserved | None = None
    ids: list[str] = field(default_factory=list)
    """Of every reservation there was. Nobody else may see them."""
    renewals: int = 0
    renews: bool = True
    """Else it does not answer a renewal."""
    to_come_back: list[str] = field(default_factory=list)
    """The resident models that were unloaded while its host was reserved."""
    on_state: Callable[[], None] | None = None
    """Called before it tells its state."""
    on_command: Callable[[], None] | None = None
    """Called before it loads something by command."""
    before_chat: Callable[[int], None] | None = None
    """Called with the number of the request, from 1, when it arrives."""
    on_chat: Callable[[int], None] | None = None
    """The same when its first token is out."""
    received: list[tuple[str, str, str]] = field(default_factory=list)
    """The method, the path and the key of every request."""
    chats: list[dict[str, Any]] = field(default_factory=list)
    """The body of every chat request, with its headers under `headers`."""
    prompts: list[str] = field(default_factory=list)
    """What is in the prompt cache of its engines."""
    log: list[str] = field(default_factory=list)
    """Loads, unloads and chats in order."""
    port: int = 0

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @contextmanager
    def running(self) -> Iterator["FakeFrontDoor"]:
        with serving(self._answer) as self.port:
            yield self

    def put(self, name: str, phase: str = "loaded", **more: Any) -> Load:
        """Someone else had this loaded."""
        load = Load(self._entry(name), phase, **more)
        self.loads.append(load)
        return load

    def drop(self, name: str) -> None:
        """Someone else unloads it, or it was not needed for a while."""
        self.loads = [load for load in self.loads if load.alias != name]

    def reserve_for(self, holder: str, seconds: float = 60) -> None:
        self.reserved = Reserved(holder, time.monotonic() + seconds)
        self.ids.append(self.reserved.id)

    def end_reservation(self) -> None:
        """Its owner does that, or its time is up. Then it loads the resident models again."""
        self.reserved = None
        self.log.append("not reserved")
        for name in self.to_come_back:
            self._load(name, by_command=True)
        self.to_come_back = []

    def _is_reserved(self) -> Reserved | None:
        if self.reserved and time.monotonic() >= self.reserved.until:
            self.end_reservation()
        return self.reserved

    def someone_asks(self, load: Load, after_s: float, answer_s: float) -> None:
        def go() -> None:
            time.sleep(after_s)
            load.in_flight += 1
            time.sleep(answer_s)
            load.in_flight -= 1

        threading.Thread(target=go, daemon=True).start()

    def _entry(self, name: str) -> Entry:
        return next(entry for entry in (*self.workloads, *self.models) if entry.name == name)

    def _answer(self, request: BaseHTTPRequestHandler) -> None:
        path, key = request.path, request.headers.get("Authorization", "").removeprefix("Bearer ")
        self.received.append((request.command, path, key))
        length = int(request.headers.get("Content-Length") or 0)
        sent = json.loads(request.rfile.read(length)) if length else {}
        opens = self.admin_key if path.startswith("/api/") else self.inference_key
        if key != opens:
            said = "A valid key is needed: Authorization: Bearer <key>."
            return _send(request, *_error(401, said, "invalid_api_key"))
        if path == "/v1/chat/completions":
            there = self._is_reserved()
            if there and request.headers.get("X-Berth-Reservation") != there.id:
                self.log.append("refused")
                said = f"The host is reserved for {there.holder}."
                return _send(request, *_error(503, said, "host_reserved"))
            return self._chat(request, sent)
        return _send(request, *self._respond(request.command, path, sent))

    def _respond(self, method: str, path: str, sent: dict[str, Any]) -> tuple[int, Any]:
        parts = path.removeprefix("/api/v1/").split("/")
        match method, parts:
            case "GET", ["", "v1", "models"]:
                return 200, {"object": "list", "data": []}
            case "GET", ["host"]:
                return 200, self._host()
            case "GET", ["entries"]:
                return 200, {
                    "version": "69507fca58ba2e23",
                    "models": {entry.name: entry.listed() for entry in self.models},
                    "model_defaults": {},
                    "workloads": {entry.name: entry.listed() for entry in self.workloads},
                    "problems": [],
                }
            case "GET", ["state"]:
                if self.on_state:
                    self.on_state()
                return 200, self._state()
            case "POST", ["loads"]:
                if self.on_command:
                    self.on_command()
                return self._load(sent["model"], by_command=True)
            case "POST", ["loads", id, action]:
                return self._by_hand(id, action)
            case _, ["reservation", *id] if self.can_reserve:
                return self._reservation(method, id, sent)
        return _error(404, "There is no such endpoint.")

    def _reservation(self, method: str, id: list[str], sent: dict[str, Any]) -> tuple[int, Any]:
        there = self._is_reserved()
        if method == "POST" and not id:
            if there:
                status, answer = _error(409, "The host is reserved already.", "host_reserved")
                return status, answer | {"reservation": there.listed()}
            self.reserve_for(sent["for"], sent["seconds"])
            self.log.append(f"reserve for {sent['seconds']} s")
            return 201, {"id": self.ids[-1]} | self.reserved.listed()
        if not self.renews:
            return _error(500, "Something went wrong.")
        if not there or id != [there.id]:
            return _error(404, "There is no such reservation of the host.", "reservation_not_found")
        if method == "DELETE":
            self.end_reservation()
        else:
            self.renewals += 1
            there.until = time.monotonic() + sent["seconds"]
        return 200, there.listed()

    def _host(self) -> dict[str, Any]:
        return {
            "host": "ai-01",
            "api_version": self.api_version,
            "berth_version": "0.4.0",
            "model_source": "catalog" if self._has_catalog else "local",
            "engines": [
                {"name": name, "formats": [format], "settings": [], "tasks": ["chat"]}
                for name, format in FORMATS.items()
            ],
        }

    @property
    def _has_catalog(self) -> bool:
        return any(entry.revision for entry in self.models)

    def _state(self) -> dict[str, Any]:
        rooms = {None: 70_000_000_000, OMLX: 40_000_000_000}
        there = self._is_reserved()
        return {
            "host": "ai-01",
            "api_version": self.api_version,
            "version": "69507fca58ba2e23",
            "memory": [
                # The engines themselves take some without a model too.
                {"engine": name, "capacity_bytes": room, "used_bytes": 0, "measured_bytes": 10**9}
                for name, room in rooms.items()
            ],
            "loads": [load.listed() for load in self.loads],
            "rejected": {
                entry.name: entry.reasons
                for entry in (*self.models, *self.workloads)
                if entry.reasons
            },
            "failed": self.fails_to_load,
            "engines": [
                {
                    "name": OMLX,
                    "answers": self.reaches_omlx,
                    "waits_for": None if self.reaches_omlx else "the engine does not answer",
                    "problems": [],
                    "others": [{"model": name, "measured_bytes": None} for name in self.others],
                }
            ],
            "catalog": None,
        } | ({"reservation": there and there.listed()} if self.can_reserve else {})

    def _load(self, name: str, *, by_command: bool) -> tuple[int, Any]:
        entry = self._entry(name)
        if there := self._has_loaded(name):
            return 200, there.listed()
        in_memory = sum(load.phase not in ("preparing", "waiting") for load in self.loads)
        how = "" if by_command else " within a request"
        self.log.append(f"load {name} with {in_memory} in memory{how}")
        model = next(one for one in self.models if one.name == (entry.alias or entry.name))
        first = self.held_in or ("preparing" if model.revision else "loading")
        load = Load(entry, first, revision=model.revision, waited_s=self.waits_s)
        self.loads.append(load)

        def go() -> None:
            time.sleep(self.load_s)
            if load not in self.loads:
                return
            if self.copies:
                load.phase, load.copied_bytes = "preparing", 0
            elif name in self.fails_to_load:
                self.loads.remove(load)
            elif not self.held_in:
                load.measured, load.cut_to = self.measured, self.cut_to
                load.phase = "loaded"

        said = load.listed()
        if by_command:
            threading.Thread(target=go, daemon=True).start()
        else:
            go()
        return 202, said

    def _has_loaded(self, name: str) -> Load | None:
        """Names with the same settings share a load."""
        entry = self._entry(name)
        wanted = (entry.alias or entry.name, entry.served())
        return next(
            (
                load
                for load in self.loads
                if (load.alias, load.entry.served()) == wanted and load.phase != "unloading"
            ),
            None,
        )

    def _by_hand(self, id: str, action: str) -> tuple[int, Any]:
        load = next((load for load in self.loads if load.id == id), None)
        if load is None:
            return _error(404, "There is no load with this id.", "load_not_found")
        has_begun = load.phase not in ("preparing", "waiting")
        if action == "cancel" and not has_begun:
            self.log.append(f"cancel {load.entry.name}")
            self.loads.remove(load)
            return 200, load.listed()
        if action == "unload" and load.phase == "loaded" and not load.draining:
            busy = " while it answers" if load.in_flight else ""
            self.log.append(f"unload {load.entry.name}{busy}")
            load.phase = "unloading"
            if load.entry.resident and self._is_reserved():
                self.to_come_back.append(load.entry.name)

            def go() -> None:
                time.sleep(self.exit_s)
                self.loads = [each for each in self.loads if each is not load]

            threading.Thread(target=go, daemon=True).start()
            return 202, load.listed()
        return _error(409, "This load is not ready yet.", "not_possible")

    def _chat(self, request: BaseHTTPRequestHandler, sent: dict[str, Any]) -> None:
        self.chats.append(sent | {"headers": dict(request.headers.items())})
        number, name = len(self.chats), sent["model"]
        if self.before_chat:
            self.before_chat(number)
        if not self._has_loaded(name):
            # Nothing in the answer tells that it had to.
            self._load(name, by_command=False)
        load = self._has_loaded(name)
        assert load
        self.log.append(f"chat {name}")
        load.in_flight += 1
        try:
            self._stream(request, sent, load, number)
        finally:
            load.in_flight -= 1

    def _stream(
        self, request: BaseHTTPRequestHandler, sent: dict[str, Any], load: Load, number: int
    ) -> None:
        prompt, engine = sent["messages"][0]["content"], load.entry.engine
        is_kept_out = (engine == OMLX and request.headers.get("X-oMLX-Cache") == "off") or (
            engine == LLAMA_SERVER and sent.get("cache_prompt") is False
        )
        cached = 0
        if not is_kept_out:
            cached = self.prompt_tokens - 1 if prompt in self.prompts else 0
            self.prompts.append(prompt)
        asked = sent["max_tokens"]
        count = asked if sent.get("ignore_eos") else min(asked, self.ends_itself_after)

        def send(choices: list[dict[str, Any]], **more: Any) -> None:
            chunk = {"object": "chat.completion.chunk", "model": sent["model"], "choices": choices}
            request.wfile.write(f"data: {json.dumps(chunk | more)}\n\n".encode())
            request.wfile.flush()

        def part(finish: str | None = None, **delta: Any) -> dict[str, Any]:
            return {"index": 0, "delta": delta, "finish_reason": finish}

        alias = load.alias if self.says_alias is None else self.says_alias
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.send_header("Connection", "close")
        if alias:
            request.send_header("Berth-Alias", alias)
        request.end_headers()
        send([part(role="assistant", content=None)])
        time.sleep(0.01)
        send([part(content="It was")])
        if self.on_chat:
            self.on_chat(number)
        time.sleep(0.02)
        send([part(content=" a dark night.")])
        send([part("length" if count == asked else "stop")])
        usage = {"completion_tokens": count, "prompt_tokens": self.prompt_tokens,
                 "prompt_tokens_details": {"cached_tokens": cached}}
        more: dict[str, Any] = {}
        if engine == OMLX:
            usage |= {"time_to_first_token": 2.0, "total_time": 6.0,
                      "prompt_tokens_per_second": 500.0, "generation_tokens_per_second": 128.0}
        if engine == LLAMA_SERVER:
            more["timings"] = {"cache_n": cached, "prompt_ms": 4_000.0, "predicted_ms": 8_000.0,
                               "prompt_per_second": 250.0, "predicted_per_second": 64.0,
                               "draft_n": self.drafted}
        send([], usage={name: usage[name] for name in usage if name not in self.leaves_out}, **more)
        request.wfile.write(b"data: [DONE]\n\n")
        request.close_connection = True


def _error(status: int, message: str, code: str | None = None) -> tuple[int, Any]:
    kind = "invalid_request_error"
    return status, {"error": {"message": message, "type": kind, "param": None, "code": code}}


def _send(request: BaseHTTPRequestHandler, status: int, answer: Any) -> None:
    body = json.dumps(answer).encode()
    request.send_response(status)
    request.send_header("Content-Type", "application/json; charset=utf-8")
    request.send_header("Content-Length", str(len(body)))
    request.end_headers()
    request.wfile.write(body)
