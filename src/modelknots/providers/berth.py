"""Berth, a front door to several engines. What is known about its API: HANDOFF.md, "Berth as a
provider". It is never the engine: that is what Berth has the tested model in."""

import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any

from modelknots.berth import reserved_for
from modelknots.config import ProviderConfig
from modelknots.configuration import Configuration, Part, storable
from modelknots.http import WORK_S, Api
from modelknots.problems import Problem
from modelknots.providers import chat, llama_server, omlx
from modelknots.providers.base import (
    DEFAULT,
    Active,
    Answer,
    Footprint,
    Memory,
    Model,
    Snapshot,
    other_task_by_name,
)
from modelknots.providers.reserving import Reservation

API_VERSION = 1
HOST, STATE, ENTRIES, LOADS = (
    f"/api/v1/{name}" for name in ("host", "state", "entries", "loads")
)

LOADED, UNLOADING = "loaded", "unloading"
NOT_BEGUN = ("preparing", "waiting")
"""The phases of a load that takes no memory yet. It can still be taken back."""
LOADING = "loading"

LOAD_POLL_S = 0.05
"""How often to ask whether a model is loaded. The measured time can be too long by this and by the
time of one answer."""
WAIT_S = 10
"""How long Berth may wait before it begins a load. ModelKnots asks for one when nothing is loaded,
so it waits for something that a load does not hold, such as a copy or free memory."""
NOTED_S = 0.5
"""A shorter wait than this is not worth a note."""

TASKS = {
    "embeddings": "embedding model",
    "images": "image model",
    "rerank": "reranking model",
}


@dataclass(frozen=True)
class _Kind:
    """What an engine understands in a request, which Berth passes on."""

    body: Mapping[str, Any]
    headers: Mapping[str, str]
    cache_switch: str | None
    figures: Callable[[dict[str, Any]], dict[str, float]]


OMLX = _Kind(omlx.WHOLE_LENGTH, omlx.CACHE_SWITCH, omlx.KEPT_OUT_WITH, omlx.figures)
LLAMA_SERVER = _Kind(
    llama_server.CACHE_OFF | llama_server.WHOLE_LENGTH,
    {},
    llama_server.KEPT_OUT_WITH,
    llama_server.figures,
)
OTHER = _Kind(llama_server.WHOLE_LENGTH, {}, None, lambda _: {})
"""`mlx-serve`, or one that is new. No switch for its prompt cache is known."""


@dataclass(frozen=True)
class _Name:
    """What a request can name: a workload, or an alias itself."""

    name: str
    alias: str
    preset: str
    reason: str | None
    """Why it cannot be tested."""

    @property
    def shown(self) -> str:
        return f"{self.alias}:{self.preset}"


@dataclass(frozen=True)
class _Load:
    id: str
    alias: str
    engine: str
    draft: str | None
    revision: str | None
    phase: str
    is_leaving: bool
    """Berth unloads it, or will as soon as its requests are over."""
    running: int
    waiting: int
    is_copying: bool
    waits_for: str | None
    waited_s: float
    """How long it was not begun."""
    measured_bytes: int | None
    is_from_load: bool
    """Whether that is from when it was loaded, and so without what a prompt takes."""
    context_cut_to: int | None

    @property
    def is_in_memory(self) -> bool:
        """Loaded, as far as anyone can tell."""
        return self.phase not in (*NOT_BEGUN, LOADING)


@dataclass(frozen=True)
class _Engine:
    """One whose process is not Berth's own. That is always an oMLX."""

    name: str
    answers: bool
    others: tuple[str, ...]
    """The models in its memory that Berth did not load."""


@dataclass(frozen=True)
class _State:
    loads: tuple[_Load, ...]
    engines: tuple[_Engine, ...]
    rejected: Mapping[str, list[str]]
    failed: Mapping[str, str]
    budget: int
    can_reserve: bool
    """Whether this Berth can keep the host for one client."""
    reserved_for: str | None

    def find(self, id: str) -> _Load | None:
        return next((load for load in self.loads if load.id == id), None)


class BerthProvider:
    def __init__(self, config: ProviderConfig) -> None:
        self._connect_admin, connect_inference = (
            partial(
                Api,
                config.name,
                config.address,
                key=key,
                refused=f"refused the key in {env}. It has to be {kind} key of Berth",
                unclear=f"It knows version {API_VERSION} of Berth's API",
            )
            for key, env, kind in (
                (config.admin_key(), config.admin_key_env, "an admin"),
                (config.key(), config.key_env, "an inference"),
            )
        )
        self._admin, self._inference = self._connect_admin(), connect_inference()
        self._names: dict[tuple[str, str], _Name] = {}
        """By the alias and the preset, as they were at the last look."""
        self._seen: set[str] = set()
        """The loads that were in memory at any time so far."""
        self._tested: _Load | None = None
        """The latest load that ModelKnots asked for, as it was when it was loaded."""
        self._reservation: Reservation | None = None

    def look(self) -> Snapshot:
        version, _ = self._host
        _ = self._accepts_inference_key
        entries = self._admin.get(ENTRIES, dict)
        state = self._state()
        by_label = self._by_label(state.loads)
        with self._admin.understanding(ENTRIES):
            names = _names(entries, state.rejected)
            models = tuple(_models(names, entries, by_label))
        self._names = {(name.alias, name.preset): name for name in names}
        return Snapshot(
            engine="engines behind Berth",
            version=version,
            models=models,
            active=(*_requests(by_label), *_not_loaded_by_berth(state.engines)),
            # A request loads its model when that is gone. Then the load has another number.
            loads=len(self._seen),
            unseen=tuple(engine.name for engine in state.engines if not engine.answers),
            reserved_for=state.reserved_for,
        )

    @cached_property
    def _host(self) -> tuple[str | None, dict[str, list[str]]]:
        """Berth's version, and the formats of each engine."""
        return self._admin.get(HOST, _read_host)

    @cached_property
    def _accepts_inference_key(self) -> bool:
        """Or a wrong one would show only after everything was unloaded."""
        return self._inference.get("/v1/models", lambda answer: bool(answer["object"]))

    def _state(self) -> _State:
        state = self._admin.get(STATE, _read_state)
        self._seen |= {load.id for load in state.loads if load.is_in_memory}
        return state

    def _by_label(self, loads: Iterable[_Load]) -> dict[str, _Load]:
        """The loads by what to call them, which is the alias. One model can be loaded twice, with
        different settings."""
        mine = self._tested and self._tested.id
        found: dict[str, _Load] = {}
        for load in sorted(loads, key=lambda load: load.id != mine):
            label = load.alias
            if label in found:
                label = f"{load.alias} (another load, {load.id[:8]})"
            found[label] = load
        return found

    def memory(self) -> Memory:
        state = self._state()
        loads = sum(load.phase not in NOT_BEGUN for load in state.loads)
        others = sum(len(engine.others) for engine in state.engines)
        # What it measures holds the engines themselves too, so it is not 0 without a model.
        return Memory(models=loads + others, bytes=None, limit=state.budget or None)

    def footprint(self, model: str) -> Footprint:
        # Berth does not tell how much of the files a load has read.
        if not self._tested:
            return Footprint()
        found = self._state().find(self._tested.id)
        if not found:
            return Footprint()
        # What is measured by now holds what the prompt took, unless it is from the load.
        now = found.measured_bytes if found.is_from_load else None
        return Footprint(memory_bytes=self._tested.measured_bytes or now)

    def configuration(self, model: str, preset: str) -> Configuration:
        try:
            settings = self._admin.get(ENTRIES, partial(_settings, self._name(model, preset)))
        except Problem as problem:
            settings = Part(problem=str(problem))
        engine = settings.get("engine")
        kind = self._kinds.get(engine, OTHER)
        # Someone can change that at any time. The others were started by Berth, and nobody can
        # change the start of a running program.
        is_hidden = Part(problem=f"Berth does not tell what {engine} itself is set to")
        return Configuration(
            model=settings,
            decided=Part(
                notes=self._notes(),
                problem="Berth does not tell the version of the engine, or what it was started "
                "with besides",
            ),
            engine_wide=is_hidden if kind is OMLX else Part(),
            request=Part({"temperature": chat.TEMPERATURE, **kind.body, **kind.headers}),
            host=Part(problem="Berth does not report it"),
        )

    def _notes(self) -> tuple[str, ...]:
        """What to know about the load that is tested, once it is there, and about who else could
        use the host."""
        notes: list[str] = []
        with suppress(Problem):
            load = self._tested and self._state().find(self._tested.id)
            if load:
                notes += _notes(load)
        if self._reservation and (note := self._reservation.note()):
            notes.append(note)
        return tuple(notes)

    @cached_property
    def _kinds(self) -> dict[str, _Kind]:
        """By the name that the owner of the host gave the engine. Berth does not tell its type."""
        _, formats = self._host
        others = {engine.name for engine in self._state().engines}
        return {
            name: OMLX if name in others else LLAMA_SERVER if "gguf" in taken else OTHER
            for name, taken in formats.items()
        }

    def _name(self, model: str, preset: str) -> _Name:
        if found := self._names.get((model, preset)):
            return found
        raise Problem(f"{model} has no preset {preset} any more")

    def unload(self, model: str) -> None:
        load = self._by_label(self._state().loads).get(model)
        if load and load.is_in_memory:
            # 404: it is gone. 409: Berth unloads it already.
            self._admin.post(f"{LOADS}/{load.id}/unload", ok=(202, 404, 409))

    def load(self, model: str, preset: str) -> bool:
        self._tested = None
        _ = self._kinds  # not between the load and the first answer
        name = self._name(model, preset)
        if name.reason:
            raise Problem(f"{name.shown} cannot be loaded any more: {name.reason}")
        status, load = self._admin.ask_which(
            LOADS, {"model": name.name}, _read_load, ok=(202, 200)
        )
        if status == 200:
            raise Problem(f"{model} was loaded by someone else at the same moment")
        try:
            if load.alias != model:
                raise Problem(f"{name.name} leads to {load.alias} by now, and not to {model}")
            self._tested = self._wait_until_loaded(name, load.id)
        except BaseException:
            # It would wait without a limit. Once it is begun, this is refused.
            with suppress(Problem):
                self._admin.post(f"{LOADS}/{load.id}/cancel", ok=(200, 202, 404, 409))
            raise
        return True

    def _wait_until_loaded(self, name: _Name, id: str) -> _Load:
        until = time.monotonic() + WORK_S
        while True:
            state = self._state()
            load = state.find(id)
            if not load or load.phase == UNLOADING:
                if reason := state.failed.get(name.name):
                    raise Problem(f"Berth could not load {name.alias}: {reason}")
                raise Problem(f"{name.alias} was unloaded while it was loading")
            if load.phase == LOADED:
                return load
            if load.is_copying:
                raise Problem(
                    f"Berth has the files of {name.alias} copied to the SSD first, which is no "
                    "part of a load. Test it once they are there"
                )
            if load.phase in NOT_BEGUN and load.waited_s >= WAIT_S:
                raise Problem(
                    f"Berth had not begun to load {name.alias} after {WAIT_S} s"
                    f"{f': {load.waits_for}' if load.waits_for else ''}"
                )
            if time.monotonic() >= until:
                raise Problem(f"{name.alias} was still loading after {WORK_S / 60:.0f} minutes")
            time.sleep(LOAD_POLL_S)

    def answer(self, model: str, preset: str, prompt: str, output_tokens: int) -> Answer:
        tested = self._tested
        if not tested:
            raise Problem(f"{model} is not loaded")
        kind = self._kinds.get(tested.engine, OTHER)
        answer = chat.ask(
            self._inference,
            self._name(model, preset).name,
            prompt,
            output_tokens,
            extra=dict(kind.body),
            headers={**kind.headers, **(self._reservation.headers if self._reservation else {})},
            cache_switch=kind.cache_switch,
            figures=kind.figures,
            check=partial(_check_alias, model),
        )
        # Berth lets a `llama-server` draft only with a draft model. `mlx-serve` drafts by itself
        # and does not say so.
        is_unclear = kind is OTHER or (
            bool(answer.engine_figures.get("drafted_tokens")) and not tested.draft
        )
        return replace(answer, may_repeat=is_unclear)

    def reservation(self) -> Reservation | None:
        """The one that this provider's answers come under once it has begun. None for a Berth that
        cannot reserve its host."""
        if self._state().can_reserve and not self._reservation:
            self._reservation = Reservation(self._connect_admin)
        return self._reservation

    def revisions(self) -> dict[str, str | None]:
        """What Berth's catalog calls the exact files of each model: those that are loaded, or else
        those that a load would take. None for files that are not the catalog's."""
        found = self._admin.get(ENTRIES, _revisions)
        loaded = self._by_label(self._state().loads)
        return found | {
            label: load.revision
            for label, load in loaded.items()
            if label in found and load.is_in_memory
        }


def _check_alias(model: str, headers: Mapping[str, str]) -> None:
    answered = headers.get("Berth-Alias")
    if answered != model:
        raise Problem(
            f"{answered[:200]} answered, and not {model}"
            if answered
            else f"nobody can tell whether {model} answered, because the answer has no Berth-Alias"
        )


# Reading what Berth says


def _read_host(host: Any) -> tuple[str | None, dict[str, list[str]]]:
    _check_version(host)
    formats = {engine["name"]: list(engine["formats"]) for engine in host["engines"]}
    return host["berth_version"], formats


def _check_version(answer: Any) -> None:
    if answer["api_version"] != API_VERSION:
        raise ValueError


def _read_state(state: Any) -> _State:
    _check_version(state)
    return _State(
        loads=tuple(map(_read_load, state["loads"])),
        engines=tuple(
            _Engine(
                engine["name"],
                bool(engine["answers"]),
                tuple(other["model"] for other in engine["others"]),
            )
            for engine in state["engines"]
        ),
        rejected=state["rejected"],
        failed=state["failed"],
        # The room outside the pools of single engines is one of these.
        budget=sum(int(room["capacity_bytes"]) for room in state["memory"]),
        can_reserve="reservation" in state,
        reserved_for=reserved_for(state),
    )


def _read_load(load: Any) -> _Load:
    measured, times = load["measured"] or {}, load["times"]
    return _Load(
        id=load["id"],
        alias=load["alias"],
        engine=load["engine"],
        draft=load["draft"],
        revision=load["revisions"].get("model"),
        phase=load["phase"],
        is_leaving=bool(load["draining"]),
        running=int(load["in_flight"]),
        waiting=int(load["queued"]),
        # With files that are ready, it is in this phase for a moment too, but without a size.
        is_copying=(load["preparing"] or {}).get("total_bytes") is not None,
        waits_for=load["waits_for"] or (load["preparing"] or {}).get("problem"),
        waited_s=(times["preparing_s"] or 0) + (times["waiting_s"] or 0),
        measured_bytes=measured.get("bytes"),
        is_from_load=measured.get("when") == "load",
        context_cut_to=load["context_cut_to"],
    )


def _names(entries: Any, rejected: Mapping[str, list[str]]) -> list[_Name]:
    models, workloads = entries["models"], entries["workloads"]
    found = []
    for alias, model in models.items():
        # A workload hides an alias of the same name.
        entry = workloads.get(alias, model)
        reason = _why_not(alias, entry, model, rejected)
        if (leads_to := entry.get("alias", alias)) != alias:
            reason = f"its name is also that of a workload, which leads to {leads_to}"
        found.append(_Name(alias, alias, DEFAULT, reason))
    for name, entry in workloads.items():
        alias = entry["alias"]
        if name == alias and alias in models:
            continue
        preset = f"workload:{name}" if name == DEFAULT else name
        reason = _why_not(name, entry, models.get(alias), rejected)
        found.append(_Name(name, alias, preset, reason))
    return found


def _why_not(
    name: str, entry: Any, model: Any | None, rejected: Mapping[str, list[str]]
) -> str | None:
    """Why this name cannot be tested. `model` is the entry of the alias that it leads to."""
    served = entry["served"]
    # With both, it answers only while it is loaded.
    if reasons := entry["reasons"] or rejected.get(name):
        return "; ".join(reasons)
    if served is None:
        return "Berth cannot serve it"
    if served["task"] != "chat":
        return TASKS.get(served["task"]) or f"used for {served['task']}"
    draft = (model or {}).get("drafts", {}).get(served["draft"])
    for files, whose in ((model, "its files"), (draft, "the files of its draft model")):
        # Files that are not from the catalog are where they are.
        if isinstance(files, dict) and files.get("on_serving_tier") is False:
            return f"{whose} are not on the SSD, so Berth would have them copied first"
    return None


def _models(names: list[_Name], entries: Any, by_label: Mapping[str, _Load]) -> Iterator[Model]:
    aliases = list(entries["models"])
    for label in dict.fromkeys([*aliases, *by_label]):
        mine = [name for name in names if name.alias == label]
        can_be_tested = [name for name in mine if not name.reason]
        load = by_label.get(label)
        yield Model(
            id=label,
            presets=tuple(name.preset for name in can_be_tested),
            can_chat=bool(can_be_tested),
            skip_reason=(
                _skip_reason(label, mine, entries["workloads"])
                if label in aliases
                else "loaded, but not in Berth's list of models"
                if load and load.alias == label
                else "a second load of the same model"
            ),
            loaded=load is not None and load.is_in_memory,
            loading=load is not None and not load.is_in_memory,
            asleep=load is not None and (load.is_leaving or load.phase != LOADED),
            format=entries["models"].get(label, {}).get("format"),
        )
    for name in names:
        # Only so that the user sees why. Naming it says the same.
        if name.reason and name.preset != DEFAULT and name.shown not in aliases:
            yield Model(name.shown, (), can_chat=False, skip_reason=name.reason, loaded=False,
                        loading=False)


def _skip_reason(alias: str, names: list[_Name], workloads: Any) -> str | None:
    """Why a run leaves the model out unless it is named."""
    default = next(name for name in names if name.preset == DEFAULT)
    if default.reason:
        others = ", ".join(name.shown for name in names if not name.reason)
        return f"{default.reason}. It can be tested as {others}" if others else default.reason
    if reason := other_task_by_name(alias):
        return reason
    # Berth takes every model for a chat model until somebody says otherwise.
    served = [entry["served"] for entry in workloads.values() if entry["alias"] == alias]
    tasks = {each["task"] for each in served if each}
    if len(tasks) == 1 and (task := tasks.pop()) in TASKS:
        return f"{TASKS[task]}, by its workloads"
    return None


def _requests(by_label: Mapping[str, _Load]) -> Iterator[Active]:
    for label, load in by_label.items():
        if load.running or load.waiting:
            yield Active(label, load.running, load.waiting, preparing=False)


def _not_loaded_by_berth(engines: Iterable[_Engine]) -> Iterator[Active]:
    """Berth unloads them itself, once nobody uses them. It does not say whether anybody does."""
    for engine in engines:
        for model in engine.others:
            name = f"{model} (in {engine.name}, not loaded by Berth)"
            yield Active(name, running=None, waiting=None, preparing=False)


def _settings(name: _Name, entries: Any) -> Part:
    """What Berth gives the engine for this name, with every default filled in."""
    entry = entries["workloads"].get(name.name) or entries["models"].get(name.name) or {}
    if entry.get("alias", name.alias) != name.alias:
        raise Problem(f"{name.name} leads to {entry['alias']} by now, and not to {name.alias}")
    if not (served := entry.get("served")):
        raise Problem(f"Berth cannot serve {name.name} any more")
    names = ("engine", "context_length", "parallel", "drafting", "draft", "gpu_layers")
    active = {name: served[name] for name in names if served[name] is not None}
    inactive = {
        name: served[name]
        for name in ("task", "engine_from", "idle_unload_s", "resident")
        if served[name] is not None
    }
    for option, value in served["options"].items():
        kept = active if llama_server.matters(option) else inactive
        kept[f"options.{option}"] = _option(option, value)
    return Part(active, inactive)


def _option(name: str, value: Any) -> Any:
    # A profile writes oMLX's settings with another character.
    own = name.replace("-", "_")
    if own in omlx.TEXTS and name != "chat-template-kwargs":
        return storable(value, in_clear=True)
    return llama_server.stored(name, value)


def _notes(load: _Load) -> Iterator[str]:
    if load.waited_s >= NOTED_S:
        yield (
            f"the load holds {load.waited_s:.1f} s in which Berth had not begun it yet: it waited "
            "for room or made the files ready"
        )
    if load.context_cut_to is not None:
        yield f"the engine has cut the context length to {load.context_cut_to:,}"


def _revisions(entries: Any) -> dict[str, str | None]:
    return {alias: model.get("revision") for alias, model in entries["models"].items()}
