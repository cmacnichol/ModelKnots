"""`llama-server` of llama.cpp. What is known about it: HANDOFF.md, "llama-server"."""

import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import cached_property
from itertools import pairwise
from typing import Any
from urllib.parse import urlencode

from modelknots.config import ProviderConfig
from modelknots.configuration import Configuration, Part, storable
from modelknots.http import WORK_S, Api
from modelknots.problems import Problem
from modelknots.providers import chat
from modelknots.providers.base import (
    DEFAULT,
    GGUF,
    Active,
    Answer,
    Footprint,
    Memory,
    Model,
    Snapshot,
    other_task_by_name,
)

LOADING, LOADED, ASLEEP = "loading", "loaded", "sleeping"
RUNNING = (LOADING, LOADED, ASLEEP)
"""The states in which a model has a process of its own."""

DOWNLOADS = {
    "docker-repo",
    "hf-repo",
    "hf-repo-draft",
    "mmproj-url",
    "model-url",
    "spec-draft-hf",
}
"""The start arguments that name a source on the internet. Without `--offline`, a load may begin
with a download."""
DRAFTS_FROM_ITSELF = {"ngram-cache", "ngram-mod"}
"""The kinds of drafting that remember earlier answers. `--spec-default` is one of them too."""

CACHE_OFF = {"cache_prompt": False}
"""Takes nothing from its prompt cache."""
KEPT_OUT_WITH = "cache_prompt: false"
"""The same in words."""
WHOLE_LENGTH = {"ignore_eos": True}
"""An answer does not end before it has as many tokens as asked for."""

FILES = {
    "chat-template-file",
    "control-vector",
    "lora",
    "mmproj",
    "model",
    "model-draft",
}
"""The start arguments that name files. Only the name of the file is stored, without its folder."""
TEXTS = {
    "cache-type-k",
    "cache-type-k-draft",
    "cache-type-v",
    "cache-type-v-draft",
    "device",
    "device-draft",
    "fit",
    "flash-attn",
    "hf-file",
    "hf-repo",
    "hf-repo-draft",
    "n-gpu-layers",
    "n-gpu-layers-draft",
    "numa",
    "override-tensor",
    "override-tensor-draft",
    "reasoning",
    "reasoning-format",
    "rope-scaling",
    "samplers",
    "spec-type",
    "split-mode",
    "tensor-split",
}
"""The start arguments whose text is stored. Of any other text it is only the fingerprint, because
the text may be a key."""
TEXTS_FOR_TEMPLATE = {"reasoning_effort"}
"""The same for the parts of `--chat-template-kwargs`."""
NOT_STORED = {"alias", "api-key", "hf-token", "host", "port"}
"""How it is reached, and what nobody may see."""
SAYS_NO = {"no-host"}
"""A switch of its own, and not the other side of one without the `no`."""
WITHOUT_EFFECT = {
    # Only about how it is called, listed and kept, like all that begin with `log-`.
    "metrics",
    "offline",
    "props",
    "sleep-idle-seconds",
    "slots",
    "tags",
    "timeout",
    "ui",
    "webui",
    # The request says these itself.
    "cache-prompt",
    "ignore-eos",
    "n-predict",
    "temperature",
}

SAID_BY_REQUEST = {"ignore_eos", "max_tokens", "n_predict", "stream", "temperature"}
"""Those of its defaults for requests that ModelKnots' own requests replace."""
TEXTS_FOR_REQUESTS = {"chat_format", "reasoning_format", "samplers", "speculative.types"}
"""The other ones whose text is stored."""

OF_ROUTER = ("role", "max_instances", "models_autoload")
ROLE_OF_FIXED = {"role": "one fixed model"}

LOAD_POLL_S = 0.02
"""How often to ask whether a model is loaded. The measured time can be too long by this."""
EXIT_POLL_S = 0.05
EXIT_S = 15
"""How long to wait for the process of a model to end. After 10 s, `llama-server` ends it by
force."""


class LlamaServer:
    def __init__(self, config: ProviderConfig) -> None:
        env = config.key_env
        self._name = config.name
        self._api = Api(
            config.name,
            config.address,
            key=config.key(),
            refused=f"refused the key in {env}" if env else "wants a key, and key_env is not set",
            unclear="Check the address and the type",
        )

    def look(self) -> Snapshot:
        # First, because some versions list their models without a key.
        version, is_asleep = self._api.get("/props", _of_server)
        models, hiding = self._api.get(
            "/models", lambda answer: (_models(answer, is_asleep), _hiding(answer))
        )
        seen = Snapshot("llama-server", version, models, active=(), is_fixed=not self._is_router)
        found = [
            Active(model, running=None, waiting=None, preparing=False)
            if model in hiding
            else self._active(model)
            for model in seen.ready()
        ]
        return replace(seen, active=tuple(active for active in found if active))

    @cached_property
    def _is_router(self) -> bool:
        """Else it was started with a model and serves only that one."""
        return self._api.get("/props", lambda props: bool(props.get("role") == "router"))

    def _active(self, model: str) -> Active | None:
        """Only for a model that is not asleep, because this would wake it."""
        running = self._api.get(
            _about("/slots", model), lambda slots: sum(slot["is_processing"] for slot in slots)
        )
        # It does not say how many wait for a slot. They only do while every slot is in use.
        return Active(model, running, waiting=None, preparing=False) if running else None

    def memory(self) -> Memory:
        return Memory(models=self._api.get("/models", _count_running), bytes=None, limit=None)

    def footprint(self, model: str) -> Footprint:
        # It does not tell how much memory a model takes.
        return self._api.get(
            "/models", lambda answer: Footprint(_loaded_bytes(_entry(answer, model)))
        )

    def configuration(self, model: str, preset: str) -> Configuration:
        if self._is_router:
            settings = self._part("/models", lambda answer: _started_with(_entry(answer, model)))
            decided = self._part(
                _about("/props", model),
                lambda props: _joined(_came_of_it(props), _for_requests(props)),
            )
            engine_wide = self._part("/props", _of_router)
        else:
            # What is known takes the place of the settings. A part of those that could not be read
            # makes each sample unverified, but nobody can change the start of a running program.
            settings = self._part("/props", _came_of_it)
            decided = Part(
                problem="llama-server tells what a model is started with only in router mode"
            )
            engine_wide = self._part(
                "/props", lambda props: _joined(_for_requests(props), Part({}, ROLE_OF_FIXED))
            )
        return Configuration(
            model=settings,
            decided=decided,
            engine_wide=engine_wide,
            request=Part({"temperature": chat.TEMPERATURE} | CACHE_OFF | WHOLE_LENGTH),
            host=Part(problem="llama-server does not report it"),
        )

    def _part(self, path: str, read: Callable[[Any], Part]) -> Part:
        try:
            return self._api.get(path, read)
        except Problem as problem:
            return Part(problem=str(problem))

    def unload(self, model: str) -> None:
        self._api.post("/models/unload", {"model": model})
        # It says so before the process has ended. Until then, a question about its slots hangs.
        for status in self._statuses(model, EXIT_POLL_S, EXIT_S):
            if status["value"] not in RUNNING:
                break

    def load(self, model: str, preset: str) -> bool:
        if not self._is_router:
            # It answers this at once, or else when the model is awake.
            self._api.get("/slots", list, within_s=WORK_S)
            return True
        self._api.post("/models/load", {"model": model})
        # It says so before the model is loaded.
        for status in self._statuses(model, LOAD_POLL_S, WORK_S):
            if status["value"] in (LOADED, ASLEEP):
                return True
            if status["value"] != LOADING:
                raise self._not_loaded(model, status)
        self.unload(model)
        raise Problem(f"{model} was still loading after {WORK_S / 60:.0f} minutes and was stopped")

    def _statuses(self, model: str, every_s: float, for_s: float) -> Iterator[dict[str, Any]]:
        """What it says about the model, again and again for this long."""
        until = time.monotonic() + for_s
        while time.monotonic() < until:
            yield self._api.get("/models", lambda answer: dict(_entry(answer, model)["status"]))
            time.sleep(every_s)

    def _not_loaded(self, model: str, status: dict[str, Any]) -> Problem:
        if not status.get("failed"):
            return Problem(f"{model} was unloaded while it was loading")
        return Problem(
            f"{self._name} could not load {model}: its process ended with exit code "
            f"{status.get('exit_code')}. The log of llama-server says why"
        )

    def answer(self, model: str, preset: str, prompt: str, output_tokens: int) -> Answer:
        answer = chat.ask(
            self._api,
            model,
            prompt,
            output_tokens,
            extra=CACHE_OFF | WHOLE_LENGTH,
            headers={},
            cache_switch=KEPT_OUT_WITH,
            figures=figures,
            # It would load a model that is not loaded, and the time of that would be in the answer.
            path=f"{chat.PATH}?autoload=false",
        )
        if not answer.engine_figures.get("drafted_tokens"):
            return answer
        return replace(answer, may_repeat=self._drafts_from_itself(model))

    def _drafts_from_itself(self, model: str) -> bool:
        """Also when nobody can tell. A fixed model says that it drafts, but not with what."""
        if not self._is_router:
            return True
        try:
            arguments = self._api.get("/models", lambda answer: _arguments(_entry(answer, model)))
        except Problem:
            return True
        kinds = set(str(arguments.get("spec-type")).split(","))
        return bool(kinds & DRAFTS_FROM_ITSELF) or "spec-default" in arguments


def figures(chunk: dict[str, Any]) -> dict[str, float]:
    timings = chunk.get("timings")
    if not timings:
        return {}
    reading_s, generating_s = timings["prompt_ms"] / 1e3, timings["predicted_ms"] / 1e3
    return {
        "first_token_s": reading_s,
        "prompt_tokens_per_s": timings["prompt_per_second"],
        "generation_tokens_per_s": timings["predicted_per_second"],
        "total_s": reading_s + generating_s,
        "drafted_tokens": timings.get("draft_n", 0),
    }


def _about(path: str, model: str) -> str:
    """Asks for something about this model. Without the last part, that would load it."""
    return f"{path}?{urlencode({'model': model, 'autoload': 'false'})}"


def _of_server(props: Any) -> tuple[str | None, bool]:
    """Its version, and whether its fixed model is asleep. A router lists that for each model."""
    return props["build_info"], bool(props.get("is_sleeping"))


def _name(entry: dict[str, Any]) -> str:
    """A fixed model without an alias is called by the path of its file. The folder is nobody's
    business."""
    name = str(entry["id"])
    is_path = re.match(r"[/\\~.]|[A-Za-z]:[/\\]", name) or name.lower().endswith(".gguf")
    return _file_name(name) if "status" not in entry and is_path else name


def _file_name(path: str) -> str:
    return re.split(r"[/\\]", path)[-1]


def _entry(answer: Any, model: str) -> dict[str, Any]:
    entries: dict[str, dict[str, Any]] = {_name(entry): entry for entry in answer["data"]}
    return entries[model]


def _state(entry: dict[str, Any], is_asleep: bool = False) -> str:
    if "status" in entry:
        return str(entry["status"]["value"])
    return ASLEEP if is_asleep else LOADED


def _count_running(answer: Any) -> int:
    return sum(_state(entry) in RUNNING for entry in answer["data"])


def _loaded_bytes(entry: dict[str, Any]) -> int | None:
    # Without a warm-up, the answers read what the load has left out.
    if _arguments(entry).get("warmup") is False:
        return None
    # It counts no draft model and no part that sees images. So no load looks faster than it was.
    size = (entry.get("meta") or {}).get("size")
    return None if size is None else int(size)


def _arguments(entry: dict[str, Any]) -> dict[str, str | bool]:
    """What the model is started with, by name: a text, or whether a switch is on."""
    words: list[str] = (entry.get("status") or {}).get("args") or []
    found: dict[str, str | bool] = {}
    for word, following in pairwise([*words, "--"]):
        if not word.startswith("--"):
            continue  # the program, or the value of the one before
        name = word.removeprefix("--")
        if following.startswith("--"):
            is_off = name.startswith("no-") and name not in SAYS_NO
            found[name.removeprefix("no-") if is_off else name] = not is_off
        else:
            found[name] = following
    return found


def _started_with(entry: dict[str, Any]) -> Part:
    active: dict[str, Any] = {}
    inactive: dict[str, Any] = {}
    for name, value in _arguments(entry).items():
        if name in NOT_STORED:
            continue
        kept = active if matters(name) else inactive
        kept[name] = stored(name, value if name in FILES else _read(value))
    return Part(active, inactive)


def matters(name: str) -> bool:
    """Whether this start argument may affect the speed."""
    return name not in WITHOUT_EFFECT and not name.startswith("log-")


def stored(name: str, value: Any) -> Any:
    """What to keep of the value of a start argument."""
    if name in FILES and isinstance(value, str):
        return ",".join(map(_file_name, value.split(",")))
    if name == "chat-template-kwargs":
        return _for_template(str(value))
    return storable(value, in_clear=name in TEXTS)


def _for_template(text: str) -> Any:
    try:
        return {
            name: storable(value, in_clear=name in TEXTS_FOR_TEMPLATE)
            for name, value in json.loads(text).items()
        }
    except (ValueError, AttributeError):
        return storable(text, in_clear=False)


def _read(value: str | bool) -> Any:
    """A number when it is one."""
    if isinstance(value, bool) or not re.fullmatch(r"-?\d+(\.\d+)?", value, re.ASCII):
        return value
    return float(value) if "." in value else int(value)


def _came_of_it(props: Any) -> Part:
    """What the arguments and the file of the model led to."""
    found = {"n_ctx": props["default_generation_settings"]["n_ctx"]}
    for name in ("total_slots", "model_ftype", "chat_template"):
        if name in props:
            found[name] = storable(props[name], in_clear=name == "model_ftype")
    return Part(found)


def _for_requests(props: Any) -> Part:
    """What a request gets when it does not say it itself."""
    active: dict[str, Any] = {}
    inactive: dict[str, Any] = {}
    for name, value in props["default_generation_settings"]["params"].items():
        if value in ("", []):
            continue  # nothing is set
        kept = inactive if name in SAID_BY_REQUEST else active
        # It says 0.949999988079071 for 0.95.
        exact = float(f"{value:.6g}") if isinstance(value, float) else value
        kept[name] = storable(exact, in_clear=name in TEXTS_FOR_REQUESTS)
    return Part(active, inactive)


def _of_router(props: Any) -> Part:
    return Part({}, {name: props[name] for name in OF_ROUTER if name in props})


def _joined(first: Part, second: Part) -> Part:
    return Part({**first.active, **second.active}, {**first.inactive, **second.inactive})


def _models(answer: Any, is_asleep: bool) -> tuple[Model, ...]:
    return tuple(_model(entry, _state(entry, is_asleep)) for entry in answer["data"])


def _hiding(answer: Any) -> set[str]:
    """The models whose slots nobody can look at."""
    return {
        _name(entry) for entry in answer["data"] if _arguments(entry).get("slots") is False
    }


def _model(entry: dict[str, Any], state: str) -> Model:
    name, cannot_chat = _name(entry), _cannot_chat(entry, state)
    return Model(
        id=name,
        presets=(DEFAULT,),
        can_chat=not cannot_chat,
        # It lists such a model like any other when its entry has no switch for it.
        skip_reason=cannot_chat or other_task_by_name(name),
        loaded=state in (LOADED, ASLEEP),
        loading=state == LOADING,
        asleep=state == ASLEEP,
        # It reads no other.
        format=GGUF,
    )


def _cannot_chat(entry: dict[str, Any], state: str) -> str | None:
    """Why a test of it could only fail, as far as `llama-server` says so itself."""
    if state in ("downloading", "downloaded", "incomplete"):
        return "its download is not complete"
    arguments = _arguments(entry)
    if arguments.get("embeddings"):
        return "embedding model"
    if arguments.get("reranking"):
        return "reranking model"
    writes = (entry.get("architecture") or {}).get("output_modalities") or ["text"]
    if "text" not in writes:
        return f"writes {' and '.join(writes)} and no text"
    if "status" in entry:
        has_file, may_download = "model" in arguments, arguments.keys() & DOWNLOADS
        # The entry for what the user set for no model in particular.
        if entry["id"] == "default" and not has_file and not may_download:
            return "no model file is set for it"
        # Some options stand for a certain model without naming its source.
        if (may_download or not has_file) and arguments.get("offline") is not True:
            return "llama-server may download it first, unless it is started with --offline"
    if arguments.get("slots") is False:
        return "it is started with --no-slots, so nobody can tell whether it is in use"
    return None
