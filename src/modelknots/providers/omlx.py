"""oMLX, through its admin API. What is known about it: HANDOFF.md, "oMLX"."""

from functools import cached_property
from typing import Any
from urllib.parse import quote

from modelknots.config import ProviderConfig
from modelknots.problems import Problem
from modelknots.providers import chat
from modelknots.providers.base import (
    DEFAULT,
    Active,
    Answer,
    Memory,
    Model,
    Snapshot,
    skip_reason_by_name,
)
from modelknots.providers.http import Api

CHAT_TYPES = ("llm", "vlm")
OTHER_TYPES = {
    "reranker": "reranking model",
    "audio_stt": "speech model",
    "audio_tts": "speech model",
    "audio_sts": "speech model",
    "markitdown": "built-in tool, not a model",
}
OCR_TYPES = {
    "deepseekocr",
    "deepseekocr_2",
    "dots_ocr",
    "glm_ocr",
    "nemotron_parse_v3_5",
    "paddleocr_vl",
    "unlimited-ocr",
}
"""`OCR_MODEL_TYPES` in its source. It lacks some, so the name counts too."""

CACHE_SWITCH = {"X-oMLX-Cache": "off"}
"""Neither reads nor writes its prompt cache."""

FIGURES = {
    "time_to_first_token": "first_token_s",
    "prompt_tokens_per_second": "prompt_tokens_per_s",
    "generation_tokens_per_second": "generation_tokens_per_s",
    "total_time": "total_s",
    "model_load_duration": "load_s",
}
"""Its own times and speeds in `usage`, and what ModelKnots calls them."""


class Omlx:
    def __init__(self, config: ProviderConfig) -> None:
        self._api = Api(config, key_hint="oMLX's admin API needs its main key, not a sub key")

    def look(self) -> Snapshot:
        return Snapshot(
            engine="oMLX",
            version=self._version,
            models=self._api.get("/admin/api/models", _models),
            active=self._api.get("/admin/api/activity", _active),
        )

    @cached_property
    def _version(self) -> str | None:
        version = self._api.get("/openapi.json", lambda schema: schema["info"].get("version"))
        return str(version) if version else None

    def memory(self) -> Memory:
        return self._api.get("/health", _memory)

    def unload(self, model: str) -> None:
        # 202: it is still unloading. 400: the model is not loaded, which is as good.
        self._api.post(_path(model, "unload"), ok=(200, 202, 400))

    def load(self, model: str) -> None:
        # It says this at once, and the time would pass for a very fast load.
        if self._api.post(_path(model, "load")).startswith("Already loaded"):
            raise Problem(f"{model} was loaded by someone else at the same moment")

    def answer(self, model: str, prompt: str, output_tokens: int) -> Answer:
        return chat.ask(
            self._api,
            model,
            prompt,
            output_tokens,
            extra={"ignore_eos": True},
            headers=CACHE_SWITCH,
            cache_switch=", ".join(f"{name}: {value}" for name, value in CACHE_SWITCH.items()),
            figures=_figures,
        )


def _figures(chunk: dict[str, Any]) -> dict[str, float]:
    usage = chunk.get("usage") or {}
    return {name: float(usage[own]) for own, name in FIGURES.items() if usage.get(own) is not None}


def _path(model: str, action: str) -> str:
    return f"/v1/models/{quote(model, safe='')}/{action}"


def _memory(answer: Any) -> Memory:
    pool = answer["engine_pool"]
    return Memory(models=int(pool["loaded_count"]), bytes=int(pool["current_model_memory"]))


def _models(answer: Any) -> tuple[Model, ...]:
    return tuple(_model(entry) for entry in answer["models"])


def _model(entry: dict[str, Any]) -> Model:
    # What is built in always says it is loaded, and is not in memory.
    built_in = entry.get("source_type") == "builtin"
    return Model(
        id=entry["id"],
        presets=(DEFAULT, *(_preset(profile) for profile in entry.get("exposed_profiles") or ())),
        can_chat=entry["model_type"] in CHAT_TYPES,
        skip_reason=_skip_reason(entry),
        loaded=bool(entry["loaded"]) and not built_in,
        loading=bool(entry["is_loading"]),
    )


def _preset(profile: dict[str, Any]) -> str:
    """The name a request uses for it, after the model's and a colon. Only a profile that is called
    like the default preset gets another one here. Its own cannot contain a colon."""
    name = str(profile.get("api_name") or profile["name"])
    return f"profile:{name}" if name == DEFAULT else name


def _skip_reason(entry: dict[str, Any]) -> str | None:
    kind = entry["model_type"]
    if entry.get("is_helper"):
        return "draft model"
    if kind not in CHAT_TYPES:
        return OTHER_TYPES.get(kind, f"{kind} model")
    if entry.get("config_model_type") in OCR_TYPES:
        return "OCR model"
    return skip_reason_by_name(entry["id"])


def _active(answer: Any) -> tuple[Active, ...]:
    found = []
    for entry in answer["active_models"]["models"]:
        running, waiting = int(entry["active_requests"]), int(entry["waiting_requests"])
        # It counts a request only once the prompt is ready. Until then this is exactly 0.
        in_use = entry["idle_seconds"] == 0
        if running or waiting or in_use:
            preparing = not running and not waiting
            found.append(Active(entry["id"], running, waiting, preparing))
    return tuple(found)
