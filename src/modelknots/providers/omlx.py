"""oMLX, through its admin API. What is known about it: HANDOFF.md, "oMLX"."""

from typing import Any

from modelknots.config import ProviderConfig
from modelknots.providers.base import DEFAULT, Active, Model, Snapshot, skip_reason_by_name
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


class Omlx:
    def __init__(self, config: ProviderConfig) -> None:
        self._api = Api(config, key_hint="oMLX's admin API needs its main key, not a sub key")

    def look(self) -> Snapshot:
        return Snapshot(
            models=self._api.get("/admin/api/models", _models),
            active=self._api.get("/admin/api/activity", _active),
            engine="oMLX",
            version=self._api.get("/openapi.json", lambda schema: schema["info"].get("version")),
        )


def _models(answer: Any) -> tuple[Model, ...]:
    return tuple(_model(entry) for entry in answer["models"])


def _model(entry: dict[str, Any]) -> Model:
    # What is built in always says it is loaded, and is not in memory.
    built_in = entry.get("source_type") == "builtin"
    return Model(
        id=entry["id"],
        presets=(DEFAULT, *(_preset(profile) for profile in entry.get("exposed_profiles") or ())),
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
    counted = (
        Active(entry["id"], int(entry["active_requests"]), int(entry["waiting_requests"]))
        for entry in answer["active_models"]["models"]
    )
    return tuple(active for active in counted if active.running or active.waiting)
