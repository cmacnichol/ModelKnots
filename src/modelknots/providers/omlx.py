"""oMLX, through its admin API. What is known about it: HANDOFF.md, "oMLX"."""

from collections.abc import Callable
from dataclasses import replace
from functools import cached_property
from typing import Any
from urllib.parse import quote

from modelknots.config import ProviderConfig
from modelknots.configuration import Configuration, Part, number, storable
from modelknots.http import Api
from modelknots.problems import Problem
from modelknots.providers import chat
from modelknots.providers.base import (
    DEFAULT,
    MLX,
    Active,
    Answer,
    Footprint,
    Memory,
    Model,
    Snapshot,
    skip_reason_by_name,
)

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
KEPT_OUT_WITH = ", ".join(f"{name}: {value}" for name, value in CACHE_SWITCH.items())
"""The same in words."""
WHOLE_LENGTH = {"ignore_eos": True}
"""An answer does not end before it has as many tokens as asked for."""

LISTING = {
    "active_profile_name",
    "additional_aliases",
    "description",
    "display_name",
    "is_default",
    "is_favorite",
    "is_hidden",
    "is_pinned",
    "model_alias",
    "ttl_seconds",
}
"""Saved with a model's settings too, but only about how the model is called, listed and kept."""
TEXTS = {
    "chat_template_kwargs",
    "dflash_draft_model",
    "dflash_verify_mode",
    "external_engine",
    "forced_ct_kwargs",
    "lora_adapter",
    "model_type_override",
    "reasoning_effort",
    "reasoning_parser",
    "specprefill_draft_model",
    "turboquant_kv_scheme",
    "vlm_mtp_draft_model",
}
"""The settings of a model whose text is stored. oMLX adds settings all the time. An unknown one
is stored too when it is a number or a switch. Of a text it is only the fingerprint, because the
text may be a key."""
OFF_IS_A_CHOICE = {
    "cache_reasoning_output",
    "deepseek_v41_ced_prefill_enabled",
    "dflash_draft_quant_enabled",
    "enable_thinking",
    "preserve_thinking",
    "qwen35_ane_prefill_cpu_shared_resource",
    "qwen35_ane_prefill_dual_ane",
    "qwen35_ane_prefill_gdn",
    "turboquant_skip_last",
}
"""Switches that are on by default, or for which oMLX decides. Another one that is off, also one of
a later version, is taken to be at its default."""
ON_WHEN_UNSET = {"deepseek_v41_ced_prefill_enabled", "dflash_draft_quant_enabled"}
BELONGS_TO = {"turboquant_skip_last": "turboquant_kv"}
"""The rest of a feature `x_enabled` has names that begin with `x`. This one has not."""

FORCED_OFFLOAD = ("qwen4_ple_ssd_offload_forced", "deepseek_v41_engram_ssd_offload_forced")
"""Says that a model only fits with a part of it on the SSD. It goes by the memory that is free at
the moment, and the load by a steadier limit. So it is only a hint and not in the fingerprint."""
DECIDED = (
    "engine_type",
    "model_type",
    "config_model_type",
    "model_context_length",
    "thinking_default",
    "distributed",
)
ENGINE_WIDE = {
    "memory": ("prefill_memory_guard", "memory_guard_tier", "memory_guard_custom_ceiling_gb"),
    "scheduler": (
        "max_concurrent_requests",
        "chunked_prefill",
        "prefill_priority",
        "concurrent_priority",
    ),
    "cache": (
        "enabled",
        "ssd_cache_max_size",
        "hot_cache_only",
        "hot_cache_write_through",
        "hot_cache_max_size",
        "initial_cache_blocks",
        "ane_compile_cache",
        "gdn_snapshot_storage",
        "gdn_ssd_pending_max_size",
        "gdn_sidecar_precision",
    ),
    "sampling": (
        "max_context_window",
        "max_context_window_policy",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
    ),
    "server": ("burst_decode_mode", "gpu_keep_warm_interval", "gpu_keep_warm_idle_window"),
}
"""The parts of its global settings to store. The answer also holds keys, and values that change by
themselves, such as `ssd_cache_auto_size_bytes` with the free space on the disk."""
OF_SPLASH = {
    "integrations": (
        "splash_kv_format",
        "splash_activations",
        "splash_max_memory_gb",
        "splash_ssd_cache_gb",
        "splash_sparse_kv_memory_gb",
        "splash_ane_prefill",
        "splash_max_concurrent_requests",
        "splash_strict_thinking",
        "splash_exact_cached_states",
    ),
}
"""The same for a model that Splash serves instead of oMLX's own engines."""

BUFFERS = 1.05
"""The size it reports for a model is that of the files times this, except for a GGUF file."""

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
        env = config.key_env
        refused = f"refused the key in {env}" if env else "wants a key, and key_env is not set"
        self._api = Api(
            config.name,
            config.address,
            key=config.key(),
            refused=f"{refused}. oMLX's admin API needs its main key, not a sub key",
            unclear="Check the address and the type",
        )

    def look(self) -> Snapshot:
        return Snapshot(
            engine="oMLX",
            version=self._version,
            models=self._api.get("/admin/api/models", _models),
            loads=self._api.get("/v1/models/status", _loads),
            active=self._api.get("/admin/api/activity", _active),
        )

    @cached_property
    def _version(self) -> str | None:
        version = self._api.get("/openapi.json", lambda schema: schema["info"].get("version"))
        return str(version) if version else None

    def memory(self) -> Memory:
        return self._api.get("/health", _memory)

    def footprint(self, model: str) -> Footprint:
        return self._api.get(
            "/v1/models/status", lambda answer: _footprint(_entry(answer, model))
        )

    def configuration(self, model: str, preset: str) -> Configuration:
        models, everything = "/admin/api/models", "/admin/api/global-settings"
        saved = self._part(models, lambda answer: _saved(_entry(answer, model), preset))
        decided = self._part(models, lambda answer: _decided(_entry(answer, model)))
        engine_wide = self._part(everything, lambda answer: _engine_wide(answer, saved))
        if saved.get("force_sampling"):
            own = _own_temperature(saved, decided, engine_wide)
            if own != chat.TEMPERATURE:
                note = (
                    "not a temperature 0 run: oMLX used its own temperature"
                    f"{'' if own is None else f' ({own})'}, "
                    "because force_sampling is on for this model"
                )
                saved = replace(saved, notes=(note,))
        return Configuration(
            model=saved,
            decided=decided,
            engine_wide=engine_wide,
            request=Part({"temperature": chat.TEMPERATURE} | WHOLE_LENGTH | CACHE_SWITCH),
            host=self._part("/admin/api/device-info", _host),
        )

    def _part(self, path: str, read: Callable[[Any], Part]) -> Part:
        try:
            return self._api.get(path, read)
        except Problem as problem:
            return Part(problem=str(problem))

    def unload(self, model: str) -> None:
        # 202: it is still unloading. 400: the model is not loaded, which is as good.
        self._api.post(_path(model, "unload"), ok=(200, 202, 400))

    def load(self, model: str, preset: str) -> bool:
        # This call knows no exposed names, and it would load the model with its saved settings.
        can_load = preset == DEFAULT
        if can_load:
            # It says this at once, and the time would pass for a very fast load.
            was_loaded = self._api.post(_path(model, "load")).startswith("Already loaded")
        else:
            found = next((found for found in self.look().models if found.id == model), None)
            if found is None or preset not in found.presets:
                # A request for it could be answered by a fallback, with other settings.
                raise _no_longer(model, preset)
            was_loaded = found.loaded or found.loading
        if was_loaded:
            raise Problem(f"{model} was loaded by someone else at the same moment")
        return can_load

    def answer(self, model: str, preset: str, prompt: str, output_tokens: int) -> Answer:
        return chat.ask(
            self._api,
            _exposed(model, preset),
            prompt,
            output_tokens,
            extra=WHOLE_LENGTH,
            headers=CACHE_SWITCH,
            cache_switch=KEPT_OUT_WITH,
            figures=figures,
        )


def figures(chunk: dict[str, Any]) -> dict[str, float]:
    usage = chunk.get("usage") or {}
    return {name: float(usage[own]) for own, name in FIGURES.items() if usage.get(own) is not None}


def _path(model: str, action: str) -> str:
    return f"/v1/models/{quote(model, safe='')}/{action}"


def _memory(answer: Any) -> Memory:
    pool = answer["engine_pool"]
    return Memory(
        models=int(pool["loaded_count"]),
        bytes=int(pool["current_model_memory"]),
        # It says 0 when its memory guard is off or could not tell.
        limit=int(pool.get("final_ceiling") or 0) or None,
    )


def _loads(answer: Any) -> int | None:
    # It counts every load, however short, and also when it loads a model with another preset.
    count = answer.get("load_time_observations")
    return None if count is None else int(count)


def _footprint(entry: dict[str, Any]) -> Footprint:
    if not entry["loaded"]:
        return Footprint()
    measured = entry.get("actual_size")
    if measured == entry.get("resident_estimated_size"):
        # It saw no growth, and repeats here what it had planned.
        measured = None
    return Footprint(_read_bytes(entry), int(measured) if measured else None)


def _read_bytes(entry: dict[str, Any]) -> int | None:
    all_files = entry.get("estimated_size")
    if not all_files:
        return None
    # What it planned to hold is less when it leaves out a part, such as the one that sees images,
    # or keeps one on the SSD. It is more when it needs memory besides.
    planned = min(all_files, entry.get("resident_estimated_size") or all_files)
    # It subtracts some parts with their share of the buffers and others without. Taking off the
    # buffers for all files is right for the latter, and a little too much for the former. So no
    # load looks faster than it was.
    buffers = 0 if entry.get("model_format") == "gguf" else all_files - all_files / BUFFERS
    return max(round(planned - buffers), 0) or None


def _entry(answer: Any, model: str) -> dict[str, Any]:
    entries: dict[str, dict[str, Any]] = {entry["id"]: entry for entry in answer["models"]}
    return entries[model]


def _saved(entry: dict[str, Any], preset: str) -> Part:
    """What is saved for the model, with the settings of the preset over it. Once anything was saved
    for a model, oMLX reports every setting there is, with its default."""
    settings = (entry.get("settings") or {}) | _of_preset(entry, preset)
    off = [
        name.removesuffix("_enabled")
        for name, value in settings.items()
        if name.endswith("_enabled") and not value
        and not (value is None and name in ON_WHEN_UNSET)
    ]

    def matters(name: str, value: Any) -> bool:
        # The request says these two itself.
        if name == "max_tokens" or (name == "temperature" and not settings.get("force_sampling")):
            return False
        if value is False and name not in OFF_IS_A_CHOICE:
            return False
        feature = BELONGS_TO.get(name, name)
        return not any(feature.startswith(one) and name != f"{one}_enabled" for one in off)

    active: dict[str, Any] = {}
    inactive: dict[str, Any] = {}
    for name, value in settings.items():
        if value is None or name in LISTING:
            continue
        if name == "chat_template_kwargs":
            value = {key: storable(own, in_clear=key in TEXTS) for key, own in value.items()}
        kept = active if matters(name, value) else inactive
        kept[name] = storable(value, in_clear=name in TEXTS)
    return Part(active, inactive)


def _of_preset(entry: dict[str, Any], preset: str) -> dict[str, Any]:
    if preset == DEFAULT:
        return {}
    for profile in entry.get("exposed_profiles") or ():
        if _preset(profile) == preset:
            # Nothing or an empty text leaves a setting to the model. Only for an adapter, nothing
            # is a choice.
            return {
                name: None if value == "" else value
                for name, value in (profile.get("settings") or {}).items()
                if value not in (None, "") or name == "lora_adapter"
            }
    raise _no_longer(entry["id"], preset)


def _no_longer(model: str, preset: str) -> Problem:
    return Problem(f"{model} has no preset {preset} any more")


def _decided(entry: dict[str, Any]) -> Part:
    found = {name: entry[name] for name in DECIDED if entry.get(name) is not None}
    # Behind the colon are the words of any library, with the number of a request for example.
    error = " ".join(str(entry.get("drafter_error") or "").split())[:500]
    explained: dict[str, Any] = {}
    notes = []
    if error:
        found["drafter_error"] = error.partition(": ")[0]
        explained["drafter_error_in_full"] = error
        notes.append(error)
    for name in FORCED_OFFLOAD:
        if entry.get(name):
            explained[name] = True
            notes.append(
                "a part of the model may have been read from the SSD during the answers, which is "
                f"slower: oMLX reported {name}"
            )
    return Part(found, explained, tuple(notes))


def _engine_wide(answer: Any, saved: Part) -> Part:
    by_splash = saved.get("external_engine") == "splash"
    values = {
        f"{section}.{name}": number(answer[section][name])
        for section, names in (ENGINE_WIDE | (OF_SPLASH if by_splash else {})).items()
        for name in names
        if answer[section].get(name) is not None
    }
    # The request says these two itself. A model may be set not to listen.
    unused = {"sampling.max_tokens"}
    if not saved.get("force_sampling") or saved.get("temperature") is not None:
        unused.add("sampling.temperature")
    return Part(
        {name: value for name, value in values.items() if name not in unused},
        {name: value for name, value in values.items() if name in unused},
    )


def _host(answer: Any) -> Part:
    chip = " ".join(filter(None, (answer["chip_name"], answer.get("chip_variant"))))
    known = {"chip": chip, "gpu_cores": answer.get("gpu_cores"), "memory_gb": answer["memory_gb"]}
    return Part({name: value for name, value in known.items() if value is not None})


def _own_temperature(saved: Part, decided: Part, engine_wide: Part) -> float | None:
    """What it uses for a model that does not let a request choose."""
    own: float | None = saved.get("temperature")
    if own is None and decided.get("config_model_type") in OCR_TYPES:
        return 0
    return engine_wide.get("sampling.temperature") if own is None else own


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
        format=_format(entry),
    )


def _format(entry: dict[str, Any]) -> str | None:
    """It names only GGUF, which another engine serves for it. All else is for its own ones, which
    are MLX, and has null there. One that is too old to know GGUF does not have the field."""
    if "model_format" not in entry:
        return None
    return str(entry["model_format"] or MLX)


CALLED_DEFAULT = f"profile:{DEFAULT}"
"""What a profile is called here when its name is that of the default preset. No name of a profile
contains a colon."""


def _preset(profile: dict[str, Any]) -> str:
    name = str(profile.get("api_name") or profile["name"])
    return CALLED_DEFAULT if name == DEFAULT else name


def _exposed(model: str, preset: str) -> str:
    """The name that a request uses for the model with this preset."""
    if preset == DEFAULT:
        return model
    return f"{model}:{DEFAULT if preset == CALLED_DEFAULT else preset}"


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
