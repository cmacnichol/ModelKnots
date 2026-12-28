"""An oMLX without models: the endpoints ModelKnots uses, answering as the source of 0.8.9 does.
Tests change what it holds and how it behaves."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from os.path import commonprefix
from typing import Any
from urllib.parse import unquote

from serving import pause, serving

from modelknots import clock

MARKITDOWN = {
    "id": "markitdown",
    "loaded": True,
    "is_loading": False,
    "engine_type": "markitdown",
    "model_type": "markitdown",
    "config_model_type": "markitdown",
    "source_type": "builtin",
    "virtual": True,
}
"""Its built-in document converter. It says it is loaded, and nothing of it is in memory."""

UNSET = (
    "max_context_window", "max_tokens", "temperature", "top_p", "top_k", "repetition_penalty",
    "min_p", "presence_penalty", "max_tool_result_tokens", "chat_template_kwargs",
    "forced_ct_kwargs", "ttl_seconds", "model_type_override", "model_alias",
    "additional_aliases", "index_cache_freq", "enable_thinking",
    "deepseek_v41_ced_prefill_enabled", "prefill_helper_node_id", "prefill_helper_layers",
    "preserve_thinking", "cache_reasoning_output", "thinking_budget_tokens",
    "gpu_power_limit_w", "reasoning_parser", "guided_grammar", "qwen35_ane_prefill_fraction",
    "qwen35_ane_prefill_attn_mlp_fraction", "a8_prefill_enabled", "specprefill_draft_model",
    "specprefill_keep_pct", "specprefill_threshold", "dflash_draft_model",
    "dflash_draft_quant_enabled", "dflash_draft_quant_weight_bits",
    "dflash_draft_quant_group_size", "dflash_draft_window_size", "dflash_block_size",
    "dflash_verify_mode", "mtp_adaptive_max_depth", "mtp_fixed_depth", "vlm_mtp_draft_model",
    "vlm_mtp_draft_block_size", "lora_adapter", "external_engine",
    "embedding_audio_max_seconds", "display_name", "description", "active_profile_name",
)
OFF = (
    "force_sampling", "qwen4_ple_ssd_offload", "deepseek_v41_engram_ssd_offload",
    "hy4_engram_ssd_offload", "activation_fp16_enabled", "thinking_budget_enabled",
    "guided_grammar_enabled", "turboquant_kv_enabled", "qwen35_ane_prefill_enabled",
    "qwen35_ane_prefill_fused_down", "qwen35_ane_prefill_cpu_enabled",
    "qwen35_ane_prefill_causal_pipeline", "qwen35_ane_prefill_attn_q_gate",
    "moe_expert_offload_enabled", "specprefill_enabled", "dflash_enabled", "mtp_enabled",
    "vlm_mtp_enabled", "loopcd_enabled", "loopcd_skip_thinking", "is_pinned", "is_default",
    "is_hidden", "is_favorite", "trust_remote_code", "skip_vision_encoder",
    "embedding_audio_enabled",
)
DEFAULTS: dict[str, Any] = {
    **dict.fromkeys(UNSET),
    **dict.fromkeys(OFF, False),
    "turboquant_kv_scheme": "turboquant",
    "turboquant_kv_bits": 4.0,
    "turboquant_skip_last": True,
    "qwen35_ane_prefill_sequence_length": 2048,
    "qwen35_ane_prefill_tail_padding_min_tokens": 0,
    "qwen35_ane_prefill_shared_fraction": 1.0,
    "qwen35_ane_prefill_max_layers": 64,
    "qwen35_ane_prefill_dual_ane": True,
    "qwen35_ane_prefill_gdn": True,
    "qwen35_ane_prefill_gdn_fraction": 0.5,
    "qwen35_ane_prefill_gdn_max_layers": 48,
    "qwen35_ane_prefill_cpu_fraction": 0.135,
    "qwen35_ane_prefill_cpu_down_fraction": 0.0,
    "qwen35_ane_prefill_cpu_gdn_fraction": 0.0,
    "qwen35_ane_prefill_cpu_threads": 8,
    "qwen35_ane_prefill_cpu_shared_resource": True,
    "a8_prefill_min_tokens": 128,
    "moe_expert_offload_resident_fraction": 0.25,
}
"""All it reports for a model as soon as one of its settings was saved, whichever."""

SECRETS = {
    "sub key": "sk-sub-key-of-a-client",
    "web search key": "BSA-web-search-key",
    "proxy password": "password-of-the-proxy",
    "hardware": "owner-hash-from-the-hardware-id",
}
"""What its admin answers hold beside the settings, and nobody else may see."""


@dataclass
class Model:
    id: str
    type: str = "llm"
    config_type: str = "qwen3"
    loaded: bool = False
    loading: bool = False
    running: int = 0
    waiting: int = 0
    preparing: bool = False
    """In use by a request that has not been counted yet, while its prompt is made ready."""
    helper: bool = False
    """A draft model by its files, or one that another model's settings name as its draft."""
    size: int = 1_000
    """What it adds to the model memory in use."""
    file_bytes: int | None = 2_000_000_000
    """How large its files are. None for an oMLX that does not say it."""
    loads_bytes: int | None = None
    """How much of them a load reads, when it leaves out a part."""
    offloads_bytes: int = 0
    """How much of them stays on the SSD, as with the experts of some models."""
    memory_bytes: int | None = 2 * 1024**3
    """How much its memory grew with the load. When it saw no growth, None here, it says what it had
    planned instead."""
    tells_memory: bool = True
    """Off for an oMLX that does not say it."""
    gguf: bool = False
    tells_format: bool = True
    """Off for an oMLX from before it knew GGUF."""
    profiles: dict[str, bool] = field(default_factory=dict)
    """The saved profiles by name, and whether each is exposed as a model."""
    profile_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    """What is saved in a profile, by its name."""
    saved: Any = None
    """The settings someone saved for it. None when nobody ever did."""
    drafter_error: str | None = None
    """Why its draft model could not be loaded. It is known only while the model is loaded."""
    loads_as: str | None = None
    """The engine type it falls back to when it is loaded."""
    offload_forced: bool = False
    """It says that the model only fits with a part of it on the SSD."""
    variant: str = ""
    """The profile it was loaded with. The model list does not show it."""

    def status(self) -> dict[str, Any]:
        entry: dict[str, Any] = {"id": self.id, "loaded": self.loaded}
        if self.file_bytes is None:
            return entry
        # It adds 5% for its buffers, except to a GGUF file.
        share = 1 if self.gguf else 1.05
        whole = int(self.file_bytes * share)
        planned = whole if self.loads_bytes is None else int(self.loads_bytes * share)
        # What stays on the SSD is subtracted without the 5%.
        planned -= self.offloads_bytes
        measured = (self.memory_bytes or planned) if self.loaded else None
        return entry | {
            "estimated_size": whole,
            # What it holds counts only while the model is loaded.
            "resident_estimated_size": planned if self.loaded else whole,
            "model_format": "gguf" if self.gguf else None,
        } | ({"actual_size": measured} if self.tells_memory else {})

    def listed(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": self.id,
            "display_name": self.id,
            "loaded": self.loaded,
            "is_loading": self.loading,
            "is_helper": self.helper,
            "is_dflash_draft": False,
            "model_type": self.type,
            "engine_type": "batched" if self.type == "llm" else self.type,
            "config_model_type": self.config_type,
            "model_path": f"/models/{self.id}",
            "model_context_length": 131_072,
            "thinking_default": True,
            "distributed": False,
            "last_access": time.time() if self.loaded else None,
            "drafter_error": self.drafter_error if self.loaded else None,
            "qwen4_ple_ssd_offload_forced": self.offload_forced,
            "deepseek_v41_engram_ssd_offload_forced": False,
        }
        if self.tells_format:
            entry["model_format"] = "gguf" if self.gguf else None
        if self.loaded and self.loads_as:
            entry["engine_type"] = self.loads_as
        if self.saved is not None:
            known = isinstance(self.saved, dict)
            entry["settings"] = DEFAULTS | self.saved if known else self.saved
        entry["exposed_profiles"] = [
            {
                "name": name,
                "display_name": name.title(),
                "api_name": name,
                "expose_as_model": True,
                "model_id": f"{self.id}:{name}",
                "settings": self.profile_settings.get(name, {}),
            }
            for name, exposed in self.profiles.items()
            if exposed
        ]
        return entry


@dataclass
class FakeOmlx:
    key: str = "main-key-of-the-simulated-omlx"
    version: str | None = "0.8.9"
    models: list[Model] = field(default_factory=list)
    markitdown: bool = False
    answers: dict[str, tuple[int, bytes]] = field(default_factory=dict)
    """For a path, the status and body it gives instead of its own answer."""
    hangs: threading.Event | None = None
    """While set to an event, nothing is answered until the event is."""
    received: list[tuple[str, str]] = field(default_factory=list)
    """The method and path of every request."""
    on_request: Callable[[str], None] | None = None
    """Called with the path of every request, before it is answered."""
    load_s: float = 0
    load_fails: dict[str, tuple[int, str]] = field(default_factory=dict)
    """For a model, the status and message its load ends with."""
    reports_loads_over_s: float = 1.0
    """It says how long a load within a request took only when it took longer than this."""
    unload_s: float = 0
    """How long a model stays in memory after it was asked to go. It answers 202 at once."""
    lingering: int = 0
    """Memory still in use while no model is loaded any more, until `unload_s` is over."""
    reads_s: float = 0
    """How long it reads the prompt. A keepalive goes out before."""
    writes_s: float = 0
    """How long it takes for all tokens after the first."""
    token_s: float = 0
    """How long it takes for each token."""
    prompt_tokens: int = 1_000
    separator: str = " "
    """What follows each token of the answer."""
    reasoning_tokens: int = 1
    """How many of the tokens are reasoning, which come first."""
    figures: dict[str, float] = field(default_factory=dict)
    """Its own figures where they should differ from the times it really takes."""
    digits: int = 2
    """How far it rounds the times it reports."""
    ignores_switch: bool = False
    """Uses its prompt cache although a request says not to."""
    stops_at: dict[int, int] = field(default_factory=dict)
    """For the number of a request, how many tokens come out whatever it asked for."""
    leaves_out: set[str] = field(default_factory=set)
    """Fields missing in `usage`, or `usage` itself."""
    lingers_s: float = 0
    """How long a model stays in use after its answer is out. The request is not counted then."""
    engine_wide: dict[str, dict[str, Any]] = field(default_factory=dict)
    """For a section of its global settings, what differs from the usual."""
    memory_limit: int = 96 * 1024**3
    on_health: Callable[[], None] | None = None
    """Called after it has said what is in memory."""
    on_unload: Callable[[], None] | None = None
    on_load: Callable[[], None] | None = None
    on_chat: Callable[[int], None] | None = None
    """Called with the number of the request, from 1, when its first token is out."""
    chat_fails: dict[int, str] = field(default_factory=dict)
    """For the number of a request, `before` it streams, `during` it, or `cut` off."""
    chats: list[dict[str, Any]] = field(default_factory=list)
    """The body of every chat request, with its headers under `headers`."""
    log: list[str] = field(default_factory=list)
    """Loads, unloads and chats in order, with what was in memory at a load."""
    port: int = 0
    prompts: list[str] = field(default_factory=list)
    """What is in its prompt cache."""
    loads: int = 0
    """How many loads it has finished since it started."""
    lock: Any = field(default_factory=threading.RLock)
    """Held for a whole load. An unload waits for it, and then cuts off what the model answers."""
    fallback: str | None = None
    """The model that answers when it does not know the one in a request."""

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @contextmanager
    def running(self) -> Iterator["FakeOmlx"]:
        with serving(self._answer) as self.port:
            try:
                yield self
            finally:
                if self.hangs:
                    self.hangs.set()

    def _answer(self, request: BaseHTTPRequestHandler) -> None:
        path = unquote(request.path.partition("?")[0])
        self.received.append((request.command, path))
        length = int(request.headers.get("Content-Length") or 0)
        sent = json.loads(request.rfile.read(length)) if length else {}
        if self.on_request:
            self.on_request(path)
        if self.hangs:
            self.hangs.wait()
        if request.command == "POST" and path == "/v1/chat/completions":
            return self._chat(request, sent)
        status, body = self._respond(request, path)
        request.send_response(status)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)

    def _respond(self, request: BaseHTTPRequestHandler, path: str) -> tuple[int, bytes]:
        if path in self.answers:
            return self.answers[path]
        if path == "/openapi.json":
            info = {"title": "oMLX API"} | ({"version": self.version} if self.version else {})
            return 200, json.dumps({"openapi": "3.1.0", "info": info}).encode()
        if request.headers.get("Authorization") != f"Bearer {self.key}":
            return 401, b'{"detail": "Invalid API key"}'
        if path == "/admin/api/models":
            listed = [model.listed() for model in self.models]
            return 200, json.dumps(
                {"models": listed + ([MARKITDOWN] if self.markitdown else [])}
            ).encode()
        if path == "/v1/models/status":
            status = [model.status() for model in self.models]
            return 200, json.dumps(
                {"load_time_observations": self.loads, "models": status}
            ).encode()
        if path == "/admin/api/activity":
            return 200, json.dumps({"active_models": self._activity()}).encode()
        if path == "/admin/api/global-settings":
            return 200, json.dumps(self._global_settings()).encode()
        if path == "/admin/api/device-info":
            device = {"chip_name": "M3", "chip_variant": "Ultra", "memory_gb": 512, "gpu_cores": 80}
            return 200, json.dumps(device | {"owner_hash": SECRETS["hardware"]}).encode()
        if path == "/health":
            pool = self._pool()
            if self.on_health:
                self.on_health()
            return 200, json.dumps({"status": "healthy", "engine_pool": pool}).encode()
        if request.command == "POST" and path.startswith("/v1/models/"):
            name, _, action = path.removeprefix("/v1/models/").rpartition("/")
            model = next((model for model in self.models if model.id == name), None)
            if model is None:
                return 404, json.dumps({"detail": f"Model not found: {name}"}).encode()
            if action in ("load", "unload"):
                status, message = self._load(model) if action == "load" else self._unload(model)
                return status, json.dumps({"detail": message, "message": message}).encode()
        return 404, b'{"detail": "Not Found"}'

    def _global_settings(self) -> dict[str, dict[str, Any]]:
        usual: dict[str, dict[str, Any]] = {
            "server": {
                "host": "0.0.0.0",
                "port": 8000,
                "burst_decode_mode": "balanced",
                "gpu_keep_warm_interval": 0.5,
                "gpu_keep_warm_idle_window": 300.0,
            },
            "memory": {
                "prefill_memory_guard": True,
                "memory_guard_tier": "balanced",
                "memory_guard_custom_ceiling_gb": 0.0,
            },
            "scheduler": {
                "max_concurrent_requests": 8,
                "embedding_batch_size": 32,
                "chunked_prefill": False,
                "prefill_priority": "context",
                "concurrent_priority": "balanced",
                "decode_fairness": True,
            },
            "cache": {
                "enabled": True,
                "ssd_cache_dir": "/Users/someone/.omlx/cache",
                "ssd_cache_unavailable": False,
                "ssd_cache_max_size": "auto",
                # Half of what is free on the disk at this moment.
                "ssd_cache_auto_size_bytes": time.monotonic_ns(),
                "hot_cache_only": False,
                "hot_cache_write_through": False,
                "ane_compile_cache": False,
                "gdn_snapshot_storage": "auto",
                "gdn_ssd_split_enabled": True,
                "gdn_ssd_pending_max_size": "512MB",
                "gdn_sidecar_precision": "fp32",
                "hot_cache_max_size": "0",
                "initial_cache_blocks": 256,
            },
            "network": {
                "http_proxy": f"http://someone:{SECRETS['proxy password']}@proxy.example.lan",
            },
            "sampling": {
                "max_context_window": 32768,
                "max_context_window_policy": None,
                "max_tokens": 32768,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 0,
                "repetition_penalty": 1.0,
            },
            "auth": {
                "api_key_set": True,
                "sub_keys": [{"name": "client", "key": SECRETS["sub key"]}],
            },
            "integrations": {
                "web_search_brave_api_key": SECRETS["web search key"],
                "splash_path": "/Users/someone/splash",
                "splash_kv_format": "int8",
                "splash_activations": "bf16",
                "splash_max_memory_gb": None,
                "splash_ssd_cache_gb": None,
                "splash_sparse_kv_memory_gb": None,
                "splash_ane_prefill": True,
                "splash_max_concurrent_requests": None,
                "splash_strict_thinking": False,
                "splash_exact_cached_states": False,
            },
        }
        return {name: section | self.engine_wide.get(name, {}) for name, section in usual.items()}

    def _idle(self, model: Model) -> float | None:
        if not model.loaded:
            return None
        return 0.0 if model.running or model.waiting or model.preparing else 0.01

    def _pool(self) -> dict[str, int]:
        loaded = [model for model in self.models if model.loaded]
        memory = sum(model.size for model in loaded) + self.lingering
        return {
            "loaded_count": len(loaded),
            "current_model_memory": memory,
            "final_ceiling": self.memory_limit,
        }

    def _load(self, model: Model) -> tuple[int, str]:
        pool = self._pool()
        in_use = f"{pool['loaded_count']} loaded, {pool['current_model_memory']} bytes"
        self.log.append(f"load {model.id} with {in_use}")
        if model.loaded:
            return 200, f"Already loaded: {model.id}"
        with self.lock:
            return (200, f"Loaded {model.id}") if model.loaded else self._bring_in(model, "")

    def _bring_in(self, model: Model, variant: str) -> tuple[int, str]:
        model.loading = True
        if self.on_load:
            self.on_load()
        pause(self.load_s)
        model.loading = False
        if model.id in self.load_fails:
            return self.load_fails[model.id]
        model.loaded, model.variant = True, variant
        self.loads += 1
        return 200, f"Loaded {model.id}"

    def someone_loads(self, name: str, load_s: float, answer_s: float = 0) -> None:
        """Another client asks this model something, which has to be loaded for it."""
        model = next(model for model in self.models if model.id == name)
        began = threading.Event()

        def go() -> None:
            with self.lock:
                model.loading = True
                began.set()
                pause(load_s)
                model.loading, model.loaded, model.variant = False, True, ""
                self.loads += 1
                model.running += 1
            pause(answer_s)
            model.running -= 1

        threading.Thread(target=go, daemon=True).start()
        began.wait()

    def someone_asks(self, name: str, after_s: float, answer_s: float) -> None:
        """Another client asks a model that is loaded."""
        model = next(model for model in self.models if model.id == name)

        def go() -> None:
            pause(after_s)
            model.running += 1
            pause(answer_s)
            model.running -= 1

        threading.Thread(target=go, daemon=True).start()

    def _named(self, name: str) -> tuple[Model | None, str]:
        """The model that a request means, and the profile if the name is an exposed one."""
        for model in self.models:
            if model.id == name:
                return model, ""
            for profile, exposed in model.profiles.items():
                if exposed and name == f"{model.id}:{profile}":
                    return model, profile
        return next((model for model in self.models if model.id == self.fallback), None), ""

    def _load_within(self, model: Model, variant: str) -> tuple[int, str, float]:
        """What a request does first: it loads the model, or loads it again with other settings."""
        if model.loaded and model.variant == variant:
            return 200, "", 0
        began = clock.now()
        with self.lock:
            if model.loaded and model.running:
                return 409, f"Model {model.id} is busy: cannot reload runtime settings variant", 0
            pool = self._pool()
            in_use = f"{pool['loaded_count']} loaded, {pool['current_model_memory']} bytes"
            self.log.append(f"load {model.id} within a request with {in_use}")
            model.loaded = False
            status, message = self._bring_in(model, variant)
        return status, message, clock.now() - began

    def _unload(self, model: Model) -> tuple[int, str]:
        if model.loading or not model.loaded:
            return self._unload_now(model)
        with self.lock:
            return self._unload_now(model)

    def _unload_now(self, model: Model) -> tuple[int, str]:
        self.log.append(f"unload {model.id}{' while it answers' if model.running else ''}")
        if self.on_unload:
            self.on_unload()
        if model.loading:
            return 409, f"Model still loading: {model.id}"
        if not model.loaded:
            return 400, f"Model not loaded: {model.id}"
        if not self.unload_s:
            model.loaded = False
            return 200, "ok"

        def go() -> None:
            pause(self.unload_s / 2)
            self.lingering, model.loaded = model.size, False
            pause(self.unload_s / 2)
            self.lingering = 0

        threading.Thread(target=go, daemon=True).start()
        return 202, "Aborting active requests before unloading"

    def _cached(self, prompt: str, switched_off: bool) -> int:
        """Whole blocks of 256 tokens from the beginning, like the real one."""
        if switched_off and not self.ignores_switch:
            return 0
        known = max((len(commonprefix([prompt, old])) for old in self.prompts), default=0)
        self.prompts.append(prompt)
        return int(self.prompt_tokens * known / len(prompt)) // 256 * 256

    def _chat(self, request: BaseHTTPRequestHandler, sent: dict[str, Any]) -> None:
        self.chats.append(sent | {"headers": dict(request.headers)})
        number = len(self.chats)
        self.log.append(f"chat {sent['model']}")
        fails = self.chat_fails.get(number)

        def refuse(status: int, message: str) -> None:
            body = json.dumps({"error": {"message": message}}).encode()
            request.send_response(status)
            request.send_header("Content-Length", str(len(body)))
            request.end_headers()
            request.wfile.write(body)

        if request.headers.get("Authorization") != f"Bearer {self.key}":
            return refuse(401, "Invalid API key")
        model, variant = self._named(sent["model"])
        if model is None:
            return refuse(404, f"Model '{sent['model']}' not found")
        # Nothing of the answer is sent before the model is loaded.
        status, message, loading_s = self._load_within(model, variant)
        if status != 200:
            return refuse(status, message)
        if fails == "before":
            return refuse(400, "Prompt too long")
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.send_header("Connection", "close")
        request.end_headers()
        request.close_connection = True

        def send(**chunk: Any) -> None:
            # Like pydantic, which it uses, this leaves every character as it is.
            data = json.dumps({"id": "c"} | chunk, ensure_ascii=False)
            request.wfile.write(f"data: {data}\n\n".encode())

        def delta(finish: str | None = None, **text: str) -> None:
            send(choices=[{"index": 0, "delta": text, "finish_reason": finish}])

        cached = self._cached(
            sent["messages"][0]["content"], request.headers.get("X-oMLX-Cache") == "off"
        )
        model.running += 1
        counted = True
        began = clock.now()
        try:
            request.wfile.write(b": keep-alive\n\n")
            delta(role="assistant", content="")  # a keepalive, not a token
            delta(role="assistant")
            pause(self.reads_s)
            first = clock.now() - began
            count = self.stops_at.get(number, sent["max_tokens"])
            for token in range(count):
                reasons = token < self.reasoning_tokens
                kind = "reasoning_content" if reasons else "content"
                delta(**{kind: f"{'r' if reasons else 'w'}{token}{self.separator}"})
                if token == 0:
                    if self.on_chat:
                        self.on_chat(number)
                    pause(self.writes_s)
                pause(self.token_s)
                if fails and token == 1:
                    if fails == "during":
                        message = f"Metal ran out of memory\nfor Bearer {self.key}"
                        send(error={"message": message, "type": "server_error"})
                        request.wfile.write(b"data: [DONE]\n\n")
                    return
            delta(finish="length")
            total = clock.now() - began
            usage = {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": count,
                "prompt_tokens_details": {"cached_tokens": cached},
                "time_to_first_token": round(first, self.digits),
                "total_time": round(total, self.digits),
            } | self.figures
            if loading_s > self.reports_loads_over_s:
                usage["model_load_duration"] = round(loading_s, self.digits)
            # It takes a request out of the count before it says that the answer is complete.
            model.running -= 1
            counted = False
            if self.lingers_s:
                model.preparing = True
            if "usage" not in self.leaves_out:
                kept = {name: usage[name] for name in usage if name not in self.leaves_out}
                send(choices=[], usage=kept)
            request.wfile.write(b"data: [DONE]\n\n")
            if self.lingers_s:
                pause(self.lingers_s)
                model.preparing = False
        except ConnectionError:
            pass  # the client has left
        finally:
            model.running -= counted

    def _activity(self) -> dict[str, Any]:
        in_memory = [model for model in self.models if model.loaded or model.loading]
        return {
            "models": [
                {
                    "id": model.id,
                    # It counts none for a model that is still loading, even the one it loads for.
                    "active_requests": model.running if model.loaded else 0,
                    "waiting_requests": model.waiting if model.loaded else 0,
                    # Exactly 0 while anything uses the model, and else the time since then.
                    "idle_seconds": self._idle(model),
                }
                for model in in_memory
            ],
            "total_active_requests": sum(m.running for m in in_memory if m.loaded),
            "total_waiting_requests": sum(m.waiting for m in in_memory if m.loaded),
        }
