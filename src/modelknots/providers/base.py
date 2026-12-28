"""What every provider type answers, in terms that name no engine."""

import re
from dataclasses import dataclass
from typing import Protocol

from modelknots.configuration import Configuration

DEFAULT = "default"
"""The preset a provider uses when none is named."""
MLX, GGUF = "mlx", "gguf"
"""The formats of model files, in the words of ModelHarbor and Berth."""


@dataclass(frozen=True)
class Model:
    id: str
    presets: tuple[str, ...]
    """The default one first."""
    can_chat: bool
    """Off when the engine itself says it is something else, so that a test could only fail."""
    skip_reason: str | None
    """Why it is left out unless named, or None for a chat model."""
    loaded: bool
    loading: bool
    asleep: bool = False
    """It counts as loaded, but its engine took it out of memory until the next request."""
    format: str | None = None
    """Of its files. None when the provider does not tell, and never guessed from the name."""


@dataclass(frozen=True)
class Active:
    """Requests that one model is working on or has waiting."""

    model: str
    running: int | None
    """None when the engine does not tell. Then the model counts as in use."""
    waiting: int | None
    """An engine may count none here for a model that is still loading, or not tell."""
    preparing: bool
    """In use while the engine counts no request: one is about to begin or has just ended."""


@dataclass(frozen=True)
class Snapshot:
    """What a provider offers and is doing at one moment."""

    engine: str
    version: str | None
    models: tuple[Model, ...]
    active: tuple[Active, ...]
    """Read last, since unloading a model cuts off its answers."""
    loads: int | None = None
    """How many loads the engine has finished since it started, if it tells."""
    is_fixed: bool = False
    """The provider serves one model from its start to its end, so it cannot unload it."""
    unseen: tuple[str, ...] = ()
    """The engines behind the provider that it cannot look into at this moment. Nobody can tell what
    they have in memory."""
    reserved_for: str | None = None
    """Who has the host to themselves, and until when. The provider refuses the requests of
    everybody else meanwhile."""

    def busy(self) -> list[str]:
        """The models that answer a request, or that are loading and so may have one waiting."""
        answering = [active.model for active in self.active]
        return list(dict.fromkeys(answering + self.loading()))

    def loading(self) -> list[str]:
        return [model.id for model in self.models if model.loading]

    def loaded(self) -> list[str]:
        return [model.id for model in self.models if model.loaded]

    def ready(self) -> list[str]:
        """The loaded ones that a request does not have to wake first."""
        return [model.id for model in self.models if model.loaded and not model.asleep]

    def beside(self, tested: str) -> list[str]:
        """The other models that are in memory or in use."""
        there = dict.fromkeys(self.loaded() + self.busy())
        return [model for model in there if model != tested]


@dataclass(frozen=True)
class Memory:
    """What the provider has in memory."""

    models: int
    bytes: int | None
    limit: int | None
    """How many bytes it allows itself at this moment. Each of the two is None when the provider
    does not tell."""

    @property
    def is_free(self) -> bool:
        return not self.models and not self.bytes


@dataclass(frozen=True)
class Footprint:
    """What a loaded model took. Each is None when the model is not loaded or the engine does not
    tell."""

    read_bytes: int | None = None
    """How much of its files the load has read."""
    memory_bytes: int | None = None
    """How much memory the engine measured for it, and never what the engine only expects."""


@dataclass(frozen=True)
class Answer:
    """One finished answer, with the times on ModelKnots' own clock. Both hold the load as well when
    the model was loaded within this answer."""

    first_token_s: float
    """Until the first text, whether it is reasoning or the answer."""
    total_s: float
    """Until the last token."""
    prompt_tokens: int | None
    cached_tokens: int | None
    output_tokens: int | None
    """Each of these is None when the engine does not tell. It is never estimated."""
    cache_kept_out: str | None
    """What kept the prompt cache out: the engine's switch by its name, or a unique first line. None
    only in results from before this was recorded."""
    reasoning: str
    text: str
    engine_figures: dict[str, float]
    """What the engine itself says, as far as it does: `first_token_s`, `prompt_tokens_per_s`,
    `generation_tokens_per_s` and `total_s`, none of them with a load. `load_s` is there only when
    the engine had to load the model within this request."""
    holds_load: bool = False
    """The provider cannot load this preset before, so this answer had to."""
    may_repeat: bool = False
    """The engine guessed some of its tokens, perhaps from what it had answered to the same prompt
    since the model was loaded. Then it was faster than an answer to a new prompt."""

    @property
    def reading_s(self) -> float | None:
        """Until the first text, without the load that this answer `holds_load`."""
        return self._without_load(self.first_token_s)

    @property
    def answering_s(self) -> float | None:
        """Until the last token, without the same."""
        return self._without_load(self.total_s)

    def _without_load(self, seconds: float) -> float | None:
        """None when the engine did not say how long the load within this answer took."""
        if not self.holds_load:
            return seconds
        load_s = self.engine_figures.get("load_s")
        return None if load_s is None or load_s > seconds else seconds - load_s

    @property
    def prompt_tokens_per_s(self) -> float | None:
        """Without the engine's figures, so there is none for an answer that holds a load."""
        if self.prompt_tokens is None or self.holds_load or not self.first_token_s:
            return None
        return (self.prompt_tokens - (self.cached_tokens or 0)) / self.first_token_s

    @property
    def generation_s(self) -> float:
        return self.total_s - self.first_token_s

    @property
    def engine_generation_s(self) -> float | None:
        first, total = (self.engine_figures.get(name) for name in ("first_token_s", "total_s"))
        return None if first is None or total is None else total - first

    @property
    def generation_tokens_per_s(self) -> float | None:
        """Without the first token, which is out when this time begins."""
        if self.output_tokens is None:
            return None
        more = self.output_tokens - 1
        return more / self.generation_s if more > 0 and self.generation_s > 0 else None


class Provider(Protocol):
    def look(self) -> Snapshot:
        """Reads only: it loads nothing and changes nothing."""
        ...

    def memory(self) -> Memory:
        """Reads only."""
        ...

    def footprint(self, model: str) -> Footprint:
        """Reads only."""
        ...

    def configuration(self, model: str, preset: str) -> Configuration:
        """Reads only. What cannot be read is marked in it."""
        ...

    def unload(self, model: str) -> None:
        """Asks for it, and never for a fixed model. The model may stay in memory for a while. It
        ends answers in progress, and while any model is loading, it may do so only after that."""
        ...

    def load(self, model: str, preset: str) -> bool:
        """Returns when the model is loaded. False when the provider cannot load it with this preset
        before it is used, so that the next answer will do it. A fixed model is only woken up, if it
        is asleep."""
        ...

    def answer(self, model: str, preset: str, prompt: str, output_tokens: int) -> Answer:
        """At temperature 0, with exactly this many tokens and without the prompt cache."""
        ...


def engine_name(engine: str, version: str | None) -> str:
    return f"{engine} {version}" if version else f"{engine}, version unknown"


def other_task_by_name(model: str) -> str | None:
    """For providers that list a model for another task like any other."""
    if re.search(r"(?i)rerank", model):
        return "reranking model, by its name"
    # Not "embedded" or "embers".
    if re.search(r"(?i)embedding|(?<![a-z])embed(?![a-z])", model):
        return "embedding model, by its name"
    return skip_reason_by_name(model)


def skip_reason_by_name(model: str) -> str | None:
    """For engines that take a model for a chat model when it is not."""
    # In small letters only at the end of a word, or "mediocre" would be one.
    if re.search(r"OCR|(?i:ocr(?![a-z]))", model):
        return "OCR model, by its name"
    if re.search(r"(?i)(?<![a-z])(image|flux\d*|sdxl|stable-diffusion)(?![a-z])", model):
        return "image model, by its name"
    return None
