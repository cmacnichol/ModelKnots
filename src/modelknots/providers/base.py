"""What every provider type answers, in terms that name no engine."""

import re
from dataclasses import dataclass
from typing import Protocol

from modelknots.configuration import Configuration

DEFAULT = "default"
"""The preset a provider uses when none is named."""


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


@dataclass(frozen=True)
class Active:
    """Requests that one model is working on or has waiting."""

    model: str
    running: int
    waiting: int
    """An engine may count none here for a model that is still loading."""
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

    def busy(self) -> list[str]:
        """The models that answer a request, or that are loading and so may have one waiting."""
        answering = [active.model for active in self.active]
        loading = [model.id for model in self.models if model.loading]
        return list(dict.fromkeys(answering + loading))

    def loaded(self) -> list[str]:
        return [model.id for model in self.models if model.loaded]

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
class Answer:
    """One finished answer, with the times on ModelKnots' own clock."""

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
    `generation_tokens_per_s` and `total_s`. `load_s` is there only when the engine had to load the
    model within this request."""

    @property
    def prompt_tokens_per_s(self) -> float | None:
        if self.prompt_tokens is None:
            return None
        read = self.prompt_tokens - (self.cached_tokens or 0)
        return read / self.first_token_s if self.first_token_s > 0 else None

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

    def configuration(self, model: str) -> Configuration:
        """Reads only. What cannot be read is marked in it."""
        ...

    def unload(self, model: str) -> None:
        """Asks for it. The model may stay in memory for a while. It ends answers in progress."""
        ...

    def load(self, model: str) -> None:
        """Returns when the model is loaded."""
        ...

    def answer(self, model: str, prompt: str, output_tokens: int) -> Answer:
        """At temperature 0, with exactly this many tokens and without the prompt cache."""
        ...


def engine_name(engine: str, version: str | None) -> str:
    return f"{engine} {version}" if version else f"{engine}, version unknown"


def skip_reason_by_name(model: str) -> str | None:
    """For engines that take a model for a chat model when it is not."""
    # In small letters only at the end of a word, or "mediocre" would be one.
    if re.search(r"OCR|(?i:ocr(?![a-z]))", model):
        return "OCR model, by its name"
    if re.search(r"(?i)(?<![a-z])(image|flux\d*|sdxl|stable-diffusion)(?![a-z])", model):
        return "image model, by its name"
    return None
