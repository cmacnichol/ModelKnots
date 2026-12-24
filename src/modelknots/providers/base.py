"""What every provider type answers, in terms that name no engine."""

import re
from dataclasses import dataclass
from typing import Protocol

DEFAULT = "default"
"""The preset a provider uses when none is named."""


@dataclass(frozen=True)
class Model:
    id: str
    presets: tuple[str, ...]
    """The default one first."""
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


@dataclass(frozen=True)
class Snapshot:
    """What a provider offers and is doing at one moment."""

    engine: str
    version: str | None
    models: tuple[Model, ...]
    active: tuple[Active, ...]


class Provider(Protocol):
    def look(self) -> Snapshot:
        """Reads only: it loads nothing and changes nothing."""
        ...


def skip_reason_by_name(model: str) -> str | None:
    """For engines that take a model for a chat model when it is not."""
    # In small letters only at the end of a word, or "mediocre" would be one.
    if re.search(r"OCR|(?i:ocr(?![a-z]))", model):
        return "OCR model, by its name"
    if re.search(r"(?i)(?<![a-z])(image|flux\d*|sdxl|stable-diffusion)(?![a-z])", model):
        return "image model, by its name"
    return None
