"""Which models a run tests, and with which presets."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from modelknots.problems import Problem
from modelknots.providers.base import DEFAULT, Model, Snapshot


@dataclass(frozen=True)
class Choice:
    """What one test is about."""

    model: str
    preset: str

    def __str__(self) -> str:
        return f"{self.model}, {self.preset} preset"

    @property
    def names(self) -> tuple[str, ...]:
        """What the user may call it, the shortest first."""
        whole = f"{self.model}:{self.preset}"
        return (self.model, whole) if self.preset == DEFAULT else (whole,)


def choose(snapshot: Snapshot, names: Sequence[str], provider: str) -> tuple[Choice, ...]:
    """What the user named, in that order. Without a name, every chat model with its default
    preset."""
    if names:
        return tuple(dict.fromkeys(_named(snapshot, name, provider) for name in names))
    choices = tuple(Choice(model.id, DEFAULT) for model in snapshot.models if not model.skip_reason)
    if not choices:
        raise Problem(f"{provider} has no chat model. `modelknots models {provider}` lists what "
                      "it has")
    return choices


def is_listed(snapshot: Snapshot, name: str) -> bool:
    """Whether it names a model that the provider has."""
    return find(name, _ids(snapshot)) is not None


def find(name: str, models: Iterable[str]) -> Choice | None:
    """Which of these it names. It is a model's name, or that with a colon and a preset. Both parts
    may hold colons themselves."""
    for model in sorted(models, key=len, reverse=True):
        if name == model or name.startswith(f"{model}:"):
            return Choice(model, name.removeprefix(model).removeprefix(":") or DEFAULT)
    return None


def _ids(snapshot: Snapshot) -> dict[str, Model]:
    return {model.id: model for model in snapshot.models}


def _named(snapshot: Snapshot, name: str, provider: str) -> Choice:
    models = _ids(snapshot)
    if choice := find(name, models):
        return check(models[choice.model], choice.preset)
    raise Problem(f"{provider} has no model {name}. `modelknots models {provider}` lists them")


def check(model: Model, preset: str) -> Choice:
    """Raises a problem when it cannot be tested with this preset."""
    if not model.can_chat:
        raise Problem(f"{model.id} cannot be tested: {model.skip_reason}")
    if preset not in model.presets:
        raise Problem(f"{model.id} has no preset {preset}. It has: {', '.join(model.presets)}")
    return Choice(model.id, preset)
