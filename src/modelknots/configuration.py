"""What a model is tested with: its settings, the engine's, the request and the host."""

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Self


@dataclass(frozen=True)
class Part:
    """Settings that a provider reports together. Without a problem, both kinds being empty means
    that nothing is saved."""

    active: Mapping[str, Any] = field(default_factory=dict)
    """Those that may affect the speed."""
    inactive: Mapping[str, Any] = field(default_factory=dict)
    """Those that make no difference, such as a default or a detail of something that is off. Also
    what only explains the others."""
    notes: tuple[str, ...] = ()
    """What a reader of the result has to know about it, in words."""
    problem: str | None = None
    """Why it could not be read."""

    def get(self, name: str) -> Any:
        return self.active.get(name, self.inactive.get(name))


@dataclass(frozen=True)
class Configuration:
    model: Part
    """The settings saved for the model."""
    decided: Part
    """What the engine decided itself. Some of it is known only once the model is loaded."""
    engine_wide: Part
    request: Part
    """What ModelKnots asks for, beside the model, the prompt and the output length."""
    host: Part

    @property
    def settings(self) -> tuple[Part, ...]:
        """What someone can change while a test runs."""
        return self.model, self.engine_wide

    @property
    def notes(self) -> tuple[str, ...]:
        return self.model.notes + self.decided.notes

    @property
    def fingerprint(self) -> str | None:
        """Of everything that may affect the speed, apart from the host. None when some of it could
        not be read."""
        counting = (self.model, self.decided, self.engine_wide, self.request)
        if any(part.problem for part in counting):
            return None
        text = json.dumps([part.active for part in counting], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    def completed_by(self, later: Self) -> Self:
        """The settings as they are here, with what the engine has decided since. What it had
        decided before the load would lack a part, so it is no substitute. All else that could be
        read only one of the two times is taken from there."""
        return type(self)(
            model=_readable(self.model, later.model),
            decided=later.decided,
            engine_wide=_readable(self.engine_wide, later.engine_wide),
            request=self.request,
            host=_readable(self.host, later.host),
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> Self:
        return cls(**{
            name: Part(**part | {"notes": tuple(part["notes"])})
            for name, part in json.loads(text).items()
        })


def _readable(first: Part, second: Part) -> Part:
    return second if first.problem else first


def edits(before: Configuration, after: Configuration) -> list[str]:
    """Each setting that may affect the speed and that someone changed, in words, as far as both
    could be read."""
    return [
        f"{name} changed from {in_words(old)} to {in_words(new)}"
        for one, other in zip(before.settings, after.settings, strict=True)
        if not one.problem and not other.problem
        for name, old, new in unlike(one, other)
    ]


def unlike(first: Part, second: Part) -> Iterator[tuple[str, Any, Any]]:
    """Each setting that may affect the speed and has another value in the second, with both."""
    for name in dict.fromkeys([*first.active, *second.active]):
        if first.get(name) != second.get(name):
            yield name, first.get(name), second.get(name)


def in_words(value: Any) -> str:
    if value is None:
        return "not set"
    if isinstance(value, bool):
        return "on" if value else "off"
    return value if isinstance(value, str) else json.dumps(value)


def storable(value: Any, *, in_clear: bool) -> Any:
    """A number or a switch as it is, and a text only when it is known to hold no key. Of any other
    it is the fingerprint."""
    if isinstance(value, bool | int | float) or in_clear:
        return number(value)
    text = json.dumps(value, sort_keys=True)
    return f"(text, sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]})"


def number(value: Any) -> Any:
    """The same number has the same form, or 4 and 4.0 would have different fingerprints."""
    return int(value) if isinstance(value, float) and value.is_integer() else value
