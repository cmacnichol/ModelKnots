"""The provider types. Everything a type does differently is in its own module here."""

from collections.abc import Callable, Collection, Mapping
from dataclasses import replace

from modelknots.config import ProviderConfig
from modelknots.problems import Problem
from modelknots.providers.base import Provider, Snapshot
from modelknots.providers.berth import BerthProvider
from modelknots.providers.llama_server import LlamaServer
from modelknots.providers.omlx import Omlx
from modelknots.providers.reserving import Reservation

TYPES: dict[str, Callable[[ProviderConfig], Provider]] = {
    "omlx": Omlx,
    "llama-server": LlamaServer,
    "berth": BerthProvider,
}

SETTINGS_BY_NAME = {"llama-server"}
"""The types without presets. There, two names can be one model with different settings, so the user
chooses a name like a preset."""


def check_type(config: ProviderConfig) -> None:
    if config.type not in TYPES:
        raise Problem(f"the type of provider {config.name!r} must be one of: {', '.join(TYPES)}")


def connect(config: ProviderConfig) -> Provider:
    check_type(config)
    return TYPES[config.type](config)


def revisions_of(provider: Provider) -> Callable[[], Mapping[str, str | None]] | None:
    """How to ask it for the exact revision of each model, in ModelHarbor's words. None for a
    provider that does not know where its models are from."""
    return provider.revisions if isinstance(provider, BerthProvider) else None


def reservation_of(provider: Provider) -> Reservation | None:
    """What keeps the requests of everybody else away for a run. None for a provider that cannot do
    that."""
    return provider.reservation() if isinstance(provider, BerthProvider) else None


def mark_skipped(
    snapshot: Snapshot, config: ProviderConfig, leaving: Collection[str] = ()
) -> Snapshot:
    """The same, with a reason to skip each model that the user never wants, or that is `leaving`
    the SSD."""
    reasons = dict.fromkeys(leaving, "ModelHarbor takes it off the SSD")
    reasons |= dict.fromkeys(config.skip, f"named under skip {config.place_of_settings}")
    models = tuple(
        replace(model, skip_reason=model.skip_reason or reasons.get(model.id))
        for model in snapshot.models
    )
    return replace(snapshot, models=models)
