"""The provider types. Everything a type does differently is in its own module here."""

from dataclasses import replace

from modelknots.config import ProviderConfig
from modelknots.problems import Problem
from modelknots.providers.base import Provider, Snapshot
from modelknots.providers.omlx import Omlx

TYPES = {"omlx": Omlx}


def connect(config: ProviderConfig) -> Provider:
    if config.type not in TYPES:
        raise Problem(f"the type of provider {config.name!r} must be one of: {', '.join(TYPES)}")
    return TYPES[config.type](config)


def mark_skipped(snapshot: Snapshot, config: ProviderConfig) -> Snapshot:
    """The same, with a reason to skip each model that the user never wants."""
    models = tuple(
        replace(model, skip_reason=model.skip_reason or "named under skip in the config file")
        if model.id in config.skip
        else model
        for model in snapshot.models
    )
    return replace(snapshot, models=models)
