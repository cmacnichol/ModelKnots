"""Everything that a run could test through a provider, and what it could not test with the reason:
the models of the provider and, with ModelHarbor, all others of its catalog."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from modelknots import wording
from modelknots.config import ProviderConfig
from modelknots.modelharbor import CatalogModel, Library, WholeCatalog
from modelknots.providers.base import DEFAULT, Snapshot

SIZES = (
    (10_000_000_000, "Up to 10 GB"),
    (50_000_000_000, "10 to 50 GB"),
    (150_000_000_000, "50 to 150 GB"),
    (None, "Over 150 GB"),
)
"""The most bytes of each, the smallest first."""


class Kind(StrEnum):
    READY = "ready"
    COPIED_FIRST = "copied"
    NOT_TESTABLE = "not"


class Source(StrEnum):
    """What lists a model. One that both have counts as the provider's."""

    PROVIDER = "provider"
    MODELHARBOR = "modelharbor"


@dataclass(frozen=True)
class Offer:
    name: str
    """What a run or a job calls it."""
    kind: Kind
    source: Source
    presets: tuple[str, ...] = ()
    """Those that can be tested. None when the model cannot."""
    says: str | None = None
    """Why it cannot be tested, or what to know before."""
    model: CatalogModel | None = None
    """What ModelHarbor knows about it, if it does."""

    @property
    def details(self) -> str:
        """What ModelHarbor knows about it, in short."""
        if not self.model:
            return ""
        alias = self.model.alias if self.model.alias != self.name else None
        tiers = f"on {' and '.join(self.model.tiers)}" if self.model.tiers else None
        parts = (alias, wording.size(self.model.bytes), self.model.quantization, self.model.format,
                 tiers, *self.model.tags)
        return ", ".join(filter(None, parts))

    @property
    def facts(self) -> dict[str, list[str]]:
        """What it can be filtered by, by the name of the filter."""
        if not self.model:
            return {}
        facts = {
            "Quantization": [self.model.quantization],
            "Format": [self.model.format],
            "Size": [_size(self.model.bytes)],
            "Tier": self.model.tiers,
            "Tag": self.model.tags,
        }
        return {name: [value for value in values if value] for name, values in facts.items()}


def offers(
    provider: ProviderConfig, snapshot: Snapshot, catalog: WholeCatalog | None
) -> list[Offer]:
    """Each model once: first those that are ready, then those to be copied, then the others."""
    known = {model.artifact: model for model in catalog.models} if catalog else {}
    names = catalog.names if catalog else {}
    found = []
    for model in snapshot.models:
        reason = model.skip_reason
        if model.can_chat and reason:
            reason = f"A run skips it unless you pick it: {reason}"
        found.append(Offer(
            model.id,
            Kind.READY if model.can_chat else Kind.NOT_TESTABLE,
            Source.PROVIDER,
            model.presets if model.can_chat else (),
            reason if model.can_chat else reason or "not a chat model",
            known.get(names.get(model.id, -1)),
        ))
    if catalog:
        listed = {model.id for model in snapshot.models}
        there = {names[name] for name in listed if name in names}
        found += [
            _of_catalog(model, provider, listed, catalog.library)
            for model in catalog.models
            if model.is_current and model.artifact not in there
        ]
    return sorted(found, key=lambda offer: ([*Kind].index(offer.kind), offer.name.casefold()))


def filters(found: Iterable[Offer]) -> dict[str, list[str]]:
    """What there is to choose from in each filter. One without a choice is left out."""
    values: dict[str, set[str]] = {}
    for offer in found:
        for name, own in offer.facts.items():
            values.setdefault(name, set()).update(own)
    order = [size for _, size in SIZES]
    return {
        name: sorted(own, key=order.index if name == "Size" else str.casefold)
        for name, own in values.items()
        if own
    }


def _of_catalog(
    model: CatalogModel, provider: ProviderConfig, listed: set[str], library: Library | None
) -> Offer:
    """One that the provider does not list."""
    def cannot(reason: str) -> Offer:
        return Offer(model.alias, Kind.NOT_TESTABLE, Source.MODELHARBOR, says=reason, model=model)

    if model.alias in listed:
        # A run would take that one.
        return cannot(f"{provider.name} lists other files under this name")
    if not library:
        where = f", and it is assigned to {model.assigned_tier}" if model.assigned_tier else ""
        return cannot(f"Berth does not list it{where}")
    copy = next((each for each in library.copyable if each.artifact == model.artifact), None)
    if copy:
        if reason := library.why_not(copy):
            return cannot(reason)
        says = ", ".join(filter(None, (
            f"Copied from {copy.source} to {library.tier} first", wording.copying(copy)
        )))
        return Offer(
            model.alias, Kind.COPIED_FIRST, Source.MODELHARBOR, (DEFAULT,), says, model
        )
    if model.alias in library.listed:
        return cannot(f"ModelHarbor's report has it in {provider.name}, which does not list it")
    if model.alias in library.unsuited:
        return cannot(f"not known to work with {library.engine_type}")
    return cannot(dict(library.others).get(model.alias, "ModelHarbor cannot copy it"))


def _size(count: int | None) -> str | None:
    if count is None:
        return None
    return next(name for most, name in SIZES if most is None or count <= most)
