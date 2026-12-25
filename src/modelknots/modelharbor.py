"""What exactly the provider's models are, as ModelHarbor knows it. What is known about its API:
HANDOFF.md, "ModelHarbor". Only reading requests are sent, and a run never depends on them."""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from ipaddress import ip_address
from typing import Any

import httpx

from modelknots.config import ProviderConfig
from modelknots.http import Api
from modelknots.problems import Problem
from modelknots.providers.base import skip_reason_by_name

ANSWER_S = 10
"""How long it may take for one answer. A run waits for it, so this is short."""


class Origin(StrEnum):
    LOCAL = "local"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Artifact:
    """What ModelHarbor says a tested model is. Whatever it cannot tell is None."""

    alias: str | None = None
    repository: str | None = None
    revision: str | None = None
    quantization: str | None = None
    format: str | None = None
    origin: Origin = Origin.UNKNOWN
    unknown_because: str | None = None
    """Why something of it cannot be told."""

    @property
    def is_known(self) -> bool:
        """Though not everything about it may be."""
        return self.alias is not None

    @property
    def model(self) -> str | None:
        """What this is one revision of: a source repository in one quantization. Without both, a
        model is recognised by the name the engine uses."""
        if self.repository and self.quantization:
            return f"{self.repository}, {self.quantization}"
        return None


@dataclass(frozen=True)
class Catalog:
    """What ModelHarbor knew at one moment."""

    models: Mapping[str, Collection[int | None]] = field(default_factory=dict)
    """The numbers of the artifacts it takes a model for, by the name the engine uses. None stands
    for an unknown one."""
    artifacts: Mapping[int, Artifact] = field(default_factory=dict)
    on_serving_tier: Collection[int] = ()
    """Those with a verified copy there."""
    problem: str | None = None
    """Why it could tell nothing about any model."""

    def artifact(self, model: str, began: "Catalog", earlier: Artifact | None = None) -> Artifact:
        """`began` is what it knew when the run began. `earlier` is what this returned right before
        the load: only when both agree, it is certain which files were loaded."""
        if self.problem:
            return earlier or Artifact(unknown_because=self.problem)
        artifact = self._artifact(model, began)
        if earlier and earlier.is_known and artifact.is_known and artifact != earlier:
            return Artifact(
                unknown_because="ModelHarbor took it for another artifact before the load than at "
                "the end of the test"
            )
        return artifact

    def _artifact(self, model: str, began: "Catalog") -> Artifact:
        numbers = self.models.get(model, ())
        if len(numbers) > 1:
            return Artifact(unknown_because="ModelHarbor takes it for more than one artifact")
        number = next(iter(numbers), None)
        if number is None or number not in self.artifacts:
            return Artifact(unknown_because="ModelHarbor does not know this model")
        artifact = self.artifacts[number]
        # Which artifact it is comes from the last report about the engine, which may be older than
        # an update of the files.
        if number not in self.on_serving_tier:
            return Artifact(
                unknown_because=f"ModelHarbor has no verified copy of {artifact.alias} on its "
                "serving tier"
            )
        if number in began.on_serving_tier:
            return replace(artifact, origin=Origin.LOCAL)
        why = (
            f"when the run began, {began.problem}"
            if began.problem
            else "it was not on ModelHarbor's serving tier when the run began"
        )
        return replace(
            artifact, unknown_because="; ".join(filter(None, (artifact.unknown_because, why)))
        )


@dataclass(frozen=True)
class Copyable:
    """A model that ModelHarbor could copy to the serving tier for a test."""

    alias: str
    bytes: int | None
    source: str
    """The tier the copy would come from: the fastest one that has the model. ModelHarbor takes
    another one when none of its agents can copy from there."""
    brings: tuple[tuple[str, int | None], ...]
    """What is copied along because the model needs it, such as its draft model, with the size."""
    fits: bool | None
    """None when a size or the room is unknown."""


@dataclass(frozen=True)
class Library:
    """The models of ModelHarbor that the engine does not list."""

    tier: str
    """The serving tier."""
    room: int | None
    """How many bytes ModelHarbor would still put there. None when nobody can tell."""
    copyable: tuple[Copyable, ...]
    others: tuple[tuple[str, str], ...]
    """Those that cannot be copied or tested, with the reason."""
    engine_type: str
    unsuited: int
    """How many more are not known to work with this type of engine."""


class ModelHarbor:
    def __init__(self, address: str | None, provider: ProviderConfig) -> None:
        """The user may not have a ModelHarbor, and then there is no address."""
        self._api = address and Api(
            "ModelHarbor", address, refused="asks for a login", unclear="Check its address"
        )
        self._provider = provider

    def look(self) -> Catalog:
        """Never fails."""
        if not self._api:
            return Catalog(problem="ModelHarbor is not configured")
        try:
            # In this order, so that the state of the copies is the latest.
            models = self._get("/api/engines", self._models)
            serving = self._get("/api/tiers", _serving)
            return self._get(
                "/api/catalog/artifacts", lambda answer: _catalog(models, serving, answer)
            )
        except Problem as problem:
            return Catalog(problem=str(problem))

    def library(self) -> Library:
        """Raises a problem when it cannot tell."""
        if not self._api:
            raise Problem("ModelHarbor is not configured")
        engine_type, listed = self._get(
            "/api/engines", lambda answer: _what_it_lists(self._current_engine(answer))
        )
        tiers = self._get("/api/tiers", _Tiers.read)
        return self._get(
            "/api/catalog/artifacts",
            lambda answer: _library(engine_type, listed, tiers, answer),
        )

    def refresh_is_pending(self) -> bool:
        """Whether it still has to have the engine look for new models, which unloads everything.
        Never fails: without an answer nobody knows of one, and its agent gets no order for it."""
        try:
            return self._get("/api/engines", lambda answer: _awaits_refresh(self._engine(answer)))
        except Problem:
            return False

    def _get[T](self, path: str, read: Callable[[Any], T]) -> T:
        assert self._api
        return self._api.get(path, read, within_s=ANSWER_S)

    def _models(self, answer: Any) -> dict[str, set[int | None]]:
        models: dict[str, set[int | None]] = {}
        for model in self._current_engine(answer)["models"]:
            models.setdefault(model["model"], set()).add(model["artifact_id"])
        return models

    def _current_engine(self, answer: Any) -> Any:
        engine = self._engine(answer)
        # ModelHarbor may replace files that an engine uses while it takes that engine to be down.
        if engine["status"] != "reachable":
            raise Problem(
                f"ModelHarbor has no current report about this engine ({engine['status']})"
            )
        return engine

    def _engine(self, answer: Any) -> Any:
        """The one behind the provider. Taking another one for it would store a wrong revision for
        good, so in doubt it is none."""
        listed = [
            (host["host"] + "/" + engine["name"], engine)
            for host in answer["hosts"]
            for engine in host["engines"]
        ]
        named = "modelharbor_engine in the config file"
        address, wanted = self._provider.address, self._provider.modelharbor_engine
        if wanted:
            found = [each for each in listed if each[0] == wanted]
            missing = f"ModelHarbor lists no engine {wanted}. It lists"
        else:
            found = [each for each in listed if _place(address) in _places(each[1])]
            missing = (
                f"ModelHarbor lists no engine at {address}. "
                f"If it is one of these, name it as {named}"
            )
        if not found:
            raise Problem(f"{missing}: {_names(listed)}")
        if len(found) > 1:
            raise Problem(
                f"ModelHarbor lists more than one engine at {address}. Name the right one as "
                f"{named}: {_names(found)}"
            )
        return found[0][1]


def _awaits_refresh(engine: Any) -> bool:
    # An agent that cannot reach the engine, or does not report, does not refresh it either.
    return engine["pending_refresh"] is not None and engine["status"] == "reachable"


def _names(listed: list[tuple[str, Any]]) -> str:
    return ", ".join(name for name, _ in listed) or "none"


def _places(engine: Any) -> set[tuple[str, int]]:
    """Where the engine is, by the address that ModelHarbor's agent reads and the one for clients.
    Every computer calls itself 127.0.0.1, and nobody can tell which one is meant."""
    places = {_place(engine["url"]), _place(engine["client_url"])}
    return {place for place in places if place and not _is_loopback(place[0])}


def _place(address: str | None) -> tuple[str, int] | None:
    """The host and port, whatever path follows."""
    try:
        url = httpx.URL(address or "")
    except httpx.InvalidURL:
        return None
    return (url.host, url.port or (443 if url.scheme == "https" else 80)) if url.host else None


def _is_loopback(host: str) -> bool:
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _serving(answer: Any) -> set[str]:
    return {tier["name"] for tier in answer if tier["role"] == "serving"}


def _catalog(
    models: Mapping[str, Collection[int | None]], serving: Collection[str], answer: Any
) -> Catalog:
    return Catalog(
        models,
        artifacts={entry["id"]: _artifact(entry) for entry in answer},
        on_serving_tier={
            entry["id"]
            for entry in answer
            for copy in entry["copies"]
            if copy["tier"] in serving and copy["state"] == "verified"
        },
    )


def _artifact(entry: Any) -> Artifact:
    repository, revision = _text(entry["repo"]), _text(entry["revision"])
    quantization = _text(entry["quantization"])
    gaps = []
    if repository and repository.startswith("local/"):
        repository = None
        gaps.append("it is a local artifact in ModelHarbor, without a source")
    elif not revision:
        gaps.append("ModelHarbor does not state its revision")
    if not quantization:
        gaps.append("ModelHarbor does not state its quantization")
    return Artifact(
        alias=_text(entry["alias"]),
        repository=repository,
        revision=revision,
        quantization=quantization,
        format=_text(entry["format"]),
        unknown_because="; ".join(gaps) or None,
    )


def _text(value: Any) -> str | None:
    if value is not None and not isinstance(value, str):
        raise TypeError
    return value or None


def _what_it_lists(engine: Any) -> tuple[str, set[int | None]]:
    return engine["type"], {model["artifact_id"] for model in engine["models"]}


@dataclass(frozen=True)
class _Tiers:
    serving: str
    colder: tuple[str, ...]
    """The fastest first."""
    room: int | None

    @staticmethod
    def read(answer: Any) -> "_Tiers":
        tiers = sorted(answer, key=lambda tier: tier["level"])
        serving = next((tier for tier in tiers if tier["role"] == "serving"), None)
        if not serving:
            raise Problem("ModelHarbor has no serving tier")
        limits = []
        if serving["budget_bytes"] is not None:
            # It copies nothing there that would go beyond this share of the budget.
            most = int(serving["budget_bytes"] * serving["high_water"])
            limits.append(most - serving["used_bytes"])
        if serving["reported_free"] is not None and not serving["space_stale"]:
            limits.append(serving["reported_free"])
        return _Tiers(
            serving["name"],
            tuple(tier["name"] for tier in tiers if tier is not serving),
            min(limits, default=None),
        )

    def source(self, entry: Any) -> str | None:
        """Where a copy of it would come from."""
        copies = _copies(entry)
        return next((tier for tier in self.colder if copies.get(tier) == "verified"), None)


def _copies(entry: Any) -> dict[str, str]:
    """The state of its copy on each tier that has one."""
    return {copy["tier"]: copy["state"] for copy in entry["copies"]}


def _library(
    engine_type: str, listed: Collection[int | None], tiers: _Tiers, answer: Any
) -> Library:
    by_label = {entry["label"]: entry for entry in answer}
    replaceable = {
        (entry["alias"], entry["repo"])
        for entry in answer
        if entry["superseded"] and _copies(entry).get(tiers.serving, "missing") != "missing"
    }
    copyable, others, unsuited = [], [], 0
    for entry in sorted(answer, key=lambda entry: entry["alias"]):
        if entry["id"] in listed or entry["superseded"] or entry["removed"]:
            continue
        alias = entry["alias"]
        support = {each["type"]: each["state"] for each in entry["engine_support"]}
        state = support.get(engine_type)
        if entry["role"] != "target":
            others.append((alias, _kind(entry["role"])))
        elif state == "incompatible":
            others.append((alias, f"marked as incompatible with {engine_type}"))
        elif state not in ("verified", "compatible"):
            unsuited += 1
        elif entry["model_type"] not in ("text", "unknown"):
            others.append((alias, _kind(entry["model_type"])))
        elif reason := skip_reason_by_name(alias):
            others.append((alias, reason))
        elif (alias, entry["repo"]) in replaceable:
            # Then it could not be taken off again without losing that one there.
            others.append(
                (alias, f"an older revision is on {tiers.serving}, and a copy would replace it")
            )
        else:
            try:
                copyable.append(_copy(entry, tiers, by_label))
            except Problem as problem:
                others.append((alias, str(problem)))
    return Library(
        tiers.serving, tiers.room, tuple(copyable), tuple(others), engine_type, unsuited
    )


def _kind(kind: str) -> str:
    """Of a model that does not chat."""
    names = {"other": "not a chat model", "reranker": "reranking model"}
    return names.get(kind) or f"{kind} model"


def _copy(entry: Any, tiers: _Tiers, by_label: Mapping[str, Any]) -> Copyable:
    """Raises a problem when ModelHarbor could not make it now."""
    state = _copies(entry).get(tiers.serving)
    if state == "verified":
        raise Problem(f"on {tiers.serving}, but the engine does not list it")
    if state == "transferring":
        raise Problem(f"on its way to {tiers.serving}")
    source = tiers.source(entry)
    if not source:
        raise Problem("no verified copy")
    brings = []
    for label in _needs(entry, by_label):
        needed = by_label.get(label)
        if needed and _copies(needed).get(tiers.serving) == "verified":
            continue
        if not needed or not tiers.source(needed):
            raise Problem(f"it needs {label}, which has no verified copy")
        brings.append((label, needed["total_bytes"]))
    sizes = [entry["total_bytes"], *(size for _, size in brings)]
    fits = None if tiers.room is None or None in sizes else sum(sizes) <= tiers.room
    return Copyable(entry["alias"], entry["total_bytes"], source, tuple(brings), fits)


def _needs(entry: Any, by_label: Mapping[str, Any]) -> list[str]:
    """The labels of all that has to be there with it, also what those need."""
    found: list[str] = []
    ahead = list(entry["dependencies"])
    while ahead:
        label = ahead.pop(0)
        if label not in (entry["label"], *found):
            found.append(label)
            ahead += by_label[label]["dependencies"] if label in by_label else []
    return found
