"""What exactly the provider's models are, as ModelHarbor knows it, and what it is asked to do with
them. What is known about its API: HANDOFF.md, "ModelHarbor". Only `assign` and `cancel` change
anything there. Never ask it to remove an artifact: that deletes every copy."""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import StrEnum
from ipaddress import ip_address
from typing import Any

import httpx

from modelknots.config import ModelHarborConfig, ProviderConfig
from modelknots.http import Api
from modelknots.problems import Problem
from modelknots.providers.base import skip_reason_by_name

ANSWER_S = 10
"""How long it may take for one answer. A run waits for it, so this is short."""
JOBS = 200
"""How many of its latest jobs to look at."""
CLOCKS_S = 1
"""How much more time than ModelKnots' clock the one of ModelHarbor may count for the same."""
REQUESTS = 1000
"""How many of its latest requests to look through for one that was sent before."""


class Origin(StrEnum):
    LOCAL = "local"
    COPIED = "copied"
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

    def names(self, artifact: int) -> list[str]:
        """What the engine calls it."""
        return [name for name, numbers in self.models.items() if artifact in numbers]

    def artifact(
        self,
        model: str,
        began: "Catalog",
        earlier: Artifact | None = None,
        copied: Collection[int] = (),
    ) -> Artifact:
        """`began` is what it knew when the run began, and `copied` what the run had it copy since.
        `earlier` is what this returned right before the load: only when both agree, it is certain
        which files were loaded."""
        if self.problem:
            return earlier or Artifact(unknown_because=self.problem)
        artifact = self._artifact(model, began, copied)
        if earlier and earlier.is_known and artifact.is_known and artifact != earlier:
            return Artifact(
                unknown_because="ModelHarbor took it for another artifact before the load than at "
                "the end of the test"
            )
        return artifact

    def _artifact(self, model: str, began: "Catalog", copied: Collection[int]) -> Artifact:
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
        if number in copied:
            return replace(artifact, origin=Origin.COPIED)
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

    artifact: int
    alias: str
    bytes: int | None
    source: str
    """The tier the copy would come from: the fastest one that has the model. ModelHarbor takes
    another one when none of its agents can copy from there."""
    brings: tuple[tuple[str, int | None], ...]
    """What is copied along because the model needs it, such as its draft model, with the size."""
    fits: bool | None
    """None when a size or the room is unknown."""
    assigned_tier: str | None
    """None when ModelHarbor places it by itself."""
    used_by: str | None
    """What keeps it on the serving tier once it is there, even when no engine has it loaded."""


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
    unsuited: tuple[str, ...]
    """Those that are not known to work with this type of engine."""
    listed: Mapping[str, str]
    """What the engine calls each model that it does list, by the alias."""

    @property
    def aliases(self) -> list[str]:
        """Of all its models, also of those that the engine does list."""
        copyable = [model.alias for model in self.copyable]
        return [*self.listed, *copyable, *dict(self.others), *self.unsuited]

    def for_test(self, alias: str) -> "Loan":
        """Raises a problem when it cannot be copied for a test."""
        found = next((model for model in self.copyable if model.alias == alias), None)
        if found:
            reason = self._why_not(found)
        elif alias in self.listed:
            reason = f"it is on {self.tier} already"
        elif alias in self.unsuited:
            reason = f"not known to work with {self.engine_type}"
        else:
            reason = dict(self.others).get(alias, "it has none of that name any more")
        if not found or not found.assigned_tier or reason:
            raise Problem(f"ModelHarbor cannot copy {alias} for a test: {reason}")
        return Loan(found, self.tier, self.room, found.assigned_tier)

    def _why_not(self, model: Copyable) -> str | None:
        yet = "and ModelKnots cannot copy such a model yet"
        if model.assigned_tier is None:
            return f"it has no assigned tier, {yet}"
        if model.assigned_tier == self.tier:
            return f"it is assigned to {self.tier} already, so ModelHarbor copies it by itself"
        if model.brings:
            return f"{', '.join(name for name, _ in model.brings)} comes along with it, {yet}"
        if model.used_by:
            return f"it is in use there ({model.used_by}), so its copy would stay on {self.tier}"
        if model.fits is False and model.bytes is not None and self.room is not None:
            room = f"room for {gb(self.room)}" if self.room > 0 else "no room"
            return f"it has {gb(model.bytes)}, and {self.tier} has {room}"
        return None


@dataclass(frozen=True)
class Loan:
    """A model that can be on the serving tier for the time of a test, by being assigned to it."""

    model: Copyable
    tier: str
    """The serving tier."""
    room: int | None
    tier_before: str
    """The one it is assigned to otherwise."""


@dataclass(frozen=True)
class Request:
    """What became of asking for a move."""

    id: int
    artifact: int
    tier: str
    note: str | None
    """What it was sent with. Unlike the number, it is never used again."""
    is_assignment: bool
    """Off for a one-time move, which leaves the assigned tier as it is."""
    state: str
    detail: str | None

    @property
    def is_pending(self) -> bool:
        """It waits for the user."""
        return self.state == "pending"

    @property
    def is_declined(self) -> bool:
        return self.state == "cancelled"

    @property
    def is_done(self) -> bool:
        return self.state == "done"


class Goal(StrEnum):
    """What ModelHarbor is to do on a tier. This is also what it calls the jobs for that."""

    COPY = "copy"
    REMOVE = "remove"


@dataclass(frozen=True)
class Standing:
    """How far ModelHarbor is with that."""

    artifact: int
    """The current revision, when a newer one has taken the place of the one asked about."""
    is_replaced: bool
    assigned_tier: str | None
    has_copy: bool
    """Whether a copy of either is on the tier, whole or not."""
    is_verified: bool
    """Whether that is a verified one of the revision asked about."""
    progress: object
    """Another one as soon as something got further. None when nothing is going on."""
    is_moving: bool
    """Whether files of either are being copied to the tier or removed from it right now."""
    share: float | None
    """How much of it is transferred, from 0 to 1."""
    held_up: str | None
    """What it waits for, when that takes somebody to change something."""
    failed: str | None
    """Why the job failed. Nobody but the user has it tried again."""


@dataclass(frozen=True)
class CopiedModel:
    """One that ModelHarbor brought to the serving tier. What is not known is None."""

    alias: str
    source: str | None = None
    """The tier that it really came from."""
    source_role: str | None = None
    bytes: int | None = None


@dataclass(frozen=True)
class Copied:
    """A copy for a test that is done."""

    models: tuple[CopiedModel, ...]
    """The one to be tested, then what came along because it needs that."""
    seconds: float | None
    """What the transfer took with the check of the files, on ModelHarbor's clock. None when nobody
    can tell."""
    waited_s: float | None
    """The rest of the time from asking for it until the engine listed the model."""
    unknown_because: str | None
    """Why it has no time."""

    @property
    def bytes(self) -> int | None:
        sizes = [model.bytes for model in self.models]
        return None if None in sizes else sum(size or 0 for size in sizes)

    @property
    def bytes_per_s(self) -> float | None:
        return self.bytes / self.seconds if self.bytes and self.seconds else None

    def within(self, elapsed_s: float) -> "Copied":
        """`elapsed_s` is the time from asking for it until the engine listed the model, on this
        computer's clock. The clocks may differ, but what each one counted for the same does not."""
        if self.seconds is None:
            return self
        if self.seconds > elapsed_s + CLOCKS_S:
            why = "by ModelHarbor's clock it took longer than ModelKnots waited for it"
            return replace(self, seconds=None, unknown_because=why)
        return replace(self, waited_s=max(elapsed_s - self.seconds, 0))


class ModelHarbor:
    def __init__(self, setup: ModelHarborConfig | None, provider: ProviderConfig) -> None:
        """The user may not have a ModelHarbor."""
        self._setup = setup
        self._api = setup and Api(
            "ModelHarbor", setup.address, refused="asks for a login", unclear="Check its address"
        )
        self._changing: Api | None = None
        self._provider = provider

    @property
    def address(self) -> str:
        assert self._setup
        return self._setup.address

    def is_at(self, address: str) -> bool:
        return self._setup is not None and self._setup.address == address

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

    def get_ready_to_change(self) -> None:
        """Raises a problem when the variable with its admin token is not set. Only what changes
        something carries the token, because nothing else needs it."""
        assert self._setup
        named = self._setup.key_env
        self._changing = Api(
            "ModelHarbor",
            self._setup.address,
            key=self._setup.key(),
            refused=f"refused the admin token in {named}" if named else (
                "wants its admin token. Put it in an environment variable, and name that as "
                "key_env under modelharbor in the config file"
            ),
            unclear="Check its address",
            locked=(401,),
        )

    def assign(self, artifact: int, tier: str, note: str) -> Request:
        """Has it copy the model to that tier, or take it off the faster ones once it is there.
        Unless this raises a `Refused`, it may have been done."""
        body = {
            "artifact": artifact, "tier": tier, "assign": True, "source": "api", "note": note
        }
        return self._change("/api/moves", body, ok=(201,))

    def cancel(self, request: int) -> Request:
        """Refused when it does not wait any more."""
        return self._change(f"/api/moves/{request}/cancel", {}, ok=(200,))

    def _change(self, path: str, body: dict[str, Any], *, ok: tuple[int, ...]) -> Request:
        assert self._changing
        return self._changing.ask(path, body, _request, ok=ok, within_s=ANSWER_S)

    def request(self, number: int) -> Request:
        return self._get(f"/api/moves/{number}", _request)

    def requests(self) -> list[Request]:
        """The latest first, up to `REQUESTS` of them."""
        return self._get(
            f"/api/moves?limit={REQUESTS}", lambda answer: [_request(each) for each in answer]
        )

    def find_request(self, note: str) -> Request | None:
        """The one that was sent with that note, among the latest."""
        return next((each for each in self.requests() if each.note == note), None)

    def standing(self, artifact: int, tier: str, goal: Goal) -> Standing:
        # In this order, so that the state of the copies is the latest.
        jobs = self._get(f"/api/jobs?limit={JOBS}", lambda answer: _Jobs.read(answer, tier))
        return self._get(
            "/api/catalog/artifacts", lambda answer: _standing(artifact, tier, goal, jobs, answer)
        )

    def finished_copies(self) -> set[int]:
        """The numbers of the jobs for them, among the latest."""
        return self._get(
            f"/api/jobs?limit={JOBS}",
            lambda answer: {job["id"] for job in answer["jobs"] if _is_finished_copy(job)},
        )

    def copied(self, loan: Loan, before: Collection[int]) -> Copied:
        """What it did for this, once it is done. `before` is what `finished_copies` returned before
        it was asked: a later one is for this, whatever the clocks say."""
        roles = self._get(
            "/api/tiers", lambda answer: {tier["name"]: tier["role"] for tier in answer}
        )
        return self._get(
            f"/api/jobs?limit={JOBS}", lambda answer: _copied(loan, before, roles, answer["jobs"])
        )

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


def _what_it_lists(engine: Any) -> tuple[str, dict[int | None, str]]:
    """Its type, and its name for each artifact."""
    return engine["type"], {model["artifact_id"]: model["model"] for model in engine["models"]}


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
    engine_type: str, listed: Mapping[int | None, str], tiers: _Tiers, answer: Any
) -> Library:
    by_label = {entry["label"]: entry for entry in answer}
    replaceable = {
        (entry["alias"], entry["repo"])
        for entry in answer
        if entry["superseded"] and _copies(entry).get(tiers.serving, "missing") != "missing"
    }
    copyable, others, unsuited = [], [], []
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
            unsuited.append(alias)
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
        tiers.serving,
        tiers.room,
        tuple(copyable),
        tuple(others),
        engine_type,
        tuple(unsuited),
        listed={
            entry["alias"]: listed[entry["id"]]
            for entry in answer
            if entry["id"] in listed and not entry["superseded"]
        },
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
    return Copyable(
        entry["id"],
        entry["alias"],
        entry["total_bytes"],
        source,
        tuple(brings),
        fits,
        _text(entry["assigned_tier"]),
        next(
            (f"{use['kind']} {use['name']}" for use in entry["in_use"] if use["kind"] != "loaded"),
            None,
        ),
    )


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


def gb(count: int) -> str:
    """The size of files."""
    return f"{count / 1e9:,.1f} GB"


def _request(answer: Any) -> Request:
    return Request(
        answer["id"],
        answer["artifact_id"],
        answer["tier"],
        answer["note"],
        answer["assign"],
        answer["state"],
        _text(answer["detail"]),
    )


@dataclass(frozen=True)
class _Jobs:
    """What is going on at one tier."""

    jobs: list[Any]
    """The latest first."""
    waiting: list[Any]
    """What it does not begin, with the reason."""
    running: object
    """How far all running jobs are, on every tier."""

    @staticmethod
    def read(answer: Any, tier: str) -> "_Jobs":
        return _Jobs(
            [job for job in answer["jobs"] if job["tier"] == tier],
            [each for each in answer["waiting"] if each["tier"] == tier],
            [_how_far(job) for job in answer["jobs"] if job["state"] == "running"] or None,
        )


def _how_far(job: Any) -> tuple[object, ...]:
    return job["id"], job["state"], job["bytes_done"], job["detail"]


def _standing(artifact: int, tier: str, goal: Goal, jobs: _Jobs, answer: Any) -> Standing:
    entry = next((entry for entry in answer if entry["id"] == artifact), None)
    if not entry:
        raise Problem("ModelHarbor does not have this model any more")
    current = _current(entry, answer)
    both = (entry, current)
    states = [_copies(each).get(tier, "missing") for each in both]
    mine = [job for job in jobs.jobs if job["artifact_id"] in [each["id"] for each in both]]
    # One that failed keeps ModelHarbor from making another one of its kind.
    last = next((job for job in mine if job["op"] == goal), None)
    now = next((job for job in mine if job["state"] in OPEN), None)

    progress: object = None
    share = held_up = failed = None
    if now and now["state"] == "proposed":
        held_up = f"a job waits for your approval ({now['reason']})"
    elif now and now["state"] != "queued":
        progress = _how_far(now)
        share = now["bytes_done"] / now["bytes_total"] if now["bytes_total"] else None
    elif not now and last and last["state"] == "failed":
        failed = _text(last["detail"]) or "it gives no reason"
    else:
        if now:
            held_up = _text(now["waits_for"]) or _text(now["detail"])
        else:
            labels = [each["label"] for each in both]
            held_up = next(
                (
                    each["reason"]
                    for each in jobs.waiting
                    if each["op"] == goal and each["artifact"] in labels
                ),
                None,
            )
        # Otherwise it gets its turn as long as the others get on. While ModelHarbor's own agent
        # transfers something, there is not even a job for this yet.
        progress = None if held_up else jobs.running
    return Standing(
        artifact=current["id"],
        is_replaced=current is not entry,
        assigned_tier=_text(current["assigned_tier"]),
        has_copy=any(state != "missing" for state in states),
        is_verified=states[0] == "verified",
        progress=progress,
        is_moving=any(job["state"] in MOVING for job in mine),
        share=share,
        held_up=held_up and held_up.removeprefix("waiting: "),
        failed=failed,
    )


def _is_finished_copy(job: Any) -> bool:
    return bool(job["op"] == Goal.COPY and job["state"] == "done")


def _copied(
    loan: Loan, before: Collection[int], roles: Mapping[str, str], jobs: list[Any]
) -> Copied:
    mine = [
        job
        for job in jobs
        if _is_finished_copy(job) and job["tier"] == loan.tier and job["id"] not in before
    ]
    # The latest of each. One that was cancelled left nothing, so the next began from the start.
    found = [(
        loan.model.alias,
        next((job for job in mine if job["artifact_id"] == loan.model.artifact), None),
    )]
    for label, _ in loan.model.brings:
        found.append((label, next((job for job in mine if job["artifact"] == label), None)))
    spans, unknown = [], []
    for name, job in found:
        try:
            spans.append(_span(job))
        except Problem as problem:
            unknown.append(f"{name}: {problem}" if len(found) > 1 else str(problem))
    return Copied(
        tuple(
            CopiedModel(
                name,
                job["source_tier"],
                roles.get(job["source_tier"]),
                # It copies every file, also one that is there already. 0 is an unknown size.
                job["bytes_done"] or None,
            )
            if job
            else CopiedModel(name)
            for name, job in found
        ),
        seconds=None if unknown else _together(spans).total_seconds(),
        waited_s=None,
        unknown_because="; ".join(unknown) or None,
    )


def _span(job: Any | None) -> tuple[datetime, datetime]:
    """From when to when a finished job worked, on ModelHarbor's clock. It holds the check of the
    files. Raises a problem when the job does not tell. ModelHarbor's own statistics leave out those
    begun twice or finished late too."""
    if not job:
        raise Problem("ModelHarbor lists no copy that it finished for this")
    if job["attempts"] != 1:
        raise Problem(
            f"ModelHarbor began it {job['attempts']} times, and only says when it did first"
        )
    if job["detail"]:
        # Usually there is none. When its agent was not heard for a while, `finished` is too late.
        raise Problem(f"ModelHarbor says about its end: {job['detail']}")
    if not job["started"] or not job["finished"]:
        raise Problem(f"ModelHarbor does not say when it {'ended' if job['started'] else 'began'}")
    began, ended = (datetime.fromisoformat(job[name]) for name in ("started", "finished"))
    if ended < began:
        raise Problem("by ModelHarbor's clock it ended before it began")
    return began, ended


def _together(spans: Collection[tuple[datetime, datetime]]) -> timedelta:
    """How long at least one of them was going on."""
    whole, until = timedelta(), None
    for began, ended in sorted(spans):
        begins = began if until is None else max(began, until)
        whole += max(ended - begins, timedelta())
        until = ended if until is None else max(ended, until)
    return whole


OPEN = ("proposed", "queued", "running", "cancelling")
"""The states of a job that is not over."""
MOVING = ("running", "cancelling")
"""The states of one that an agent is at work on."""


def _current(entry: Any, answer: Any) -> Any:
    """What has taken its place by now, if anything. That also has its assigned tier."""
    by_label = {each["label"]: each for each in answer}
    seen = []
    while entry["superseded"] and entry["superseded_by"] in by_label and entry["id"] not in seen:
        seen.append(entry["id"])
        entry = by_label[entry["superseded_by"]]
    return entry
