"""What else is loaded and in use on the inference host, as Berth sees it. What is known about its
API: HANDOFF.md, "Berth". Only reading requests are sent, and without an answer a run goes on."""

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, Self

from modelknots.config import BerthConfig
from modelknots.http import Api
from modelknots.problems import Problem

ANSWER_S = 10
"""How long it may take for one answer. A run waits for it, so this is short."""
API_VERSION = 1
LOADED = "loaded"
NOT_IN_MEMORY = ("preparing", "waiting")
"""The phases of a load that takes no memory yet. It may have requests waiting."""

type Moment = Literal["before", "after"]
"""When it was looked: right before a test loads its model for the first answer, or after its last
sample."""


@dataclass(frozen=True)
class OtherModel:
    """One model on the host, as Berth names it."""

    name: str
    engine: str
    """What Berth calls it."""
    draft: str | None
    """The draft model that is loaded with it."""
    phase: str | None
    """None when Berth did not load it: it may be loading or loaded."""
    reserved_bytes: int | None
    """What Berth keeps free for it, or will once there is room. None when Berth did not load it."""
    measured_bytes: int | None
    """What it takes, if that is known. It may be too low."""
    requests: int | None
    """In progress or waiting. None when Berth did not load it, because then Berth cannot tell."""

    def __str__(self) -> str:
        draft = f" with draft {self.draft}" if self.draft else ""
        return f"{self.name}{draft} in {self.engine}"

    @property
    def is_from_berth(self) -> bool:
        """Whether Berth loaded it, or found it in an engine."""
        return self.reserved_bytes is not None

    @property
    def is_in_memory(self) -> bool:
        return self.phase not in NOT_IN_MEMORY


@dataclass(frozen=True)
class HostCheck:
    """What Berth saw at one moment."""

    models: tuple[OtherModel, ...] = ()
    unseen: tuple[str, ...] = ()
    """The engines that Berth cannot use at that moment, so it does not know what they have
    loaded."""
    problem: str | None = None
    """Why nothing could be checked."""
    reserved_for: str | None = None
    """Who had the host to themselves in Berth, and until when."""

    def busy(self) -> list[str]:
        """The models with requests."""
        return list(dict.fromkeys(model.name for model in self.models if model.requests))

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> Self:
        stored = json.loads(text)
        return cls(
            tuple(OtherModel(**model) for model in stored["models"]),
            tuple(stored["unseen"]),
            stored["problem"],
            # Not in results from before Berth could do that.
            stored.get("reserved_for"),
        )


class Berth:
    def __init__(self, setup: BerthConfig | None) -> None:
        """There may be none on the host of the provider."""
        self._api = setup and Api(
            "Berth",
            setup.address,
            key=setup.key(),
            refused="did not accept the key. It has to be Berth's admin key",
            unclear=f"It knows version {API_VERSION} of Berth's API",
        )

    def look(self) -> HostCheck | None:
        """Never fails. None without a Berth."""
        if not self._api:
            return None
        try:
            return self._api.get("/api/v1/state", _read_state, within_s=ANSWER_S)
        except Problem as problem:
            return HostCheck(problem=str(problem))


def _read_state(state: Any) -> HostCheck:
    if state["api_version"] != API_VERSION:
        raise ValueError
    return HostCheck(
        models=(*map(_load, state["loads"]), *_not_loaded_by_berth(state["engines"])),
        unseen=tuple(engine["name"] for engine in state["engines"] if not engine["answers"]),
        reserved_for=reserved_for(state),
    )


def reserved_for(state: Any) -> str | None:
    """Who has the host to themselves by this state of Berth. A Berth that cannot reserve it does
    not have the key."""
    there = state.get("reservation")
    return in_words(there) if there else None


def in_words(reservation: Any) -> str:
    # By the clock of this computer, which need not be that of Berth's.
    until = datetime.now() + timedelta(seconds=int(reservation["seconds_left"]))
    return f"{reservation['for']} until {until:%H:%M}, or longer if that is renewed"


def _load(load: Any) -> OtherModel:
    return OtherModel(
        name=load["alias"],
        engine=load["engine"],
        draft=load["draft"],
        phase=load["phase"],
        reserved_bytes=int(load["size_bytes"]),
        measured_bytes=load["measured"] and int(load["measured"]["bytes"]),
        requests=int(load["in_flight"]) + int(load["queued"]),
    )


def _not_loaded_by_berth(engines: Any) -> Iterator[OtherModel]:
    for engine in engines:
        for other in engine["others"]:
            yield OtherModel(
                name=other["model"],
                engine=engine["name"],
                draft=None,
                phase=None,
                reserved_bytes=None,
                measured_bytes=other["measured_bytes"],
                requests=None,
            )
