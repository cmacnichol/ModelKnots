"""Whether ModelKnots can use a provider, as far as reading tells. It loads and unloads nothing and
sends no prompt."""

from dataclasses import dataclass

from modelknots import providers
from modelknots.berth import Berth, HostCheck
from modelknots.config import THROUGH_BERTH, ProviderConfig
from modelknots.problems import Problem
from modelknots.providers.base import Snapshot


@dataclass(frozen=True)
class Check:
    setup: ProviderConfig
    """What was checked. It says nothing about other settings."""
    snapshot: Snapshot | None
    problem: str | None
    """Why there is none."""
    host: HostCheck | None
    """What the Berth beside it said. None without one."""
    unchecked: tuple[str, ...]
    """What nobody can tell by reading."""

    @property
    def testable(self) -> int:
        """How many models a run tests when none is named."""
        return sum(not model.skip_reason for model in self.snapshot.models) if self.snapshot else 0

    @property
    def skipped(self) -> int:
        return len(self.snapshot.models) - self.testable if self.snapshot else 0


def check(setup: ProviderConfig) -> Check:
    """Asks each address once and never again by itself: after several wrong keys, oMLX refuses this
    computer for a while, also with the right one."""
    snapshot = problem = None
    try:
        snapshot = providers.mark_skipped(providers.connect(setup).look(), setup)
    except Problem as found:
        problem = str(found)
    try:
        host = Berth(setup.berth).look()
    except Problem as found:
        host = HostCheck(problem=str(found))
    unchecked = ["whether a model loads and answers, because only a run does that"]
    if setup.key_env and setup.type != THROUGH_BERTH:
        # Berth always asks for one.
        unchecked.append("whether it looks at the key at all. An engine that asks for none takes "
                         "every key, also a wrong one")
    return Check(setup, snapshot, problem, host, tuple(unchecked) if snapshot else ())
