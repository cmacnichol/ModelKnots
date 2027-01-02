"""One model through several sides, one after the other and in several rounds, so that their engines
can be held against each other."""

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from urllib.parse import urlsplit

from modelknots import measure
from modelknots.berth import Berth
from modelknots.config import THROUGH_BERTH, ProviderConfig
from modelknots.measure import Say
from modelknots.modelharbor import Artifact, Drive, ModelHarbor
from modelknots.problems import Problem
from modelknots.prompt import Prompt
from modelknots.providers.base import Provider, Snapshot
from modelknots.providers.reserving import Reservation
from modelknots.results import Results, Side, StoredMatchup, StoredRun, Turn
from modelknots.storage import StorageFailed

ROUNDS = 2
"""Unless the user says so. One load can happen to be fast or slow, and the samples within it do not
show that."""


@dataclass(frozen=True)
class Through:
    """A provider of one side or several."""

    setup: ProviderConfig
    provider: Provider
    snapshot: Snapshot
    """What it had when the user was asked."""
    harbor: ModelHarbor
    berth: Berth
    reservation: Reservation | None
    drive: Drive | None


@dataclass(frozen=True)
class Plan:
    sides: Sequence[Side]
    through: Sequence[Through]
    """Each provider once, however many sides it has."""
    rounds: int
    prompt: Prompt
    output_tokens: int
    has_modelharbor: bool

    def of(self, side: Side) -> Through:
        return next(each for each in self.through if each.setup.name == side.provider)


def are_apart(first: str | None, second: str | None) -> bool:
    """Whether these are two hosts, so that what happens on one cannot disturb the other. Only the
    user can say so. As long as they have not, two providers can share a host."""
    return bool(first and second and first.lower() != second.lower())


def has_separate_hosts(hosts: Sequence[str | None]) -> bool:
    return any(are_apart(*pair) for pair in combinations(hosts, 2))


def about_the_hosts(hosts: Sequence[str | None]) -> list[str]:
    """What it means for the result that they differ. Empty when they are not known to."""
    if not has_separate_hosts(hosts):
        return []
    named = {host.lower(): host for host in reversed(hosts) if host}
    names = " and ".join(named[host] for host in dict.fromkeys(h.lower() for h in hosts if h))
    return [
        f"the sides are on different hosts, {names}. So a difference between them can come from "
        "the host, and not only from the engine or the build"
    ]


def order(sides: int, rounds: int) -> Iterator[tuple[int, int]]:
    """The round and the side of each test, both from 1. Each round begins with the next side, so
    that none is always first."""
    for number in range(rounds):
        for place in range(sides):
            yield number + 1, (number + place) % sides + 1


def check_sides(sides: Sequence[Side], through: Sequence[Through]) -> None:
    """Raises a problem when they cannot be held against each other."""
    if len(sides) < 2:
        raise Problem("a matchup needs at least two sides. Name each with --side PROVIDER MODEL")
    for number, side in enumerate(sides):
        if side in sides[:number]:
            raise Problem(f"two sides are the same: {side}")
    at: dict[str, str] = {}
    for each in through:
        other = at.setdefault(each.setup.address.lower(), each.setup.name)
        if other != each.setup.name:
            raise Problem(
                f"{other} and {each.setup.name} have the same address, so they are one engine. "
                "Name one of the two for both sides"
            )


def warnings(through: Sequence[Through]) -> list[str]:
    """What to know before it begins."""
    could_share = [
        (one, other)
        for one in through
        for other in through
        if one.setup.type != THROUGH_BERTH == other.setup.type
        and not are_apart(one.setup.host, other.setup.host)
    ]
    direct = dict.fromkeys(one.setup.name for one, _ in could_share)
    behind = dict.fromkeys(other.setup.name for _, other in could_share)
    found = [
        f"{each.setup.name} serves only the model it was started with and cannot unload it, so "
        "that holds memory while the other sides are tested"
        for each in through
        if each.snapshot.is_fixed and _beside(each, through)
    ]
    found += about_the_hosts([each.setup.host for each in through])
    if has_separate_hosts([each.setup.host for each in through]) and (
        unnamed := [each.setup.name for each in through if not each.setup.host]
    ):
        found.append(
            f"no host is set for {', '.join(unnamed)}, so it counts as being on the host of every "
            "other side"
        )
    for one, other in combinations(through, 2):
        if are_apart(one.setup.host, other.setup.host) and _have_same_computer(one, other):
            found.append(
                f"{one.setup.name} and {other.setup.name} have other hosts set, but the same "
                "computer in their addresses. If they do share a host, set the same one, or each "
                "can slow the other down unnoticed"
            )
    if behind and direct:
        found.append(
            f"{', '.join(direct)} could be on the same host as {', '.join(behind)}. Never test an "
            "engine directly that Berth uses: Berth unloads what it did not load"
        )
    return found


def _beside(side: Through, through: Sequence[Through]) -> list[Through]:
    """The others that can be on the same host."""
    return [
        each
        for each in through
        if each is not side and not are_apart(each.setup.host, side.setup.host)
    ]


def _have_same_computer(one: Through, other: Through) -> bool:
    return urlsplit(one.setup.address).hostname == urlsplit(other.setup.address).hostname


def carry_out(
    results: Results, matchup: int, plan: Plan, loaded: Mapping[str, Collection[str]], say: Say
) -> list[str]:
    """Stores a run for each side in each round. `loaded` are the models that each provider had
    loaded when it began. A side that fails leaves the others running, and a Ctrl+C ends all of it.
    Returns what may still be in memory at the end, and why. When nothing can be stored any more, it
    ends early, and `results` know why."""
    left = []
    try:
        _carry_out_the_runs(results, matchup, plan, loaded, say)
    except (KeyboardInterrupt, StorageFailed):
        # Between two runs. What is stored shows how far it came.
        pass
    finally:
        # All of them: it may have been interrupted while another side's provider was emptied.
        for each in plan.through:
            if each.snapshot.is_fixed:
                continue
            if what := measure.leave_empty(each.provider, say, each.setup.name):
                left.append(f"{each.setup.name}: {what}")
    if not results.failure:
        results.end_matchup(matchup)
    return left


def _carry_out_the_runs(
    results: Results, matchup: int, plan: Plan, loaded: Mapping[str, Collection[str]], say: Say
) -> None:
    for number, place in order(len(plan.sides), plan.rounds):
        side = plan.sides[place - 1]
        say(f"\nRound {number} of {plan.rounds}, side {place}, through {side.provider}")
        turn = Turn(matchup, number, place)
        ending = _run(results, plan, side, turn, loaded[side.provider], say)
        if ending.was_interrupted or results.failure:
            return


def _run(
    results: Results,
    plan: Plan,
    side: Side,
    turn: Turn,
    loaded: Collection[str],
    say: Say,
) -> measure.Ending:
    through = plan.of(side)
    harbor = through.harbor
    began = harbor.look()

    def identify(model: str, earlier: Artifact | None) -> Artifact:
        return harbor.look().artifact(model, began, earlier, [])

    run = results.start_run(
        through.setup, through.snapshot, plan.prompt, plan.output_tokens, drive=through.drive,
        turn=turn,
    )
    return measure.carry_out(
        through.provider,
        results,
        run,
        measure.Plan(
            (side.choice,),
            plan.prompt,
            plan.output_tokens,
            identify=identify,
            loaded=loaded,
            check_host=through.berth.look,
            refresh_is_pending=harbor.refresh_is_pending if plan.has_modelharbor else None,
            is_fixed=through.snapshot.is_fixed,
            copies={},
            refused={},
            leftovers=(),
            others={each.setup.name: each.provider for each in _beside(through, plan.through)},
        ),
        say,
    )


# What is stored of it


class FromCache(StrEnum):
    """Why a load may have found its files in the file cache of the host, which makes it faster than
    one from the SSD."""

    LATER_ROUND = "after the first round"
    SAME_FILES = "another side has read the same files before"
    UNCLEAR = "nobody can tell whether another side has read the same files before"


def may_be_cached(matchup: StoredMatchup, run: StoredRun) -> FromCache | None:
    """About the load of this run of it. None when only the SSD can have had the files."""
    assert run.turn
    if run.turn.round > 1:
        return FromCache.LATER_ROUND
    before = [
        other
        for other in matchup.runs[: matchup.runs.index(run)]
        # One that was skipped has read nothing, and another host has a file cache of its own.
        if any(not test.skip_reason for test in other.tests)
        and not are_apart(_host_of(matchup, other), _host_of(matchup, run))
    ]
    same = [_have_same_files(other, run) for other in before]
    if True in same:
        return FromCache.SAME_FILES
    return FromCache.UNCLEAR if None in same else None


def _host_of(matchup: StoredMatchup, run: StoredRun) -> str | None:
    return matchup.sides[run.turn.side - 1].host if run.turn else None


def _have_same_files(first: StoredRun, second: StoredRun) -> bool | None:
    """None when nobody can tell."""
    if not first.tests or not second.tests:
        return None
    one, other = first.tests[0], second.tests[0]
    if (first.provider, one.choice.model) == (second.provider, other.choice.model):
        return True
    known = [
        (artifact.format, artifact.repository, artifact.quantization, artifact.revision)
        for artifact in (test.artifact or Artifact() for test in (one, other))
    ]
    pairs = list(zip(*known, strict=True))
    if any(None not in pair and pair[0] != pair[1] for pair in pairs):
        return False
    return None if any(None in pair for pair in pairs) else True
