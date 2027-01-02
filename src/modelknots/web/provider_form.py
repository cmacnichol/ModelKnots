"""What the user writes into the form of a provider: what is wrong with it, and what to ask before
it is stored."""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256

from modelknots import config, providers
from modelknots.config import THROUGH_BERTH, ProviderConfig
from modelknots.jobs import Job

KEYS = ("key_env", "admin_key_env", "berth_key_env")
FIELDS = (
    "name", "type", "address", "host", *KEYS, "berth_address", "skip", "modelharbor_engine",
    "ssd_read_gb_per_s",
)
NOT_THROUGH_BERTH = ("berth_address", "berth_key_env")
"""What a provider of that type does not take. The admin key is what only that one takes."""
NEEDED = "This is needed"
NOT_SHOWN = "What you wrote is not shown again, because it may be a key"


@dataclass(frozen=True)
class Filled:
    values: Mapping[str, str]
    """What to show in each field again. Nothing that may be a key."""
    mistakes: Mapping[str, str]
    """What is wrong, by the field."""
    provider: ProviderConfig | None
    """None as long as there is a mistake."""


EMPTY = Filled(dict.fromkeys(FIELDS, "") | {"type": next(iter(providers.TYPES))}, {}, None)


def of(provider: ProviderConfig) -> Filled:
    """The form as it is before the user changes anything."""
    speed, berth = provider.ssd_bytes_per_s, provider.berth
    return Filled(
        {
            "name": provider.name,
            "type": provider.type,
            "address": provider.address,
            "host": provider.host or "",
            "key_env": provider.key_env or "",
            "admin_key_env": provider.admin_key_env or "",
            "berth_address": berth.address if berth else "",
            "berth_key_env": berth.key_env if berth else "",
            "skip": "\n".join(provider.skip),
            "modelharbor_engine": provider.modelharbor_engine or "",
            "ssd_read_gb_per_s": f"{speed / 1e9:.12g}" if speed else "",
        },
        {},
        provider,
    )


def read(written: Mapping[str, str], own: Collection[str]) -> Filled:
    """`own` are the variables that ModelKnots has for itself. No provider gets what is in them."""
    values = {name: written.get(name, "").strip() for name in FIELDS}
    is_berth = values["type"] == THROUGH_BERTH
    left_out = NOT_THROUGH_BERTH if is_berth else ("admin_key_env",)
    taken = {name: value for name, value in values.items() if value and name not in left_out}
    needed = ["name", "address"]
    if is_berth:
        needed += ["key_env", "admin_key_env"]
    elif "berth_address" in taken or "berth_key_env" in taken:
        needed += ["berth_address", "berth_key_env"]

    entry: dict[str, object] = {
        name: value for name, value in taken.items() if not name.startswith("berth_")
    }
    entry["skip"] = list(dict.fromkeys(
        line.strip() for line in values["skip"].splitlines() if line.strip()
    ))
    if berth := {
        name.removeprefix("berth_"): value for name, value in taken.items()
        if name.startswith("berth_")
    }:
        entry["berth"] = berth
    wrong = {name: f"This {why}" for name, why in config.mistakes(entry)}
    for name in KEYS:
        variable = taken.get(name, "")
        if name not in wrong and variable.removesuffix("_FILE") in own:
            wrong[name] = "This variable is for ModelKnots itself. No provider gets what is in it"
    if values["type"] not in providers.TYPES:
        wrong["type"] = f"This must be one of: {', '.join(providers.TYPES)}"
    wrong |= {name: NEEDED for name in needed if name not in taken}

    for name in values:
        if _may_be_a_key(name, values[name]):
            values[name] = ""
            if name in wrong:
                wrong[name] += f". {NOT_SHOWN}"
    return Filled(values, wrong, None if wrong else config.provider_of(entry))


def name_is_taken(filled: Filled) -> Filled:
    why = "There is a provider of this name already"
    return replace(filled, mistakes={**filled.mistakes, "name": why}, provider=None)


def _may_be_a_key(name: str, value: str) -> bool:
    if name in KEYS:
        return bool(value) and any(config.mistakes({"key_env": value}))
    # A password, or a key in the part behind the path.
    return name.endswith("address") and bool(re.search(r"[@?#]", value))


def questions(
    before: ProviderConfig | None, after: ProviderConfig, jobs: Sequence[Job]
) -> list[str]:
    """What the user has to agree to first."""
    asked = []
    is_elsewhere = before is None or before.address != after.address
    if before and is_elsewhere:
        asked += _goes_to(after.address, after.key_env, after.admin_key_env)
    if before and before.berth and after.berth and before.berth.address != after.berth.address:
        asked += _goes_to(f"the Berth at {after.berth.address}", after.berth.key_env)
    if is_elsewhere and (named := with_set_times(jobs, [after.name])):
        asked.append(
            f"These jobs have set times: {', '.join(named)}. When one is due, it unloads every "
            f"model at {after.address} without asking."
        )
    return asked


def _goes_to(address: str, *variables: str | None) -> list[str]:
    named = [variable for variable in variables if variable]
    if not named:
        return []
    keys = "key" if len(named) == 1 else "keys"
    return [f"The {keys} in {' and '.join(named)} will be sent to {address}."]


def with_set_times(jobs: Sequence[Job], names: Collection[str]) -> list[str]:
    """The jobs of these providers that the service will still start by itself."""
    now = datetime.now(UTC)
    return [
        job.name for job in jobs
        if job.provider in names and job.schedule and job.schedule.after(now)
    ]


def mark(*what: object) -> str:
    """The same for the same settings only. So a page can tell what the user saw on the one
    before."""
    return sha256(repr(what).encode()).hexdigest()
