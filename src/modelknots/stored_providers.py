"""The providers that are stored with the results, and which ones count: these or those of the
config file. Never both, because the same name could then mean two things."""

import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime

from modelknots.config import EXAMPLE, BerthConfig, Config, ProviderConfig
from modelknots.lasting import LastingStorage
from modelknots.problems import Problem
from modelknots.storage import Row, Storage


class NoProviders(Problem):
    """Neither in the config file nor with the results."""


class ChangedMeanwhile(Problem):
    """Someone else has changed or removed the provider."""


class StoredProviders:
    """As they are stored, with the results. Of a key, only the name of its variable is."""

    def __init__(self, storage: LastingStorage) -> None:
        self._storage = storage

    def all(self) -> list[ProviderConfig]:
        """In the order in which they were stored."""
        return [_provider(row) for row in self._storage.read("SELECT * FROM provider ORDER BY id")]

    def add_missing(self, providers: Sequence[ProviderConfig]) -> list[str]:
        """All of them or none. One whose name is stored already stays as it is there. Returns the
        names of those that are new."""
        def store(storage: Storage) -> list[str]:
            with storage.one_at_a_time():
                there = {row["name"] for row in storage.execute("SELECT name FROM provider")}
                new = [provider for provider in providers if provider.name not in there]
                for provider in new:
                    storage.insert("provider", storage.number("provider"), _columns(provider))
            return [provider.name for provider in new]

        return self._storage.once(store)

    def find(self, name: str) -> ProviderConfig:
        for provider in self.all():
            if provider.name == name:
                return provider
        raise Problem(f"no provider {name} is stored with the results")

    def change(self, before: ProviderConfig, after: ProviderConfig | None) -> None:
        """Only when it still is as it was `before`. Without `after` it is removed, but not while a
        job uses it. Its runs stay. `Results.change_provider` keeps runs away meanwhile."""
        def store(storage: Storage) -> None:
            with storage.one_at_a_time():
                name = (before.name,)
                rows = storage.execute("SELECT * FROM provider WHERE name = ?", name)
                if not rows or _provider(rows[0]) != before:
                    did = "changed" if rows else "removed"
                    raise ChangedMeanwhile(f"someone else has {did} {before.name} meanwhile")
                if after:
                    # Its name stays, because runs, jobs and series go by it.
                    columns = _columns(replace(after, name=before.name))
                    settings = ", ".join(f"{column} = ?" for column in columns)
                    storage.execute(
                        f"UPDATE provider SET {settings} WHERE name = ?", (*columns.values(), *name)
                    )
                    return
                if users := storage.execute(
                    "SELECT name FROM job WHERE provider = ? ORDER BY name", name
                ):
                    jobs = ", ".join(row["name"] for row in users)
                    raise Problem(f"{before.name} is the provider of {jobs}. Remove that first")
                storage.execute("DELETE FROM provider WHERE name = ?", name)

        self._storage.once(store)

    def check_that_it_is_still(self, provider: ProviderConfig) -> None:
        """For a run that was planned with these settings, which the user has agreed to."""
        stored = self.all()
        is_same = provider in stored if stored else not provider.is_stored
        if not is_same:
            raise Problem(
                f"the settings of {provider.name} have changed since this run was planned. Nothing "
                "was started"
            )


def that_count(settings: Config, stored: Sequence[ProviderConfig], where: str) -> Config:
    """The config with the providers to use. As soon as one is stored `where` the results are, only
    the stored ones are. Raises a problem when there is none at all."""
    if not stored:
        if not settings.providers:
            raise NoProviders(
                f"{settings.where} has no providers yet. Add one, as {EXAMPLE} shows"
            )
        return settings
    left_out = tuple(
        provider.name for provider in settings.providers if provider not in stored
    )
    return replace(settings, providers=tuple(stored), of_providers=where, left_out=left_out)


def _columns(provider: ProviderConfig) -> dict[str, object]:
    return dict(
        name=provider.name,
        type=provider.type,
        address=provider.address,
        host=provider.host,
        key_env=provider.key_env,
        admin_key_env=provider.admin_key_env,
        skip=json.dumps(provider.skip),
        modelharbor_engine=provider.modelharbor_engine,
        ssd_bytes_per_s=provider.ssd_bytes_per_s,
        berth_address=provider.berth and provider.berth.address,
        berth_key_env=provider.berth and provider.berth.key_env,
        stored=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def _provider(row: Row) -> ProviderConfig:
    return ProviderConfig(
        name=row["name"],
        type=row["type"],
        address=row["address"],
        key_env=row["key_env"],
        skip=tuple(json.loads(row["skip"])),
        modelharbor_engine=row["modelharbor_engine"],
        ssd_bytes_per_s=row["ssd_bytes_per_s"],
        berth=(
            BerthConfig(row["berth_address"], row["berth_key_env"])
            if row["berth_address"] else None
        ),
        admin_key_env=row["admin_key_env"],
        host=row["host"],
        is_stored=True,
    )
