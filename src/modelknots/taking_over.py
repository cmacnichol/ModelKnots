"""Takes the results of a file over into the database, so that the history does not begin anew. The
providers that are stored there come along, because the runs were made through them. The SQL for the
database is PostgreSQL's own, because nothing is taken over into a file."""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from itertools import batched
from pathlib import Path
from typing import Any

from modelknots.config import PostgresConfig
from modelknots.problems import Problem
from modelknots.results import Results
from modelknots.storage import FileStorage, Row, Storage, StorageFailed, insertion

PARTS = {
    "test": ("run_id", "run"),
    "sample": ("test_id", "test"),
    "copy": ("test_id", "test"),
    "copied": ("copy_id", "copy"),
}
"""What belongs to a run: the column of each table that names what it is a part of, and in which
table that is. That one comes first. `figures` is calculated anew afterwards. A matchup is no part
of a run but holds several, so `_take_matchups` sees to it before them."""
IDENTITY = (
    "started", "provider", "address", "prompt_fingerprint", "output_tokens", "modelknots_version"
)
"""What a run is recognised by. It never changes after its start."""
ROWS = 500
"""In one statement. PostgreSQL takes 65,535 values, and each statement takes its way to the
server."""


@dataclass(frozen=True)
class Taken:
    """What became of the runs of a file. Each has its number there and the one in the database."""

    new: Mapping[int, int]
    known: Mapping[int, int]
    """Those that the database had already. They stay as they are there."""
    cut_off: Sequence[int]
    """Those of them that have ended in the file since, but not in the database."""
    matchups: Mapping[int, int] = field(default_factory=dict)
    """Those of the new runs, in the same way."""
    new_providers: Sequence[str] = ()
    known_providers: Sequence[str] = ()
    """The names that the database had already. Its providers stay as they are."""


def take_over(file: Path, database: PostgresConfig) -> Taken:
    """All of it or nothing. Only what the database does not have yet, and the file is only read."""
    with closing(_read(file)) as old:
        runs = old.execute("SELECT * FROM run ORDER BY id")
        providers = old.execute("SELECT * FROM provider ORDER BY id")
        if not runs and not providers:
            raise Problem(f"there is no run in {old.where} yet")
        # Only here, because its driver is optional.
        from modelknots.postgresql import PostgresStorage

        with closing(PostgresStorage(database)) as new, new.all_or_nothing():
            Results(new, create=True)  # Makes the tables or brings them up to date.
            taken = _take(runs, old, new)
            added, known = _take_providers(providers, new)
            return replace(taken, new_providers=added, known_providers=known)


def _read(file: Path) -> FileStorage:
    """What is in the file, in memory and with the tables of today."""
    try:
        with closing(FileStorage(file, create=False)) as original:
            # From the first reading until it is closed, no run can begin, go on or end.
            original.execute("BEGIN")
            original.layout()
            if others := original.runs_of_others():
                raise Problem(
                    f"run {others[0]} in {original.where} is still going on, or another window "
                    "takes care of what it left. Nothing was taken over"
                )
            copy = original.in_memory()
    except StorageFailed as failure:
        raise Problem(f"{file.as_posix()} cannot be read ({failure.why})") from None
    Results(copy, create=False)  # Brings the tables up to date.
    return copy


def _take(runs: Sequence[Row], old: Storage, new: Storage) -> Taken:
    # Until this is over, no other run begins, and nobody else takes the same runs over. Those that
    # are going on can still store their results.
    new.execute("LOCK TABLE run IN SHARE ROW EXCLUSIVE MODE")
    there = new.execute(f"SELECT id, ended, matchup_id, {', '.join(IDENTITY)} FROM run ORDER BY id")
    known = _known(runs, there)
    missing = [run for run in runs if run["id"] not in known]
    without_end = {run["id"] for run in there if not run["ended"]}
    cut_off = [run["id"] for run in runs if run["ended"] and known.get(run["id"]) in without_end]
    if not missing:
        return Taken({}, known, cut_off)
    if there:
        after = max(run["id"] for run in there) + 1
        numbers = {run["id"]: number for number, run in enumerate(missing, after)}
    else:
        numbers = {run["id"]: run["id"] for run in missing}
    of_known = {run["id"]: run["matchup_id"] for run in there}
    matchups, new_matchups = _take_matchups(
        missing,
        # One of which only some of the runs are there goes on with the others.
        {
            run["matchup_id"]: of_known[known[run["id"]]]
            for run in runs
            if run["matchup_id"] and run["id"] in known
        },
        old,
        new,
    )
    _insert(new, "run", [
        dict(run) | {"id": numbers[run["id"]], "matchup_id": matchups.get(run["matchup_id"])}
        for run in missing
    ])

    found = {"run": numbers}
    for table, (column, whole) in PARTS.items():
        rows = [
            dict(row)
            for row in old.execute(f"SELECT * FROM {table} ORDER BY id")
            if row[column] in found[whole]
        ]
        found[table] = _numbered(new, table, rows)
        _insert(new, table, [
            row | {"id": found[table][row["id"]], column: found[whole][row[column]]}
            for row in rows
        ])
    # Unlike `nextval`, this is undone too when something fails.
    new.execute(f"ALTER TABLE run ALTER COLUMN id RESTART WITH {max(numbers.values()) + 1}")
    return Taken(numbers, known, cut_off, new_matchups)


def _numbered(new: Storage, table: str, rows: Sequence[Mapping[str, Any]]) -> dict[int, int]:
    """The number that each gets. They are taken from the counter, because a run that is going on
    takes some too."""
    free = new.execute(
        "SELECT nextval(pg_get_serial_sequence(?, 'id')) AS id FROM generate_series(1, ?)",
        (table, len(rows)),
    )
    return {row["id"]: number["id"] for row, number in zip(rows, free, strict=True)}


def _take_matchups(
    missing: Sequence[Row], known: Mapping[int, int], old: Storage, new: Storage
) -> tuple[dict[int, int], dict[int, int]]:
    """The number in the database of each matchup that the `missing` runs are part of, and of those
    alone that were not there. `known` are the others."""
    wanted = {run["matchup_id"] for run in missing if run["matchup_id"]} - set(known)
    rows = [
        dict(row)
        for row in old.execute("SELECT * FROM matchup ORDER BY id")
        if row["id"] in wanted
    ]
    numbers = _numbered(new, "matchup", rows)
    _insert(new, "matchup", [row | {"id": numbers[row["id"]]} for row in rows])
    return {**known, **numbers}, numbers


def _take_providers(providers: Sequence[Row], new: Storage) -> tuple[list[str], list[str]]:
    """The names of those that are new there, and of those that it had already."""
    new.execute("LOCK TABLE provider IN SHARE ROW EXCLUSIVE MODE")
    there = {row["name"] for row in new.execute("SELECT name FROM provider")}
    missing = [row for row in providers if row["name"] not in there]
    for row in missing:
        new.insert("provider", new.number("provider"), {
            name: value for name, value in dict(row).items() if name != "id"
        })
    known = [row["name"] for row in providers if row["name"] in there]
    return [row["name"] for row in missing], known


def _known(runs: Iterable[Row], there: Iterable[Row]) -> dict[int, int]:
    """Two runs that began in the same second count as two."""
    left: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for run in there:
        left[_identity(run)].append(run["id"])
    known = {}
    for run in runs:
        if numbers := left[_identity(run)]:
            known[run["id"]] = numbers.pop(0)
    return known


def _identity(run: Row) -> tuple[object, ...]:
    return tuple(run[column] for column in IDENTITY)


def _insert(new: Storage, table: str, rows: Sequence[Mapping[str, Any]]) -> None:
    for some in batched(rows, ROWS):
        names = tuple(some[0])
        new.execute(
            insertion(table, names, len(some)), [row[name] for row in some for name in names]
        )
