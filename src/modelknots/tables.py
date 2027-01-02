"""The tables that the results are in. They are written as SQLite has them, and are the same in
PostgreSQL but for the names of the types."""

import re
from contextlib import suppress

from modelknots.problems import Problem
from modelknots.storage import NoResults, Storage

LAYOUT = 16
"""Kept with the tables, in a file as its `user_version`. Raise it with every change of them, and
add the way from the one before to `CHANGES`."""
TABLES = (
    """
    CREATE TABLE matchup (
        id INTEGER PRIMARY KEY,
        started TEXT NOT NULL,
        ended TEXT,
        sides TEXT NOT NULL,
        rounds INTEGER NOT NULL,
        prompt_name TEXT NOT NULL,
        prompt_fingerprint TEXT NOT NULL,
        output_tokens INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE run (
        id INTEGER PRIMARY KEY,
        started TEXT NOT NULL,
        ended TEXT,
        provider TEXT NOT NULL,
        provider_type TEXT NOT NULL,
        address TEXT NOT NULL,
        engine TEXT NOT NULL,
        engine_version TEXT,
        prompt_name TEXT NOT NULL,
        prompt_fingerprint TEXT NOT NULL,
        output_tokens INTEGER NOT NULL,
        modelknots_version TEXT NOT NULL,
        ssd_bytes_per_s REAL,
        note TEXT,
        computer TEXT,
        job TEXT,
        ssd_measured INTEGER,
        ssd_unknown_reason TEXT,
        matchup_id INTEGER REFERENCES matchup (id),
        matchup_round INTEGER,
        matchup_side INTEGER
    )
    """,
    """
    CREATE TABLE test (
        id INTEGER PRIMARY KEY,
        run_id INTEGER NOT NULL REFERENCES run (id),
        model TEXT NOT NULL,
        preset TEXT NOT NULL,
        started TEXT NOT NULL,
        ended TEXT,
        load_s REAL,
        error TEXT,
        skip_reason TEXT,
        configuration TEXT,
        configuration_fingerprint TEXT,
        memory_limit_bytes INTEGER,
        alias TEXT,
        source_repository TEXT,
        revision TEXT,
        quantization TEXT,
        format TEXT,
        origin TEXT,
        unknown_reason TEXT,
        was_loaded INTEGER,
        loaded_bytes INTEGER,
        load_bytes_per_s REAL,
        host_before TEXT,
        host_after TEXT,
        memory_used_bytes INTEGER
    )
    """,
    """
    CREATE TABLE sample (
        id INTEGER PRIMARY KEY,
        test_id INTEGER NOT NULL REFERENCES test (id),
        number INTEGER NOT NULL,
        attempt INTEGER NOT NULL,
        load_s REAL,
        first_token_s REAL NOT NULL,
        total_s REAL NOT NULL,
        prompt_tokens INTEGER,
        cached_tokens INTEGER,
        output_tokens INTEGER,
        cache_kept_out TEXT,
        prompt_tokens_per_s REAL,
        generation_tokens_per_s REAL,
        engine_figures TEXT NOT NULL,
        reasoning TEXT NOT NULL,
        text TEXT NOT NULL,
        state TEXT NOT NULL,
        reason TEXT,
        load_within INTEGER NOT NULL DEFAULT 0,
        load_bytes_per_s REAL
    )
    """,
    """
    CREATE TABLE copy (
        id INTEGER PRIMARY KEY,
        test_id INTEGER NOT NULL REFERENCES test (id),
        modelharbor TEXT NOT NULL,
        artifact INTEGER NOT NULL,
        alias TEXT NOT NULL,
        bytes INTEGER,
        tier TEXT NOT NULL,
        tier_before TEXT,
        asked TEXT NOT NULL,
        put_back TEXT,
        taken_off TEXT,
        goes_back_to TEXT NOT NULL,
        brings TEXT NOT NULL,
        request_note TEXT,
        forgotten TEXT,
        copy_s REAL,
        waited_s REAL,
        unknown_reason TEXT
    )
    """,
    """
    CREATE TABLE copied (
        id INTEGER PRIMARY KEY,
        copy_id INTEGER NOT NULL REFERENCES copy (id),
        alias TEXT NOT NULL,
        source_tier TEXT,
        source_role TEXT,
        bytes INTEGER
    )
    """,
    """
    CREATE TABLE figures (
        test_id INTEGER NOT NULL PRIMARY KEY REFERENCES test (id),
        run INTEGER NOT NULL,
        started TIMESTAMP NOT NULL,
        series TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        preset TEXT NOT NULL,
        prompt TEXT NOT NULL,
        prompt_fingerprint TEXT NOT NULL,
        output_tokens INTEGER NOT NULL,
        engine TEXT NOT NULL,
        engine_version TEXT,
        source_repository TEXT,
        quantization TEXT,
        revision TEXT,
        configuration_fingerprint TEXT,
        changes TEXT,
        run_note TEXT,
        outcome TEXT NOT NULL,
        copy TEXT NOT NULL,
        copy_s REAL,
        samples TEXT,
        samples_used INTEGER,
        first_answer TEXT,
        prompt_tokens INTEGER,
        prompt_tokens_per_s REAL,
        generation_tokens_per_s REAL,
        time_to_first_token_s REAL,
        load_s REAL,
        load_from_memory INTEGER,
        load_timed_by_engine INTEGER,
        end_to_end_s REAL,
        end_to_end_without_copy_s REAL,
        end_to_end_is_incomplete INTEGER
    )
    """,
    """
    CREATE TABLE prompt (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        text TEXT NOT NULL,
        stored TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE job (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        provider TEXT NOT NULL,
        models TEXT NOT NULL,
        prompt_id INTEGER NOT NULL REFERENCES prompt (id),
        output_tokens INTEGER NOT NULL,
        note TEXT,
        starts_at TEXT,
        days TEXT,
        latest_end TEXT,
        wait_min INTEGER NOT NULL,
        saved TEXT NOT NULL,
        next_due TEXT
    )
    """,
    """
    CREATE TABLE job_start (
        id INTEGER PRIMARY KEY,
        job TEXT NOT NULL,
        due TEXT NOT NULL,
        run_id INTEGER REFERENCES run (id),
        reason TEXT,
        given_up TEXT
    )
    """,
    """
    CREATE TABLE service (
        id INTEGER PRIMARY KEY,
        computer TEXT NOT NULL,
        zone TEXT NOT NULL,
        started TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE provider (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        type TEXT NOT NULL,
        address TEXT NOT NULL,
        key_env TEXT,
        admin_key_env TEXT,
        skip TEXT NOT NULL,
        modelharbor_engine TEXT,
        ssd_bytes_per_s REAL,
        berth_address TEXT,
        berth_key_env TEXT,
        stored TEXT NOT NULL,
        host TEXT
    )
    """,
)
"""A sample has the number 0 when it is a first answer, and `load_s` is then the load before it. A
test has a `load_s` only for a load after which the first answer never came. With `load_within`, the
load happened within the first answer: `load_s` is then the engine's own time for it, if it reports
one, and the times of the answer hold it too. The speeds never do. `loaded_bytes` is how much each
load of the test read, and `was_loaded` whether the model was loaded when the run began. A load came
from memory when its `load_bytes_per_s` is more than 20% above the run's `ssd_bytes_per_s`, which is
how fast the SSD reads. With `ssd_measured`, ModelHarbor's agent had measured that. Otherwise the
user had set it for the provider, and `ssd_unknown_reason` says why ModelHarbor had none. The speed
of a load and the fingerprint are there for queries: ModelKnots itself calculates them again.
`host_before` and `host_after` are what Berth saw on the host, as JSON. They
are empty without a Berth, and `problem` in them says why nothing could be checked.
`memory_used_bytes` is what the engine measured for the model after its load, so without the memory
that a long prompt takes besides. `note` is what the user wrote about the run, `computer` the name
of the one that ModelKnots ran on, and `job` the one that the run was started for. A `copy` is
stored before ModelHarbor, at the address in `modelharbor`, is asked to make it. Until `put_back`,
when its assigned tier needed no restoring any more, the model may still be assigned to `tier`
instead of `tier_before`. Without a `tier_before` it had no assigned tier: ModelHarbor was asked to
move it to `tier` once, and `put_back` is when it accepted to move it back to `goes_back_to`, or
need not. Until `taken_off`, it may still be on `tier`. `brings` is what came along, as JSON: for
each the `artifact`, `name` and `bytes`, and in `stays` whether ModelHarbor may leave it on `tier`.
When a run ends before `put_back` or `taken_off`, the next one sees to it, so both can be later than
the run.
It finds the request among ModelHarbor's by the `request_note`. Neither matters any more once the
copy is `forgotten`, because the request changed nothing, someone else has decided about the model
since, or the user has dismissed it. `copy_s` is what the transfer took with the check of the files,
on ModelHarbor's clock. It is a part of the end-to-end time, and `unknown_reason` says why it is
empty. `waited_s` is the rest of the time from `asked` until the engine listed the model, and no
part of the end-to-end time.
`copied` has each model that was transferred for a copy, the tested one first and then what came
along, such as its draft model. Its `source_tier` is the one it really came from. A test that found
its model copied for an earlier test of the run has no `copy`.
`figures` has what ModelKnots has calculated for each test, for charts. `figures.py` fills it and
says what is in it. A login for charts may read this table and nothing else, so it holds no answer,
no prompt and no address. **Never drop it to make it again:** the rights to a table go with it, and
the charts would have no access any more. Add a column with `ALTER TABLE`, and empty the table with
`DELETE FROM figures`. The next command then fills it again.
A `job` has in `models` the names as the command `run` takes them, as JSON. `starts_at` is empty for
one that is only started by hand, a date with a time for one that starts once, and a time for one
that starts on certain `days`, such as `mon,thu`. These and `latest_end` go by the clock of the
computer with the service, which stores when a job is `next_due`. A `prompt` never changes, because
that would begin a new series. `job_start` has each time at which a job was due, and the name of the
job, also of one that is gone. Without a `run_id` it is still waiting, unless it was `given_up`. The
`reason` says why there is no run. `service` has one row, for the service that had the jobs last.
A `provider` has what an entry of the config file has. As soon as there is one, those of the config
file do not count any more. `key_env`, `admin_key_env` and `berth_key_env` are the **names** of
environment variables. No key is in any table. `skip` is a list as JSON.
A `matchup` tests one model through several `sides`, which are JSON: for each the `provider`, its
`address`, the `model` and the `preset`. Each side in each round is a run of its own, with the
`matchup_id`, the `matchup_round` and the `matchup_side`, both from 1. Such a run is in no series
and has no `figures`. The `was_loaded` of its test is about the beginning of the matchup. A matchup
that has `ended` without all of its runs was interrupted."""
NAMES = tuple(name for table in TABLES for name in re.findall(r"CREATE TABLE (\w+)", table))
CHANGES = {
    1: (
        "ALTER TABLE sample RENAME TO old_sample",
        """
        CREATE TABLE sample (
            id INTEGER PRIMARY KEY,
            test_id INTEGER NOT NULL REFERENCES test (id),
            number INTEGER NOT NULL,
            attempt INTEGER NOT NULL,
            load_s REAL,
            first_token_s REAL NOT NULL,
            total_s REAL NOT NULL,
            prompt_tokens INTEGER,
            cached_tokens INTEGER,
            output_tokens INTEGER,
            cache_kept_out TEXT,
            prompt_tokens_per_s REAL,
            generation_tokens_per_s REAL,
            engine_figures TEXT NOT NULL,
            reasoning TEXT NOT NULL,
            text TEXT NOT NULL,
            state TEXT NOT NULL,
            reason TEXT
        )
        """,
        """
        INSERT INTO sample (
            id, test_id, number, attempt, load_s, first_token_s, total_s, prompt_tokens,
            cached_tokens, output_tokens, prompt_tokens_per_s, generation_tokens_per_s,
            engine_figures, reasoning, text, state, reason
        )
        SELECT old.id, old.test_id,
            CASE WHEN first_answer THEN 0
                ELSE row_number() OVER (PARTITION BY old.test_id, first_answer ORDER BY old.id)
            END,
            1, CASE WHEN first_answer THEN test.load_s END, first_token_s, total_s, prompt_tokens,
            cached_tokens, old.output_tokens, prompt_tokens_per_s, generation_tokens_per_s,
            engine_figures, reasoning, text,
            CASE WHEN cached_tokens > 0 OR old.output_tokens != run.output_tokens THEN 'invalid'
                ELSE 'unverified' END,
            CASE
                WHEN cached_tokens > 0 THEN printf(
                    '%,d of %,d prompt tokens came from the cache', cached_tokens, prompt_tokens)
                WHEN old.output_tokens != run.output_tokens THEN printf(
                    '%,d tokens came out instead of %,d', old.output_tokens, run.output_tokens)
                ELSE 'it was stored before samples were judged' END
        FROM old_sample AS old
        JOIN test ON test.id = old.test_id
        JOIN run ON run.id = test.run_id
        """,
        "UPDATE test SET load_s = NULL WHERE id IN (SELECT test_id FROM sample WHERE number = 0)",
        "DROP TABLE old_sample",
        "ALTER TABLE test DROP COLUMN end_to_end_s",
    ),
    2: (
        "ALTER TABLE test ADD COLUMN configuration TEXT",
        "ALTER TABLE test ADD COLUMN configuration_fingerprint TEXT",
        "ALTER TABLE test ADD COLUMN memory_limit_bytes INTEGER",
    ),
    3: (
        "ALTER TABLE test ADD COLUMN skip_reason TEXT",
        "ALTER TABLE sample ADD COLUMN load_within INTEGER NOT NULL DEFAULT 0",
    ),
    4: (
        "ALTER TABLE test ADD COLUMN alias TEXT",
        "ALTER TABLE test ADD COLUMN source_repository TEXT",
        "ALTER TABLE test ADD COLUMN revision TEXT",
        "ALTER TABLE test ADD COLUMN quantization TEXT",
        "ALTER TABLE test ADD COLUMN format TEXT",
        "ALTER TABLE test ADD COLUMN origin TEXT",
        "ALTER TABLE test ADD COLUMN unknown_reason TEXT",
    ),
    5: (
        "ALTER TABLE run ADD COLUMN ssd_bytes_per_s REAL",
        "ALTER TABLE test ADD COLUMN was_loaded INTEGER",
        "ALTER TABLE test ADD COLUMN loaded_bytes INTEGER",
        "ALTER TABLE test ADD COLUMN load_bytes_per_s REAL",
        "ALTER TABLE sample ADD COLUMN load_bytes_per_s REAL",
    ),
    6: (
        "ALTER TABLE test ADD COLUMN host_before TEXT",
        "ALTER TABLE test ADD COLUMN host_after TEXT",
    ),
    7: (
        "ALTER TABLE run ADD COLUMN note TEXT",
        "ALTER TABLE test ADD COLUMN memory_used_bytes INTEGER",
    ),
    8: (
        """
        CREATE TABLE copy (
            id INTEGER PRIMARY KEY,
            test_id INTEGER NOT NULL REFERENCES test (id),
            modelharbor TEXT NOT NULL,
            artifact INTEGER NOT NULL,
            alias TEXT NOT NULL,
            bytes INTEGER,
            tier TEXT NOT NULL,
            tier_before TEXT NOT NULL,
            asked TEXT NOT NULL,
            put_back TEXT,
            taken_off TEXT
        )
        """,
    ),
    9: (
        "ALTER TABLE copy RENAME TO old_copy",
        """
        CREATE TABLE copy (
            id INTEGER PRIMARY KEY,
            test_id INTEGER NOT NULL REFERENCES test (id),
            modelharbor TEXT NOT NULL,
            artifact INTEGER NOT NULL,
            alias TEXT NOT NULL,
            bytes INTEGER,
            tier TEXT NOT NULL,
            tier_before TEXT,
            asked TEXT NOT NULL,
            put_back TEXT,
            taken_off TEXT,
            goes_back_to TEXT NOT NULL,
            brings TEXT NOT NULL,
            request_note TEXT,
            forgotten TEXT,
            copy_s REAL,
            waited_s REAL,
            unknown_reason TEXT
        )
        """,
        """
        INSERT INTO copy
        SELECT id, test_id, modelharbor, artifact, alias, bytes, tier, tier_before, asked, put_back,
            taken_off, tier_before, '[]', NULL, NULL, NULL, NULL, NULL
        FROM old_copy
        """,
        "DROP TABLE old_copy",
        """
        CREATE TABLE copied (
            id INTEGER PRIMARY KEY,
            copy_id INTEGER NOT NULL REFERENCES copy (id),
            alias TEXT NOT NULL,
            source_tier TEXT,
            source_role TEXT,
            bytes INTEGER
        )
        """,
    ),
    10: (
        """
        CREATE TABLE figures (
            test_id INTEGER NOT NULL PRIMARY KEY REFERENCES test (id),
            run INTEGER NOT NULL,
            started TIMESTAMP NOT NULL,
            series TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            preset TEXT NOT NULL,
            prompt TEXT NOT NULL,
            prompt_fingerprint TEXT NOT NULL,
            output_tokens INTEGER NOT NULL,
            engine TEXT NOT NULL,
            engine_version TEXT,
            source_repository TEXT,
            quantization TEXT,
            revision TEXT,
            configuration_fingerprint TEXT,
            changes TEXT,
            run_note TEXT,
            outcome TEXT NOT NULL,
            copy TEXT NOT NULL,
            copy_s REAL,
            samples TEXT,
            samples_used INTEGER,
            first_answer TEXT,
            prompt_tokens INTEGER,
            prompt_tokens_per_s REAL,
            generation_tokens_per_s REAL,
            time_to_first_token_s REAL,
            load_s REAL,
            load_from_memory INTEGER,
            load_timed_by_engine INTEGER,
            end_to_end_s REAL,
            end_to_end_without_copy_s REAL,
            end_to_end_is_incomplete INTEGER
        )
        """,
    ),
    11: (
        "ALTER TABLE run ADD COLUMN computer TEXT",
        "ALTER TABLE run ADD COLUMN job TEXT",
        """
        CREATE TABLE prompt (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            text TEXT NOT NULL,
            stored TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE job (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            provider TEXT NOT NULL,
            models TEXT NOT NULL,
            prompt_id INTEGER NOT NULL REFERENCES prompt (id),
            output_tokens INTEGER NOT NULL,
            note TEXT,
            starts_at TEXT,
            days TEXT,
            latest_end TEXT,
            wait_min INTEGER NOT NULL,
            saved TEXT NOT NULL,
            next_due TEXT
        )
        """,
        """
        CREATE TABLE job_start (
            id INTEGER PRIMARY KEY,
            job TEXT NOT NULL,
            due TEXT NOT NULL,
            run_id INTEGER REFERENCES run (id),
            reason TEXT,
            given_up TEXT
        )
        """,
        """
        CREATE TABLE service (
            id INTEGER PRIMARY KEY,
            computer TEXT NOT NULL,
            zone TEXT NOT NULL,
            started TEXT NOT NULL
        )
        """,
    ),
    12: (
        """
        CREATE TABLE provider (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            type TEXT NOT NULL,
            address TEXT NOT NULL,
            key_env TEXT,
            admin_key_env TEXT,
            skip TEXT NOT NULL,
            modelharbor_engine TEXT,
            ssd_bytes_per_s REAL,
            berth_address TEXT,
            berth_key_env TEXT,
            stored TEXT NOT NULL
        )
        """,
    ),
    13: (
        "ALTER TABLE run ADD COLUMN ssd_measured INTEGER",
        "ALTER TABLE run ADD COLUMN ssd_unknown_reason TEXT",
        # Since then a load has to be clearly faster than the SSD to count as one from memory.
        "DELETE FROM figures",
    ),
    14: (
        """
        CREATE TABLE matchup (
            id INTEGER PRIMARY KEY,
            started TEXT NOT NULL,
            ended TEXT,
            sides TEXT NOT NULL,
            rounds INTEGER NOT NULL,
            prompt_name TEXT NOT NULL,
            prompt_fingerprint TEXT NOT NULL,
            output_tokens INTEGER NOT NULL
        )
        """,
        "ALTER TABLE run ADD COLUMN matchup_id INTEGER REFERENCES matchup (id)",
        "ALTER TABLE run ADD COLUMN matchup_round INTEGER",
        "ALTER TABLE run ADD COLUMN matchup_side INTEGER",
    ),
    15: ("ALTER TABLE provider ADD COLUMN host TEXT",),
}
"""What turns tables with this layout into those of the next. These stay as they are when `TABLES`
changes. PostgreSQL has had tables since layout 10, so from there on they have to work in both."""


class _NotKept(Exception):
    pass


def try_to_make(storage: Storage) -> None:
    """Raises why there can be no tables. Otherwise there are none afterwards either."""
    with suppress(_NotKept), storage.changing_tables():
        if storage.layout() is None:
            _make(storage)
        raise _NotKept


def _make(storage: Storage) -> None:
    for table in TABLES:
        storage.change_tables(table)
    storage.set_layout(LAYOUT)


def prepare(storage: Storage, *, create: bool) -> None:
    """Makes the tables where there are none, when it may, and brings older ones up to date."""
    layout = storage.layout()
    if layout is None and not create:
        raise NoResults(storage.where)
    if layout is None or layout in CHANGES:
        with storage.changing_tables():
            # Someone else may have done it since.
            layout = storage.layout()
            if layout is None:
                _make(storage)
                layout = LAYOUT
            while layout in CHANGES:
                for change in CHANGES[layout]:
                    storage.change_tables(change)
                layout += 1
                storage.set_layout(layout)
    if layout > LAYOUT:
        raise Problem(f"{storage.where} was written by a newer ModelKnots")
    if layout != LAYOUT:
        raise Problem(f"{storage.where} is not {storage.KIND}")
