"""What is stored of each test for charts."""

import random
import re
import threading
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from keeping import (
    DATABASE,
    FILE,
    SERVER,
    login_for_charts,
    on_the_server,
    only_in_postgresql,
    opened,
    place,
)
from past import (
    CONFIGURATION,
    GEMMA,
    INVALID,
    NEW,
    OLD,
    QWEN,
    UNVERIFIED,
    VALID,
    Past,
    artifact,
    failed,
    past_run,
    seen,
    skipped,
    with_notes,
    with_settings,
)

from modelknots import cli, comparing, figures, results, tables
from modelknots.comparing import Entry
from modelknots.modelharbor import Copied, CopiedModel
from modelknots.results import Results
from modelknots.storage import FileStorage

BUSY = "The host was busy"
COPIED = Copied((CopiedModel("qwen3-30b", "nas", "ready", 17 * 10**9),), 60.5, 12.25, None)
UNTIMED = Copied(COPIED.models, None, None, "ModelHarbor did not answer")
OF_RESULTS = ("prompt_tokens_per_s", "generation_tokens_per_s", "time_to_first_token_s", "load_s",
              "end_to_end_s", "end_to_end_without_copy_s")


@pytest.fixture
def charted(tmp_path):
    """The rows as they are, one for each test."""

    def charted() -> list[SimpleNamespace]:
        with opened(tmp_path) as db:
            found = db.execute("SELECT * FROM figures ORDER BY test_id")
            names = [column[0] for column in found.description]
            return [SimpleNamespace(**dict(zip(names, row, strict=True))) for row in found]

    return charted


@pytest.fixture
def figures_of(run, charted) -> Callable[..., list[SimpleNamespace]]:
    """Of a run with these tests, once a command has looked at it."""

    def figures_of(*tests: Past, **how) -> list[SimpleNamespace]:
        past_run(*tests, **how)
        assert run("show").code == 0
        return charted()[-max(len(tests), 1) :]

    return figures_of


@pytest.fixture
def change(tmp_path):
    def change(what: str, *values) -> None:
        with opened(tmp_path) as db:
            db.execute(what, values)

    return change


# What a test was carried out with


def test_each_test_has_one_row_with_what_it_was_carried_out_with(run, charted, stored):
    past_run(Past(), Past(GEMMA, preset="fast", artifact=None, configuration=None))
    past_run(version=None, output_tokens=256)
    run("show")

    first, second, third = charted()

    assert [row.test_id for row in (first, second, third)] == [1, 2, 3]
    assert [row.run for row in (first, second, third)] == [1, 1, 2]
    assert (first.provider, first.engine, first.engine_version) == ("studio", "oMLX", "0.8.9")
    assert (first.model, first.preset) == (QWEN, "default")
    assert (first.source_repository, first.quantization, first.revision) == (
        "mlx-community/Qwen3-30B-4bit", "4bit", OLD
    )
    assert (first.prompt, first.output_tokens) == ("night.txt", 512)
    [(fingerprint,)] = stored("SELECT prompt_fingerprint FROM run WHERE id = 1")
    assert first.prompt_fingerprint == fingerprint
    assert first.configuration_fingerprint == CONFIGURATION.fingerprint
    assert (second.model, second.preset) == (GEMMA, "fast")
    assert (second.source_repository, second.quantization, second.revision) == (None,) * 3
    assert second.configuration_fingerprint is None
    assert (third.engine_version, third.output_tokens) == (None, 256)


def test_its_time_is_when_the_test_itself_began(run, charted, monkeypatch):
    times = iter(f"2026-12-25T12:00:{second:02}+00:00" for second in range(60))
    monkeypatch.setattr(results, "_now", lambda: next(times))
    past_run(Past(), Past(GEMMA))
    run("show")

    began = [row.started for row in charted()]

    if SERVER:
        assert began == [datetime(2026, 12, 25, 12, 0, second, tzinfo=UTC) for second in (1, 3)]
    else:
        assert began == ["2026-12-25T12:00:01+00:00", "2026-12-25T12:00:03+00:00"]


# The figures


@pytest.mark.parametrize(
    ("test", "first_token_s"),
    [
        (Past(reading_s=(0.71, 0.31, 0.47, 0.39), writing_s=(1.13, 1.07, 0.93, 1.01)), 0.39),
        (
            Past(
                reading_s=(0.71, 0.31, 0.47, 0.39), writing_s=(1.13, 1.07, 0.93, 1.01),
                verdicts=(VALID, VALID, INVALID, VALID),
            ),
            0.35,
        ),
        (Past(load_s=2.345, prompt_tokens=15_760, verdicts=(UNVERIFIED,) * 4), 0.5),
        (
            Past(
                preset="fast", holds_load=True, load_s=1.25, figures={"load_s": 1.25},
                reading_s=(1.95, 0.31, 0.47, 0.39),
            ),
            0.39,
        ),
    ],
    ids=["three samples", "two samples", "unverified", "the engine's load"],
)
def test_the_figures_are_those_of_show_and_series(run, figures_of, test, first_token_s):
    [row] = figures_of(test)
    assert row.time_to_first_token_s == pytest.approx(first_token_s)

    shown, series = run("show"), run("series", row.series)

    speeds = [
        f"{row.prompt_tokens_per_s:,.1f}",
        f"{row.generation_tokens_per_s:,.1f}",
        f"{row.time_to_first_token_s:,.2f} s",
    ]
    load, total = f"{row.load_s:,.2f} s", f"{row.end_to_end_s:,.2f} s"
    whose = " by oMLX" * row.load_timed_by_engine
    [line] = [line for line in series.out.splitlines() if re.match(r" +1 +\d{4}-", line)]
    assert " ".join(line.split()[3:]).startswith(
        " ".join([f"{row.prompt_tokens:,}", *speeds, f"{load}{whose}", total])
    )
    for head, speed in zip(("Prompt tokens/s", "Generation tokens/s"), speeds, strict=False):
        cells = shown.line(head).removeprefix(head).replace("not measured", "none").split()
        # Behind the one of the first answer.
        assert cells[1] == speed
    assert shown.line("End to end").startswith(f"End to end {total}")
    assert shown.line("Load").startswith(f"Load {load}")
    assert row.samples_used == sum(verdict in (VALID, UNVERIFIED) for verdict in test.verdicts[1:])
    assert (row.outcome, row.samples) == ("tested", test.verdicts[1].state)


def test_tests_that_failed_or_were_skipped_say_so_and_have_no_figures(figures_of):
    partly = Past(
        "Phi-5", reading_s=(0.7, 0.5), writing_s=(1, 1), verdicts=(VALID, VALID), error="gone"
    )

    for row, outcome in zip(
        figures_of(failed(load_s=2), skipped(GEMMA), partly), ("failed", "skipped", "failed"),
        strict=True,
    ):
        assert row.outcome == outcome
        assert (row.samples, row.samples_used, row.first_answer) == (None,) * 3
        assert [getattr(row, name) for name in OF_RESULTS] == [None] * len(OF_RESULTS)


def test_invalid_and_unverified_tests_say_so(figures_of):
    wrong, doubtful, first_wrong = figures_of(
        Past(verdicts=(INVALID,) * 4),
        Past(GEMMA, verdicts=(UNVERIFIED,) * 4),
        Past("Phi-5", verdicts=(INVALID, VALID, INVALID, INVALID)),
    )

    assert {row.outcome for row in (wrong, doubtful, first_wrong)} == {"tested"}
    assert (wrong.samples, wrong.samples_used, wrong.first_answer) == ("invalid", 0, "invalid")
    assert [getattr(wrong, name) for name in OF_RESULTS] == [None] * len(OF_RESULTS)
    assert (doubtful.samples, doubtful.first_answer) == ("unverified", "unverified")
    assert doubtful.samples_used == 3 and doubtful.end_to_end_s == pytest.approx(3.3)
    assert (first_wrong.samples, first_wrong.samples_used) == ("valid", 1)
    assert first_wrong.first_answer == "invalid" and first_wrong.time_to_first_token_s == 0.5
    assert (first_wrong.load_s, first_wrong.end_to_end_s) == (None, None)


def test_what_was_not_measured_is_missing_and_not_zero(figures_of):
    untold, unloaded = figures_of(
        Past(output_tokens=None, prompt_tokens=None, verdicts=(UNVERIFIED,) * 4),
        Past(GEMMA, load_s=None),
    )

    assert (untold.prompt_tokens, untold.prompt_tokens_per_s) == (None, None)
    assert untold.generation_tokens_per_s is None and untold.time_to_first_token_s == 0.5
    assert (unloaded.load_s, unloaded.load_from_memory, unloaded.load_timed_by_engine) == (
        None, None, None
    )
    assert (unloaded.end_to_end_s, unloaded.end_to_end_without_copy_s) == (None, None)
    assert unloaded.end_to_end_is_incomplete is None


def test_a_load_from_memory_is_told_apart(run, charted):
    past_run(Past(), Past(GEMMA, load_s=0.25))  # 3 GB, at 12 GB per second
    past_run(Past(load_s=0.25), ssd_bytes_per_s=None)
    past_run(Past(preset="fast", holds_load=True, load_s=1.25, figures={"load_s": 1.25}))
    run("show")

    rows = charted()

    assert [row.load_s for row in rows] == [1.5, 0.25, 0.25, 1.25]
    assert [row.load_from_memory for row in rows] == [0, 1, None, 0]
    assert [row.load_timed_by_engine for row in rows] == [0, 0, 0, 1]


def test_end_to_end_times_say_whether_they_hold_a_copy(figures_of):
    copied, later, local = figures_of(
        Past(copy=COPIED, artifact=artifact(alias="qwen3-30b")), Past(preset="fast"),
        Past(GEMMA, artifact=artifact("someone/Gemma-4", alias="gemma")),
    )
    [unknown] = figures_of(Past(copy=UNTIMED))

    assert [row.copy for row in (copied, later, local, unknown)] == [
        "for this test", "for an earlier test", "none", "for this test"
    ]
    assert [row.copy_s for row in (copied, later, local, unknown)] == [60.5, None, None, None]
    assert copied.end_to_end_s == pytest.approx(63.8)
    assert copied.end_to_end_without_copy_s == pytest.approx(3.3)
    for row in (later, local, unknown):
        assert row.end_to_end_s == row.end_to_end_without_copy_s == pytest.approx(3.3)
    assert [row.end_to_end_is_incomplete for row in (copied, later, local, unknown)] == [0, 0, 0, 1]


def test_the_copy_of_a_failed_test_is_kept_because_later_ones_lack_it(figures_of):
    [row] = figures_of(failed(copy=COPIED))

    assert (row.outcome, row.copy, row.copy_s, row.end_to_end_s) == (
        "failed", "for this test", 60.5, None
    )


# Its series and what changed


def test_a_series_has_the_name_of_its_first_test_and_each_test_what_changed(run, charted):
    past_run(Past(), Past(preset="fast"))
    past_run(version="0.9.0")
    past_run(skipped(), version="0.9.1")
    past_run(
        Past(artifact=artifact(revision=NEW),
             configuration=with_settings(model={"max_context_window": 131072})),
        version="0.9.1",
    )
    past_run(output_tokens=256)
    run("show")

    rows = charted()

    of_first = f"1/{QWEN}"
    assert [row.series for row in rows] == [
        of_first, f"{of_first}:fast", of_first, of_first, of_first, f"5/{QWEN}"
    ]
    assert [row.changes for row in rows] == [
        None,
        None,
        "engine version from 0.8.9 to 0.9.0",
        None,
        "engine version from 0.9.0 to 0.9.1\n"
        f"revision from {OLD[:12]} to {NEW[:12]}\n"
        "max_context_window from 65536 to 131072",
        None,
    ]
    shown = run("series", of_first)
    changes = [line.split("Change: ")[1] for line in shown.out.splitlines() if "Change: " in line]
    assert changes == "\n".join(filter(None, (row.changes for row in rows))).splitlines()


@pytest.mark.parametrize(
    ("device", "said"),
    [
        ("RPC0[192.0.2.7:50052]", "device changed"),
        ("RPC0[db-01.example.lan:50052]", "device changed"),
        ("RPC0[2001:db8::a7]", "device changed"),
        ("192.0.2.7", "device changed"),
        ("http://db-01.example.lan", "device changed"),
        ("Metal 1.2.3, Qwen3:4b", "device from CPU to Metal 1.2.3, Qwen3:4b"),
    ],
)
def test_a_change_never_names_an_address(run, charted, device, said):
    for value in ("CPU", device, "CPU"):
        past_run(Past(configuration=with_settings(model={"device": value})))
    run("show")

    _, there, back = (row.changes for row in charted())

    assert there == said
    assert (back == "device changed") == (there == "device changed")


def test_the_address_of_the_provider_is_not_named_but_a_long_version_is(run, charted):
    past_run()
    past_run(address="http://192.0.2.20:8000", version="0.9.0.1")
    run("show")

    assert charted()[1].changes == "address changed\nengine version from 0.8.9 to 0.9.0.1"


def test_a_load_that_took_no_time_has_no_speed(run, charted):
    past_run(Past(load_s=0))
    with closing(Results(place(), create=False)) as store:
        # As when the first answer never came.
        store.set_load(1, 0)
        store.set_loaded_bytes(1, 3_000_000_000)

    assert run("show").code == 0
    assert (charted()[0].load_s, charted()[0].load_from_memory) == (0, None)


def test_a_new_test_can_join_two_series(run, charted):
    past_run(Past("Old-name", artifact=None))
    past_run()
    run("show")
    assert [row.series for row in charted()] == ["1/Old-name", f"2/{QWEN}"]

    past_run(Past("Old-name"))
    run("show")

    rows = charted()
    assert [row.series for row in rows] == ["1/Old-name"] * 3
    assert [row.changes for row in rows] == [
        None,
        f"name in the engine from Old-name to {QWEN}",
        f"name in the engine from {QWEN} to Old-name",
    ]


def test_each_test_is_in_the_series_that_the_command_shows_for_it(run, charted):
    past_run(Past("A-copy"), Past())
    past_run(Past("A-copy"), Past())
    past_run()
    past_run(Past(artifact=artifact("someone/Qwen3-30B-4bit")))
    past_run(Past(artifact=None), provider="laptop")
    run("show")

    rows = charted()

    assert [row.series for row in rows] == [
        "1/A-copy", f"1/{QWEN}", "1/A-copy", f"1/{QWEN}", f"1/{QWEN}", f"4/{QWEN}", f"5/{QWEN}"
    ]
    for row in rows:
        shown = run("series", f"{row.run}/{row.model}").out
        assert shown == run("series", row.series).out.replace(
            f"Series    {row.series.split('/')[1]},", f"Series    {row.model},"
        )
        runs = re.findall(r"^ +(\d+)  \d{4}-", shown, re.MULTILINE)
        assert {str(one.run) for one in rows if one.series == row.series} <= set(runs)


def test_a_change_is_since_the_test_before_it_in_the_same_series_of_the_table(run, charted):
    past_run(Past("A-copy"), Past())
    past_run(Past("A-copy"), version="0.9.0")
    past_run(version="0.9.0")
    run("show")

    # `series` also has the test of run 2 between those two, and names the change there.
    assert [(row.series, row.changes) for row in charted()] == [
        ("1/A-copy", None),
        (f"1/{QWEN}", None),
        ("1/A-copy", "engine version from 0.8.9 to 0.9.0"),
        (f"1/{QWEN}", "engine version from 0.8.9 to 0.9.0"),
    ]


def test_notes_about_the_configuration_that_come_and_go_are_changes(run, charted):
    slow, asked = "a part was read from the SSD", "http://192.0.2.20/x did not answer"
    past_run(skipped())
    past_run(Past(configuration=with_notes("known from the start")))
    past_run(Past(configuration=with_notes("known from the start", slow, asked)))
    past_run(Past(configuration=with_notes("known from the start", slow, asked)))
    past_run(Past(configuration=with_notes("known from the start")))
    run("show")

    assert [row.changes for row in charted()] == [
        None, None, f"note: {slow}\na new note", None, f"no longer: {slow}\na note is gone"
    ]
    shown = run("series", QWEN).out
    assert f"Note: {slow}" in shown and f"No longer: {slow}" in shown


def test_what_another_provider_calls_by_this_name_makes_no_series(run, charted):
    past_run(Past("local-model", artifact=None))
    past_run(Past("local-model"), provider="laptop")
    past_run()
    run("show")

    assert [row.series for row in charted()] == ["1/local-model", "2/local-model", f"3/{QWEN}"]
    assert run("series", "1/local-model").under("Model") == [
        "goes by its name in oMLX, local-model"
    ]


def test_all_series_together_are_those_that_are_found_one_by_one():
    """With every kind of thing that a series goes by, in any order."""
    chance = random.Random(25)
    sources = (
        None, artifact(), artifact("someone/Other"), artifact(quantization=None), artifact("x/Y")
    )
    for _ in range(40):
        engine = chance.choice(("omlx", "omlx", "llama-server"))
        presets = ("default", "fast") if engine == "omlx" else ("default",)
        choices = [(name, preset) for name in "ABC" for preset in presets]
        past_run(
            *(
                Past(name, preset=preset, artifact=chance.choice(sources))
                for name, preset in chance.sample(choices, chance.randint(1, 3))
            ),
            provider=chance.choice(("studio", "laptop")),
            provider_type=engine,
            output_tokens=chance.choice((512, 512, 256)),
        )
    with closing(Results(place(), create=False)) as store:
        entries = [Entry(run, test) for run in store.read_all() for test in run.tests]

    def alone(entry: Entry) -> list[int]:
        return [each.test.id for each in comparing.series(entry, entries).tests]

    together = comparing.every_series(entries)

    assert sorted(entry.test.id for own in together for entry in own) == [
        entry.test.id for entry in entries
    ]
    for own in together:
        assert all(alone(entry) == alone(own[0]) for entry in own)
        assert {entry.test.id for entry in own} <= set(alone(own[0]))
        assert own == [entry for entry in entries if entry in own]
    assert len({tuple(alone(own[0])) for own in together}) == len(together)


# When they are stored


def test_a_run_stores_them_at_its_end(start, omlx, charted):
    assert start(models=("Qwen3-30B-4bit", "Gemma-4"), model=None).code == 0

    qwen, gemma = charted()

    assert (qwen.model, gemma.model) == ("Qwen3-30B-4bit", "Gemma-4")
    assert qwen.outcome == gemma.outcome == "tested" and qwen.end_to_end_s > 0


@pytest.mark.parametrize("times", [1, 2])
def test_a_run_that_is_interrupted_stores_them_too(start, omlx, charted, monkeypatch, times):
    left = [KeyboardInterrupt] * times

    def interrupt(path):
        if left and ("chat" in path or len(left) < times):
            raise left.pop()

    real = cli.providers.connect

    def connect(setup):
        provider = real(setup)
        for name in ("answer", "look"):
            own = getattr(provider, name)

            def call(*arguments, own=own, name=name, **how):
                interrupt("chat" if name == "answer" else name)
                return own(*arguments, **how)

            monkeypatch.setattr(provider, name, call, raising=False)
        return provider

    monkeypatch.setattr(cli.providers, "connect", connect)
    result = start(models=("Qwen3-30B-4bit", "Gemma-4"), model=None)

    assert result.code == 1 and not left
    rows = charted()
    assert rows[0].outcome == "failed"
    assert [row.outcome for row in rows[1:]] == ["skipped"]


@pytest.mark.parametrize(
    "command", [("show",), ("series", QWEN), ("compare", f"1/{QWEN}", f"2/{QWEN}")]
)
def test_every_command_that_reads_results_adds_missing_ones(run, charted, change, command):
    past_run()
    past_run()
    assert charted() == []
    assert run(*command).err == ""
    before = charted()
    assert [row.run for row in before] == [1, 2]

    change("DELETE FROM figures WHERE run = ?", 1)
    run(*command)

    assert charted() == before


def test_reading_results_calculates_nothing_when_none_are_missing(run, charted, change):
    past_run()
    run("show")
    change("UPDATE figures SET load_s = ?", 99)

    run("show")

    assert charted()[0].load_s == 99


def test_a_later_note_changes_them_and_an_empty_one_removes_it(run, charted):
    past_run(Past(), Past(GEMMA))
    past_run()

    run("note", "1", BUSY)
    assert [row.run_note for row in charted()] == [BUSY, BUSY, None]
    run("note", "1", "")
    assert [row.run_note for row in charted()] == [None] * 3


def test_a_later_verdict_changes_them(figures_of, run, charted, change):
    assert figures_of()[0].samples == "valid"
    change("UPDATE sample SET state = 'unverified', reason = 'nobody could tell'")

    run("note", "1", BUSY)

    assert (charted()[0].samples, charted()[0].first_answer) == ("unverified",) * 2


def test_a_test_that_may_still_be_going_on_has_none_yet(run, charted, change):
    past_run(Past(), Past(GEMMA), ended=False)
    change("UPDATE test SET ended = NULL WHERE id = 2")

    run("show")
    assert [row.model for row in charted()] == [QWEN]
    past_run(Past("Phi-5"), provider="laptop")
    run("note", "1", BUSY)
    assert [row.model for row in charted()] == [QWEN, "Phi-5"]

    # Another run of its provider means that this one was stopped.
    past_run(Past("Phi-5"))
    run("show")

    assert [(row.model, row.outcome) for row in charted()] == [
        (QWEN, "tested"), (GEMMA, "failed"), ("Phi-5", "tested"), ("Phi-5", "tested")
    ]


def test_a_run_has_not_been_stopped_while_another_modelknots_has_its_lock(run, charted, change):
    """As when two computers have a provider of the same name."""
    past_run(Past(), Past(GEMMA), ended=False)
    change("UPDATE test SET ended = NULL WHERE id = 2")
    past_run(Past("Phi-5"))

    with closing(FileStorage(FILE, create=False) if not SERVER else on_the_server(DATABASE)) as its:
        if SERVER:
            its.execute("SELECT pg_advisory_lock(%s, 1)", (0x4D4B4E54,))
        else:
            assert its.lock(1)
        run("show")
        assert [row.model for row in charted()] == [QWEN, "Phi-5"]
        with closing(Results(place(), create=False)) as store:
            assert not store.lacks_figures()

    run("show")
    assert [row.outcome for row in charted()] == ["tested", "failed", "tested"]


def test_two_at_once_leave_the_newer_ones(run, charted, monkeypatch):
    """The one that has read the results first must not be the last to write."""
    past_run()
    has_read, may_write = threading.Event(), threading.Event()
    real = figures._of_all

    def slowly(runs):
        found = real(runs)
        if not has_read.is_set():
            has_read.set()
            may_write.wait(5)
        return found

    monkeypatch.setattr(figures, "_of_all", slowly)
    problems = []

    def older():
        with closing(Results(place(), create=False)) as store:
            problems.append(figures.bring_up_to_date(store))

    def newer():
        with closing(Results(place(), create=False)) as store:
            store.set_note(1, BUSY)
            problems.append(figures.bring_up_to_date(store))

    first, second = threading.Thread(target=older), threading.Thread(target=newer)
    first.start()
    assert has_read.wait(5)
    second.start()
    second.join(0.5)
    may_write.set()
    first.join()
    second.join()

    assert problems == [None, None]
    assert charted()[0].run_note == BUSY


def test_many_tests_take_no_more_statements_than_a_few(run, monkeypatch):
    """Each takes its time when the server is on another computer."""
    if SERVER:
        from modelknots.postgresql import PostgresStorage as Storage
    else:
        from modelknots.storage import FileStorage as Storage
    said = []
    real = Storage.execute

    def execute(storage, statement, values=()):
        said.append(statement)
        return real(storage, statement, values)

    monkeypatch.setattr(Storage, "execute", execute)
    counts = []
    for more in (1, 20):
        for _ in range(more):
            past_run(Past(copy=COPIED), Past(GEMMA), Past("Phi-5"))
        with closing(Results(place(), create=False)) as store:
            said.clear()
            assert figures.bring_up_to_date(store) is None
            counts.append(len(said))

    assert counts[0] == counts[1] < 20


# Older results


def test_older_tests_get_theirs_after_an_update(run, charted, monkeypatch):
    with monkeypatch.context() as earlier:
        earlier.setattr(tables, "LAYOUT", 10)
        earlier.setattr(tables, "TABLES", [
            table for table in tables.TABLES if "CREATE TABLE figures" not in table
        ])
        earlier.setattr(tables, "CHANGES", {
            layout: change for layout, change in tables.CHANGES.items() if layout < 10
        })
        past_run(Past(), failed(GEMMA))
        past_run(version="0.9.0")
    with pytest.raises(Exception, match="figures"):
        charted()

    shown = run("show", "1")

    assert (shown.code, shown.err) == (0, "")
    assert [(row.run, row.model, row.outcome, row.changes) for row in charted()] == [
        (1, QWEN, "tested", None),
        (1, GEMMA, "failed", None),
        (2, QWEN, "tested", "engine version from 0.8.9 to 0.9.0"),
    ]


def test_the_table_is_the_same_whether_new_or_added(run, charted):
    def columns(statement: str) -> list[str]:
        return " ".join(statement.split()).split(", ")

    [new] = [table for table in tables.TABLES if "CREATE TABLE figures" in table]
    [added] = [change for change in tables.CHANGES[10] if "CREATE TABLE figures" in change]

    assert columns(new) == columns(added)


def test_no_change_of_the_tables_takes_the_rights_of_the_login_for_charts():
    for layout, changes in tables.CHANGES.items():
        for change in changes if layout > 10 else ():
            assert not re.search(r"DROP TABLE (IF EXISTS )?figures\b", change)
            assert not re.search(r"ALTER TABLE figures RENAME TO", change)


# When it does not work


def test_a_result_is_kept_and_shown_when_its_figures_cannot_be_calculated(
    start, run, charted, monkeypatch, stored
):
    def fail(*_):
        raise ValueError("strange result")

    with monkeypatch.context() as broken:
        broken.setattr(comparing, "every_series", fail)
        started = start()
        assert started.code == 0 and "End to end" in started.out
        note = ("note: the figures for charts are not up to date, but the results are stored: "
                "ValueError: strange result\n")
        assert started.err == note
        noted = run("note", "1", BUSY)
        assert (noted.code, noted.out, noted.err) == (0, f"Run 1 has the note: {BUSY}\n", note)
        assert run("show").line("Note") == f"Note {BUSY}"
    assert charted() == [] and stored("SELECT note FROM run") == [(BUSY,)]

    run("show")
    assert [row.run_note for row in charted()] == [BUSY]


def test_a_result_is_kept_and_shown_when_its_figures_cannot_be_stored(start, run, change, stored):
    start()
    change("ALTER TABLE figures DROP COLUMN load_s")

    again = start()

    assert again.code == 0 and "End to end" in again.out
    assert again.err.startswith("note: the figures for charts are not up to date, but the results")
    assert stored("SELECT count(*) FROM test WHERE ended IS NOT NULL") == [(2,)]
    # Nor is there only a part of them.
    assert stored("SELECT run FROM figures") == [(1,)]


# Who may read them


SECRETS = ("192.0.2.", "example.lan", "dark night", "It was.", "Phi-5 was still", "no memory")


def past_with_secrets(change) -> None:
    """Every place that can hold an answer, a prompt or an address has one."""
    past_run(Past(host_before=seen(), host_after=seen(), copy=COPIED))
    past_run(
        Past(
            configuration=with_settings(model={"device": "RPC0[192.0.2.7:50052]"}),
            host_before=seen(problem="http://192.0.2.9:8080 did not answer"),
        ),
        failed(GEMMA), skipped("Phi-5"), address="http://192.0.2.20:8000",
    )
    change("UPDATE sample SET reasoning = ?, reason = ?", "dark night", "192.0.2.20 was away")
    change("UPDATE test SET error = ? WHERE error IS NOT NULL",
           "no memory at http://192.0.2.20:8000, it said: It was.")
    change("UPDATE test SET unknown_reason = ?", "db-01.example.lan did not answer")


def test_they_hold_no_answer_no_prompt_and_no_address(run, charted, change, stored):
    past_with_secrets(change)
    run("show")

    rows = str(charted())

    assert "device changed" in rows and "failed" in rows
    assert [secret for secret in SECRETS if secret in rows] == []
    everything = str([
        stored(f"SELECT * FROM {table}") for table in ("run", "test", "sample", "copy")
    ])
    assert [secret for secret in SECRETS if secret not in everything] == []


@only_in_postgresql
def test_the_login_of_the_readme_reads_them_and_nothing_else(run, charted, change):
    from psycopg.errors import InsufficientPrivilege

    past_with_secrets(change)
    run("show")
    with on_the_server(DATABASE) as owner:
        others = [name for name, in owner.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'modelknots' "
            "AND tablename != 'figures'"
        )]
    assert {"run", "test", "sample", "copy", "copied", "layout"} == set(others)
    with login_for_charts() as charts:
        rows = charts.execute("SELECT * FROM modelknots.figures ORDER BY test_id").fetchall()
        assert rows == [tuple(vars(row).values()) for row in charted()] and len(rows) == 4
        for statement in (
            *(f"SELECT * FROM modelknots.{name}" for name in others),
            "UPDATE modelknots.figures SET load_s = 1",
            "DELETE FROM modelknots.figures",
            "INSERT INTO modelknots.figures (test_id) VALUES (99)",
            "CREATE TABLE modelknots.mine (a INTEGER)",
        ):
            with pytest.raises(InsufficientPrivilege):
                charts.execute(statement)
        # And still does once they were calculated again.
        run("note", "1", BUSY)
        assert charts.execute(
            "SELECT count(*) FROM modelknots.figures WHERE run_note = %s", (BUSY,)
        ).fetchone() == (1,)
