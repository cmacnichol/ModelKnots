"""Which samples count: valid, invalid or unverified, and what becomes of a disturbed one."""

import _thread
import re
import sqlite3

import pytest
from keeping import SERVER

from modelknots import judging, providers
from modelknots.providers import chat
from modelknots.providers.base import Answer
from modelknots.providers.omlx import Omlx

QWEN = "Qwen3-30B-4bit"

# What the answer itself tells


def test_samples_are_valid_when_everything_is_confirmed(start, run):
    assert start().code == 0

    shown = run("show")
    assert shown.line("Samples") == "Samples 3 valid"
    assert "Median of 3" in shown.out
    assert "First answer:" not in shown.out


def test_an_answer_from_the_prompt_cache_is_invalid(start, omlx, run):
    omlx.ignores_switch = True

    assert start().code == 0

    shown = run("show")
    # The first answer found nothing in the cache. The others read the same prompt again.
    assert shown.line("Samples") == "Samples 3 invalid, so there is no median"
    assert shown.line("Sample 1:") == (
        "Sample 1: invalid, 768 of 1,000 prompt tokens came from the cache"
    )
    assert "First answer:" not in shown.out
    assert "Median of 0" in shown.out
    assert len(omlx.chats) == 4


def test_an_answer_of_another_length_is_invalid_and_not_in_the_median(start, omlx, run):
    omlx.stops_at = {2: 3}
    omlx.reads_s = 0.05

    assert start("--output-tokens", "8").code == 0

    shown = run("show")
    assert shown.line("Samples") == "Samples 2 valid, 1 invalid"
    assert shown.line("Sample 1:") == "Sample 1: invalid, 3 tokens came out instead of 8"
    assert "Median of 2" in shown.out
    assert len(omlx.chats) == 4


def test_an_invalid_first_answer_marks_the_end_to_end_time(start, omlx, run):
    omlx.stops_at = {1: 3}

    start("--output-tokens", "8")

    shown = run("show")
    assert shown.line("First answer:") == (
        "First answer: invalid, 3 tokens came out instead of 8"
    )
    assert shown.line("End to end").endswith(" s invalid")
    assert shown.line("Samples") == "Samples 3 valid"


@pytest.mark.parametrize(
    ("missing", "why"),
    [
        ({"prompt_tokens_details"}, "the provider does not say how many tokens were cached"),
        ({"completion_tokens"}, "the provider does not say how many tokens came out"),
        (
            {"usage"},
            "the provider does not say how many tokens were cached, "
            "the provider does not say how many tokens came out",
        ),
    ],
)
def test_without_the_counts_samples_are_unverified_and_used_with_a_word_about_it(
    start, omlx, run, missing, why
):
    omlx.leaves_out = missing

    assert start().code == 0

    shown = run("show")
    assert shown.line("Samples") == "Samples 3 unverified, used because none is valid"
    # The first answer too, so one line says it for all.
    assert shown.line("All:") == f"All: unverified, {why}"
    assert shown.line("End to end").endswith(" s unverified")
    assert "Median of 3" in shown.out


def test_a_speed_without_a_token_count_is_not_measured(start, omlx, run):
    omlx.leaves_out = {"completion_tokens"}

    start()

    shown = run("show")
    assert shown.line("Tokens") == "Tokens 1,000 in, an unknown number out"
    assert shown.line("Generation tokens/s").startswith("Generation tokens/s not measured")
    assert not shown.line("Prompt tokens/s").startswith("Prompt tokens/s not measured")


def test_valid_samples_are_used_alone_when_others_are_unverified(start, omlx, run):
    def forget(number: int) -> None:
        omlx.leaves_out = {"completion_tokens"} if number == 3 else set()

    omlx.on_chat = forget

    start()

    shown = run("show")
    assert shown.line("Samples") == "Samples 2 valid, 1 unverified"
    assert "Median of 2" in shown.out


# Keeping the prompt cache out


def test_the_engines_own_switch_is_used_and_recorded(start, omlx, run):
    start()

    assert {sent["messages"][0]["content"] for sent in omlx.chats} == {"It was a dark night.\n"}
    assert run("show").line("Cache") == "Cache kept out with X-oMLX-Cache: off"


def test_without_a_switch_each_prompt_begins_with_a_line_of_its_own(
    start, omlx, run, monkeypatch
):
    class WithoutSwitch(Omlx):
        def answer(self, model: str, preset: str, prompt: str, output_tokens: int):
            return chat.ask(self._api, model, prompt, output_tokens, extra={}, headers={},
                            cache_switch=None, figures=lambda chunk: {})

    monkeypatch.setitem(providers.TYPES, "omlx", WithoutSwitch)

    assert start().code == 0

    prompts = [sent["messages"][0]["content"] for sent in omlx.chats]
    first_lines = {prompt.partition("\n")[0] for prompt in prompts}
    assert len(first_lines) == 4 and all(len(line) < 50 for line in first_lines)
    assert {prompt.partition("\n")[2] for prompt in prompts} == {"It was a dark night.\n"}
    shown = run("show")
    assert shown.line("Samples") == "Samples 3 valid"
    assert shown.line("Cache") == "Cache kept out with a unique first line"


# Results from before samples were judged


FIRST_LAYOUT = """
CREATE TABLE run (
    id INTEGER PRIMARY KEY, started TEXT NOT NULL, ended TEXT, provider TEXT NOT NULL,
    provider_type TEXT NOT NULL, address TEXT NOT NULL, engine TEXT NOT NULL, engine_version TEXT,
    prompt_name TEXT NOT NULL, prompt_fingerprint TEXT NOT NULL, output_tokens INTEGER NOT NULL,
    modelknots_version TEXT NOT NULL
);
CREATE TABLE test (
    id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES run (id), model TEXT NOT NULL,
    preset TEXT NOT NULL, started TEXT NOT NULL, ended TEXT, load_s REAL, end_to_end_s REAL,
    error TEXT
);
CREATE TABLE sample (
    id INTEGER PRIMARY KEY, test_id INTEGER NOT NULL REFERENCES test (id),
    first_answer INTEGER NOT NULL, first_token_s REAL NOT NULL, total_s REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL, cached_tokens INTEGER, output_tokens INTEGER NOT NULL,
    prompt_tokens_per_s REAL, generation_tokens_per_s REAL, engine_figures TEXT NOT NULL,
    reasoning TEXT NOT NULL, text TEXT NOT NULL
);
INSERT INTO run VALUES (1, '2026-12-24T21:21:43+00:00', '2026-12-24T21:22:32+00:00', 'studio',
    'omlx', 'http://192.0.2.1:8000', 'oMLX', '0.8.9', 'novel.txt', 'abcdef0123456789', 512, '0.1');
INSERT INTO test VALUES (1, 1, 'Phi-5', 'default', '2026-12-24T21:21:43+00:00',
    '2026-12-24T21:22:31+00:00', 4.33, 14.25, NULL);
INSERT INTO test VALUES (2, 1, 'Gemma-4', 'default', '2026-12-24T21:22:31+00:00',
    '2026-12-24T21:22:32+00:00', 2.5, NULL, 'Prompt too long');
INSERT INTO sample VALUES (1, 1, 1, 4.0, 9.92, 16050, 0, 512, 4012.5, 86.3, '{"total_s": 9.85}',
    '', 'first text');
INSERT INTO sample VALUES (2, 1, 0, 3.0, 9.0, 16050, 0, 512, 5350, 85.2, '{}', 'why', 'text 1');
INSERT INTO sample VALUES (3, 1, 0, 3.5, 9.5, 16050, 0, 512, 4585.7, 85.2, '{}', '', 'text 2');
INSERT INTO sample VALUES (4, 1, 0, 4.0, 9.0, 16050, 0, 512, 4012.5, 102.2, '{}', '', 'text 3');
PRAGMA user_version = 1;
"""


@pytest.fixture
def old_results(tmp_path):
    if SERVER:
        pytest.skip("only files had this layout")
    (tmp_path / "data").mkdir()
    path = tmp_path / "data" / "modelknots.db"
    db = sqlite3.connect(path)
    db.executescript(FIRST_LAYOUT)
    db.close()
    return path


def test_older_results_are_kept_and_unverified(old_results, start, run):
    shown = run("show", "--answers")

    assert shown.code == 0, shown.err
    shown.out, failed = shown.out.split("Model     Gemma-4")
    assert "Failed    Prompt too long" in failed and "2.50 s" in failed
    assert shown.line("End to end") == "End to end 14.25 s unverified"
    assert shown.line("Load") == (
        "Load 4.33 s cannot tell whether from memory: the size of the model is unknown"
    )
    assert shown.line("Samples") == "Samples 3 unverified, used because none is valid"
    assert shown.line("All:") == "All: unverified, it was stored before samples were judged"
    assert "4.00 s         3.50 s         3.00 s to 4.00 s" in shown.out
    assert shown.line("Cache") == "Cache how it was kept out was not recorded"
    assert re.findall(r"--- (.+)\n(.+)", shown.out) == [
        ("First answer, answer", "first text"), ("Sample 1, reasoning", "why"),
        ("Sample 1, answer", "text 1"), ("Sample 2, answer", "text 2"),
        ("Sample 3, answer", "text 3"),
    ]

    assert start().code == 0
    assert run("show").line("Run").startswith("Run 2")
    assert run("show", "1").line("Samples").startswith("Samples 3 unverified")


def test_older_samples_that_are_known_to_be_wrong_are_invalid(old_results, run):
    db = sqlite3.connect(old_results)
    db.execute("UPDATE sample SET cached_tokens = 15872 WHERE id = 2")
    db.execute("UPDATE sample SET output_tokens = 40 WHERE id = 3")
    db.commit()
    db.close()

    shown = run("show")

    assert shown.line("Sample 1:") == (
        "Sample 1: invalid, 15,872 of 16,050 prompt tokens came from the cache"
    )
    assert shown.line("Sample 2:") == "Sample 2: invalid, 40 tokens came out instead of 512"
    assert shown.line("Sample 3:").startswith("Sample 3: unverified")
    assert "Median of 1" in shown.out


def test_older_results_that_cannot_be_converted_stay_as_they_are(old_results, run):
    db = sqlite3.connect(old_results)
    db.execute("DROP TABLE test")
    db.close()

    result = run("show")

    assert result.code == 1 and "modelknots.db" in result.err
    db = sqlite3.connect(old_results)
    assert db.execute("PRAGMA user_version").fetchone() == (1,)
    assert db.execute("SELECT count(*) FROM sample").fetchone() == (4,)
    db.close()


# Someone else uses the provider


def appears(omlx, number, model=1, looks=3, **use):
    """During this request someone uses that model. They are done after this many looks."""
    seen = []

    def begin(current: int) -> None:
        if current == number:
            for name, value in ({"loaded": True, "running": 1} | use).items():
                setattr(omlx.models[model], name, value)

    def look(path: str) -> None:
        if path == "/admin/api/activity" and len(omlx.chats) == number:
            seen.append(path)
            if len(seen) == looks + 1:
                omlx.models[model].running = omlx.models[model].waiting = 0
                omlx.models[model].loading = omlx.models[model].preparing = False

    omlx.on_chat, omlx.on_request = begin, look


OTHER = "Gemma-4 was in memory or in use at the same time"


@pytest.mark.parametrize(
    "use",
    [{}, {"running": 0, "waiting": 1}, {"running": 0, "preparing": True}, {"running": 0},
     {"running": 0, "loaded": False, "loading": True}],
    ids=["answers", "waits", "prepares", "only in memory", "loads"],
)
def test_a_sample_disturbed_by_another_model_is_repeated_once(start, omlx, run, use):
    appears(omlx, number=3, **use)

    assert start("--output-tokens", "8").code == 0

    shown = run("show", "--answers")
    assert shown.line("Samples") == "Samples 3 valid, 1 invalid"
    assert shown.line("Sample 2, attempt 1:") == f"Sample 2, attempt 1: invalid, {OTHER}"
    assert "Median of 3" in shown.out
    assert "--- Sample 2, attempt 1, answer" in shown.out
    assert "--- Sample 2, attempt 2, answer" in shown.out
    assert "--- Sample 1, answer" in shown.out
    assert len(omlx.chats) == 5


def test_waits_for_the_other_answer_and_unloads_its_model_before_repeating(start, omlx):
    appears(omlx, number=3)

    start()

    chat = f"chat {QWEN}"
    assert omlx.log[-6:] == [chat, chat, "unload Gemma-4", chat, chat, f"unload {QWEN}"]


@pytest.mark.parametrize(
    ("running", "looks"), [(2, 20), (2, 1), (3, 3)], ids=["long", "ends soon after", "two"]
)
def test_another_request_to_the_same_model_disturbs_too(start, omlx, run, running, looks):
    appears(omlx, number=2, model=0, running=running, looks=looks)

    assert start().code == 0

    shown = run("show")
    assert shown.line("Sample 1, attempt 1:") == (
        f"Sample 1, attempt 1: invalid, {QWEN} was answering another request at the same time"
    )
    assert shown.line("Samples") == "Samples 3 valid, 1 invalid"


def test_its_own_request_that_is_still_counted_for_a_moment_does_not_disturb(start, omlx, run):
    omlx.lingers_s = 0.1

    assert start().code == 0

    assert run("show").line("Samples") == "Samples 3 valid"
    assert len(omlx.chats) == 4


def test_a_sample_is_not_repeated_a_second_time(start, omlx, run):
    def always(number: int) -> None:
        if number in (3, 4):
            omlx.models[1].loaded = True

    omlx.on_chat = always

    assert start().code == 0

    shown = run("show")
    assert shown.line("Samples") == "Samples 2 valid, 2 invalid"
    assert shown.line("Sample 2, attempt 2:") == f"Sample 2, attempt 2: invalid, {OTHER}"
    assert "Median of 2" in shown.out
    assert len(omlx.chats) == 5


def test_a_disturbed_first_answer_is_repeated_with_its_load(start, omlx, run):
    appears(omlx, number=1)
    omlx.load_s = 0.2
    omlx.on_unload = lambda: setattr(omlx, "load_s", 0.4)

    assert start().code == 0

    shown = run("show")
    assert shown.line("First answer, attempt 1:") == f"First answer, attempt 1: invalid, {OTHER}"
    assert shown.line("Samples") == "Samples 3 valid"
    assert 0.4 <= float(shown.line("Load").split()[1]) < 0.6
    assert not shown.line("End to end").endswith("invalid")
    loads = [f"load {QWEN} with 0 loaded, 0 bytes"]
    chats = [f"chat {QWEN}"]
    assert omlx.log[:2] == loads + chats
    assert set(omlx.log[2:4]) == {"unload Gemma-4", f"unload {QWEN}"}
    assert omlx.log[4:] == [*loads, *chats * 4, f"unload {QWEN}"]


def test_stops_when_the_others_do_not_come_to_an_end(start, omlx, run, monkeypatch):
    monkeypatch.setattr("modelknots.measure.BUSY_S", 0.1)
    appears(omlx, number=3, looks=10**6)

    result = start()

    assert result.code == 1
    shown = run("show")
    assert shown.line("Failed") == (
        "Failed Gemma-4 was still answering a request or loading after 0 minutes of waiting"
    )
    assert shown.line("Samples") == "Samples 1 valid, 1 invalid"
    assert "Gemma-4 was left loaded" in result.out.splitlines()[-1]


def test_repeats_the_sample_when_the_other_model_took_the_place_of_this_one(start, omlx, run):
    appears(omlx, number=3)
    begin = omlx.on_chat

    def evict(number: int) -> None:
        begin(number)
        if number == 3:
            omlx.models[0].loaded = False

    omlx.on_chat = evict

    result = start()

    assert result.code == 0
    assert f"Loading {QWEN} again, because it was no longer in memory" in result.out
    assert run("show").line("Samples") == "Samples 3 valid, 1 invalid"
    # Directly after a load a model is slower, so it answers once more than there are samples.
    chat = f"chat {QWEN}"
    load = f"load {QWEN} with 0 loaded, 0 bytes"
    assert omlx.log == [
        load, chat, chat, chat, "unload Gemma-4", load, chat, chat, chat, f"unload {QWEN}"
    ]


def test_stops_when_the_model_is_unloaded_over_and_over(start, omlx, run):
    def unload(path: str) -> None:
        if path == "/admin/api/models" and len(omlx.chats) >= 2:
            omlx.models[0].loaded = False

    omlx.on_request = unload

    assert start().code == 1

    shown = run("show")
    assert shown.line("Failed") == f"Failed someone else unloaded {QWEN} over and over"
    assert shown.line("Samples") == "Samples 1 valid"
    assert len(omlx.chats) == 3


def test_a_load_within_a_sample_disturbs_it(start, omlx, run):
    # As when someone used the model with another preset, for which oMLX loads it differently.
    omlx.on_chat = lambda number: setattr(
        omlx, "figures", {"model_load_duration": 1.5} if number == 2 else {}
    )

    assert start().code == 0

    shown = run("show")
    assert shown.line("Samples") == "Samples 3 valid, 1 invalid"
    assert shown.line("Sample 1, attempt 1:") == (
        "Sample 1, attempt 1: invalid, the engine loaded the model within it, for 1.50 s"
    )


def test_when_the_look_afterwards_fails_the_sample_is_unverified(start, omlx, run):
    failed = []

    def fail_once(path: str) -> None:
        omlx.answers.clear()
        if path == "/admin/api/activity" and len(omlx.chats) == 2 and not failed:
            omlx.answers[path] = (500, b"")
            failed.append(path)

    omlx.on_request = fail_once

    assert start().code == 0

    shown = run("show")
    assert shown.line("Samples") == "Samples 2 valid, 1 unverified"
    assert shown.line("Sample 1:") == (
        "Sample 1: unverified, nobody could tell whether something else was in use"
    )


def test_a_sample_is_kept_when_the_test_is_interrupted_before_it_is_judged(start, omlx, run):
    def interrupt(path: str) -> None:
        if path == "/admin/api/activity" and len(omlx.chats) == 2:
            omlx.on_request = None
            _thread.interrupt_main()

    omlx.on_request = interrupt

    assert start().code == 1

    shown = run("show")
    assert shown.line("Failed") == "Failed interrupted"
    assert shown.line("Sample 1:") == "Sample 1: unverified, the test ended before it was judged"


def test_says_before_the_start_that_other_models_are_unloaded_in_between(start, omlx):
    out = " ".join(start(answer="n").out.split())

    assert "A model that someone else loads during the run is unloaded too, once it is idle" in out


# ModelKnots' clock against the engine's own


@pytest.mark.parametrize(
    ("first_token_s", "total_s", "far_apart"),
    [
        (0.91, 9.91, []),
        (0.89, 9.89, ["time to first token"]),
        (1, 9.85, []),
        (1, 9.81, ["generation"]),
        (1, 9.79, ["generation", "total time"]),
        (1, 10.21, ["generation", "total time"]),
    ],
)
def test_how_far_apart_the_times_may_be(first_token_s, total_s, far_apart):
    """2%, and 0.1 s as well for the first token. The times are made up here, because a busy
    computer adds that much to measured ones."""
    answer = Answer(
        first_token_s=1, total_s=10, prompt_tokens=1000, cached_tokens=0, output_tokens=512,
        cache_kept_out=None, reasoning="", text="",
        engine_figures={"first_token_s": first_token_s, "total_s": total_s},
    )
    sample = judging.Sample(1, 1, answer, None, judging.Verdict(judging.State.VALID, None))

    assert [each.part for each in judging.differences([sample])] == far_apart


def test_no_warning_when_both_clocks_agree(start, omlx, run, monkeypatch):
    # A busy computer can add more than 2% to one of them.
    monkeypatch.setattr(judging, "TOLERANCE", 0.2)
    omlx.reads_s, omlx.writes_s, omlx.digits = 1, 2, 4

    assert start("--output-tokens", "8").code == 0

    assert "Warning" not in run("show").out


@pytest.mark.parametrize(
    ("own", "warnings"),
    [
        # Here it is 0.2 s to the first token, 0.3 s of generation and so 0.5 s in total.
        ({"time_to_first_token": 0.28, "total_time": 0.4}, ["generation", "total time"]),
        ({"time_to_first_token": 0.05, "total_time": 0.3},
         ["time to first token", "generation", "total time"]),
        ({"time_to_first_token": 0.05}, ["time to first token"]),
        ({}, []),
    ],
    ids=["writing", "reading", "no total", "nothing to compare"],
)
def test_warns_when_the_engines_own_times_differ(start, omlx, run, own, warnings):
    omlx.reads_s, omlx.writes_s = 0.2, 0.3
    omlx.leaves_out = {"time_to_first_token", "total_time"} - set(own)
    omlx.figures = own

    assert start("--output-tokens", "8").code == 0

    lines = [line.split() for line in run("show").out.splitlines() if line.startswith("Warning")]
    assert [" ".join(line[1:]).partition(" differs")[0] for line in lines] == warnings


def test_a_warning_names_the_sample_that_is_furthest_apart(start, omlx, run):
    omlx.reads_s = 0.3
    own = iter([0.28, 0.1, 0.15, 0.28])
    omlx.on_chat = lambda number: setattr(omlx, "figures", {"time_to_first_token": next(own)})
    omlx.leaves_out = {"total_time"}

    start("--output-tokens", "8")

    line = run("show").line("Warning")
    found = re.fullmatch(
        r"Warning time to first token differs from oMLX's own by up to (\d+)%: "
        r"0\.3\d s here, 0\.10 s there \(Sample 1\)", line
    )
    assert found and 66 <= int(found[1]) < 76, line


def test_a_sample_that_is_not_used_gives_no_warning(start, omlx, run):
    omlx.reads_s, omlx.stops_at = 0.3, {2: 3}
    omlx.leaves_out = {"total_time"}
    omlx.on_chat = lambda number: setattr(
        omlx, "figures", {"time_to_first_token": 0.1 if number == 2 else 0.3}
    )

    start("--output-tokens", "8")

    assert "Warning" not in run("show").out
