"""What the user writes about a run."""

import pytest
from conftest import to_layout
from past import QWEN, Past, past_run, with_notes

BUSY = "The host was busy"


def notes(result) -> list[str]:
    return [line.strip() for line in result.out.splitlines() if "note:" in line.lower()]


def test_a_run_can_begin_with_a_note(start, run):
    started = start("--note", BUSY)

    assert started.code == 0
    # Once before the question and once with the results.
    assert started.out.count(f"Note      {BUSY}\n") == 2
    assert run("show").line("Note") == f"Note {BUSY}"


@pytest.mark.parametrize("arguments", [(), ("--note", ""), ("--note", "  ")])
def test_without_one_nothing_is_said_about_it(start, run, arguments):
    started = start(*arguments)

    assert started.code == 0
    assert "Note" not in started.out + run("show").out


def test_a_note_can_be_added_later(run):
    past_run()
    past_run()

    added = run("note", "1", BUSY)

    assert (added.code, added.out) == (0, f"Run 1 has the note: {BUSY}\n")
    assert run("show", "1").line("Note") == f"Note {BUSY}"
    assert "Note" not in run("show", "2").out


def test_another_note_takes_its_place_and_the_old_one_is_said(run):
    past_run()
    run("note", "1", BUSY)

    replaced = run("note", "1", "It was not")

    assert replaced.out.splitlines() == ["Run 1 has the note: It was not", f"Before it was: {BUSY}"]
    assert run("show").line("Note") == "Note It was not"


def test_an_empty_note_removes_it_and_says_what_it_was(run):
    past_run()
    run("note", "1", BUSY)

    removed = run("note", "1", " ")

    assert removed.out.splitlines() == ["Run 1 has no note", f"Before it was: {BUSY}"]
    assert "Note" not in run("show").out


def test_a_note_is_one_line(run):
    past_run()

    run("note", "1", " The host\n  was\tbusy ")

    assert run("show").line("Note") == f"Note {BUSY}"


def test_a_run_that_is_not_there_gets_none(run):
    past_run()

    missing = run("note", "7", BUSY)

    assert (missing.code, missing.out) == (1, "")
    assert "there is no run 7" in missing.err


def test_without_results_no_file_is_made(run, tmp_path):
    missing = run("note", "1", BUSY)

    assert missing.code == 1
    assert "there are no results" in missing.err
    assert not (tmp_path / "data").exists()


def test_compare_shows_the_notes_of_both_runs(run):
    past_run()
    past_run()
    run("note", "2", BUSY)

    for names in (("1", "2"), (f"1/{QWEN}", f"2/{QWEN}")):
        compared = run("compare", *names)
        assert notes(compared) == [f"Note: {BUSY}"]
        assert compared.under("Second")[1] == f"Note: {BUSY}"
        assert len(compared.under("First")) == 1


def test_a_note_makes_no_difference_between_tests(run):
    past_run()
    past_run()
    run("note", "2", BUSY)

    assert run("compare", "1", "2").line("Differs") == "Differs nothing that is known"


def test_a_series_shows_a_note_only_at_its_run(run):
    for _ in range(3):
        past_run()
    run("note", "2", BUSY)

    lines = [line.strip() for line in run("series", QWEN).out.splitlines()]

    at = lines.index(f"Run note: {BUSY}")
    assert lines[at - 1].startswith("1 ")
    assert lines[at + 1].startswith("2 ")
    assert lines[at + 2].startswith("3 ")


def test_a_series_keeps_it_apart_from_a_note_about_the_settings(run):
    past_run(Past(configuration=with_notes("it uses its own temperature")))
    run("note", "1", BUSY)

    assert notes(run("series", QWEN)) == [
        f"Run note: {BUSY}", "Note: it uses its own temperature",
    ]


def test_an_older_results_file_can_take_a_note(run, tmp_path):
    past_run()
    to_layout(7, tmp_path / "data" / "modelknots.db")

    assert run("note", "1", BUSY).code == 0
    assert run("show").line("Note") == f"Note {BUSY}"
