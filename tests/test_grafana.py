"""The dashboard for Grafana. What it asks the database is asked here in the way Grafana does it,
with the login for charts."""

import json
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest
from keeping import login_for_charts, only_in_postgresql
from past import (
    GEMMA,
    INVALID,
    NEW,
    QWEN,
    UNVERIFIED,
    VALID,
    Past,
    artifact,
    failed,
    past_run,
    skipped,
    with_settings,
)

from modelknots import figures, results
from modelknots.modelharbor import Copied, CopiedModel

FILE = Path(__file__).parent.parent / "grafana" / "modelknots.json"
DASHBOARD = json.loads(FILE.read_text(encoding="utf-8"))
OVER_TIME = {
    "End-to-end time": 3.3,
    "Time to first token": 0.5,
    "Prompt processing speed": 2000,
    "Generation speed": 511,
}
"""Each chart, with what it shows of a usual test."""
MODEL = (CopiedModel("qwen3-30b", "nas", "ready", 17 * 10**9),)
COPIED, UNTIMED = Copied(MODEL, 60.5, 12.25, None), Copied(MODEL, None, None, "no answer")


class Grafana:
    """What it does with the dashboard."""

    def __init__(self, db) -> None:
        self._db = db
        self.options: dict[str, list[str]] = {}
        self.chosen: dict[str, str] = {}
        self.period = "2000-01-01", "2100-01-01"

    def open(self, **wanted: str) -> "Grafana":
        """What is not among the options any more gives way to the first of them."""
        self.options, self.chosen = {}, {}
        for variable in DASHBOARD["templating"]["list"]:
            name = variable["name"]
            options = [row[0] for row in self._ask(variable["query"])]
            self.options[name] = options
            self.chosen[name] = wanted[name] if wanted.get(name) in options else [*options, ""][0]
        return self

    def panel(self, title: str) -> list[tuple]:
        [panel] = [panel for panel in DASHBOARD["panels"] if panel["title"] == title]
        [target] = panel["targets"]
        return self._ask(target["rawSql"])

    def chart(self, title: str) -> list[tuple[str, float]]:
        return [(mark, pytest.approx(value)) for _, mark, value in self.panel(title)]

    def table(self, title: str) -> list[dict[str, object]]:
        rows = self.panel(title)
        return [dict(zip(self.columns, row, strict=True)) for row in rows]

    def changes(self) -> list[tuple[datetime, str]]:
        [annotation] = DASHBOARD["annotations"]["list"]
        return self._ask(annotation["target"]["rawSql"])

    def _ask(self, sql: str) -> list[tuple]:
        begin, end = self.period
        sql = re.sub(r"\$__timeFilter\((\w+)\)", rf"\1 BETWEEN '{begin}' AND '{end}'", sql)
        # Grafana doubles the quotes in what was chosen.
        sql = re.sub(r"\$(\w+)", lambda found: self.chosen[found[1]].replace("'", "''"), sql)
        answer = self._db.execute(sql)
        self.columns = [column.name for column in answer.description]
        return answer.fetchall()


@pytest.fixture
def grafana(run, monkeypatch) -> Iterator[Grafana]:
    # The login can only be made when there are tables.
    monkeypatch.setattr(results, "_now", lambda: "2026-01-01T12:00:00+00:00")
    past_run(provider="elsewhere")
    with login_for_charts() as charts:
        yield Grafana(charts)


@pytest.fixture
def each_day(monkeypatch):
    """Every run is a day after the one before."""
    days = iter(range(1, 31))
    today = [""]
    monkeypatch.setattr(results, "_now", lambda: today[0])

    def each_day(*tests: Past, **how) -> int:
        today[0] = f"2026-12-{next(days):02}T12:00:00+00:00"
        return past_run(*tests, **how)

    return each_day


def parts(of: object) -> Iterator[dict]:
    if isinstance(of, dict):
        yield of
        of = list(of.values())
    if isinstance(of, list):
        for each in of:
            yield from parts(each)


def test_it_names_no_address_and_the_data_source_is_chosen_at_the_import():
    assert not figures.ADDRESS.search(FILE.read_text(encoding="utf-8"))
    [chosen] = DASHBOARD["__inputs"]
    assert (chosen["type"], chosen["pluginId"]) == ("datasource", "grafana-postgresql-datasource")
    sources = [part["datasource"]["uid"] for part in parts(DASHBOARD) if "datasource" in part]
    assert len(sources) > 10 and set(sources) == {f"${{{chosen['name']}}}"}
    assert DASHBOARD["id"] is None


@only_in_postgresql
def test_everything_that_makes_a_series_can_be_chosen(grafana, each_day, run):
    each_day(Past(), Past(GEMMA, artifact=None), Past(preset="coding"), provider="bench")
    each_day(Past(), Past(preset="coding"), Past(preset="art"))
    each_day(output_tokens=256)
    run("show")

    opened = grafana.open()

    assert opened.options == {
        "provider": ["studio", "bench", "elsewhere"],
        "model": [QWEN],
        "preset": ["default", "art", "coding"],
        "prompt": ["night.txt"],
        "length": ["256", "512"],
        "series": [f"4/{QWEN}"],
    }
    assert grafana.open(length="512").chosen["series"] == f"3/{QWEN}"
    assert grafana.open(preset="art").chosen["series"] == f"3/{QWEN}:art"
    assert grafana.open(provider="bench", model=GEMMA).chosen["series"] == f"2/{GEMMA}"


@only_in_postgresql
def test_the_latest_of_several_series_comes_first_and_the_older_can_be_chosen(
    grafana, each_day, run
):
    each_day()
    each_day(prompt="Another text in the same file.\n")
    run("show")

    grafana.open()

    assert grafana.options["series"] == [f"3/{QWEN}", f"2/{QWEN}"]
    older = grafana.open(series=f"2/{QWEN}")
    assert [row["Run"] for row in older.table("Tests of this series")] == [2]


@only_in_postgresql
@pytest.mark.parametrize("title", OVER_TIME)
def test_each_chart_shows_its_figure_and_marks_what_is_unverified(grafana, each_day, run, title):
    each_day()
    each_day(Past(verdicts=(UNVERIFIED,) * 4))
    each_day(failed())
    each_day(skipped())
    each_day(Past(verdicts=(INVALID,) * 4))
    each_day(Past(GEMMA, artifact=artifact("a/b")))
    each_day()
    run("show")

    usual = OVER_TIME[title]

    opened = grafana.open(model=QWEN)
    assert opened.chart(title) == [("valid", usual), ("unverified", usual), ("valid", usual)]
    assert [row[0].day for row in opened.panel(title)] == [1, 2, 7]


@only_in_postgresql
def test_the_samples_and_the_first_answer_are_marked_each_for_itself(grafana, each_day, run):
    each_day(Past(verdicts=(UNVERIFIED, VALID, VALID, VALID)))
    each_day(Past(verdicts=(VALID, UNVERIFIED, UNVERIFIED, UNVERIFIED)))
    each_day(Past(verdicts=(INVALID, VALID, VALID, VALID)))
    run("show")

    opened = grafana.open()

    assert [mark for mark, _ in opened.chart("End-to-end time")] == ["unverified", "valid"]
    assert [mark for mark, _ in opened.chart("Generation speed")] == [
        "valid", "unverified", "valid"
    ]
    assert [row["Marks"] for row in opened.table("Tests of this series")] == [
        "first answer invalid", "samples unverified", "first answer unverified"
    ]


@only_in_postgresql
def test_end_to_end_times_with_a_copy_are_marked(grafana, each_day, run):
    each_day(Past(copy=COPIED), Past(preset="fast"))
    each_day(Past(copy=COPIED, verdicts=(UNVERIFIED,) * 4))
    each_day(Past(copy=UNTIMED))
    each_day()
    run("show")

    opened = grafana.open()

    assert opened.chart("End-to-end time") == [
        ("with a copy", 63.8), ("unverified, with a copy", 63.8), ("incomplete", 3.3),
        ("valid", 3.3),
    ]
    assert [mark for mark, _ in opened.chart("Generation speed")] == [
        "valid", "unverified", "valid", "valid"
    ]
    assert [row["Marks"] for row in opened.table("Tests of this series")] == [
        "", "incomplete", "unverified, with a copy", "with a copy"
    ]
    # Its model was there already, because it was copied for the test before.
    fast = grafana.open(preset="fast")
    assert fast.chart("End-to-end time") == [("without its copy", 3.3)]
    assert fast.table("Tests of this series")[0]["Marks"] == "without its copy"


@only_in_postgresql
def test_a_load_from_memory_is_marked(grafana, each_day, run):
    from_memory = 0.1
    each_day()
    each_day(Past(load_s=from_memory))
    each_day(Past(load_s=from_memory, copy=COPIED, verdicts=(UNVERIFIED,) * 4))
    run("show")

    opened = grafana.open()

    marks = ["", "load from memory", "unverified, load from memory, with a copy"]
    assert [mark for mark, _ in opened.chart("End-to-end time")] == ["valid", *marks[1:]]
    assert [row["Marks"] for row in opened.table("Tests of this series")] == marks[::-1]
    assert opened.table("$prompt, $length tokens")[0]["Marks"] == marks[-1]
    shown = run("series", QWEN).out
    assert shown.count("from memory  ") == 2

def look(title: str, mark: str) -> dict[str, object]:
    """How a chart draws what has this mark. The last rule that fits wins."""
    [panel] = [panel for panel in DASHBOARD["panels"] if panel["title"] == title]
    found = {"custom.drawStyle": panel["fieldConfig"]["defaults"]["custom"]["drawStyle"]}
    for each in panel["fieldConfig"]["overrides"]:
        rule = each["matcher"]
        if rule["id"] == "byName":
            fits = mark == rule["options"]
        else:
            fits = re.search(rule["options"].strip("/"), mark)
        if fits:
            found |= {one["id"]: one["value"] for one in each["properties"]}
    return found


@pytest.mark.parametrize("title", OVER_TIME)
def test_only_valid_tests_are_on_the_line_and_the_unverified_have_a_colour_of_their_own(title):
    marks = ["valid", "unverified"]
    if title == "End-to-end time":
        marks += ["with a copy", "incomplete", "without its copy", "load from memory"]
        marks += [f"unverified, {mark}" for mark in marks[2:]]
    looks = {mark: look(title, mark) for mark in marks}

    lines = [mark for mark in marks if looks[mark]["custom.drawStyle"] == "line"]
    assert lines == ["valid"]
    colours = {mark: looks[mark]["color"]["fixedColor"] for mark in marks}
    assert {mark for mark in marks if colours[mark] == colours["unverified"]} == {
        mark for mark in marks if "unverified" in mark
    }
    assert [mark for mark in marks if colours[mark] == colours["valid"]] == ["valid"]
    if title == "End-to-end time":
        assert colours["with a copy"] != colours["incomplete"]
        big = {mark for mark in marks if "custom.pointSize" in looks[mark]}
        assert big == {"with a copy", "unverified, with a copy"}


@only_in_postgresql
def test_each_change_is_marked_where_it_begins(grafana, each_day, run):
    each_day()
    each_day(version="0.9.0")
    each_day(version="0.9.0")
    each_day(
        Past(
            artifact=artifact(revision=NEW),
            configuration=with_settings(
                model={"stop": "<b> & more"}, decided={"engine_type": "batched"},
                engine_wide={"scheduler.prefill_priority": "context"},
                request={"temperature": 0}, host={"chip": "M3 Ultra"},
            ),
        ),
        version="0.9.0",
    )
    run("show")

    opened = grafana.open()

    (first, engine), (second, others) = opened.changes()
    assert (first.day, engine) == (2, "engine version from 0.8.9 to 0.9.0")
    assert second.day == 4
    assert "revision from 0123456789ab to ffffffffffff" in others.split("<br>")
    assert len(others.split("<br>")) > 2
    assert "&lt;b> &amp; more" in others
    rows = opened.table("Tests of this series")
    assert [bool(row["Changes"]) for row in rows] == [True, False, True, False]
    assert "\n" not in rows[0]["Changes"] and "<b> & more" in rows[0]["Changes"]


@only_in_postgresql
def test_the_table_has_the_tests_that_no_chart_shows(grafana, each_day, run):
    each_day()
    each_day(failed(), version="0.9.0")
    each_day(skipped(), version="0.9.0")
    run("show")

    rows = grafana.open().table("Tests of this series")

    numbers = ("End to end", "First token", "Prompt", "Generation")
    assert [row["Marks"] for row in rows] == ["skipped", "failed", ""]
    assert [row["Engine"] for row in rows] == ["oMLX 0.9.0", "oMLX 0.9.0", "oMLX 0.8.9"]
    assert [[row[name] for name in numbers] for row in rows[:2]] == [[None] * 4] * 2
    assert all(rows[2][name] for name in numbers)


@only_in_postgresql
def test_only_the_chosen_time_is_shown_but_every_model_is_compared(grafana, each_day, run):
    for version in ("0.8.8", "0.8.9", "0.9.0"):
        each_day(version=version)
    run("show")
    grafana.open()

    grafana.period = "2026-12-02", "2026-12-03"

    assert all(len(grafana.panel(title)) == 1 for title in OVER_TIME)
    assert [row["Run"] for row in grafana.table("Tests of this series")] == [3]
    assert [text for _, text in grafana.changes()] == ["engine version from 0.8.8 to 0.8.9"]
    [compared] = grafana.table("$prompt, $length tokens")
    assert compared["Engine"] == "oMLX 0.9.0"


@only_in_postgresql
def test_the_latest_test_of_every_model_is_compared(grafana, each_day, run):
    fast, slow = (0.7, 0.5, 0.5, 0.5), (1.1, 2.0, 2.0, 2.0)
    gemma = artifact("g/g")
    each_day(
        Past(GEMMA, artifact=gemma), Past("Phi-5", artifact=None),
        Past("old-name", artifact=artifact("a/b")),
    )
    each_day(Past(), Past(preset="fast", writing_s=fast), Past("glm-5", artifact=artifact("x/y")))
    each_day(Past(writing_s=slow, copy=COPIED), failed(GEMMA, artifact=gemma), version="0.9.0")
    each_day(Past("new-name", artifact=artifact("a/b"), writing_s=(9, 9, 9, 9)))
    each_day(Past("glm-5", artifact=artifact("x/z"), verdicts=(UNVERIFIED, *(INVALID,) * 3)))
    # None of these can be compared with them.
    each_day(Past("another-length"), output_tokens=256)
    each_day(Past("another-text"), prompt="Another text in the same file.\n")
    run("show")

    opened = grafana.open(model=GEMMA)
    rows = opened.table("$prompt, $length tokens")

    assert [(row["Model"], row["Tested"].day, row["Marks"]) for row in rows] == [
        (f"{QWEN}, fast", 2, ""),
        (GEMMA, 1, ""),
        ("Phi-5", 1, ""),
        (QWEN, 3, "with a copy"),
        ("new-name", 4, ""),
        ("glm-5", 5, "samples invalid, first answer unverified"),
    ]
    assert [row["Generation"] and round(row["Generation"]) for row in rows] == [
        1022, 511, 511, 256, 57, None
    ]
    assert [round(row["End to end"], 1) for row in rows][:4] == [2.9, 3.3, 3.3, 63.8]
    assert rows[3]["Engine"] == "oMLX 0.9.0"


@only_in_postgresql
def test_a_name_with_a_quote_can_be_chosen(grafana, each_day, run):
    each_day(Past("it's-a-model"))
    run("show")

    opened = grafana.open()

    assert opened.chosen["series"] == "2/it's-a-model"
    assert opened.chart("Time to first token") == [("valid", 0.5)]
    assert [row["Model"] for row in opened.table("$prompt, $length tokens")] == ["it's-a-model"]


@only_in_postgresql
def test_without_any_result_nothing_breaks(grafana, run):
    grafana.chosen = dict.fromkeys(
        ("provider", "model", "preset", "prompt", "length", "series"), ""
    )

    assert all(not grafana.panel(title) for title in (*OVER_TIME, "Tests of this series"))
    assert not grafana.table("$prompt, $length tokens") and not grafana.changes()
