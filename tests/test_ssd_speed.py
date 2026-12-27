"""Where the read speed of the SSD comes from: ModelHarbor's agent, or what the user has set."""

import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import KEY_ENV, to_layout_anywhere
from fake_front_door import Entry as Served
from fake_front_door import FakeFrontDoor
from fake_modelharbor import SSD, Engine
from past import Past, past_run
from test_web_checking import shown_of
from test_web_providers import edit

from modelknots import modelharbor, wording
from modelknots.config import ModelHarborConfig, ProviderConfig
from modelknots.modelharbor import Drive
from modelknots.results import SsdSpeed

QWEN, GEMMA = "Qwen3-30B-4bit", "Gemma-4"
ADMIN_KEY_ENV = "MODELKNOTS_TEST_ADMIN_KEY"
MEASURED = 12_468_950_178
ITS_AGENT = "ModelHarbor's agent on host-1"
BY_AGENT = "SSD reads 12.47 GB/s, measured by ModelHarbor's agent"
READING = {("GET", path) for path in (
    "/api/engines", "/api/tiers", "/api/agents", "/api/catalog/artifacts",
)}


def ssd(result) -> list[str]:
    """What it says about the drive. A run does so before it asks, and with its results."""
    lines = [" ".join(line.split()) for line in result.out.splitlines()]
    return [line for line in lines if line.startswith("SSD ")]


@pytest.fixture
def speeds(stored):
    columns = "ssd_bytes_per_s, ssd_measured, ssd_unknown_reason"
    return lambda: stored(f"SELECT {columns} FROM run ORDER BY id")


@pytest.fixture
def typed(with_harbor):
    """The config file with ModelHarbor and a speed that the user has set."""

    def typed(named: str | None = "host-1/omlx") -> str:
        return with_harbor(named).replace(
            "\nmodelharbor:", "    ssd_read_gb_per_s: 7.4\n\nmodelharbor:"
        )

    return typed


# What counts for a run


def test_the_agents_speed_counts_before_the_one_that_was_set(start, run, harbor, typed, speeds):
    harbor.read_speed = MEASURED

    result = start(config=typed())

    assert ssd(result) == [BY_AGENT] * 2 and result.code == 0
    assert speeds() == [(MEASURED, 1, None)]
    assert run("show").line("SSD") == BY_AGENT


def test_without_a_figure_the_one_that_was_set_counts(start, run, harbor, typed, speeds):
    result = start(config=typed())

    why = f"{ITS_AGENT} says about {SSD}: not measured yet: a job runs on the tier"
    said = f"SSD reads 7.40 GB/s, as set for studio, because {why}"
    assert ssd(result) == [said] * 2 and result.code == 0
    assert speeds() == [(7.4e9, 0, why)]
    assert run("show").line("SSD") == said


def test_with_neither_the_result_says_why_and_not_that_a_setting_is_missing(
    start_with, run, speeds
):
    assert ssd(start_with())[0].startswith(f"SSD read speed unknown, because {ITS_AGENT}")
    assert speeds()[0][:2] == (None, 0)
    shown = run("show")
    assert "cannot tell whether from memory: the read speed of the SSD is unknown" in shown.out
    assert "ssd_read_gb_per_s" not in shown.out


def _nobody_there(harbor):
    harbor.engines[0].url = "http://192.0.2.7:8000"


def _away(harbor):
    harbor.answers = (503, b"", {})


def _without_agent(harbor):
    harbor.hosts_without_agent = (1,)


def _older(harbor):
    harbor.is_older = True


def _says(speed):
    return lambda harbor: setattr(harbor, "read_speed", speed)


@pytest.mark.parametrize(("change", "named", "why"), [
    (_away, "host-1/omlx", "ModelHarbor"),
    (_nobody_there, None, "ModelHarbor lists no engine at"),
    (lambda harbor: None, "host-1/typo", "host-1/typo"),
    (_without_agent, "host-1/omlx", "has no agent on host-1"),
    (_older, "host-1/omlx", "is too old to tell"),
    (_says("fast"), "host-1/omlx", "does not understand"),
    (_says(-1), "host-1/omlx", "does not understand"),
])
def test_whatever_is_missing_never_stops_a_run(start, harbor, typed, speeds, change, named, why):
    change(harbor)
    result = start(config=typed(named))
    assert result.code == 0, result.err
    [(speed, measured, because)] = speeds()
    assert (speed, measured) == (7.4e9, 0) and why in because


def test_the_last_figure_counts_while_agent_and_engine_are_away(start_with, harbor, speeds):
    harbor.read_speed, harbor.engines[0].status = MEASURED, "unreachable"
    assert start_with().code == 0 and speeds() == [(MEASURED, 1, None)]


@pytest.mark.parametrize("kind", ["omlx", "berth"])
def test_it_is_the_drive_of_the_host_at_the_providers_address(harbor, kind):
    harbor.engines = [
        Engine(url="http://192.0.2.7:8000"), Engine(type=kind, url="http://192.0.2.5:8000"),
    ]
    harbor.hosts_without_agent, harbor.read_speed = (1,), MEASURED
    provider = ProviderConfig(
        name="studio", type=kind, address="http://192.0.2.5:8000", key_env=None, skip=(),
        modelharbor_engine=None, ssd_bytes_per_s=None, berth=None,
    )
    found = modelharbor.drive_of(ModelHarborConfig(harbor.address, None), provider)
    assert (found.bytes_per_s, found.host, found.problem) == (MEASURED, "host-2", None)


def test_it_only_reads_from_modelharbor(start_with, harbor):
    harbor.read_speed = MEASURED
    start_with()
    assert set(harbor.received) == READING
    assert all("authorization" not in headers for headers in harbor.headers)


def test_without_modelharbor_nothing_is_said_about_it(start, run, studio, speeds):
    result = start(config=f"{studio}    ssd_read_gb_per_s: 7.4\n")
    assert ssd(result) == ssd(run("show")) == []
    assert speeds() == [(7.4e9, 0, None)]


def test_a_run_through_berth_gets_it_too(start, harbor, monkeypatch, speeds):
    harbor.read_speed = MEASURED
    # Its agent knows it by an address that proves nothing, so the user names it.
    harbor.engines = [Engine(type="berth", url="http://127.0.0.1:1")]
    with FakeFrontDoor().running() as door:
        monkeypatch.setenv(KEY_ENV, door.inference_key)
        monkeypatch.setenv(ADMIN_KEY_ENV, door.admin_key)
        door.models = [Served("phi-5-q4")]
        result = start(models=("phi-5-q4",), config=f"""
providers:
  - name: studio
    type: berth
    address: {door.address}
    key_env: {KEY_ENV}
    admin_key_env: {ADMIN_KEY_ENV}
    modelharbor_engine: host-1/berth
modelharbor:
  address: {harbor.address}
""")
    assert result.code == 0, result.err
    assert speeds() == [(MEASURED, 1, None)]


def test_a_stored_provider_gets_it_too(start, run, harbor, typed, speeds):
    harbor.read_speed = MEASURED
    start(config=typed(), answer="n")
    run("providers", "store")
    start(config=typed())
    assert speeds() == [(MEASURED, 1, None)]


# How a load is judged


@pytest.mark.parametrize(("load_s", "is_marked"), [(0.34, False), (0.33, True)])
def test_a_load_is_from_memory_when_it_was_clearly_faster(run, load_s, is_marked):
    past_run(Past(load_s=load_s))  # 3 GB, so 8.82 and 9.09 GB/s, around 1.2 times 7.4
    assert (", from memory" in run("show").line("Load")) == is_marked


def test_results_from_before_the_margin_are_judged_again(run, charted):
    past_run(Past(load_s=0.35))  # 8.6 GB/s, so above 7.4 but not by a fifth
    run("show")
    to_layout_anywhere(13)
    run("show")
    assert [row.load_from_memory for row in charted()] == [0]
    assert ssd(run("show")) == []


def test_another_speed_is_named_only_when_it_changes_a_judgement(run):
    past_run(Past(load_s=0.25), drive=Drive(7e9))  # 12 GB/s
    past_run(Past(load_s=0.25), drive=Drive(7.1e9))
    past_run(Past(load_s=0.25), drive=Drive(14e9))
    assert "read speed" not in run("compare", "1", "2").out
    assert "read speed of the SSD from 7.1 GB/s to 14 GB/s" in " ".join(
        run("compare", "2", "3").out.split()
    )
    series = run("series", QWEN).out
    assert series.count("read speed of the SSD") == 1


def test_the_same_reason_is_not_said_twice():
    speed = SsdSpeed(None, False, "it is gone")
    assert wording.ssd(speed, "studio", said="it is gone") == [
        "SSD       read speed unknown, for the same reason"
    ]


# The pages of a provider


def test_the_page_shows_the_figure_with_time_and_host(app, harbor, typed):
    harbor.read_speed = MEASURED
    shown = shown_of(app(typed()).get("/providers/show?name=studio"))["SSD"]
    at = wording.moment(datetime(2026, 12, 27, 10, 3, 20, tzinfo=UTC))
    assert shown == (
        f"reads 12.5 GB per second Measured by ModelHarbor's agent on host-1, {at}. A load more "
        "than 20% faster came from memory. The 7.4 GB per second set here count only when "
        "ModelHarbor has no speed."
    )
    assert set(harbor.received) == READING - {("GET", "/api/catalog/artifacts")}


def test_the_page_says_why_there_is_none(app, typed):
    shown = shown_of(app(typed()).get("/providers/show?name=studio"))["SSD"]
    assert shown.startswith("reads 7.4 GB per second") and "As set here, because" in shown


def test_the_page_says_that_nobody_can_tell(app, harbor, with_harbor):
    shown = shown_of(app(with_harbor()).get("/providers/show?name=studio"))["SSD"]
    assert re.match("Read speed unknown Nobody can tell .* a job runs on the tier", shown)


def test_a_modelharbor_that_hangs_holds_the_page_up_for_seconds_only(
    app, harbor, with_harbor, monkeypatch
):
    monkeypatch.setattr(modelharbor, "GLANCE_S", 0.3)
    browser = app(with_harbor())
    harbor.hangs = threading.Event()
    began = time.monotonic()
    page = browser.get("/providers/show?name=studio")
    harbor.hangs.set()
    assert time.monotonic() - began < 3 and "did not answer" in shown_of(page)["SSD"]


def test_the_form_says_that_the_field_is_only_the_fallback(app, run, harbor, with_harbor, studio):
    browser = app(with_harbor())
    run("providers", "store")
    assert "Only for when ModelHarbor has no speed" in edit(browser).text
    Path("config/modelknots.yml").write_text(studio, encoding="utf-8")
    assert "Only for when ModelHarbor" not in edit(browser).text
