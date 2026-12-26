"""The web app: who may use it, what its pages show, and what one can start with it."""

import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from browsing import Browser
from fake_front_door import Entry, FakeFrontDoor
from keeping import NAME, place
from past import (
    GEMMA,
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

from modelknots import config, service
from modelknots.problems import Problem
from modelknots.results import Results
from modelknots.web import access
from modelknots.web.server import PASSWORD, TOKEN, open_to

SECRET = "correct horse"


@pytest.fixture
def app(run, studio, start):
    """Opens the web app, with the simulated oMLX as `studio`, and a browser for it."""
    opened, browsers = [], []

    def app(config_text: str = studio, address: str = "127.0.0.1:0") -> Browser:
        run("prompts", config=config_text)
        said: list[str] = []
        at_work = service.Service(place(), [], said.append)
        web = open_to(address, at_work, config.DEFAULT_PATH, place(), said.append)
        web.__enter__()
        opened.append((web, at_work))
        [port] = re.findall(r"^The web app is at http://\S+:(\d+)$", said[0])
        browsers.append(Browser(f"http://127.0.0.1:{port}"))
        browsers[-1].service, browsers[-1].said = at_work, said
        return browsers[-1]

    yield app
    for browser in browsers:
        browser.close()
    for web, at_work in opened:
        if at_work.is_busy:
            at_work.command.stop()
            at_work.command.wait(60)
        web.__exit__(None, None, None)


@pytest.fixture
def with_password(monkeypatch):
    monkeypatch.setenv(PASSWORD, SECRET)


# Who may use it


def test_without_a_password_only_this_computer_may_use_it(app):
    browser = app()
    assert browser.get("/").code == 200
    # A name of another site may lead to this computer.
    for host in ("elsewhere.example", "localhost.elsewhere.example", "", "[", "127.0.0.1@x"):
        assert browser.client.get("/", headers={"Host": host}).status_code in (400, 403), host
    port = browser.address.rpartition(":")[2]
    assert browser.client.get("/", headers={"Host": f"localhost:{port}"}).status_code == 200


@pytest.mark.parametrize(
    "address", ["0.0.0.0:0", "[::]:0", "192.0.2.7:8642", "ai-01.example.lan:80"]
)
def test_an_address_that_others_reach_needs_a_password(app, address):
    with pytest.raises(Problem, match=f"needs a password. Put one into {PASSWORD}, or into a file"):
        app(address=address)


def test_a_short_password_is_refused(app, monkeypatch):
    monkeypatch.setenv(PASSWORD, "1234567")
    with pytest.raises(Problem, match="shorter than 8 characters") as told:
        app()
    assert "1234567" not in str(told.value)


@pytest.mark.parametrize("address", ["8642", "nowhere", "127.0.0.1:", "a b:1", "127.0.0.1:99999"])
def test_an_address_needs_a_host_and_a_port(app, address):
    with pytest.raises(Problem, match="is no host with a port, such as 127.0.0.1:8642"):
        app(address=address)


def test_a_port_that_is_taken_is_a_problem(app):
    with socket.create_server(("127.0.0.1", 0)) as other:
        address = f"127.0.0.1:{other.getsockname()[1]}"
        with pytest.raises(Problem, match=f"the web app cannot use {address}"):
            app(address=address)


def test_a_form_of_another_site_does_nothing(app, omlx):
    browser = app()
    chosen = {"provider": "studio", "prompt": "three-men-in-a-boat", "output_tokens": "512"}
    for headers in (
        {"Origin": "http://elsewhere.example"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {},
    ):
        sent = browser.client.post("/new", data=chosen, headers=headers)
        assert sent.status_code == 403, headers
    assert browser.service.command is None and not omlx.log


def test_everything_asks_for_the_password_when_there_is_one(app, with_password, monkeypatch):
    past_run()
    browser = app(address="0.0.0.0:0")
    monkeypatch.setattr(access, "WRONG_S", 0.05)

    login = browser.get("/series?test=1/Qwen3-30B-4bit")
    assert login.path == "/login?next=/series?test=1/Qwen3-30B-4bit"
    assert "night.txt" not in login.text and "Status" not in login.links
    wrong = browser.press(login, "Log in", password="wrong horse")
    assert wrong.code == 401 and "That is not the password" in wrong.text
    for path in ("/live.json", "/api/latest"):
        assert browser.client.get(path).status_code == 401
    assert browser.client.post("/jobs/start", headers={"Origin": browser.address}, data={}
                               ).status_code == 401

    page = browser.press(wrong, "Log in", password=SECRET)
    assert page.path == "/series?test=1/Qwen3-30B-4bit" and page.links["Run 1"]
    assert browser.client.get("/api/latest").status_code == 200

    out = browser.press(page, "Log out")
    assert out.path == "/login" and browser.get("/").path.startswith("/login")


def test_the_login_is_kept_from_scripts_and_other_sites(app, with_password):
    browser = app()
    sent = browser.client.post(
        "/login", data={"password": SECRET}, follow_redirects=False,
        headers={"Origin": browser.address},
    )
    [cookie] = sent.headers.get_list("set-cookie")
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "Secure" not in cookie
    behind_https = browser.client.post(
        "/login", data={"password": SECRET}, follow_redirects=False,
        headers={"Origin": browser.address, "X-Forwarded-Proto": "https"},
    )
    assert "Secure" in behind_https.headers["set-cookie"]


def test_everyone_may_ask_whether_it_works_and_hears_nothing_else(app, with_password, monkeypatch):
    browser = app()
    def ask():
        return browser.client.get("/health", follow_redirects=False)

    assert (ask().status_code, ask().text) == (200, "at work")
    assert browser.client.post("/health", headers={"Origin": browser.address}, data={}
                               ).status_code == 405
    assert browser.client.get("/health/x", follow_redirects=False).status_code == 303

    monkeypatch.setattr(service, "STUCK_S", 0)
    assert (ask().status_code, ask().text) == (503, "stuck")
    # One that ends does not look at the clock any more, and may take minutes to clean up.
    browser.service._is_stopping.set()
    assert ask().status_code == 200


def test_a_login_ends_after_a_while(app, with_password, monkeypatch):
    browser = app()
    monkeypatch.setattr(access, "LASTS_S", 0)
    page = browser.press(browser.get("/"), "Log in", password=SECRET)
    assert page.path.startswith("/login")


@pytest.mark.parametrize(
    "wanted", ["//elsewhere.example", "https://elsewhere.example", r"/\x.example"]
)
def test_a_login_leads_to_no_other_site(app, with_password, wanted):
    browser = app()
    sent = browser.client.post(
        "/login", params={"next": wanted}, data={"password": SECRET}, follow_redirects=False,
        headers={"Origin": browser.address},
    )
    assert sent.headers["location"] == "/"


def test_the_token_of_another_program_only_reads_what_is_meant_for_one(
    app, with_password, monkeypatch, tmp_path
):
    (tmp_path / "token").write_text("for-the-harbor\n", encoding="utf-8")
    monkeypatch.setenv(f"{TOKEN}_FILE", str(tmp_path / "token"))
    past_run()
    browser = app()

    def ask(path, token):
        shown = {"Authorization": f"Bearer {token}"}
        return browser.client.get(path, headers=shown, follow_redirects=False).status_code

    assert ask("/api/latest", "for-the-harbor") == 200
    assert ask("/api/tests", "for-the-harbor") == 200
    assert ask("/api/latest", "another") == 401
    assert ask("/runs", "for-the-harbor") == 303
    assert ask("/live.json", "for-the-harbor") == 401
    assert ask("/providers", "for-the-harbor") == 303
    assert ask("/providers/show?name=studio", "for-the-harbor") == 303


def test_without_a_token_an_empty_one_opens_nothing(app, with_password):
    client = app().client
    for shown in ("Bearer", "Bearer x", "x"):
        answer = client.get("/api/latest", headers={"Authorization": shown})
        assert answer.status_code == 401


def test_a_page_brings_nothing_from_elsewhere_and_is_not_kept(app):
    browser = app()
    page = browser.client.get("/")
    assert page.headers["content-security-policy"].startswith("default-src 'none'")
    assert page.headers["cache-control"] == "no-store"
    assert not re.findall(r'(?:src|href)="(?![/#])', page.text) and "style=" not in page.text
    for name in re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text):
        file = browser.client.get(name)
        assert (file.status_code, file.headers["cache-control"]) == (200, "no-cache")
    assert browser.client.get("/static/../app.py").status_code == 404
    assert browser.client.get("/static/%2e%2e/app.py").status_code == 404


def test_more_than_a_prompt_can_be_is_refused(app, monkeypatch):
    browser = app()
    large = b"x" * (access.LARGEST + 1)
    sent = browser.client.post("/prompts", content=large, headers={"Origin": browser.address})
    assert sent.status_code == 413
    unknown = browser.client.post(
        "/prompts", content=iter([b"x"]), headers={"Origin": browser.address}
    )
    assert unknown.status_code == 411


# What the pages show


def test_every_page_says_what_to_do_when_there_is_nothing_yet(app):
    browser = app()
    assert "Nothing has been measured yet" in browser.get("/").text
    assert "Nothing has been measured yet" in browser.get("/results").text
    assert browser.get("/runs").links["Start the first one"] == "/new"
    assert "No job yet" in browser.get("/jobs").text
    assert "Nothing is going on" in browser.get("/live").text
    assert browser.get("/compare").code == browser.get("/prompts").code == 200
    assert browser.client.get("/live.json").json() == {"count": 0}


def test_the_latest_result_of_each_series_is_shown(app):
    past_run(Past(writing_s=(5,) * 4), Past(GEMMA), version="0.9.0")
    past_run(Past(), Past(preset="fast"), skipped(GEMMA), version="0.9.1")
    page = app().get("/results")

    rows = re.findall(r"<tr>(.*?)</tr>", page.html, re.DOTALL)[1:]
    shown = [" ".join(re.sub(r"<[^>]+>", " ", row).split()) for row in rows]
    assert len(shown) == 3
    by_name = {" ".join(line.split()[:2]): line for line in shown}
    first = by_name[f"{QWEN} default"]
    assert first.startswith(f"{QWEN} default 2,000.0 511.0 0.50 s 1.50 s 3.30 s oMLX 0.9.1 studio")
    assert first.partition("512 out ")[2].startswith("2 ") and f"{QWEN} fast" in by_name
    # The skipped one has no result, so the one before it is still the latest.
    assert shown[2].startswith("Gemma-4 default") and "0.9.0" in shown[2]
    assert page.links["Gemma-4"] == "/series?test=1%2FGemma-4"


def test_the_first_page_counts_what_there_is(app):
    past_run(Past(), failed(GEMMA))
    past_run()
    page = app().get("/")
    assert "Runs 2 with 3 tests" in page.text
    assert "1 tested, 1 failed" in page.text and page.links["Run 2"] == "/runs/2"
    assert "No service at work" in page.text


def test_a_series_is_drawn_with_what_changed(app):
    past_run(version="0.9.0")
    past_run(Past(writing_s=(1.1, 0.8, 1.0, 1.2)), version="0.9.1")
    past_run(failed(), version="0.9.1")
    past_run(
        Past(configuration=with_settings(model={"max_context_window": 131072})), version="0.9.1"
    )
    page = app().get("/series?test=4/Qwen3-30B-4bit")

    names = ["End to end", "Prompt tokens/s", "Generation tokens/s", "Time to first token", "Load"]
    assert re.findall(r"<figcaption><h2>(.*?)</h2>", page.html) == names
    assert page.html.count('class="point') == 3 * len(names)
    assert page.html.count('class="missing"') == len(names)
    assert any(tip.startswith("Run 2, ") and "samples from 425.8 to 638.8" in tip
               for tip in page.tips)
    assert any(tip.startswith("Run 3, ") and "no memory" in tip for tip in page.tips)
    assert "a engine version from 0.9.0 to 0.9.1 Run 2" in page.text
    assert "b max_context_window from 65536 to 131072 Run 4" in page.text
    assert "Series Qwen3-30B-4bit, default preset, through studio" in page.text


def test_a_series_without_any_result_has_no_chart(app):
    past_run(skipped())
    page = app().get("/series?test=1/Qwen3-30B-4bit")
    assert page.code == 200 and "there is nothing to draw" in page.text
    assert "figcaption" not in page.html


def test_a_run_shows_its_tests_and_more_when_asked(app):
    past_run(
        Past(verdicts=(VALID, UNVERIFIED, VALID, VALID)), failed(GEMMA), skipped("Phi-5"),
    )
    browser = app()
    page = browser.get("/runs/1")
    assert "Gemma-4 default failed no memory" in page.text
    assert "Phi-5 default skipped Phi-5 was still in use after 5 minutes" in page.text
    assert "It was." not in page.text

    shown = browser.get(page.links["Show what the models wrote"].replace("&amp;", "&"))
    assert "It was." in shown.text and "Hide what the models wrote" in shown.links
    both = browser.get(shown.links["Show what it was tested with"])
    assert "It was." in both.text and "temperature" in both.text


def test_a_note_is_set_and_taken_away(app, run):
    past_run()
    browser = app()
    page = browser.press(browser.get("/runs/1"), "Save note", note="its  host <b>was</b> busy")
    assert "its host &lt;b&gt;was&lt;/b&gt; busy" in page.html
    assert run("show", "1").line("Note") == "Note its host <b>was</b> busy"
    assert "its host <b>was</b> busy" in browser.get("/runs").text
    browser.press(page, "Save note", note=" ")
    assert "Note" not in run("show", "1").out


def test_what_a_model_is_called_or_writes_is_only_text(app):
    evil = '"><script>alert(1)</script>'
    past_run(Past(evil, artifact=artifact(evil)), engine=evil, version=evil)
    browser = app()
    for path in ("/", "/results", "/runs", "/runs/1?configuration=1&answers=1",
                 "/compare?with=1&with=1", "/static/app.js"):
        page = browser.client.get(path)
        assert "<script>alert" not in page.text, path
    link = browser.get("/results").links[evil]
    assert "<script>alert" not in browser.get(link).html


def test_two_runs_are_compared_from_the_earlier_one(app):
    past_run(Past(writing_s=(1.1, 2.0, 2.0, 2.0)))
    past_run()
    past_run(prompt="Another night.\n")
    browser = app()
    assert "Generation tokens/s 255.5 511.0 100.0% faster" in browser.compare("1", "2").text
    assert "100.0% faster" in browser.compare("2", "1").text
    tests = browser.compare("1/Qwen3-30B-4bit", "2/Qwen3-30B-4bit")
    assert "100.0% faster" in tests.text
    assert "so no tests can be compared" in browser.compare("1", "3").text
    same = browser.compare("2", "2")
    assert same.code == 400 and "Both are the same run 2" in same.text


@pytest.mark.parametrize("path, code, why", [
    ("/runs/7", 400, "There is no run 7"),
    ("/runs/x", 400, "'x' is no number"),
    ("/series?test=1", 400, "1 is a run. A series is of a test, such as 1/NAME"),
    ("/series?test=1/Other", 400, "Other"),
    ("/compare?with=1", 400, "choose two to compare"),
    ("/jobs/show?name=none", 400, "none"),
    ("/prompts/show?name=../secret", 400, "There is no prompt ../secret"),
    ("/new?provider=other", 400, "other"),
])
def test_what_is_not_there_is_said(app, path, code, why):
    past_run()
    page = app().get(path)
    assert why.lower() in page.text.lower(), page.text
    assert page.code == code and "Status" in page.links


def test_another_program_reads_the_latest_results(app):
    number = past_run()
    with closing(Results(place(), create=False)) as store:
        store.set_note(number, "private")
    browser = app()
    answer = browser.client.get("/api/latest")
    [latest] = answer.json()["results"]
    assert "private" not in answer.text
    assert latest.pop("started") and latest.pop("series")
    assert latest == {
        "run": 1, "provider": "studio", "model": QWEN, "preset": "default", "engine": "oMLX",
        "engine_version": "0.8.9", "source_repository": "mlx-community/Qwen3-30B-4bit",
        "quantization": "4bit", "revision": "0123456789abcdef0123456789abcdef01234567",
        "prompt": "night.txt", "output_tokens": 512, "prompt_tokens": 1000, "samples": "valid",
        "samples_used": 3, "prompt_tokens_per_s": 2000.0, "generation_tokens_per_s": 511.0,
        "time_to_first_token_s": 0.5, "load_s": 1.5, "end_to_end_s": 3.3,
        "load_from_memory": False, "end_to_end_is_incomplete": False,
        "url": "/runs/1", "series_url": "/series?test=1%2FQwen3-30B-4bit",
    }
    assert browser.get(latest["series_url"]).code == browser.get(latest["url"]).code == 200


def test_another_program_reads_how_many_requests_were_tests(app):
    past_run(Past(), skipped(GEMMA), Past(GEMMA, artifact=None, error="it was gone"))
    tests = app().client.get("/api/tests").json()["tests"]
    assert [test.pop("ended") >= test["started"] for test in tests] == [True, True]
    assert all(test.pop("started") for test in tests)
    assert tests == [
        {
            "model": QWEN, "alias": artifact().alias, "requests": 4,
            "source_repository": "mlx-community/Qwen3-30B-4bit",
            "revision": "0123456789abcdef0123456789abcdef01234567",
        },
        {
            "model": GEMMA, "alias": None, "requests": 4, "source_repository": None,
            "revision": None,
        },
    ]


def test_a_test_has_no_end_only_while_it_goes_on(app, omlx):
    browser = app()

    def tests():
        found = browser.client.get("/api/tests").json()["tests"]
        return [(test["ended"] is not None, test["requests"]) for test in found]

    seen = []
    omlx.on_chat = lambda number: seen.append(tests())
    browser.press(browser.get("/new"), "Show the plan", model=[QWEN])
    browser.press(browser.wait_for("Start this run?"), "Start")
    browser.wait_for("See run 1")
    assert seen == [[(False, answered)] for answered in range(4)]
    assert tests() == [(True, 4)]


def test_a_test_that_goes_on_has_not_failed(app, omlx, run):
    browser = app()
    begun, looked = threading.Event(), threading.Event()

    def wait(_):
        begun.set()
        looked.wait(30)

    omlx.on_chat = wait
    browser.press(browser.get("/new"), "Show the plan", model=[QWEN])
    browser.press(browser.wait_for("Start this run?"), "Start")
    assert begun.wait(30)
    status, runs, page, shown = (
        browser.get("/").text, browser.get("/runs").text, browser.get("/runs/1").text,
        " ".join(run("show").out.split()),
    )
    looked.set()
    browser.wait_for("See run 1")
    assert "Run 1 , going on" in status and "going on" in runs
    assert "going on it has not ended yet" in page and "Going on it has not ended yet" in shown
    assert not any("ailed" in each for each in (status, runs, page, shown))
    assert "Run 1 , 1 tested" in browser.get("/").text


def test_a_run_that_broke_off_says_so(app):
    past_run(ended=False)
    assert "Run 1 , 1 tested, not ended" in app().get("/").text


def test_the_end_of_a_test_that_broke_off_is_about_right(app, monkeypatch):
    began = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
    monkeypatch.setattr("modelknots.results.now", began.isoformat)
    monkeypatch.setattr(Results, "end_test", lambda *_, **__: None)
    past_run(ended=False)
    [test] = app().client.get("/api/tests").json()["tests"]
    # A load of 1.5 s and four answers, of 1.8 s and three times 1.5 s.
    assert datetime.fromisoformat(test["ended"]) - began == timedelta(seconds=7.8)


@pytest.mark.parametrize("days", ["0", "367", "-1", "1.5", "x", "", "٣"])
def test_a_wrong_number_of_days_is_refused(app, days):
    past_run()
    answer = app().client.get("/api/tests", params={"days": days})
    assert answer.status_code == 400 and "from 1 to 366" in answer.json()["error"]


def test_another_program_gets_an_empty_answer_before_the_first_run(app):
    client = app().client
    assert client.get("/api/tests").json() == {"tests": []}
    assert client.get("/api/latest").json() == {"results": []}


# Starting a run


def test_a_run_is_started_from_the_browser(app, omlx, run):
    omlx.models[0].profiles = {"fast": True}
    browser = app()
    page = browser.get("/new")
    assert "oMLX 0.8.9, nothing loaded Idle" in page.text

    browser.press(
        page, "Show the plan", model=[QWEN, f"{QWEN}:fast", "Phi-5"], output_tokens="64",
        note="after  the update",
    )
    asked = browser.wait_for("Start this run?")
    assert "3, in this order" in asked.text and "It asks you" in browser.get("/runs").links
    assert not omlx.log

    assert browser.press(asked, "Start").path == "/live"
    over = browser.wait_for("See run 1")
    assert "Finished" in over.text and not browser.service.is_busy
    page = browser.get(over.links["See run 1"])
    assert "Phi-5" in page.text and "Gemma-4" not in page.text and "64 tokens out" in page.text
    assert run("show", "1").line("Note") == "Note after the update"
    assert {chat["max_tokens"] for chat in omlx.chats} == {64}
    assert not any(model.loaded for model in omlx.models)


def test_nothing_is_tested_after_a_no(app, omlx):
    browser = app()
    browser.press(browser.get("/new"), "Show the plan", model=[QWEN])
    asked = browser.wait_for("Start this run?")
    browser.press(asked, "Don't start")
    over = browser.wait_for("[y/N] n")
    assert not omlx.log and "See run" not in over.text
    assert "Nothing has been measured yet" in browser.get("/").text


def test_a_run_is_stopped_from_the_browser(app, omlx, run):
    omlx.on_chat = lambda number: time.sleep(1)
    browser = app()
    browser.press(browser.get("/new"), "Show the plan", model=[QWEN, "Gemma-4"])
    browser.press(browser.wait_for("Start this run?"), "Start")
    running = browser.wait_for("Loading Qwen3-30B-4bit")
    while not omlx.chats:
        time.sleep(0.02)

    stopping = browser.press(running, "Stop")
    # From a page that is not up to date. It must not end the clean-up.
    browser.press(running, "Stop")
    assert "Cleaning up" in stopping.text or "Stopped" in stopping.text
    browser.wait_for("Stopped")
    assert not any(model.loaded for model in omlx.models)
    assert "interrupted" in run("show").out and "not ended" not in run("show").out


def test_an_old_page_answers_no_new_question(app, omlx):
    browser = app()
    browser.press(browser.get("/new"), "Show the plan", model=[QWEN])
    old = browser.wait_for("Start this run?")
    browser.press(old, "Don't start")
    browser.wait_for("[y/N] n")
    again = browser.press(old, "Start")
    assert again.code == 400 and "answered already" in again.text
    assert browser.service.command.wait(30)

    browser.press(browser.get("/new"), "Show the plan", model=["Gemma-4"])
    new = browser.wait_for("Start this run?")
    wrong = browser.press(old, "Start")
    assert wrong.code == 400 and "something else is going on" in wrong.text.lower()
    assert browser.service.command.question == "Start?" and not omlx.log
    browser.press(new, "Don't start")


def test_only_one_thing_goes_on_at_a_time(app):
    browser = app()
    page = browser.get("/new")
    browser.press(page, "Show the plan", model=[QWEN])
    asked = browser.wait_for("Start this run?")
    second = browser.press(page, "Show the plan", model=["Phi-5"])
    assert second.code == 400 and "Nothing was started" in second.text
    assert "Show the plan" in browser.get("/new").form("Show the plan").disabled
    browser.press(asked, "Don't start")


def test_a_refused_start_says_why(app, omlx):
    browser = app()
    page = browser.get("/new")
    omlx.models[0].loaded, omlx.models[0].running = True, 1
    browser.press(page, "Show the plan", model=["Gemma-4"])
    over = browser.wait_for("Ended")
    assert f"{QWEN} is answering a request or loading. Nothing was started" in over.text
    assert not omlx.log


@pytest.mark.parametrize("changed, why", [
    ({"prompt": "prompt.txt"}, "There is no prompt prompt.txt"),
    ({"prompt": ""}, "Choose a prompt"),
    ({"prompt": "stored:other"}, "other"),
    ({"output_tokens": "1"}, "2"),
    ({"output_tokens": "many"}, "many"),
    ({"until": "25:00"}, "25:00"),
    ({"provider": "other"}, "other"),
])
def test_what_cannot_be_tested_is_refused_at_once(app, changed, why):
    browser = app()
    chosen = {"provider": "studio", "prompt": "three-men-in-a-boat", "output_tokens": "512",
              "do": "start"} | changed
    page = browser.post("/new", chosen.items())
    assert page.code == 400 and why.lower() in page.text.lower()
    assert browser.service.command is None


def test_a_name_is_never_taken_for_an_option(app, run):
    browser = app()
    chosen = [("provider", "studio"), ("prompt", "three-men-in-a-boat"), ("output_tokens", "512"),
              ("do", "start"), ("model", "--note=mine"), ("model", "--help")]
    browser.post("/new", chosen)
    over = browser.wait_for("Ended")
    assert "--note=mine" in over.text and "usage" not in over.text.lower()


def test_models_that_have_to_be_picked_or_copied_are_listed_apart(app, with_harbor, glm):
    text = with_harbor().replace("    type: omlx\n", "    type: omlx\n    skip: [Phi-5]\n")
    page = app(text).get("/new")
    assert "ModelHarbor would copy these to ssd first glm-5 17.0 GB from nas" in page.text
    assert "1 that a run skips unless you pick them Phi-5" in page.text


def test_a_provider_that_is_away_can_be_asked_again(app, omlx):
    text = f"""
providers:
  - name: one
    type: omlx
    address: {omlx.address}
    key_env: MODELKNOTS_TEST_KEY
  - name: away
    type: omlx
    address: http://127.0.0.1:9
    key_env: MODELKNOTS_TEST_KEY
"""
    browser = app(text)
    page = browser.get("/new")
    assert "Choose a provider" in page.text and "Models" not in page.text
    away = browser.press(page, "Look at it", provider="away")
    assert away.code == 200 and "away" in away.text and "Show the plan" not in away.text
    assert "Show the plan" in browser.press(away, "Look at it", provider="one").text


def test_a_stored_provider_counts_without_a_restart(app, run, studio):
    browser = app("providers: []\n")
    none = browser.get("/new")
    assert none.code == 200 and "has no providers yet" in none.text
    assert browser.get(none.links["See the providers"]).code == 200

    run("providers", "store", config=studio)
    run("prompts", config="providers: []\n")
    page = browser.get("/new")
    assert QWEN in page.text
    browser.press(page, "Show the plan", model=[QWEN])
    browser.press(browser.wait_for("Start this run?"), "Start")
    browser.wait_for("See run 1")

    saved = browser.press(browser.get("/new"), "Save job", name="by hand", model=[QWEN])
    assert saved.path.startswith("/jobs/show") and "by hand" in saved.text


def test_models_behind_berth_are_tested_with_their_workloads(app, harbor, monkeypatch):
    with FakeFrontDoor(models=[Entry("phi-5-q4")]).running() as door:
        door.workloads = [Entry("coding", "phi-5-q4", options={"threads": 8})]
        door.reaches_omlx = False
        monkeypatch.setenv("MODELKNOTS_INFERENCE_KEY", door.inference_key)
        monkeypatch.setenv("MODELKNOTS_ADMIN_KEY", door.admin_key)
        browser = app(f"""
providers:
  - name: front-door
    type: berth
    address: {door.address}
    key_env: MODELKNOTS_INFERENCE_KEY
    admin_key_env: MODELKNOTS_ADMIN_KEY
modelharbor:
  address: {harbor.address}
""")
        page = browser.get("/new")
        assert "Until someone can, no sample is valid" in page.text
        assert "no model copied for a test through Berth" in page.text

        browser.press(page, "Show the plan", model=["phi-5-q4:coding"])
        browser.press(browser.wait_for("Start this run?"), "Start")
        over = browser.wait_for("See run 1")
        assert "phi-5-q4 coding" in browser.get(over.links["See run 1"]).text


def test_a_host_that_somebody_has_reserved_is_marked(app, monkeypatch):
    with FakeFrontDoor(models=[Entry("phi-5-q4")], can_reserve=True).running() as door:
        monkeypatch.setenv("MODELKNOTS_INFERENCE_KEY", door.inference_key)
        monkeypatch.setenv("MODELKNOTS_ADMIN_KEY", door.admin_key)
        browser = app(f"""
providers:
  - name: front-door
    type: berth
    address: {door.address}
    key_env: MODELKNOTS_INFERENCE_KEY
    admin_key_env: MODELKNOTS_ADMIN_KEY
""")
        assert "Idle" in browser.get("/new").text

        door.reserve_for("nightly-bench")
        page = browser.get("/new")
        assert "Reserved for nightly-bench until " in page.text and "Idle" not in page.text


# Providers

TWO = """
providers:
  - name: studio
    type: omlx
    address: http://ai-01.example.lan:8000
    key_env: MODELKNOTS_TEST_STUDIO
    skip: [Phi-5, Huge-Model]
    modelharbor_engine: studio/omlx
    ssd_read_gb_per_s: 7.4
    berth:
      address: http://ai-01.example.lan:8080
      key_env: MODELKNOTS_TEST_BERTH
  - name: work station
    type: llama-server
    address: http://127.0.0.1:9
"""


@pytest.fixture
def no_requests(monkeypatch):
    """Fails when the web app asks anyone."""
    def ask(*_, **__):
        raise AssertionError("a provider was asked")

    monkeypatch.setattr("modelknots.http.Api.__init__", ask)


def rows_of(page) -> list[str]:
    """What the rows of its lists say."""
    [found] = re.findall(r'<ul class="rows">(.*?)</ul>', page.html, re.DOTALL)
    return [
        " ".join(re.sub(r"<[^>]+>", " ", row).split())
        for row in re.findall(r"<li>(.*?)</li>", found, re.DOTALL)
    ]


def test_the_providers_are_listed_without_asking_one(app, no_requests, monkeypatch):
    monkeypatch.setenv("MODELKNOTS_TEST_STUDIO", "the-key-of-studio")
    browser = app(TWO)

    page = browser.get(browser.get("/").links["Providers"])

    assert rows_of(page) == [
        "studio http://ai-01.example.lan:8000 omlx Key missing",
        "work station http://127.0.0.1:9 llama-server No key",
    ]
    assert "These are from the config file, config/modelknots.yml." in page.text
    monkeypatch.setenv("MODELKNOTS_TEST_BERTH", "the-key-of-berth")
    assert rows_of(browser.get("/providers"))[0].endswith("omlx Keys set")
    assert browser.get(page.links["work station"]).path == "/providers/show?name=work station"


def test_a_provider_shows_what_is_set_and_nothing_else(app, no_requests):
    browser = app(TWO)

    full = browser.get("/providers/show?name=studio").text
    for shown in (
        "Type omlx", "Address http://ai-01.example.lan:8000", "Skips Phi-5 Huge-Model",
        "SSD reads 7.4 GB per second", "ModelHarbor calls it studio/omlx",
        "Berth http://ai-01.example.lan:8080", "Set up in config/modelknots.yml",
    ):
        assert shown in full
    bare = browser.get("/providers/show?name=work%20station")
    assert "It asks for no key" in bare.text
    for absent in ("Skips", "SSD", "ModelHarbor", "Berth"):
        assert absent not in bare.text


def test_a_provider_that_is_berth_names_both_keys(app, no_requests):
    page = app("""
providers:
  - {name: door, type: berth, address: "http://ai-01.example.lan:8080",
     key_env: MODELKNOTS_TEST_ONE, admin_key_env: MODELKNOTS_TEST_TWO}
""").get("/providers/show?name=door")

    assert rows_of(page) == [
        "Key MODELKNOTS_TEST_ONE Not set", "Admin key MODELKNOTS_TEST_TWO Not set"
    ]


def test_a_key_is_never_shown_only_whether_there_is_one(app, monkeypatch, tmp_path):
    secret, file = "a-very-secret-key-1234", tmp_path / "key"
    browser = app(TWO)

    def shown() -> str:
        pages = [browser.get(path) for path in ("/providers", "/providers/show?name=studio")]
        for page in pages:
            assert secret not in page.html and "secret" not in page.html
            assert str(tmp_path) not in page.html and str(len(secret)) not in page.text
        return rows_of(pages[1])[0]

    assert shown() == "Key MODELKNOTS_TEST_STUDIO Not set"
    monkeypatch.setenv("MODELKNOTS_TEST_STUDIO", secret)
    assert shown() == "Key MODELKNOTS_TEST_STUDIO Set"
    monkeypatch.setenv("MODELKNOTS_TEST_STUDIO", f"{secret} and more")
    assert shown() == (
        "Key MODELKNOTS_TEST_STUDIO Set, but has a space, line break or other character that a key "
        "cannot have Not usable"
    )
    monkeypatch.delenv("MODELKNOTS_TEST_STUDIO")
    monkeypatch.setenv("MODELKNOTS_TEST_STUDIO_FILE", str(file))
    assert "names could not be read (FileNotFoundError) Not usable" in shown()
    file.write_text(f"{secret}\n", encoding="utf-8")
    assert shown() == (
        "Key MODELKNOTS_TEST_STUDIO Set through MODELKNOTS_TEST_STUDIO_FILE Set"
    )


def test_the_page_says_when_the_providers_are_stored_and_what_does_not_count(app, run, studio):
    browser = app()
    run("providers", "store", config=studio)
    run("prompts", config=TWO)

    page = browser.get("/providers")

    assert [row.split()[0] for row in rows_of(page)] == ["studio"]
    assert f"These are stored with the results, in {NAME}." in page.text
    assert "has other settings for studio, work station, which do not count" in page.text
    one = browser.get(page.links["studio"])
    assert f"Set up in {NAME} Stored with the results" in one.text


def test_without_a_provider_the_page_says_how_to_add_one(app):
    page = app("providers: []\n").get("/providers")

    assert page.code == 200
    assert "config/modelknots.yml has no providers yet. Add one, as" in page.text


def test_a_problem_with_a_provider_is_shown(app, run):
    browser = app(TWO)
    unknown = browser.get("/providers/show?name=laptop")
    assert unknown.code == 400 and "It has: studio, work station" in unknown.text
    run("prompts", config=TWO.replace("llama-server", "other"))
    assert "The type of provider 'work station' must be one of" in browser.get(
        "/providers/show?name=work%20station"
    ).text
    run("prompts", config=TWO.replace("7.4", "7400"))
    for path in ("/providers", "/providers/show?name=studio"):
        wrong = browser.get(path)
        assert wrong.code == 400 and "ssd_read_gb_per_s must be" in wrong.text


def test_new_run_leads_to_the_providers_and_back(app):
    browser = app()
    page = browser.get(browser.get("/new").links["How they are set up"])
    one = browser.get(page.links["studio"])
    assert QWEN in browser.get(one.links["Look at its models"]).text


# Jobs and prompts


def test_a_job_is_saved_shown_started_and_removed(app, run, omlx):
    browser = app()
    page = browser.press(
        browser.get("/new"), "Save job", name="nightly", model=[QWEN], when="days", at="23:00",
        day=["mon", "thu"], until="06:30", wait="90", note="mine",
    )
    assert page.path == "/jobs/show?name=nightly" and not omlx.log
    assert "every mon, thu at 23:00, until 06:30" in run("job", "list").out
    assert "No service is at work, so nothing starts this job at its time" in page.text
    assert "up to 90 minutes" in page.text and "mine" in page.text
    assert "It has not run yet" in browser.get("/jobs").text

    browser.press(page, "Show the plan")
    browser.press(browser.wait_for("Start this run?"), "Start")
    browser.wait_for("See run 1")
    page = browser.get("/jobs/show?name=nightly")
    assert page.links["Run 1"] == "/runs/1"
    assert browser.get("/runs/1").links["Job nightly"] == "/jobs/show?name=nightly"

    assert browser.press(page, "Remove nightly").path == "/jobs"
    assert "nightly" not in run("job", "list").out


def test_a_job_can_be_for_once_or_by_hand(app, run):
    browser = app()
    form = browser.get("/new")
    browser.press(form, "Save job", name="once", when="once", date="2031-02-03", at="04:05")
    browser.press(form, "Save job", name="by hand")
    listed = run("job", "list").out
    assert "once, 2031-02-03 at 04:05" in listed and "studio, every chat model, by hand" in listed


@pytest.mark.parametrize("filled, why", [
    ({"name": ""}, "name"),
    ({"when": "days", "at": "23:00"}, "choose the days"),
    ({"when": "days", "day": ["mon"]}, "needs the time"),
    ({"when": "once", "at": "04:05", "date": "2001-01-01"}, "2001"),
    ({"wait": "0"}, "0"),
])
def test_a_job_that_makes_no_sense_is_not_saved(app, run, filled, why):
    browser = app()
    page = browser.press(browser.get("/new"), "Save job", **({"name": "one"} | filled))
    assert page.code == 400 and why in page.text.lower()
    assert "no job" in run("job", "list").out.lower()


def test_prompts_are_added_shown_used_and_removed(app, run, omlx):
    browser = app()
    page = browser.press(
        browser.get("/prompts"), "Add prompt", file=("C:\\texts\\night.txt", b"A dark night.\r\n")
    )
    assert page.path == "/prompts" and "night.txt" in page.links
    page = browser.press(page, "Add prompt", name="mine", text="A bright <day>.\nTell it.")
    assert "A bright &lt;day&gt;.\nTell it." in browser.get(page.links["mine"]).html

    browser.press(browser.get("/new"), "Save job", name="one", prompt="stored:mine")
    page = browser.get("/prompts")
    assert "Used by one" in page.text
    assert not any("Remove mine" in form.buttons for form in page.forms)
    kept = browser.post("/prompts/remove", [("name", "mine")])
    assert kept.code == 400 and "one" in kept.text
    page = browser.press(page, "Remove night.txt")
    assert "night.txt" not in page.text

    browser.press(browser.get("/new"), "Show the plan", model=[QWEN], prompt="stored:mine")
    browser.press(browser.wait_for("Start this run?"), "Start")
    browser.wait_for("See run 1")
    assert "A bright <day>." in omlx.chats[0]["messages"][-1]["content"]


@pytest.mark.parametrize("sent, why", [
    ({"text": "A night."}, "needs a name"),
    ({"name": "one"}, "one"),
    ({"name": "one", "file": ("one.txt", b"\xff\xfe\x00")}, "one"),
])
def test_a_prompt_without_a_name_or_text_is_refused(app, sent, why):
    browser = app()
    page = browser.press(browser.get("/prompts"), "Add prompt", **sent)
    assert page.code == 400 and why in page.text
    assert "characters" not in browser.get("/prompts").text


@pytest.mark.parametrize("name, part", [
    ("three-men-in-a-boat", "Montmorency"),
    ("sqlite-printf", '#include "sqliteInt.h"'),
    ("the-spring-chart", "It is called the Spring Chart."),
])
def test_a_built_in_prompt_can_be_read(app, name, part):
    browser = app()
    assert name in browser.get("/prompts").text
    assert part in browser.get(f"/prompts/show?name={name}").text


# Beside the service


def _served(folder: Path, *more: str, **environment: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "modelknots", "serve", *more],
        cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        env=os.environ | {"PYTHONUNBUFFERED": "1"} | environment,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )


def test_the_service_serves_it_and_takes_it_along(studio, run, start, omlx, tmp_path):
    run("models", "studio", config=studio)
    process = _served(tmp_path, "--web", "127.0.0.1:0")
    try:
        [address] = re.findall(r"^The web app is at (\S+)$", process.stdout.readline())
        assert "The service is at work on " in process.stdout.readline()
        browser = Browser(address)
        assert "Service at work on" in browser.get("/").text
        omlx.on_chat = lambda number: time.sleep(2)
        browser.press(browser.get("/new"), "Show the plan", model=[QWEN])
        browser.press(browser.wait_for("Start this run?"), "Start")
        while not omlx.chats:
            time.sleep(0.02)

        process.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM))
        out, _ = process.communicate(timeout=60)

        assert process.returncode == 0, out
        assert "The service ends as soon as the run has cleaned up" in out
        assert not any(model.loaded for model in omlx.models)
        with pytest.raises(httpx.TransportError):
            browser.get("/")
        browser.close()
    finally:
        process.kill()
        process.communicate()


def test_a_missing_package_is_named(run, studio, monkeypatch):
    for name in [name for name in sys.modules if name.startswith("modelknots.web")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    told = run("serve", "--web", config=studio)
    assert told.code == 1 and "`uv sync --extra web` installs what it needs" in told.err


def test_nobody_answering_is_a_no(app, omlx, monkeypatch):
    browser = app()
    browser.press(browser.get("/new"), "Show the plan", model=[QWEN])
    browser.wait_for("Start this run?")
    at_work = browser.service
    at_work._take_no_for_an_answer()
    assert at_work.command.question

    # Less than 0, because a clock may show the same time twice.
    monkeypatch.setattr(service, "ANSWER_S", -1)
    at_work._take_no_for_an_answer()
    assert at_work.command.wait(30) and not omlx.log
    assert any("So it is no" in line for line in browser.said)
