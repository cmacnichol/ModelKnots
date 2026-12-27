"""Checking a provider from the web app, and the page with the integrations."""

import html
import re
import threading
import time
from pathlib import Path

import pytest
from conftest import KEY_ENV
from fake_berth import FakeBerth, Load
from fake_front_door import FakeFrontDoor
from fake_modelharbor import Engine
from fake_omlx import Model
from serving import NOBODY

from modelknots import http, modelharbor
from modelknots.web.access import TOKEN

QWEN = "Qwen3-30B-4bit"
BERTH_KEY = "MODELKNOTS_TEST_BERTH_KEY"


def shown_of(page) -> dict[str, str]:
    """What is behind each head on the page."""
    return {
        head: " ".join(html.unescape(re.sub("<[^>]+>", " ", text)).split())
        for head, text in re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", page.html, re.DOTALL)
    }


def check(browser, name: str = "studio"):
    return browser.press(browser.get(f"/providers/show?name={name}"), "Check it now")


# Checking a provider


def test_a_check_says_what_can_be_used_and_changes_nothing(app, omlx, studio):
    omlx.models = [Model(QWEN, loaded=True), Model("Gemma-4"), Model("Phi-5"), Model("A-OCR")]
    browser = app(f"{studio}    skip: [Phi-5, Typo]\n")
    assert browser.get("/providers/show?name=studio").code == 200 and not omlx.received

    page = check(browser)

    shown = shown_of(page)
    assert shown["Provider"] == "Can be used It answers and takes the key"
    assert shown["Engine"] == f"oMLX {omlx.version}"
    assert shown["Models"].startswith("2 can be tested, 2 skipped")
    assert "skip names Typo, which studio does not have" in shown["Models"]
    assert shown["Loaded"] == QWEN and shown["In use"] == "no requests"
    assert "Whether a model loads and answers" in shown["Unchecked"]
    assert "also a wrong one" in shown["Unchecked"]
    assert {method for method, _ in omlx.received} == {"GET"} and not omlx.log and not omlx.chats
    asked = len(omlx.received)
    browser.get("/providers/show?name=studio")
    assert len(omlx.received) == asked
    assert "Check again" in page.form("Check again").buttons


def test_a_wrong_key_is_sent_once_and_told_as_the_command_does(app, omlx, run, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "a-wrong-key-1234")
    browser = app()
    page = check(browser)

    assert len([path for _, path in omlx.received if path != "/openapi.json"]) == 1
    said = run("models", "studio").err.strip().removeprefix("error: ")
    assert shown_of(page)["Provider"] == f"Cannot be used {said}"
    assert "a-wrong-key-1234" not in page.html and "Unchecked" not in shown_of(page)


def test_a_missing_key_and_an_absent_host_are_told(app, monkeypatch, studio):
    monkeypatch.delenv(KEY_ENV)
    browser = app(f"{studio}  - name: away\n    type: llama-server\n    address: {NOBODY}\n")
    assert f"{KEY_ENV}, the variable with the key" in shown_of(check(browser))["Provider"]
    assert "did not answer" in shown_of(check(browser, "away"))["Provider"]


def test_a_berth_beside_it_is_checked_too(app, omlx, studio, monkeypatch):
    with FakeBerth().running() as berth:
        monkeypatch.setenv(BERTH_KEY, berth.key)
        berth.loads = [Load("phi-4-14b-q4")]
        browser = app(
            f"{studio}    berth:\n      address: {berth.address}\n      key_env: {BERTH_KEY}\n"
        )
        shown = shown_of(check(browser))
        assert shown["Its Berth"].startswith("Can be used It answers and takes the key phi-4-14b")
        monkeypatch.setenv(BERTH_KEY, "wrong-berth-key")
        page = check(browser)
        assert shown_of(page)["Provider"].startswith("Can be used")
        assert "did not accept the key" in shown_of(page)["Its Berth"]
        assert "wrong-berth-key" not in page.html
        monkeypatch.delenv(BERTH_KEY)
        assert "is not set" in shown_of(check(browser))["Its Berth"]


def test_both_keys_of_a_berth_are_checked(app, monkeypatch):
    with FakeFrontDoor().running() as door:
        monkeypatch.setenv("MODELKNOTS_TEST_ONE", door.inference_key)
        monkeypatch.setenv("MODELKNOTS_TEST_TWO", door.admin_key)
        browser = app(f"""
providers:
  - {{name: door, type: berth, address: "{door.address}",
     key_env: MODELKNOTS_TEST_ONE, admin_key_env: MODELKNOTS_TEST_TWO}}
""")
        shown = shown_of(check(browser, "door"))
        assert shown["Provider"] == "Can be used It answers and takes both keys"
        assert "also a wrong one" not in shown["Unchecked"]
        assert {method for method, *_ in door.received} == {"GET"}
        monkeypatch.setenv("MODELKNOTS_TEST_ONE", "wrong")
        assert "refused the key in MODELKNOTS_TEST_ONE" in shown_of(check(browser, "door"))[
            "Provider"
        ]


def test_a_host_that_hangs_holds_up_nobody_else(app, omlx, monkeypatch):
    monkeypatch.setattr(http, "ANSWER_S", 1.5)
    omlx.hangs = threading.Event()
    browser = app()
    form = browser.get("/providers/show?name=studio")
    pages = []
    waiting = threading.Thread(target=lambda: pages.append(browser.press(form, "Check it now")))
    waiting.start()
    try:
        while not omlx.received:
            time.sleep(0.01)
        began = time.monotonic()
        assert browser.get("/providers").code == browser.get("/results").code == 200
        again = browser.press(form, "Check it now")
        assert again.code == 400 and "is being checked already" in again.text
        assert waiting.is_alive() and time.monotonic() - began < 1.5
        waiting.join(20)
    finally:
        omlx.hangs.set()
    assert "did not answer (ReadTimeout)" in shown_of(pages[0])["Provider"]
    omlx.hangs = None
    assert shown_of(check(browser))["Provider"].startswith("Can be used")


def test_a_result_is_not_shown_for_other_settings(app, omlx, run):
    browser = app()
    run("providers", "store")
    form = browser.get("/providers/show?name=studio")
    omlx.hangs = threading.Event()
    pages = []
    waiting = threading.Thread(target=lambda: pages.append(browser.press(form, "Check it now")))
    waiting.start()
    try:
        while not omlx.received:
            time.sleep(0.01)
        edit = browser.get("/providers/edit?name=studio")
        browser.press(edit, "Save", key_env="MODELKNOTS_TEST_OTHER")
        assert "MODELKNOTS_TEST_OTHER" in browser.get("/providers/show?name=studio").text
    finally:
        omlx.hangs.set()
        waiting.join(20)
    assert "studio was changed during the check" in pages[0].text
    assert "Can be used" not in pages[0].text and "Provider" not in shown_of(pages[0])
    omlx.hangs = None
    assert "is not set" in shown_of(check(browser))["Provider"]


def test_only_a_form_of_the_app_starts_a_check(app, omlx):
    browser = app()
    assert browser.client.get("/providers/check?name=studio").status_code == 405
    sent = browser.client.post(
        "/providers/check", data={"name": "studio"}, headers={"Origin": "http://else.example"}
    )
    assert sent.status_code == 403 and not omlx.received


# Integrations


def test_without_modelharbor_the_page_says_what_it_would_add(app):
    browser = app()
    page = browser.get(browser.get("/").links["Integrations"])
    assert "Not set up" in page.text and "each result also names the model's alias" in page.text
    assert "modelharbor: address: http://ai-01.example.lan:8765" in page.text
    assert "add this to config/modelknots.yml" in page.text


def test_it_shows_what_modelharbor_is_and_does(app, harbor, with_harbor, omlx, monkeypatch):
    monkeypatch.setenv("MODELKNOTS_TEST_HARBOR", "the-token-of-harbor")
    browser = app(with_harbor(key_env="MODELKNOTS_TEST_HARBOR"))

    page = browser.get("/integrations")

    shown = shown_of(page)
    assert shown["Address"] == harbor.address and shown["Token"] == "MODELKNOTS_TEST_HARBOR Set"
    assert "Results of studio name the alias" in shown["Names"]
    assert "copied for its test through studio" in shown["Copies"]
    assert page.rows == ["studio host-1/omlx Found"]
    assert harbor.received == [("GET", "/api/engines")] and not omlx.received
    assert "authorization" not in harbor.headers[0] and "the-token-of-harbor" not in page.html


@pytest.mark.parametrize(("key_env", "token", "copies"), [
    (None, "None is named", "copies fail if ModelHarbor asks for one"),
    ("MODELKNOTS_TEST_HARBOR", "MODELKNOTS_TEST_HARBOR Not set", "They fail as long as"),
])
def test_it_says_when_copies_may_fail(app, with_harbor, key_env, token, copies):
    shown = shown_of(app(with_harbor(key_env=key_env)).get("/integrations"))
    assert shown["Token"] == token and copies in shown["Copies"]


def test_a_provider_without_an_engine_says_what_settles_it(app, run, harbor, with_harbor):
    harbor.engines[0].url = "http://192.0.2.7:8000"
    browser = app(with_harbor(None))
    page = browser.get("/integrations")
    assert "ModelHarbor lists no engine at" in page.rows[0] and "host-1/omlx" in page.rows[0]
    assert "name it as modelharbor_engine in the config file" in page.rows[0]
    assert shown_of(page)["Names"] == "For no provider now"
    assert shown_of(page)["Copies"].startswith("For no provider now")

    run("providers", "store")
    page = browser.get("/integrations")
    assert "name it as modelharbor_engine of the provider studio" in page.rows[0]
    browser.press(browser.get(page.links["Edit studio"]), "Save", modelharbor_engine="host-1/omlx")
    assert browser.get("/integrations").rows == ["studio host-1/omlx Found"]

    # A wrong name is settled in the same place.
    form = browser.get("/providers/edit?name=studio")
    browser.press(form, "Save", modelharbor_engine="host-1/typo")
    assert "modelharbor_engine of the provider studio settles it" in browser.get(
        "/integrations"
    ).rows[0]


def test_an_engine_without_a_current_report_does_not_count(app, harbor, with_harbor):
    harbor.engines = [Engine(status="unreachable", url=harbor.engines[0].url)]
    page = app(with_harbor()).get("/integrations")
    assert page.rows == [
        "studio host-1/omlx ModelHarbor has no current report about this engine (unreachable) "
        "No report"
    ]
    assert shown_of(page)["Names"] == "For no provider now"


def test_a_provider_that_is_berth_needs_an_engine_only_for_the_ssd(app, harbor, with_harbor):
    door = (
        "  - {name: door, type: berth, address: 'http://192.0.2.5', key_env: A_KEY, "
        "admin_key_env: B_KEY}\n"
    )
    text = with_harbor().replace("\nmodelharbor:", f"{door}modelharbor:")
    browser = app(text)
    page = browser.get("/integrations")
    assert "Only the read speed of the SSD needs it" in page.rows[1]
    harbor.engines.append(Engine(type="berth", url="http://192.0.2.5"))
    assert browser.get("/integrations").rows[1] == (
        "door host-2/berth Only for the read speed of the SSD. Berth itself says which revision it "
        "has loaded Found"
    )
    shown = shown_of(page)
    assert "Results of studio, door name" in shown["Names"]
    assert shown["Copies"].startswith("A model that is not on the SSD can be copied for its test "
                                      "through studio ")


def test_a_modelharbor_that_does_not_answer_holds_the_page_up_for_seconds_only(
    app, harbor, with_harbor, monkeypatch
):
    assert modelharbor.GLANCE_S <= 3
    monkeypatch.setattr(modelharbor, "GLANCE_S", 0.5)
    text = with_harbor()
    browser = app(text)
    harbor.hangs = threading.Event()
    began = time.monotonic()
    page = browser.get("/integrations")
    harbor.hangs.set()
    assert page.code == 200 and time.monotonic() - began < 3
    assert "did not answer (ReadTimeout)" in shown_of(page)["Works now"]
    assert "Nobody can tell" in page.rows[0] and "No answer" in page.text

    path = Path("config/modelknots.yml")
    path.write_text(path.read_text("utf-8").replace(harbor.address, NOBODY), encoding="utf-8")
    assert "did not answer" in shown_of(browser.get("/integrations"))["Works now"]


def test_it_is_there_without_any_provider(app, harbor):
    page = app(f"modelharbor:\n  address: {harbor.address}\n").get("/integrations")
    assert page.code == 200 and "has no providers yet" in page.text and "Answers" in page.text


def test_the_token_of_another_program_opens_neither(app, with_password, monkeypatch, omlx):
    monkeypatch.setenv(TOKEN, "for-the-harbor")
    browser = app()
    shown = {"Authorization": "Bearer for-the-harbor"}
    page = browser.client.get("/integrations", headers=shown, follow_redirects=False)
    assert page.status_code == 303
    sent = browser.client.post(
        "/providers/check", data={"name": "studio"}, headers=shown | {"Origin": browser.address}
    )
    assert sent.status_code == 401 and not omlx.received
