"""Adding, editing and removing providers in the web app."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest
from conftest import KEY_ENV
from keeping import NAME, SERVER, everything, place
from past import past_run

from modelknots import config, jobs, prompt
from modelknots.results import Results
from modelknots.web.access import PASSWORD, TOKEN

QWEN = "Qwen3-30B-4bit"
NOTHING = "# nothing yet\n"
ELSEWHERE = "http://192.0.2.9:8000"
KEY = "sk-abc-1234-very-secret"
WITH_HARBOR = "modelharbor:\n  address: http://127.0.0.1:9\n  key_env: MODELKNOTS_TEST_HARBOR\n"


@pytest.fixture
def stored_studio(app, run, studio):
    """The web app, with `studio` stored and nothing in the config file."""
    run("providers", "store", config=studio)
    return app(NOTHING)


def in_results() -> list[config.ProviderConfig]:
    with closing(Results(place(), create=False)) as store:
        return store.providers.all()


def edit(browser, name: str = "studio"):
    return browser.get(browser.get(f"/providers/show?name={name}").links["Edit"])


def save_job(name: str, provider: str = "studio", at: str | None = "23:00") -> None:
    schedule = jobs.new_schedule(at, "day") if at else None
    text = prompt.Prompt("night.txt", "It was a dark night.")
    with closing(Results(place(), create=True)) as store:
        store.jobs.add(jobs.Job(name, provider, (), text, 16, None, schedule, None))


# Adding


def test_a_provider_is_added_with_every_setting(app, no_requests):
    browser = app(NOTHING)
    page = browser.get(browser.get("/providers").links["Add a provider"])

    shown = browser.press(
        page, "Save", name="studio", type="omlx", address="http://ai-01.example.lan:8000/",
        key_env="MODELKNOTS_STUDIO_KEY", skip="Phi-5\r\n\r\n Huge Model \r\nPhi-5",
        ssd_read_gb_per_s="7.4", modelharbor_engine="studio/omlx", host="Mac Studio",
        berth_address="http://ai-01.example.lan:8080", berth_key_env="MODELKNOTS_BERTH_KEY",
    )

    assert shown.path == "/providers/show?name=studio" and "Stored with the results" in shown.text
    assert in_results() == [config.ProviderConfig(
        "studio", "omlx", "http://ai-01.example.lan:8000", "MODELKNOTS_STUDIO_KEY",
        ("Phi-5", "Huge Model"), "studio/omlx", 7.4e9,
        config.BerthConfig("http://ai-01.example.lan:8080", "MODELKNOTS_BERTH_KEY"),
        host="Mac Studio",
    )]
    assert "Host Mac Studio" in shown.text
    # What the form shows is what is stored, so saving it as it is changes nothing.
    before = in_results()
    browser.press(edit(browser), "Save")
    assert in_results() == before
    assert browser.service.command is None


def test_a_provider_counts_at_once_for_pages_and_commands(app, run, omlx):
    browser = app(NOTHING)
    browser.press(
        browser.get("/providers/new"), "Save", name="mine", address=omlx.address, key_env=KEY_ENV
    )
    assert QWEN in browser.get("/new").text
    assert QWEN in run("models", "mine").out


def test_a_type_gets_only_the_settings_that_it_takes(app):
    browser = app(NOTHING)
    everything_filled = {
        "address": ELSEWHERE, "key_env": "A_KEY", "admin_key_env": "AN_ADMIN_KEY",
        "modelharbor_engine": "a/b", "berth_address": ELSEWHERE, "berth_key_env": "B_KEY",
    }
    for name, kind in (("door", "berth"), ("mac", "omlx")):
        browser.press(
            browser.get("/providers/new"), "Save", name=name, type=kind, **everything_filled
        )
    door, mac = in_results()

    assert (door.admin_key_env, door.berth) == ("AN_ADMIN_KEY", None)
    assert mac.admin_key_env is None and mac.berth
    assert door.modelharbor_engine == mac.modelharbor_engine == "a/b"


@pytest.mark.parametrize(("filled", "field", "why"), [
    ({"name": ""}, "name", "This is needed"),
    ({"address": "ai-01:8000"}, "address", "This must look like http://"),
    ({"address": ""}, "address", "This is needed"),
    ({"key_env": "my-key"}, "key_env", "This must be the name of an environment variable"),
    ({"type": "berth", "admin_key_env": "A_KEY"}, "key_env", "This is needed"),
    ({"type": "berth", "key_env": "A_KEY"}, "admin_key_env", "This is needed"),
    ({"ssd_read_gb_per_s": "7,4"}, "ssd_read_gb_per_s", "This must be how many GB"),
    ({"host": "http://x"}, "host", "This must be what you call the computer"),
    ({"modelharbor_engine": "omlx"}, "modelharbor_engine", "This must be a host and an engine"),
    ({"berth_address": ELSEWHERE}, "berth_key_env", "This is needed"),
    ({"berth_key_env": "A_KEY"}, "berth_address", "This is needed"),
    ({"berth_address": "x", "berth_key_env": "A_KEY"}, "berth_address", "This must look like"),
])
def test_a_mistake_is_named_at_its_field_and_the_rest_stays(app, filled, field, why):
    browser = app(NOTHING)
    typed = {"name": "studio", "address": ELSEWHERE, "skip": "Phi-5\nGemma"} | filled

    page = browser.press(browser.get("/providers/new"), "Save", **typed)

    assert page.code == 400 and in_results() == []
    [_, after] = page.html.split(f'id="{field}-wrong">')
    assert after.startswith(why)
    assert page.html.count('class="wrong"') == 1 and "One field needs another look" in page.text
    kept = dict(page.form("Save").values)
    for name, value in typed.items():
        assert kept[name] == ("" if value == "my-key" else value)


def test_all_mistakes_are_named_at_once(app):
    browser = app(NOTHING)
    page = browser.press(
        browser.get("/providers/new"), "Save", address="x", key_env="y", ssd_read_gb_per_s="z"
    )
    assert "4 fields need another look" in page.text


@pytest.mark.parametrize("field", ["key_env", "admin_key_env", "berth_key_env"])
@pytest.mark.parametrize("kind", ["omlx", "berth"])
def test_a_key_in_the_wrong_place_is_neither_shown_nor_stored(app, tmp_path, field, kind):
    browser = app(NOTHING)
    # The name is missing, so the page comes back whatever the type does with the field.
    page = browser.press(
        browser.get("/providers/new"), "Save", type=kind, address=ELSEWHERE, **{field: KEY}
    )
    assert page.code == 400 and KEY not in page.html
    assert KEY not in everything(tmp_path)


@pytest.mark.parametrize("address", [
    f"http://me:{KEY}@192.0.2.9", f"http://192.0.2.9/?key={KEY}", f"http://192.0.2.9/#{KEY}",
])
def test_a_password_in_an_address_is_not_shown_again(app, address):
    browser = app(NOTHING)
    page = browser.press(browser.get("/providers/new"), "Save", name="a", address=address)
    assert page.code == 400 and KEY not in page.html
    assert "not shown again, because it may be a key" in page.text


@pytest.mark.parametrize("variable", [
    PASSWORD, TOKEN, "MODELKNOTS_TEST_HARBOR", f"{PASSWORD}_FILE",
    pytest.param("MODELKNOTS_TEST_DB_PASSWORD", marks=pytest.mark.skipif(
        not SERVER, reason="only a database has one"
    )),
])
@pytest.mark.parametrize("field", ["key_env", "berth_key_env"])
def test_no_provider_gets_what_modelknots_has_for_itself(app, variable, field):
    browser = app(WITH_HARBOR)
    page = browser.press(
        browser.get("/providers/new"), "Save", name="a", address=ELSEWHERE,
        **({"berth_address": ELSEWHERE} | {field: variable}),
    )
    assert page.code == 400 and in_results() == []
    assert "This variable is for ModelKnots itself. No provider gets what is in it" in page.text


def test_an_own_variable_is_refused_for_an_admin_key_and_on_editing(stored_studio):
    page = stored_studio.press(
        edit(stored_studio), "Save", type="berth", admin_key_env=PASSWORD
    )
    assert page.code == 400 and "This variable is for ModelKnots itself" in page.text
    assert in_results()[0].type == "omlx"


def test_two_providers_do_not_share_a_name(stored_studio):
    page = stored_studio.press(
        stored_studio.get("/providers/new"), "Save", name="studio", address=ELSEWHERE
    )
    assert page.code == 400 and "There is a provider of this name already" in page.text
    assert len(in_results()) == 1 and in_results()[0].address != ELSEWHERE


# From the config file to the results


def test_those_of_the_config_file_are_copied_before_one_is_added(app, no_requests, studio):
    browser = app(f"{studio}  - name: other\n    type: omlx\n    address: {ELSEWHERE}\n")
    form = browser.get("/providers")
    offer = browser.get(form.links["Add a provider"])
    assert offer.path == "/providers/copy"
    assert [row.split()[0] for row in offer.rows] == ["studio", "other"]
    refused = browser.post("/providers/save", [("name", "a"), ("address", ELSEWHERE)])
    assert refused.code == 400
    assert "Copy the providers of the config file first" in refused.text

    page = browser.press(offer, "Copy them to the results")

    assert page.path == "/providers" and f"stored with the results, in {NAME}" in page.text
    assert len(page.rows) == 2 and "do not count" not in page.text
    browser.press(browser.get("/providers/new"), "Save", name="third", address=ELSEWHERE)
    assert [each.name for each in in_results()] == ["studio", "other", "third"]


def test_copying_again_brings_none_back(app, studio):
    browser = app(f"{studio}  - name: other\n    type: omlx\n    address: {ELSEWHERE}\n")
    offer = browser.get("/providers/copy")
    browser.press(offer, "Copy them to the results")
    browser.press(browser.get("/providers/show?name=other"), "Remove other")

    browser.press(offer, "Copy them to the results")

    assert [each.name for each in in_results()] == ["studio"]


def test_one_of_the_config_file_cannot_be_edited_there(app):
    browser = app()
    page = browser.get("/providers/show?name=studio")
    assert "Edit" not in page.links and "Remove" not in page.text
    assert browser.get(page.links["copy the providers to the results"]).code == 200
    assert browser.get("/providers/edit?name=studio").path == "/providers/copy"


# Editing


def test_a_change_counts_and_keeps_its_place(stored_studio, no_requests):
    stored_studio.press(
        stored_studio.get("/providers/new"), "Save", name="other", address=ELSEWHERE
    )
    page = edit(stored_studio)
    assert "The name stays, because runs, jobs and series go by it" in page.text

    shown = stored_studio.press(page, "Save", skip="Phi-5", ssd_read_gb_per_s="6")

    assert "reads 6 GB per second" in shown.text
    assert [each.name for each in in_results()] == ["studio", "other"]
    assert in_results()[0].skip == ("Phi-5",)


def test_the_name_cannot_be_changed_behind_the_form(stored_studio):
    page = edit(stored_studio)
    sent = stored_studio.press(page, "Save", name="another")
    assert sent.code == 400 and [each.name for each in in_results()] == ["studio"]


def test_a_change_of_someone_else_is_not_overwritten(stored_studio):
    mine, theirs = edit(stored_studio), edit(stored_studio)
    stored_studio.press(theirs, "Save", skip="Theirs")

    page = stored_studio.press(mine, "Save", skip="Mine")

    assert page.code == 409 and "Someone else has changed or removed studio" in page.text
    assert dict(page.form("Save").values)["skip"] == "Mine"
    assert in_results()[0].skip == ("Theirs",)
    assert stored_studio.press(page, "Save").code == 409
    again = stored_studio.get(page.links["Begin again with it as it is now"])
    assert dict(again.form("Save").values)["skip"] == "Theirs"
    assert stored_studio.press(again, "Save", skip="Mine").code == 200


def test_one_that_was_removed_meanwhile_does_not_come_back(stored_studio):
    stored_studio.press(
        stored_studio.get("/providers/new"), "Save", name="other", address=ELSEWHERE
    )
    page = edit(stored_studio)
    stored_studio.press(stored_studio.get("/providers/show?name=studio"), "Remove studio")
    sent = stored_studio.press(page, "Save", skip="Mine")
    assert sent.code == 400 and "removed the provider meanwhile" in sent.text
    assert [each.name for each in in_results()] == ["other"]


def test_of_two_changes_at_once_only_one_is_kept(stored_studio):
    before = in_results()[0]

    def change(number: int) -> bool:
        with closing(Results(place(), create=False)) as store:
            try:
                store.providers.change(before, config.provider_of({
                    "name": "studio", "type": "omlx", "address": f"http://192.0.2.{number}"
                }))
            except Exception as problem:
                assert "someone else has changed studio" in str(problem)
                return False
        return True

    with ThreadPoolExecutor(5) as pool:
        assert sum(pool.map(change, range(1, 6))) == 1


# What is asked first


def test_a_key_goes_to_a_new_address_only_after_a_question(stored_studio, no_requests):
    page = stored_studio.press(edit(stored_studio), "Save", address=ELSEWHERE, skip="A\nB")

    assert f"The key in {KEY_ENV} will be sent to {ELSEWHERE}." in page.text
    assert in_results()[0].address != ELSEWHERE
    shown = stored_studio.press(page, "Yes, save it")
    assert shown.path == "/providers/show?name=studio"
    assert (in_results()[0].address, in_results()[0].skip) == (ELSEWHERE, ("A", "B"))


def test_a_yes_is_only_for_what_was_shown(stored_studio):
    page = stored_studio.press(edit(stored_studio), "Save", address=ELSEWHERE)
    again = stored_studio.press(page, "Yes, save it", address="http://192.0.2.66")
    assert "will be sent to http://192.0.2.66" in again.text
    assert in_results()[0].address not in (ELSEWHERE, "http://192.0.2.66")


def test_the_same_goes_for_both_keys_of_berth_and_for_one_beside_a_provider(app):
    browser = app(NOTHING)
    browser.press(
        browser.get("/providers/new"), "Save", name="door", type="berth", address=ELSEWHERE,
        key_env="A_KEY", admin_key_env="B_KEY",
    )
    page = browser.press(edit(browser, "door"), "Save", address="http://192.0.2.5")
    assert "The keys in A_KEY and B_KEY will be sent to http://192.0.2.5." in page.text

    browser.press(
        browser.get("/providers/new"), "Save", name="mac", address=ELSEWHERE,
        berth_address=ELSEWHERE, berth_key_env="C_KEY",
    )
    page = browser.press(edit(browser, "mac"), "Save", berth_address="http://192.0.2.5")
    assert "The key in C_KEY will be sent to the Berth at http://192.0.2.5." in page.text


def test_jobs_with_set_times_are_named_before_they_go_elsewhere(app):
    browser = app(NOTHING)
    form = browser.get("/providers/new")
    browser.press(form, "Save", name="studio", address=ELSEWHERE)
    save_job("nightly")
    save_job("by hand", at=None)
    save_job("of another", provider="other")
    with closing(Results(place(), create=False)) as store:
        gone = (datetime.now(UTC) - timedelta(days=2)).strftime("%Y-%m-%d 04:05")
        store._storage.execute(
            "UPDATE job SET starts_at = ?, days = NULL WHERE name = ?", (gone, "by hand")
        )

    assert browser.press(edit(browser), "Save", skip="Phi-5").path.startswith("/providers/show")
    page = browser.press(edit(browser), "Save", address="http://192.0.2.5")

    assert (
        "These jobs have set times: nightly. When one is due, it unloads every model at "
        "http://192.0.2.5 without asking."
    ) in page.text
    assert "will be sent" not in page.text
    browser.press(page, "Yes, save it")
    assert in_results()[0].address == "http://192.0.2.5"
    # Also when the jobs were there before their provider.
    page = browser.press(form, "Save", name="other", address=ELSEWHERE)
    assert "These jobs have set times: of another." in page.text and len(in_results()) == 1


# While a run tests it


def test_a_provider_stays_as_it_is_while_a_run_tests_it(stored_studio):
    with closing(Results(place(), create=False)) as other:
        other.have_to_ourselves(in_results()[0])
        page = stored_studio.press(edit(stored_studio), "Save", skip="Phi-5")
        assert page.code == 400 and "is testing studio. It stays as it is" in page.text
        assert dict(page.form("Save").values)["skip"] == "Phi-5"
        shown = stored_studio.get("/providers/show?name=studio")
        refused = stored_studio.press(shown, "Remove studio")
        assert refused.code == 400 and "is testing studio" in refused.text
        assert in_results()[0].skip == ()

    assert stored_studio.press(page, "Save").path == "/providers/show?name=studio"
    stored_studio.press(stored_studio.get("/providers/show?name=studio"), "Remove studio")
    assert in_results() == []


@pytest.mark.parametrize("remove", [False, True])
def test_a_run_does_not_begin_with_settings_that_have_changed_since_its_plan(
    run, start, studio, omlx, remove
):
    run("providers", "store", config=studio)

    def answer() -> str:
        with closing(Results(place(), create=False)) as store:
            [before] = store.providers.all()
            after = None if remove else config.provider_of({
                "name": "studio", "type": "omlx", "address": ELSEWHERE
            })
            store.change_provider(before, after)
        return "y"

    result = start(answer=answer)

    assert result.code == 1 and omlx.chats == []
    assert "the settings of studio have changed since this run was planned" in result.err
    assert not any("unload" in line for line in omlx.log)


# Removing


def test_removing_leaves_the_results(stored_studio, run, no_requests):
    past_run()
    stored_studio.press(
        stored_studio.get("/providers/new"), "Save", name="other", address=ELSEWHERE
    )
    page = stored_studio.get("/providers/show?name=studio")
    assert "Its results stay." in page.text and "count again" not in page.text

    left = stored_studio.press(page, "Remove studio")

    assert left.path == "/providers" and [row.split()[0] for row in left.rows] == ["other"]
    assert QWEN in stored_studio.get("/runs/1").text and run("show").code == 0
    assert stored_studio.get("/series?test=1/Qwen3-30B-4bit").code == 200


def test_one_that_a_job_uses_is_not_removed(stored_studio):
    page = stored_studio.get("/providers/show?name=studio")
    save_job("nightly")
    save_job("weekly", at=None)

    refused = stored_studio.press(page, "Remove studio")
    assert refused.code == 400
    assert "Studio is the provider of nightly, weekly. Remove that first" in refused.text
    assert len(in_results()) == 1
    now = stored_studio.get("/providers/show?name=studio")
    assert "It is the provider of nightly, weekly." in now.text
    assert not any("Remove studio" in form.buttons for form in now.forms)


def test_removing_what_someone_has_changed_is_refused(stored_studio):
    page = stored_studio.get("/providers/show?name=studio")
    stored_studio.press(edit(stored_studio), "Save", skip="Theirs")
    refused = stored_studio.press(page, "Remove studio")
    assert refused.code == 400 and len(in_results()) == 1


def test_without_a_stored_one_those_of_the_config_file_are_named_as_back(app, run, studio):
    run("providers", "store", config=studio)
    browser = app(f"providers:\n  - name: old\n    type: omlx\n    address: {ELSEWHERE}\n")
    save_job("nightly", provider="old")
    page = browser.get("/providers/show?name=studio")
    assert "so those in the config file count again: old." in page.text
    assert "The jobs nightly then start with them at their set times, without asking" in page.text

    assert [row.split()[0] for row in browser.press(page, "Remove studio").rows] == ["old"]


# Who may do it


def test_a_page_of_another_site_changes_no_provider(stored_studio):
    for path in ("save", "remove", "copy"):
        sent = stored_studio.client.post(
            f"/providers/{path}", data={"name": "studio"},
            headers={"Origin": "http://elsewhere.example"},
        )
        assert sent.status_code == 403
    assert len(in_results()) == 1


def test_changing_takes_the_password_and_not_the_token(
    app, run, studio, with_password, monkeypatch
):
    monkeypatch.setenv(TOKEN, "for-the-harbor")
    run("providers", "store", config=studio)
    browser = app(NOTHING)
    for path in ("save", "remove", "copy"):
        sent = browser.client.post(
            f"/providers/{path}", data={"name": "studio"},
            headers={"Origin": browser.address, "Authorization": "Bearer for-the-harbor"},
        )
        assert sent.status_code == 401
    assert len(in_results()) == 1
