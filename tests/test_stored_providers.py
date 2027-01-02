"""Providers that are stored with the results, and which ones count then."""

import re
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import KEY_ENV, to_layout_anywhere
from fake_omlx import Model
from keeping import DATABASE, NAME, everything, on_the_server, only_in_postgresql, opened, place
from past import past_run

from modelknots import config, tables
from modelknots.results import Results

QWEN = "Qwen3-30B-4bit"
FILE = "config/modelknots.yml"
NOTHING = "# nothing yet\n"
"""A config file without any provider."""
FULL = """
providers:
  - name: studio
    type: omlx
    address: http://ai-01.example.lan:8000/
    host: Mac Studio
    key_env: MODELKNOTS_STUDIO_KEY
    skip: [Phi-5, "2026-12-24"]
    modelharbor_engine: studio/omlx
    ssd_read_gb_per_s: 7.4
    berth:
      address: http://ai-01.example.lan:8080
      key_env: MODELKNOTS_BERTH_KEY
  - name: front-door
    type: berth
    address: http://ai-01.example.lan:8080
    key_env: MODELKNOTS_BERTH_INFERENCE_KEY
    admin_key_env: MODELKNOTS_BERTH_ADMIN_KEY
  - name: workstation
    type: llama-server
    address: http://127.0.0.1:8080
"""


def laptop(address: str = "http://192.0.2.9:8000") -> str:
    return f"providers:\n  - name: laptop\n    type: omlx\n    address: {address}\n"


@pytest.fixture
def store(run):
    return lambda text: run("providers", "store", config=text)


def in_results() -> list[config.ProviderConfig]:
    with closing(Results(place(), create=False)) as store:
        return store.providers.all()


# Storing and listing them


def test_every_setting_is_the_same_once_it_is_stored(store):
    result = store(FULL)

    assert (result.code, result.err) == (0, "")
    assert result.out == (
        "Stored    studio, front-door, workstation\n"
        f"The providers in {NAME} count now, and those in {FILE} do not\n"
    )
    assert tuple(in_results()) == config.load(Path(FILE)).providers
    assert all(each.is_stored for each in in_results())


def test_the_list_says_where_the_providers_are_from(run, store):
    listed = [
        "  studio       omlx at http://ai-01.example.lan:8000, key in MODELKNOTS_STUDIO_KEY, key "
        "of its Berth in MODELKNOTS_BERTH_KEY",
        "  front-door   berth at http://ai-01.example.lan:8080, key in "
        "MODELKNOTS_BERTH_INFERENCE_KEY, admin key in MODELKNOTS_BERTH_ADMIN_KEY",
        "  workstation  llama-server at http://127.0.0.1:8080, no key",
    ]
    before = run("providers", config=FULL)
    assert (before.code, before.err) == (0, "")
    assert before.out.splitlines() == [f"Providers in {FILE}", *listed]

    store(FULL)

    after = run("providers", config=NOTHING)
    assert (after.code, after.err) == (0, "")
    assert after.out.splitlines() == [f"Providers in {NAME}", *listed]


def test_listing_them_makes_no_results(run, tmp_path):
    run("providers", config=FULL)

    assert not (tmp_path / "data").exists()


def test_one_that_is_stored_already_stays_as_it_is(store, studio):
    store(laptop("http://192.0.2.9:8000"))

    result = store(studio + laptop("http://192.0.2.77:8000").removeprefix("providers:\n"))

    assert result.code == 0
    assert result.line("Stored") == "Stored studio"
    assert result.under("Known") == ["laptop", "What was there stays as it is"]
    assert [(each.name, each.address) for each in in_results()][0] == (
        "laptop", "http://192.0.2.9:8000"
    )
    again = store(studio)
    assert again.code == 0 and again.line("Stored") == "Stored nothing"
    assert len(in_results()) == 2


def test_there_has_to_be_one_to_store(store, tmp_path):
    result = store(NOTHING)

    assert (result.code, result.out) == (1, "")
    assert result.err == f"error: {FILE} has no provider that could be stored\n"
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    ("text", "why"),
    [
        (laptop() + "    key_env: sk-1234-secret\n", "key_env must be the name of an environment"),
        (laptop() + "    ssd_read_gb_per_s: 7400\n", "ssd_read_gb_per_s must be"),
        (laptop() + laptop().removeprefix("providers:\n"), "two providers with the same name"),
        (
            FULL + "  - name: odd\n    type: other\n    address: http://192.0.2.9\n",
            "the type of provider 'odd' must be one of",
        ),
    ],
)
def test_a_mistake_in_the_config_file_stores_nothing(store, tmp_path, text, why):
    result = store(text)

    assert result.code == 1 and why in result.err
    assert "sk-1234-secret" not in result.out + result.err
    assert not (tmp_path / "data").exists()


def test_no_key_gets_into_the_results(run, store, start, omlx, studio, tmp_path):
    shown = store(studio)
    listed, looked, tested = run("providers"), run("models", "studio"), start()

    assert tested.code == looked.code == 0
    assert KEY_ENV in everything(tmp_path) and omlx.key not in everything(tmp_path)
    for each in (shown, listed, looked, tested):
        assert omlx.key not in each.out + each.err


# Which ones count


def test_every_command_finds_a_stored_provider(run, store, start, studio):
    store(studio)

    assert QWEN in run("models", "studio", config=NOTHING).out
    assert start(config=NOTHING).code == 0
    saved = run("job", "add", "nightly", "studio", "--prompt", "prompt.txt")
    assert (saved.code, saved.err) == (0, "")
    assert run("job", "start", "nightly").code == 0
    assert run("show").line("Started").startswith("Started ")


def test_only_the_stored_ones_count_and_the_others_are_named(run, store, studio):
    store(studio)
    other = laptop() + studio.replace("\nproviders:\n", "").replace("omlx\n", "llama-server\n")

    looked = run("models", "studio", config=other)

    assert looked.code == 0 and "oMLX" in looked.out
    note = (
        f"note: {FILE} has other settings for laptop, studio, which do not count. The providers in "
        f"{NAME} do\n"
    )
    assert looked.err == note
    missing = run("models", "laptop")
    assert missing.code == 1
    assert missing.err == (
        f"{note}error: there is no provider 'laptop' in {NAME}. It has: studio\n"
    )


def test_the_same_settings_in_both_need_no_note(run, store, studio):
    store(studio)

    assert run("models", "studio").err == ""


def test_other_results_have_providers_of_their_own(run, store, studio):
    store(studio)

    result = run("providers", "--results", "mine.db", config=laptop())

    assert result.out.splitlines()[0] == f"Providers in {FILE}"
    assert "laptop" in result.out and "studio" not in result.out + result.err


@pytest.mark.parametrize("text", ["", NOTHING, "providers: []\n"])
@pytest.mark.parametrize("command", [("providers",), ("models", "studio")])
def test_without_any_it_says_how_to_add_one(run, command, text):
    result = run(*command, config=text)

    assert (result.code, result.out) == (1, "")
    assert result.err == (
        f"error: {FILE} has no providers yet. Add one, as config/modelknots.example.yml shows\n"
    )


def test_a_message_about_a_setting_says_where_that_is(run, store, omlx, with_harbor):
    omlx.models = [Model(QWEN), Model("Huge-Model")]
    text = with_harbor(None).replace("    type: omlx\n", "    type: omlx\n    skip: [Huge-Model]\n")
    before = run("models", "studio", config=text)
    store(text)
    after = run("models", "studio")

    for result, where in ((before, "in the config file"), (after, "of the provider studio")):
        assert result.line("Huge-Model") == f"Huge-Model named under skip {where}"
        assert f"name it as modelharbor_engine {where}: host-1/omlx" in result.out


# Results of older layouts and other files


def test_older_results_get_the_table_and_keep_what_they_have(run, store, studio):
    past_run()
    before = run("show")
    to_layout_anywhere(12)
    with pytest.raises(Exception, match="provider"), opened(Path()) as db:
        db.execute("SELECT * FROM provider")

    assert store(studio).code == 0

    assert run("show") == before and [each.name for each in in_results()] == ["studio"]


def test_providers_from_before_there_were_hosts_have_none(store):
    store(FULL)
    before = in_results()
    to_layout_anywhere(15)

    assert before[0].host == "Mac Studio"
    assert in_results() == [replace(each, host=None) for each in before]


def test_the_table_is_the_same_whether_new_or_added():
    def words(statement: str) -> list[str]:
        return statement.split()

    [new] = [table for table in tables.TABLES if re.search(r"CREATE TABLE provider\b", table)]
    [added] = tables.CHANGES[12]
    [later] = tables.CHANGES[15]
    column = later.removeprefix("ALTER TABLE provider ADD COLUMN ")

    assert words(new) == words(re.sub(r"\s*\)\s*$", f", {column} )", added))


@only_in_postgresql
def test_two_that_store_at_once_store_each_only_once(studio, run):
    from concurrent.futures import ThreadPoolExecutor

    run("providers", "store", config=laptop())
    providers = config.load(Path(FILE)).providers
    with opened(Path()) as db:
        db.execute("DELETE FROM provider")

    def add(_) -> list[str]:
        with closing(Results(place(), create=False)) as store:
            return store.providers.add_missing(providers)

    with ThreadPoolExecutor(6) as pool:
        added = list(pool.map(add, range(6)))

    assert sorted(added) == [[]] * 5 + [["laptop"]] and len(in_results()) == 1


@only_in_postgresql
def test_taking_a_file_over_brings_its_providers(run, store):
    past_run(where=Path("mine.db"))
    run("providers", "store", "--results", "mine.db", config=FULL)
    text = FULL.replace("ai-01", "ai-02")
    text = text[: text.index("  - name: front-door")]
    store(text)

    result = run("take-over", "mine.db")

    assert (result.code, result.err) == (0, "")
    assert result.out.splitlines()[2:] == [
        "Taken     run 1, as run 1",
        "Providers front-door, workstation",
        f"          The providers in {NAME} count now, and those in {FILE} do not",
        "          Already there, and left as they are: studio",
    ]
    theirs = {each.name: each for each in in_results()}
    assert theirs["studio"].address == "http://ai-02.example.lan:8000"
    assert theirs["front-door"].admin_key_env == "MODELKNOTS_BERTH_ADMIN_KEY"
    again = run("take-over", "mine.db")
    assert again.line("Providers") == (
        "Providers Already there, and left as they are: studio, front-door, workstation"
    )
    assert len(in_results()) == 3


@only_in_postgresql
def test_a_file_with_providers_but_without_a_run_can_be_taken_over(run):
    run("providers", "store", "--results", "mine.db", config=laptop())

    result = run("take-over", "mine.db")

    assert (result.code, result.under("Taken")) == (0, ["nothing"])
    assert [each.name for each in in_results()] == ["laptop"]


@only_in_postgresql
def test_the_login_for_charts_cannot_read_them(run, store):
    from keeping import login_for_charts
    from psycopg.errors import InsufficientPrivilege

    store(FULL)
    with login_for_charts() as charts, pytest.raises(InsufficientPrivilege):
        charts.execute("SELECT * FROM modelknots.provider")
    with on_the_server(DATABASE) as owner:
        assert owner.execute("SELECT count(*) FROM provider").fetchone() == (3,)
