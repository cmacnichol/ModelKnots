"""The config file, as the command reads it."""

from pathlib import Path

import pytest
from conftest import KEY_ENV
from fake_omlx import FakeOmlx, Model


def test_picks_the_named_provider_out_of_several(run, omlx, studio):
    omlx.models = [Model("On-The-First")]
    with FakeOmlx(key=omlx.key, models=[Model("On-The-Second")]).running() as other:
        both = studio + f"""
  - name: laptop
    type: omlx
    address: {other.address}
    key_env: {KEY_ENV}
"""
        assert run("models", "laptop", config=both).line("On-The-Second")
        assert run("models", "studio", config=both).line("On-The-First")


def test_an_unknown_provider_is_an_error_that_lists_the_ones_that_exist(run, studio):
    config = studio + f"""
  - name: laptop
    type: omlx
    address: http://192.0.2.10:8000
    key_env: {KEY_ENV}
"""
    result = run("models", "studoi", config=config)

    assert result.code == 1
    assert result.out == ""
    assert result.err == (
        "error: there is no provider 'studoi' in config/modelknots.yml. It has: studio, laptop\n"
    )


def test_a_missing_config_file_is_an_error_that_says_how_to_make_one(run):
    result = run("models", "studio")

    assert result.code == 1
    assert "config/modelknots.yml" in result.err
    assert "config/modelknots.example.yml" in result.err


@pytest.mark.parametrize("command", [("models", "studio"), ("show",), ("take-over", "r.db")])
def test_a_folder_in_its_place_is_an_error_that_says_where_it_may_come_from(run, tmp_path, command):
    (tmp_path / "config" / "modelknots.yml").mkdir(parents=True)

    result = run(*command)

    assert result.code == 1 and result.out == ""
    assert result.err == (
        "error: config/modelknots.yml is a folder and not a config file. Docker makes one when the "
        "file to be mounted there is missing\n"
    )


def test_the_config_file_can_be_elsewhere(run, omlx, studio, tmp_path):
    omlx.models = [Model("Qwen3-30B-4bit")]
    (tmp_path / "mine.yml").write_text(studio, encoding="utf-8")

    assert run("models", "studio", "--config", "mine.yml").line("Qwen3-30B-4bit")


def test_a_missing_key_variable_is_named_and_nothing_is_sent(run, omlx, studio, monkeypatch):
    monkeypatch.delenv(KEY_ENV)

    result = run("models", "studio", config=studio)

    assert result.code == 1
    assert KEY_ENV in result.err
    assert omlx.received == []


SECRET = "sk-pasted-Secret-1234567890"
ONE = "providers: [{name: a, type: omlx, address: 'http://h'}]\n"
BERTH = "name: a, type: berth, address: 'http://h'"


@pytest.mark.parametrize(
    "config",
    [
        # The key itself in place of the variable's name.
        f"providers: [{{name: a, type: omlx, address: 'http://h', key_env: {SECRET}}}]",
        f"providers: [{{name: a, type: omlx, address: 'http://h', key: {SECRET}}}]",
        f"providers: [{{name: a, type: omlx, address: 'http://u:{SECRET}@h', key_env: K}}]",
        "providers: [{name: a, type: omlx, address: 'http://h', key_env: SECRETKEY1234567890}]",
        f"providers: [{{name: a, type: omlx, address: 'http://h', key_env: !!int {SECRET}}}]",
        # Not YAML, on the line with the key.
        f"providers:\n  - name: a\n    key_env: {SECRET}: [\n",
        f"providers:\n  - {SECRET}\n",
        f"providers: {SECRET}\n",
        f"{SECRET}\n",
        f"{SECRET}: 1\nproviders: []\n",
        f"{ONE}modelharbor: {SECRET}\n",
        "providers: [{name: a, type: omlx, address: 'http://h', "
        f"modelharbor_engine: {SECRET}}}]",
        f"{ONE}modelharbor: {{address: 'http://u:{SECRET}@h'}}\n",
        f"{ONE}modelharbor: {{address: 'http://h', token: {SECRET}}}\n",
        f"{ONE}modelharbor: {{address: 'http://h', key_env: {SECRET}}}\n",
        f"providers: [{{{BERTH}, key_env: MY_KEY, admin_key_env: {SECRET}}}]",
        f"providers: [{{{BERTH}, key_env: {SECRET}, admin_key_env: MY_KEY}}]",
        f"providers: [{{{BERTH}, key_env: MY_KEY, admin_key: {SECRET}}}]",
        f"providers: [{{name: a, type: {SECRET}, address: 'http://h', admin_key_env: MY_KEY}}]",
    ],
)
def test_a_key_written_into_the_config_file_is_refused_and_not_printed(run, config):
    result = run("models", "a", config=config)

    assert result.code == 1
    assert result.err.startswith("error: ")
    assert "secret" not in (result.out + result.err).lower()


@pytest.mark.parametrize("name", ["5", "2026-99-99", "0x_", "yes", "null"])
def test_a_name_is_a_text_whatever_it_looks_like(run, omlx, studio, name):
    omlx.models = [Model("Qwen3-30B-4bit")]

    result = run("models", name, config=studio.replace("name: studio", f"name: {name}"))

    assert result.line("Provider") == f"Provider {name} at {omlx.address}"


@pytest.mark.parametrize("key", [" \n", "two\nlines-Secret", "Sëcret-Secret"])
def test_a_key_that_cannot_be_sent_is_an_error_that_does_not_print_it(
    run, omlx, studio, monkeypatch, key
):
    monkeypatch.setenv(KEY_ENV, key)

    result = run("models", "studio", config=studio)

    assert result.code == 1
    assert KEY_ENV in result.err
    assert "ecret" not in result.out + result.err
    assert omlx.received == []


@pytest.fixture
def key_file(tmp_path, monkeypatch):
    """The key is in this file, as with the secrets of Docker, and not in the variable."""
    monkeypatch.delenv(KEY_ENV)
    monkeypatch.setenv(f"{KEY_ENV}_FILE", str(tmp_path / "secret"))
    return tmp_path / "secret"


@pytest.mark.parametrize("around", ["{}", "{}\n", "{}\r\n", "\ufeff{}\n"])
def test_the_key_can_be_in_a_file(run, omlx, studio, key_file, around):
    key_file.write_bytes(around.format(omlx.key).encode())

    assert run("models", "studio", config=studio).code == 0


def test_the_variable_itself_goes_before_the_file(run, omlx, studio, key_file, monkeypatch):
    key_file.write_text("another-key", encoding="utf-8")
    monkeypatch.setenv(KEY_ENV, omlx.key)

    assert run("models", "studio", config=studio).code == 0


@pytest.mark.parametrize(
    ("content", "why"),
    [
        (None, "could not be read (FileNotFoundError)"),
        ("a-Secret-key".encode("utf-16"), "could not be read (UnicodeDecodeError)"),
        (b"", "is empty"),
        (b"\n", "is empty"),
    ],
)
def test_a_key_file_that_is_of_no_use_is_named_by_its_variable(
    run, omlx, studio, key_file, content, why
):
    """And not by its path, because the key itself may have been put there by mistake."""
    if content is not None:
        key_file.write_bytes(content)

    result = run("models", "studio", config=studio)

    assert result.code == 1
    assert result.err == f"error: the file that {KEY_ENV}_FILE names {why}\n"
    assert omlx.received == []


def test_a_line_break_after_the_key_does_not_matter(run, omlx, studio, monkeypatch):
    monkeypatch.setenv(KEY_ENV, omlx.key + "\r\n")

    assert run("models", "studio", config=studio).code == 0


@pytest.mark.parametrize(
    ("config", "named"),
    [
        ("", "providers"),
        ("providers: []", "providers"),
        ("providers: [{type: omlx, address: 'http://h'}]", "name"),
        ("providers: [{name: a, address: 'http://h'}]", "type"),
        ("providers: [{name: a, type: omlx}]", "address"),
        ("providers: [{name: [5], type: omlx, address: 'http://h'}]", "name"),
        ("providers: [{name: a, type: omlx, address: 'h:8000'}]", "address"),
        ("providers: [{name: a, type: omlx, address: 'http://a..b:8000'}]", "address"),
        ("providers: [{name: a, type: omlx, address: 'http://.'}]", "address"),
        (f"providers: [{{name: a, type: omlx, address: 'http://{'h' * 70}'}}]", "address"),
        ("providers: [{name: a, type: other, address: 'http://h'}]", "omlx"),
        ("providers: [{name: a, type: omlx, address: 'http://h', skip: X}]", "skip"),
        ("providers: [{name: a, type: omlx, address: 'http://h', adress: x}]", "adress"),
        (
            "providers: [{name: a, type: omlx, address: 'http://h'},"
            " {name: a, type: omlx, address: 'http://i'}]",
            "two providers",
        ),
        (
            "providers: [{name: a, type: omlx, address: 'http://h', host: 'http://h'}]",
            "host",
        ),
        (
            "providers: [{name: a, type: omlx, address: 'http://h', modelharbor_engine: omlx}]",
            "modelharbor_engine",
        ),
        (
            "providers: [{name: a, type: omlx, address: 'http://h', modelharbor_engine: [a/b]}]",
            "modelharbor_engine",
        ),
        *(
            (
                "providers: [{name: a, type: omlx, address: 'http://h', "
                f"ssd_read_gb_per_s: {speed}}}]",
                "ssd_read_gb_per_s",
            )
            # The last one is in MB per second.
            for speed in ("", "fast", "'7,4'", "-7.4", "0", "0.0", ".nan", ".inf", "[7.4]", "7400")
        ),
        *(
            (f"providers: [{{name: a, type: omlx, address: 'http://h', berth: {berth}}}]", named)
            for berth, named in (
                ("", "address"),
                ("'http://h:8080'", "address"),
                ("{address: 'h:8080', key_env: MY_KEY}", "address"),
                ("{address: 'http://h:8080'}", "key_env"),
                ("{address: 'http://h:8080', key_env: my-key}", "key_env"),
                ("{address: 'http://h:8080', key_env: MY_KEY, kye: x}", "kye"),
            )
        ),
        (f"{ONE}berth: {{address: 'http://h:8080', key_env: MY_KEY}}", "berth"),
        # Berth has one key for requests and another for all else.
        *(
            (f"providers: [{{{BERTH}{keys}}}]", "needs both key_env, for the variable")
            for keys in ("", ", key_env: MY_KEY", ", admin_key_env: MY_ADMIN_KEY")
        ),
        (
            f"providers: [{{{BERTH}, key_env: MY_KEY, admin_key_env: my-key}}]",
            "admin_key_env must be the name of an environment variable, in capitals with an "
            "underscore, such as MODELKNOTS_ADMIN_KEY. The admin key goes in that variable",
        ),
        (
            f"providers: [{{{BERTH}, key_env: MY_KEY, admin_key_env: MY_ADMIN_KEY, "
            "berth: {address: 'http://h:8080', key_env: MY_KEY}}]",
            "One of type berth is asked itself, so take that part out",
        ),
        (
            "providers: [{name: a, type: omlx, address: 'http://h', admin_key_env: MY_KEY}]",
            "admin_key_env is only for a provider of type berth",
        ),
        (f"{ONE}modelharbor:", "address"),
        (f"{ONE}modelharbor: http://h:8765", "address"),
        (f"{ONE}modelharbor: {{address: 'h:8765'}}", "address"),
        (f"{ONE}modelharbor: {{address: 'http://h', key_env: my-key}}", "key_env"),
        (f"{ONE}modelharbour: {{address: 'http://h'}}", "modelharbour"),
    ],
)
def test_a_mistake_in_the_config_file_is_an_error_that_names_the_setting(run, config, named):
    result = run("models", "a", config=config)

    assert result.code == 1
    assert result.err.startswith("error: ")
    assert named in result.err


def test_the_example_config_file_can_be_used_as_it_is(run):
    example = Path(__file__).parent.parent / "config" / "modelknots.example.yml"

    result = run("models", "studio", "--config", str(example))

    # Everything in it is accepted, up to the key that it leaves to the user.
    assert result.code == 1
    assert "MODELKNOTS_STUDIO_KEY" in result.err
