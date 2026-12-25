"""The database server that `docker/temporary-database.yml` starts. Docker itself is not tried."""

from pathlib import Path

import yaml
from keeping import statements_of_the_readme

ROOT = Path(__file__).parent.parent
FILE = yaml.safe_load((ROOT / "docker" / "temporary-database.yml").read_text(encoding="utf-8"))
SQL = FILE["configs"]["login"]["content"]


def test_it_answers_only_on_the_computer_it_runs_on():
    """Its passwords are public."""
    ports = [port for service in FILE["services"].values() for port in service.get("ports", [])]

    assert ports == ["127.0.0.1:15432:5432"]
    assert not any("network_mode" in service for service in FILE["services"].values())


def test_it_makes_the_same_as_the_readme_does_on_any_server():
    assert statements_of_the_readme("CREATE DATABASE").replace("choose one", "temporary") == SQL


def test_the_readme_names_its_address_and_password():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    [settings] = [
        yaml.safe_load(block.partition("```")[0])["postgresql"]
        for block in readme.split("```yaml\n")[1:]
        if "127.0.0.1:15432" in block.partition("```")[0]
    ]

    assert settings["address"] == "127.0.0.1:15432"
    assert f"DATABASE {settings['database']} OWNER {settings['user']} " in SQL
    assert f"$env:{settings['password_env']} = \"temporary\"" in readme
