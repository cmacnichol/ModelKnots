"""The servers that `docker/temporary-servers.yml` starts. Docker itself is not tried."""

import ipaddress
import json
from pathlib import Path

import yaml
from keeping import statements_of_the_readme

ROOT = Path(__file__).parent.parent
FILE = yaml.safe_load((ROOT / "docker" / "temporary-servers.yml").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")


def content(name: str) -> str:
    return FILE["configs"][name]["content"]


def test_they_answer_only_on_the_computer_they_run_on():
    """Their passwords are public."""
    servers = FILE["services"]

    assert {name: server["ports"] for name, server in servers.items() if "ports" in server} == {
        "db": ["127.0.0.1:15432:5432"],
        "grafana": ["127.0.0.1:13000:3000"],
        "service": ["127.0.0.1:18642:8642"],
    }
    assert not any("network_mode" in server for server in servers.values())


def test_their_network_has_a_small_range_of_its_own():
    """One that Docker chooses can cover the network with the inference host."""
    [config] = FILE["networks"]["default"]["ipam"]["config"]
    network = ipaddress.ip_network(config["subnet"])

    assert network.is_private and network.num_addresses <= 16


def test_the_logins_are_made_as_the_readme_does_on_any_server():
    for name, what, password in (
        ("login", "CREATE DATABASE", "temporary"),
        ("login-for-charts", "modelknots_charts", "temporary-charts"),
    ):
        assert content(name) == statements_of_the_readme(what).replace("choose one", password)


def test_the_readme_names_the_address_and_the_password():
    [settings] = [
        yaml.safe_load(block)["postgresql"]
        for block in (each.partition("```")[0] for each in README.split("```yaml\n")[1:])
        if "127.0.0.1:15432" in block
    ]

    assert settings["address"] == "127.0.0.1:15432"
    assert f"DATABASE {settings['database']} OWNER {settings['user']} " in content("login")
    assert f"$env:{settings['password_env']} = \"temporary\"" in README


def test_the_data_source_of_grafana_fits_the_dashboard_and_the_login():
    [source] = yaml.safe_load(content("data-source"))["datasources"]
    dashboard = json.loads((ROOT / "grafana" / "modelknots.json").read_text(encoding="utf-8"))
    [wanted] = dashboard["__inputs"]
    script = FILE["services"]["grafana"]["entrypoint"][-1]

    assert source["type"] == wanted["pluginId"]
    assert f"s/$${{{wanted['name']}}}/{source['uid']}/" in script
    password = source["secureJsonData"]["password"]
    assert f"ROLE {source['user']} LOGIN PASSWORD '{password}'" in content("login-for-charts")
    assert f"127.0.0.1:13000/d/{dashboard['uid']}>" in README
