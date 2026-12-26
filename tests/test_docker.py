"""The image and the three examples of how to run it. Docker itself is not tried."""

import ipaddress
import json
import re
import tomllib
from itertools import combinations
from pathlib import Path

import pytest
import yaml
from keeping import statements_of_the_readme

from modelknots import config, results
from modelknots.web.access import HEALTH
from modelknots.web.server import PASSWORD

ROOT = Path(__file__).parent.parent
DOCKER = ROOT / "docker"
COMPOSE = yaml.safe_load((DOCKER / "temporary-servers.yml").read_text(encoding="utf-8"))
TO_STAY = yaml.safe_load((DOCKER / "compose.example.yml").read_text(encoding="utf-8"))
"""The one for a computer where ModelKnots is to stay."""
STACK = yaml.safe_load((DOCKER / "stack.example.yml").read_text(encoding="utf-8"))
IMAGE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")
WORKDIR = re.findall(r"^WORKDIR (.*)$", IMAGE, re.MULTILINE)[-1]


def in_the_stack(name: str) -> str:
    """What the stack puts into a container under this name of a config."""
    return (DOCKER / STACK["configs"][name]["file"]).read_text(encoding="utf-8")


def test_only_what_the_image_needs_can_get_into_it():
    """The folder can hold a config, results and private notes."""
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]

    assert rules[0] == "*"
    assert {rule for rule in rules if rule.startswith("!")} == {
        "!pyproject.toml", "!uv.lock", "!README.md", "!src", "!prompts",
    }


IN_COMPOSE = [COMPOSE["services"][name] for name in ("modelknots", "service")]
IN_STACK = STACK["services"]["modelknots"]
THAT_STAYS = TO_STAY["services"]["modelknots"]
SERVICES = {"compose": IN_COMPOSE[1], "to stay": THAT_STAYS, "stack": IN_STACK}
"""Each that starts jobs and serves the web app."""


@pytest.mark.parametrize("service", [IN_COMPOSE[0], *SERVICES.values()], ids=["command", *SERVICES])
def test_a_stopped_run_can_clean_up(service):
    """As after Ctrl+C. Docker usually sends another signal, and kills after 10 seconds."""

    assert "\nSTOPSIGNAL SIGINT\n" in IMAGE and "stop_signal" not in service
    assert service["stop_grace_period"] == "20m"


def test_the_example_config_fits_both():
    setup = config.load(DOCKER / "modelknots.example.yml")
    database, [provider] = setup.postgresql, setup.providers

    compose = COMPOSE["services"]["modelknots"]
    assert (database.host, database.port) == ("db", 5432)
    login = COMPOSE["configs"]["login"]["content"]
    password = compose["environment"][database.password_env]
    assert f"ROLE {database.user} LOGIN PASSWORD '{password}'" in login
    assert f"DATABASE {database.database} OWNER {database.user} " in login
    # Without a value, so that it comes from the environment.
    assert compose["environment"][provider.key_env] is None

    of_db = STACK["services"]["db"]["environment"]
    assert (of_db["POSTGRES_USER"], of_db["POSTGRES_DB"]) == (database.user, database.database)
    environment = STACK["services"]["modelknots"]["environment"]
    assert environment[f"{database.password_env}_FILE"] == of_db["POSTGRES_PASSWORD_FILE"]
    assert f"{provider.key_env}_FILE" in environment


def test_the_config_is_mounted_where_modelknots_looks_for_it():
    wanted = f"{WORKDIR}/{config.DEFAULT_PATH.as_posix()}"

    [mounted] = COMPOSE["services"]["modelknots"]["volumes"]
    assert (mounted["source"], mounted["target"]) == ("./modelknots.yml", wanted)
    [mounted] = STACK["services"]["modelknots"]["configs"]
    assert mounted["target"] == wanted
    assert STACK["configs"][mounted["source"]]["file"] == "modelknots.yml"


def test_no_password_is_in_the_stack():
    """Its ports are open to the whole network."""
    text = (DOCKER / "stack.example.yml").read_text(encoding="utf-8")
    assert "temporary" not in text + in_the_stack("data-source")

    for secret in STACK["secrets"].values():
        assert secret == {"external": True}
    for name, service in STACK["services"].items():
        for variable, value in service["environment"].items():
            if re.search("PASSWORD|KEY|TOKEN", variable):
                assert variable.endswith("_FILE"), name
                assert value.removeprefix("/run/secrets/") in service["secrets"], name


def test_the_readme_makes_every_secret_of_the_stack():
    [names] = re.findall(r"^ *for name in (.*); do$", README, re.MULTILINE)

    assert {f"modelknots_{name}" for name in names.split()} == set(STACK["secrets"])


def test_the_stack_is_one_that_a_swarm_accepts():
    """It refuses these, or ignores them without a word."""
    for service in STACK["services"].values():
        assert not {"build", "depends_on", "restart", "container_name"} & set(service)
        assert all(str(port).count(":") == 1 for port in service.get("ports", []))
    for each in STACK["configs"].values():
        assert "content" not in each and re.search(r"-\d+$", each["name"])


def test_the_examples_name_the_image_of_this_version():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    image = f"ghcr.io/cmacnichol/modelknots:v{version}"

    assert STACK["services"]["modelknots"]["image"] == image
    assert f"`{image}`" in README and f"**Version {version}.**" in README


def test_its_network_has_a_range_of_its_own():
    [ours] = STACK["networks"]["inside"]["ipam"]["config"]
    ours = ipaddress.ip_network(ours["subnet"])
    others = [
        ipaddress.ip_network(file["networks"]["default"]["ipam"]["config"][0]["subnet"])
        for file in (COMPOSE, TO_STAY)
    ]

    assert all(each.is_private for each in (ours, *others))
    assert not any(one.overlaps(two) for one, two in combinations((ours, *others), 2))
    assert all(service["networks"] == ["inside"] for service in STACK["services"].values())


def test_grafana_in_the_stack_finds_the_figures_and_the_dashboard():
    service = STACK["services"]["grafana"]
    [source] = yaml.safe_load(in_the_stack("data-source"))["datasources"]
    [folder] = yaml.safe_load(in_the_stack("dashboards"))["providers"]
    dashboard = json.loads(in_the_stack("dashboard"))
    [wanted] = dashboard["__inputs"]
    script = service["entrypoint"][-1]

    assert source["type"] == wanted["pluginId"]
    assert f"s/$${{{wanted['name']}}}/{source['uid']}/" in script
    assert f"> {folder['options']['path']}/" in script
    assert f"ROLE {source['user']} LOGIN" in statements_of_the_readme("modelknots_charts")
    [secret] = re.findall(r"^\$__file\{/run/secrets/(.*)\}$", source["secureJsonData"]["password"])
    assert secret in service["secrets"]


@pytest.mark.parametrize("service", SERVICES.values(), ids=SERVICES)
def test_the_web_app_is_reached_with_a_password(service):
    assert "--extra web " in IMAGE
    _, option, address = service["command"]
    assert option == "--web" and address.startswith("0.0.0.0:")
    [port] = service["ports"]
    assert port.endswith(f":{address.partition(':')[2]}")
    assert {PASSWORD, f"{PASSWORD}_FILE"} & set(service["environment"])


@pytest.mark.parametrize("service", SERVICES.values(), ids=SERVICES)
def test_docker_asks_the_service_whether_it_works(service):
    """Not in the image: it would also ask a container that only runs one command."""
    kind, *command = service["healthcheck"]["test"]

    assert "HEALTHCHECK" not in IMAGE and kind == "CMD" and command[:2] == ["python", "-c"]
    [asked] = re.findall(r"'http://127\.0\.0\.1:(\d+)(/\w+)'", command[2])
    assert asked == (service["command"][2].partition(":")[2], HEALTH)
    compile(command[2], "healthcheck", "exec")


def test_docker_watches_every_server():
    for file in (COMPOSE, TO_STAY, STACK):
        for name, service in file["services"].items():
            # The other one runs a single command and is gone again.
            assert "healthcheck" in service or service.get("profiles") == ["command"], name


def test_the_database_of_the_one_that_stays_is_optional():
    db, setup = TO_STAY["services"]["db"], config.load(DOCKER / "modelknots.example.yml")
    database = setup.postgresql

    assert db["profiles"] == ["postgresql"] and "ports" not in db
    assert THAT_STAYS["depends_on"]["db"] == {"condition": "service_healthy", "required": False}
    assert "profiles" not in THAT_STAYS
    assert (db["environment"]["POSTGRES_USER"], db["environment"]["POSTGRES_DB"]) == (
        database.user, database.database
    )
    # Without it the results are in a file, which has to outlive the container.
    kept = f"{WORKDIR}/{results.DEFAULT_PATH.parent.as_posix()}"
    assert f"data:{kept}" in THAT_STAYS["volumes"] and "data" in TO_STAY["volumes"]


def test_no_password_is_in_the_one_that_stays():
    """It is made to be copied, and nobody would change one that works."""
    [provider] = config.load(DOCKER / "modelknots.example.yml").providers
    for name in (PASSWORD, "MODELKNOTS_DB_PASSWORD", provider.key_env):
        assert THAT_STAYS["environment"][name] is None
    in_db = TO_STAY["services"]["db"]["environment"]["POSTGRES_PASSWORD"]
    assert in_db == "${MODELKNOTS_DB_PASSWORD:-}"
    assert all(port.startswith("127.0.0.1:") for port in THAT_STAYS["ports"])


def test_git_ignores_every_copy_that_the_readme_has_one_make():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    copies = re.findall(r"^ *(?:Copy-Item|cp) docker/\S+\.example\.yml (docker/\S+)$", README, re.M)

    assert set(copies) == {"docker/modelknots.yml", "docker/compose.yml", "docker/stack.yml"}
    assert set(copies) <= set(ignored)


def test_with_compose_only_this_computer_reaches_anything_and_nothing_runs_unasked():
    """Everyone can read its passwords."""
    for name, service in COMPOSE["services"].items():
        assert all(str(port).startswith("127.0.0.1:") for port in service.get("ports", [])), name
    command, service = IN_COMPOSE
    assert command["profiles"] == ["command"] and service["profiles"] == ["service"]
    # The rest is the same, so that both reach the same results and providers.
    assert command["environment"].items() <= service["environment"].items()
    assert command["volumes"] == service["volumes"]


def test_the_stack_has_one_service_that_starts_the_jobs():
    """Two would only wait for each other, and a second one could not take over the volume."""
    service = STACK["services"]["modelknots"]

    assert service["command"][0] == "serve" and "entrypoint" not in service
    assert service["deploy"] == {"replicas": 1, "update_config": {"order": "stop-first"}}
    assert service["hostname"] == "{{.Node.Hostname}}"
