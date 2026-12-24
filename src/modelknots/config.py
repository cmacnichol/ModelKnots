"""The config file: which providers there are and how to reach them.

A key may have been pasted into it by mistake. So messages show only the names of settings, and of
the values a provider's name, its address and the variable that `key_env` names.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

from modelknots.problems import Problem

DEFAULT_PATH = Path("config/modelknots.yml")
EXAMPLE = "config/modelknots.example.yml"
REQUIRED = ("name", "type", "address")
SETTINGS = (*REQUIRED, "key_env", "skip")


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    type: str
    address: str
    key_env: str | None
    """The name of the environment variable that holds the key."""
    skip: tuple[str, ...]
    """Models the user never wants tested unless named."""

    def key(self) -> str | None:
        if self.key_env is None:
            return None
        key = os.environ.get(self.key_env, "").strip()
        if not key:
            raise Problem(f"{self.key_env}, the variable with the key of {self.name!r}, is not set")
        if not re.fullmatch(r"[!-~]+", key):
            raise Problem(f"the key in {self.key_env} has a space, line break or other character "
                          "that a key cannot have")
        return key


def load(path: Path) -> list[ProviderConfig]:
    where = path.as_posix()
    try:
        # This loader leaves every value a text. Others fail on a name that looks like a date.
        content = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    except FileNotFoundError:
        raise Problem(f"there is no config file {where}. Copy {EXAMPLE} and edit it") from None
    except (OSError, UnicodeDecodeError) as error:
        raise Problem(f"{where} could not be read ({type(error).__name__})") from None
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        line = f", line {mark.line + 1}" if mark else ""
        raise Problem(f"{where}{line}: this is not valid YAML") from None

    if not isinstance(content, dict) or not isinstance(content.get("providers"), list):
        raise Problem(f"{where} needs a list named providers")
    _refuse_unknown(content, ("providers",), where)
    providers = [
        _provider(entry, f"{where}, provider {number}")
        for number, entry in enumerate(content["providers"], 1)
    ]
    if not providers:
        raise Problem(f"{where} has no providers yet")
    if len({provider.name for provider in providers}) < len(providers):
        raise Problem(f"{where} has two providers with the same name")
    return providers


def choose(path: Path, name: str) -> ProviderConfig:
    providers = load(path)
    for provider in providers:
        if provider.name == name:
            return provider
    names = ", ".join(provider.name for provider in providers)
    raise Problem(f"there is no provider {name!r} in {path.as_posix()}. It has: {names}")


def _provider(entry: Any, where: str) -> ProviderConfig:
    if not isinstance(entry, dict):
        raise Problem(f"{where} needs the settings {', '.join(REQUIRED)}")
    _refuse_unknown(entry, SETTINGS, where)
    for setting in REQUIRED:
        if not isinstance(entry.get(setting), str) or not entry[setting].strip():
            raise Problem(f"{where} needs a text for {setting}")
    if not _is_address(entry["address"]):
        raise Problem(f"{where}: address must look like http://ai-01.example.lan:8000, "
                      "without a user name or password")
    key_env = entry.get("key_env")
    # So strict that a key pasted here is refused, and not shown as a variable's name.
    if key_env is not None and not re.fullmatch(r"[A-Z][A-Z0-9]*(_[A-Z0-9]+)+", str(key_env)):
        raise Problem(f"{where}: key_env must be the name of an environment variable, in capitals "
                      "with an underscore, such as MODELKNOTS_KEY. The key goes in that variable")
    skip = entry.get("skip") or []
    if not isinstance(skip, list) or not all(isinstance(name, str) for name in skip):
        raise Problem(f"{where}: skip must be a list of model names")
    return ProviderConfig(
        name=entry["name"],
        type=entry["type"],
        address=entry["address"].rstrip("/"),
        key_env=key_env,
        skip=tuple(skip),
    )


def _refuse_unknown(settings: dict[Any, Any], known: tuple[str, ...], where: str) -> None:
    for setting in settings:
        if setting not in known:
            looks_like_one = re.fullmatch(r"[a-z_]{1,20}", str(setting))
            named = f"the unknown setting {setting}" if looks_like_one else "an unknown setting"
            raise Problem(f"{where} has {named}. Known are: {', '.join(known)}")


def _is_address(address: str) -> bool:
    try:
        url = httpx.URL(address)
        url.raw_host.decode("ascii").encode("idna")  # as connecting does, which fails on "a..b"
    except (httpx.InvalidURL, UnicodeError):
        return False
    return (
        url.scheme in ("http", "https")
        and bool(url.host)
        and not url.userinfo
        and not url.query
        and not url.fragment
    )
