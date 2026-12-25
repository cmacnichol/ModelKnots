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
SETTINGS = (*REQUIRED, "key_env", "skip", "modelharbor_engine", "ssd_read_gb_per_s", "berth")
OF_BERTH = ("address", "key_env")
OF_MODELHARBOR = ("address", "key_env")
FASTEST_SSD = 100
"""In GB per second. A higher number was meant in MB, and would leave every load unmarked."""


@dataclass(frozen=True)
class BerthConfig:
    address: str
    key_env: str
    """The name of the environment variable that holds its admin key."""

    def key(self) -> str:
        return _key(self.key_env, "Berth")


@dataclass(frozen=True)
class ModelHarborConfig:
    address: str
    key_env: str | None
    """The name of the environment variable that holds its admin token, if it has one."""

    def key(self) -> str | None:
        return None if self.key_env is None else _key(self.key_env, "ModelHarbor")


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    type: str
    address: str
    key_env: str | None
    """The name of the environment variable that holds the key."""
    skip: tuple[str, ...]
    """Models the user never wants tested unless named."""
    modelharbor_engine: str | None
    """What ModelHarbor calls this engine, with its host before it. Only needed when ModelKnots
    cannot tell by the address."""
    ssd_bytes_per_s: float | None
    """How fast the SSD of its host reads. A faster load came from memory."""
    berth: BerthConfig | None
    """The Berth on its host, if there is one."""

    def key(self) -> str | None:
        return None if self.key_env is None else _key(self.key_env, repr(self.name))


@dataclass(frozen=True)
class Config:
    where: str
    providers: tuple[ProviderConfig, ...]
    modelharbor: ModelHarborConfig | None

    def provider(self, name: str) -> ProviderConfig:
        for provider in self.providers:
            if provider.name == name:
                return provider
        names = ", ".join(provider.name for provider in self.providers)
        raise Problem(f"there is no provider {name!r} in {self.where}. It has: {names}")


def _key(variable: str, whose: str) -> str:
    key = os.environ.get(variable, "").strip()
    if not key:
        raise Problem(f"{variable}, the variable with the key of {whose}, is not set")
    if not re.fullmatch(r"[!-~]+", key):
        raise Problem(f"the key in {variable} has a space, line break or other character that a "
                      "key cannot have")
    return key


def load(path: Path) -> Config:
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
    _refuse_unknown(content, ("providers", "modelharbor"), where)
    providers = tuple(
        _provider(entry, f"{where}, provider {number}")
        for number, entry in enumerate(content["providers"], 1)
    )
    if not providers:
        raise Problem(f"{where} has no providers yet")
    if len({provider.name for provider in providers}) < len(providers):
        raise Problem(f"{where} has two providers with the same name")
    modelharbor = None
    if "modelharbor" in content:
        modelharbor = _modelharbor(content["modelharbor"], f"{where}, modelharbor")
    return Config(where, providers, modelharbor)


def _provider(entry: Any, where: str) -> ProviderConfig:
    _check(entry, where, REQUIRED, SETTINGS)
    _check_key_env(entry, where)
    skip = entry.get("skip") or []
    if not isinstance(skip, list) or not all(isinstance(name, str) for name in skip):
        raise Problem(f"{where}: skip must be a list of model names")
    engine = entry.get("modelharbor_engine")
    if engine is not None and not (isinstance(engine, str) and re.fullmatch("[^/]+/.+", engine)):
        raise Problem(f"{where}: modelharbor_engine must be a host and an engine as ModelHarbor "
                      "names them, such as studio/omlx")
    speed = entry.get("ssd_read_gb_per_s")
    if speed is not None and not (
        re.fullmatch(r"\d+(\.\d+)?", str(speed), re.ASCII) and 0 < float(speed) <= FASTEST_SSD
    ):
        raise Problem(f"{where}: ssd_read_gb_per_s must be how many GB the SSD reads per second, "
                      f"as a number up to {FASTEST_SSD}, such as 7.4")
    return ProviderConfig(
        name=entry["name"],
        type=entry["type"],
        address=entry["address"].rstrip("/"),
        key_env=entry.get("key_env"),
        skip=tuple(skip),
        modelharbor_engine=engine,
        ssd_bytes_per_s=None if speed is None else float(speed) * 1e9,
        berth=_berth(entry["berth"], f"{where}, berth") if "berth" in entry else None,
    )


def _berth(entry: Any, where: str) -> BerthConfig:
    _check(entry, where, OF_BERTH, OF_BERTH)
    _check_key_env(entry, where)
    return BerthConfig(entry["address"].rstrip("/"), entry["key_env"])


def _check_key_env(entry: dict[str, Any], where: str) -> None:
    """So strict that a key pasted here is refused, and not shown as a variable's name."""
    key_env = entry.get("key_env")
    if key_env is not None and not re.fullmatch(r"[A-Z][A-Z0-9]*(_[A-Z0-9]+)+", str(key_env)):
        raise Problem(f"{where}: key_env must be the name of an environment variable, in capitals "
                      "with an underscore, such as MODELKNOTS_KEY. The key goes in that variable")


def _modelharbor(entry: Any, where: str) -> ModelHarborConfig:
    _check(entry, where, ("address",), OF_MODELHARBOR)
    _check_key_env(entry, where)
    return ModelHarborConfig(entry["address"].rstrip("/"), entry.get("key_env"))


def _check(entry: Any, where: str, required: tuple[str, ...], known: tuple[str, ...]) -> None:
    """An entry with an address."""
    if not isinstance(entry, dict):
        raise Problem(f"{where} needs settings: {', '.join(required)}")
    _refuse_unknown(entry, known, where)
    for setting in required:
        if not isinstance(entry.get(setting), str) or not entry[setting].strip():
            raise Problem(f"{where} needs a text for {setting}")
    if not _is_address(entry["address"]):
        raise Problem(f"{where}: address must look like http://ai-01.example.lan:8000, "
                      "without a user name or password")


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
