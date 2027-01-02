"""The config file: which providers there are and how to reach them.

A key may have been pasted into it by mistake. So messages show only the names of settings, and of
the values a provider's name, its address and the variables that `key_env` and the like name.
"""

import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import yaml

from modelknots.problems import Problem

DEFAULT_PATH = Path("config/modelknots.yml")
EXAMPLE = "config/modelknots.example.yml"
REQUIRED = ("name", "type", "address")
KNOWN = ("providers", "modelharbor", "postgresql")
SETTINGS = (
    *REQUIRED,
    "key_env",
    "admin_key_env",
    "host",
    "skip",
    "modelharbor_engine",
    "ssd_read_gb_per_s",
    "berth",
)
THROUGH_BERTH = "berth"
"""The type of a provider whose engines are behind Berth. It has a key for requests and one for all
else."""
OF_BERTH = ("address", "key_env")
OF_MODELHARBOR = ("address", "key_env")
OF_POSTGRESQL = ("address", "database", "user", "password_env")
NOT_A_KEY = "has a space, line break or other character that a key cannot have"
POSTGRESQL_PORT = 5432
FASTEST_SSD = 100
"""In GB per second. A higher number was meant in MB, and would leave every load unmarked."""


class WrongSetting(Problem):
    """One whose value cannot be. The value is not in it, because it may be a key."""

    def __init__(self, where: str, setting: str, why: str) -> None:
        super().__init__(f"{where}: {setting} {why}")
        self.setting = setting
        self.why = why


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
class PostgresConfig:
    """The database that keeps the results instead of a file."""

    host: str
    port: int
    database: str
    user: str
    password_env: str
    """The name of the environment variable that holds the password."""

    def __str__(self) -> str:
        return f"the database {self.database} at {self.host}:{self.port}"

    def password(self) -> str:
        password = secret(self.password_env)
        if not password:
            raise Problem(f"{self.password_env}, the variable with the password of {self}, is not "
                          "set")
        return password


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
    """The Berth on its host, if there is one. Not for a provider that is Berth itself."""
    admin_key_env: str | None = None
    """The same as `key_env` for Berth's admin key. Only a provider that is Berth has one."""
    host: str | None = None
    """What the user calls the computer that it runs on. None when they have not said."""
    is_stored: bool = field(default=False, compare=False)
    """Whether it is stored with the results. Otherwise it is from the config file."""

    @property
    def place_of_settings(self) -> str:
        """Where to change one, for a message that names the setting before this."""
        return f"of the provider {self.name}" if self.is_stored else "in the config file"

    def key(self) -> str | None:
        return None if self.key_env is None else _key(self.key_env, repr(self.name))

    def admin_key(self) -> str | None:
        env = self.admin_key_env
        return None if env is None else _key(env, repr(self.name), "admin key")


@dataclass(frozen=True)
class Config:
    where: str
    providers: tuple[ProviderConfig, ...]
    """Empty when the file has none. Then they may be stored with the results."""
    modelharbor: ModelHarborConfig | None
    postgresql: PostgresConfig | None
    of_providers: str | None = None
    """What a message calls the results that the providers are from. None for the config file."""
    left_out: tuple[str, ...] = ()
    """The providers of the config file that do not count, because others are stored or the same
    name is stored with other settings."""

    def provider(self, name: str) -> ProviderConfig:
        for provider in self.providers:
            if provider.name == name:
                return provider
        names = ", ".join(provider.name for provider in self.providers)
        raise Problem(f"there is no provider {name!r} in {self.of_providers or self.where}. "
                      f"It has: {names}")


def secret(variable: str) -> str:
    """What the variable holds. Without it, what is in the file that a variable of the same name and
    `_FILE` names, which is how Docker hands over a secret. Empty when there is neither."""
    if value := os.environ.get(variable):
        return value
    of_file = f"{variable}_FILE"
    if not (path := os.environ.get(of_file)):
        return ""
    # Its path is not shown, because someone may have put the key there.
    try:
        # An editor on Windows may have put a mark at the beginning.
        value = Path(path).read_text(encoding="utf-8-sig").rstrip("\r\n")
    except (OSError, UnicodeDecodeError) as error:
        raise Problem(
            f"the file that {of_file} names could not be read ({type(error).__name__})"
        ) from None
    if not value:
        raise Problem(f"the file that {of_file} names is empty")
    return value


@dataclass(frozen=True)
class KeySeen:
    """What one may know about a key without seeing it."""

    variable: str
    is_usable: bool
    """As far as anyone can tell without asking whoever it is for."""
    state: str


def look_at_key(variable: str) -> KeySeen:
    """Whether there is one, where ModelKnots runs. Neither the key nor its length is in it."""
    try:
        key = secret(variable).strip()
    except Problem as problem:
        return KeySeen(variable, False, str(problem))
    if not key:
        return KeySeen(variable, False, "not set")
    if not _can_be_sent(key):
        return KeySeen(variable, False, f"set, but {NOT_A_KEY}")
    through = "" if os.environ.get(variable) else f" through {variable}_FILE"
    return KeySeen(variable, True, f"set{through}")


def _can_be_sent(key: str) -> bool:
    return bool(re.fullmatch(r"[!-~]+", key))


def _key(variable: str, whose: str, what: str = "key") -> str:
    key = secret(variable).strip()
    if not key:
        raise Problem(f"{variable}, the variable with the {what} of {whose}, is not set")
    if not _can_be_sent(key):
        raise Problem(f"the key in {variable} {NOT_A_KEY}")
    return key


def load_postgresql(path: Path) -> PostgresConfig | None:
    """Only that, for a command that asks no provider. None when results go into a file."""
    return _postgresql(_read(path), path.as_posix())


def _read(path: Path) -> dict[str, Any]:
    where = path.as_posix()
    if path.is_dir():
        raise Problem(f"{where} is a folder and not a config file. Docker makes one when the file "
                      "to be mounted there is missing")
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

    if content is None:
        return {}
    if not isinstance(content, dict) or not isinstance(content.get("providers", []), list):
        raise Problem(f"{where} needs settings, with the providers as a list")
    _refuse_unknown(content, KNOWN, where)
    return content


def load(path: Path) -> Config:
    """What is in the file. Which providers count depends on the results too."""
    where = path.as_posix()
    content = _read(path)
    providers = tuple(
        _provider(entry, f"{where}, provider {number}")
        for number, entry in enumerate(content.get("providers", []), 1)
    )
    if len({provider.name for provider in providers}) < len(providers):
        raise Problem(f"{where} has two providers with the same name")
    modelharbor = None
    if "modelharbor" in content:
        modelharbor = _modelharbor(content["modelharbor"], f"{where}, modelharbor")
    return Config(where, providers, modelharbor, _postgresql(content, where))


def provider_of(entry: dict[str, Any]) -> ProviderConfig:
    """The provider with these settings, for one that is not from the file."""
    return _provider(entry, f"the provider {entry.get('name', '')}")


def mistakes(entry: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Each setting of a provider whose value cannot be, with the reason. A setting that is missing
    is none of them. Those of its Berth have `berth_` before their name."""
    for before, settings, checks in (
        ("", entry, _CHECKS),
        ("berth_", entry.get("berth", {}), (_check_address, _check_key_env)),
    ):
        for check in checks:
            try:
                check(settings, "")
            except WrongSetting as wrong:
                yield before + wrong.setting, wrong.why


def _provider(entry: Any, where: str) -> ProviderConfig:
    _check(entry, where, REQUIRED, SETTINGS)
    _check_key_env(entry, where)
    _check_key_env(entry, where, "admin_key_env")
    _check_type(entry, where)
    skip = entry.get("skip") or []
    if not isinstance(skip, list) or not all(isinstance(name, str) for name in skip):
        raise Problem(f"{where}: skip must be a list of model names")
    _check_host(entry, where)
    _check_engine(entry, where)
    _check_speed(entry, where)
    speed = entry.get("ssd_read_gb_per_s")
    return ProviderConfig(
        name=entry["name"],
        type=entry["type"],
        address=entry["address"].rstrip("/"),
        key_env=entry.get("key_env"),
        skip=tuple(skip),
        modelharbor_engine=entry.get("modelharbor_engine"),
        ssd_bytes_per_s=None if speed is None else float(speed) * 1e9,
        berth=_berth(entry["berth"], f"{where}, berth") if "berth" in entry else None,
        admin_key_env=entry.get("admin_key_env"),
        host=entry.get("host"),
    )


def _check_host(entry: Mapping[str, Any], where: str) -> None:
    host = entry.get("host")
    if host is not None and not (
        isinstance(host, str) and re.fullmatch(r"\w([\w .-]*[\w.-])?", host)
    ):
        raise WrongSetting(where, "host", "must be what you call the computer, such as studio, in "
                           "letters, digits, spaces, dots, dashes and underscores")


def _check_engine(entry: Mapping[str, Any], where: str) -> None:
    engine = entry.get("modelharbor_engine")
    if engine is not None and not (isinstance(engine, str) and re.fullmatch("[^/]+/.+", engine)):
        raise WrongSetting(where, "modelharbor_engine", "must be a host and an engine as "
                           "ModelHarbor names them, such as studio/omlx")


def _check_speed(entry: Mapping[str, Any], where: str) -> None:
    speed = entry.get("ssd_read_gb_per_s")
    if speed is not None and not (
        re.fullmatch(r"\d+(\.\d+)?", str(speed), re.ASCII) and 0 < float(speed) <= FASTEST_SSD
    ):
        raise WrongSetting(where, "ssd_read_gb_per_s", "must be how many GB the SSD reads per "
                           f"second, as a number up to {FASTEST_SSD}, such as 7.4")


def _check_type(entry: dict[str, Any], where: str) -> None:
    """The settings that only some types have. Which types there are is not known here."""
    if entry["type"] != THROUGH_BERTH:
        if "admin_key_env" in entry:
            raise Problem(f"{where}: admin_key_env is only for a provider of type {THROUGH_BERTH}")
        return
    if "berth" in entry:
        raise Problem(f"{where}: the part named berth is for a provider that has a Berth beside "
                      f"it. One of type {THROUGH_BERTH} is asked itself, so take that part out")
    if not entry.get("key_env") or not entry.get("admin_key_env"):
        raise Problem(f"{where}: type {THROUGH_BERTH} needs both key_env, for the variable with an "
                      "inference key of Berth, and admin_key_env, for the one with an admin key")


def _berth(entry: Any, where: str) -> BerthConfig:
    _check(entry, where, OF_BERTH, OF_BERTH)
    _check_key_env(entry, where)
    return BerthConfig(entry["address"].rstrip("/"), entry["key_env"])


def _check_key_env(entry: Mapping[str, Any], where: str, setting: str = "key_env") -> None:
    """So strict that a key pasted here is refused, and not shown as a variable's name."""
    variable = entry.get(setting)
    if variable is not None and not re.fullmatch(r"[A-Z][A-Z0-9]*(_[A-Z0-9]+)+", str(variable)):
        what = setting.removesuffix("_env")
        raise WrongSetting(where, setting, "must be the name of an environment variable, in "
                           f"capitals with an underscore, such as MODELKNOTS_{what.upper()}. The "
                           f"{what.replace('_', ' ')} goes in that variable")


def _check_address(entry: Mapping[str, Any], where: str) -> None:
    if "address" in entry and not _is_address(entry["address"]):
        raise WrongSetting(where, "address", "must look like http://ai-01.example.lan:8000, "
                           "without a user name or password")


_CHECKS = (
    _check_address,
    _check_key_env,
    partial(_check_key_env, setting="admin_key_env"),
    _check_host,
    _check_engine,
    _check_speed,
)
"""Of what one can tell about each setting of a provider by itself."""


def _modelharbor(entry: Any, where: str) -> ModelHarborConfig:
    _check(entry, where, ("address",), OF_MODELHARBOR)
    _check_key_env(entry, where)
    return ModelHarborConfig(entry["address"].rstrip("/"), entry.get("key_env"))


def _postgresql(content: dict[str, Any], where: str) -> PostgresConfig | None:
    if "postgresql" not in content:
        return None
    entry = content["postgresql"]
    where = f"{where}, postgresql"
    _check_texts(entry, where, OF_POSTGRESQL, OF_POSTGRESQL)
    _check_key_env(entry, where, "password_env")
    address = re.fullmatch(r"([\w.-]+|\[[\da-f:]+\])(?::(\d{1,5}))?", entry["address"], re.A | re.I)
    if not address:
        raise Problem(f"{where}: address must look like db-01.example.lan or "
                      f"db-01.example.lan:{POSTGRESQL_PORT}")
    host, port = address.groups()
    return PostgresConfig(
        host=host,
        port=int(port or POSTGRESQL_PORT),
        database=entry["database"],
        user=entry["user"],
        password_env=entry["password_env"],
    )


def _check(entry: Any, where: str, required: tuple[str, ...], known: tuple[str, ...]) -> None:
    """An entry with an address of a web server."""
    _check_texts(entry, where, required, known)
    _check_address(entry, where)


def _check_texts(
    entry: Any, where: str, required: tuple[str, ...], known: tuple[str, ...]
) -> None:
    if not isinstance(entry, dict):
        raise Problem(f"{where} needs settings: {', '.join(required)}")
    _refuse_unknown(entry, known, where)
    for setting in required:
        if not isinstance(entry.get(setting), str) or not entry[setting].strip():
            raise Problem(f"{where} needs a text for {setting}")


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
