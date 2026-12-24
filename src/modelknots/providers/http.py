"""Talking to a provider over HTTP, with errors the user can act on."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from modelknots.config import ProviderConfig
from modelknots.problems import Problem

CONNECT_S = 5
ANSWER_S = 30
WORK_S = 600
"""How long it may be silent while it loads a model or reads a prompt."""


class Api:
    def __init__(self, provider: ProviderConfig, *, key_hint: str) -> None:
        """`key_hint` says which key this provider type needs."""
        self._provider = provider
        self._who = f"{provider.name} at {provider.address}"
        self._key_hint = key_hint
        self._key = provider.key()
        self._http = httpx.Client(
            base_url=provider.address,
            headers={"Authorization": f"Bearer {self._key}"} if self._key else {},
            # A proxy set for this computer would see the key and add its own time.
            trust_env=False,
        )

    def get[T](self, path: str, read: Callable[[Any], T]) -> T:
        """What `read` makes of the JSON answer."""
        with self._reaching():
            answer = self._http.get(path, timeout=_timeout(ANSWER_S))
        self._check(answer, path, (200,))
        with self.understanding(path):
            return read(answer.json())

    def post(self, path: str, *, ok: tuple[int, ...] = (200,)) -> str:
        """For a command without a body. Returns the message of the answer."""
        with self._reaching():
            answer = self._http.post(path, timeout=_timeout(WORK_S))
        self._check(answer, path, ok)
        return _message(answer)

    @contextmanager
    def stream(
        self, path: str, body: dict[str, Any], headers: dict[str, str]
    ) -> Iterator[Iterator[str]]:
        """The lines of the answer as they arrive."""
        with (
            self._reaching(),
            self._http.stream(
                "POST", path, json=body, headers=headers, timeout=_timeout(WORK_S)
            ) as answer,
        ):
            if answer.status_code != 200:
                answer.read()
            self._check(answer, path, (200,))
            yield _lines(answer.iter_bytes())

    @contextmanager
    def understanding(self, path: str) -> Iterator[None]:
        """Around reading an answer whose form is not certain."""
        try:
            yield
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            raise Problem(
                f"{self._who} answered {path} with something ModelKnots does not understand. "
                "Check the address and the type"
            ) from None

    def failed(self, path: str, message: str) -> Problem:
        """For an error the provider describes itself. It is stored, so the key is taken out."""
        said = " ".join(message.split())
        if self._key:
            said = said.replace(self._key, "(key)")
        return Problem(f"{self._who} answered {path} with an error: {said[:500]}")

    @contextmanager
    def _reaching(self) -> Iterator[None]:
        try:
            yield
        except httpx.HTTPError as error:
            raise Problem(f"{self._who} did not answer ({type(error).__name__})") from None

    def _check(self, answer: httpx.Response, path: str, ok: tuple[int, ...]) -> None:
        status = answer.status_code
        if status in ok:
            return
        if status in (401, 403):
            env = self._provider.key_env
            refused = f"refused the key in {env}" if env else "wants a key, and key_env is not set"
            raise Problem(f"{self._who} {refused}. {self._key_hint}")
        if status == 429:
            raise Problem(
                f"{self._who} asks to wait before trying again. Several wrong keys cause this"
            )
        if message := _message(answer):
            raise self.failed(path, f"{message} (status {status})")
        raise Problem(f"{self._who} answered {path} with status {status}")


def message(body: Any) -> str:
    """What an answer in JSON says in words, or nothing."""
    if not isinstance(body, dict):
        return ""
    error = body.get("error")
    if isinstance(error, dict):
        error = error.get("message") or error
    return str(error or body.get("message") or body.get("detail") or "")


def _message(answer: httpx.Response) -> str:
    try:
        return message(answer.json())
    except ValueError:
        return ""


def _lines(parts: Iterator[bytes]) -> Iterator[str]:
    """Split at line feeds only. httpx also does it at characters that an answer may hold."""
    rest = b""
    for part in parts:
        *lines, rest = (rest + part).split(b"\n")
        for line in lines:
            yield line.decode()


def _timeout(answer_s: float) -> httpx.Timeout:
    return httpx.Timeout(answer_s, connect=CONNECT_S)
