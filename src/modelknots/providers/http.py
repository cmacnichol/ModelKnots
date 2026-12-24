"""Reading from a provider over HTTP, with errors the user can act on."""

from collections.abc import Callable
from typing import Any

import httpx

from modelknots.config import ProviderConfig
from modelknots.problems import Problem

CONNECT_S = 5
ANSWER_S = 30


class Api:
    def __init__(self, provider: ProviderConfig, *, key_hint: str) -> None:
        """`key_hint` says which key this provider type needs."""
        self._provider = provider
        self._key_hint = key_hint
        key = provider.key()
        self._http = httpx.Client(
            base_url=provider.address,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=httpx.Timeout(ANSWER_S, connect=CONNECT_S),
            # A proxy set for this computer would see the key and add its own time.
            trust_env=False,
        )

    def get[T](self, path: str, read: Callable[[Any], T]) -> T:
        """What `read` makes of the JSON answer."""
        who = f"{self._provider.name} at {self._provider.address}"
        try:
            answer = self._http.get(path)
        except httpx.HTTPError as error:
            raise Problem(f"{who} did not answer ({type(error).__name__})") from None
        if answer.status_code in (401, 403):
            env = self._provider.key_env
            refused = f"refused the key in {env}" if env else "wants a key, and key_env is not set"
            raise Problem(f"{who} {refused}. {self._key_hint}")
        if answer.status_code == 429:
            raise Problem(f"{who} asks to wait before trying again. Several wrong keys cause this")
        if answer.status_code != 200:
            raise Problem(f"{who} answered {path} with status {answer.status_code}")
        try:
            return read(answer.json())
        except (ValueError, KeyError, TypeError, AttributeError):
            raise Problem(
                f"{who} answered {path} with something ModelKnots does not understand. "
                "Check the address and the type"
            ) from None
