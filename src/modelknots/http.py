"""Talking to a service over HTTP, with errors the user can act on."""

import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from ssl import SSLContext
from typing import Any

import httpcore
import httpx

from modelknots.problems import Problem

CONNECT_S = 5
ANSWER_S = 30
WORK_S = 600
"""How long loading a model or answering a prompt may take. Then it is stopped."""
STEP_S = 0.2
"""How long ModelKnots may take to notice Ctrl+C."""


class Refused(Problem):
    """The service answered, and did not do what it was asked."""


class Api:
    def __init__(
        self,
        name: str,
        address: str,
        *,
        key: str | None = None,
        refused: str,
        unclear: str,
        locked: Collection[int] = (401, 403),
        connect_s: float = CONNECT_S,
    ) -> None:
        """`refused` is what to say when it does not let ModelKnots in, which it does with a status
        in `locked`, and `unclear` what to check when its answers are not as expected."""
        self._who = f"{name} at {address}"
        self._refused = refused
        self._unclear = unclear
        self._locked = locked
        self._key = key
        self._limit = _Limit()
        network = _Network(self._limit)
        # A server may close a connection at the moment it is used again. Then nobody can tell
        # whether it has seen the request. So what must not be sent twice gets a new connection.
        self._again, self._anew = (
            httpx.Client(
                base_url=address,
                headers={"Authorization": f"Bearer {self._key}"} if self._key else {},
                timeout=httpx.Timeout(ANSWER_S, connect=connect_s),
                transport=_Transport(network, keeps_open=keeps_open),
                # A proxy set for this computer would see the key and add its own time.
                trust_env=False,
            )
            for keeps_open in (True, False)
        )

    def get[T](
        self, path: str, read: Callable[[Any], T], *, within_s: float | None = None
    ) -> T:
        """What `read` makes of the JSON answer."""
        self._limit.begin(within_s or ANSWER_S)
        with self._reaching():
            try:
                answer = self._again.get(path)
            except (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError):
                answer = self._anew.get(path)
        self._check(answer, path, (200,))
        if answer.headers.get("Content-Type", "").startswith("text/html"):
            raise Problem(f"{self._who} answered {path} with a web page, probably a login")
        with self.understanding(path):
            return read(answer.json())

    def post(
        self, path: str, body: dict[str, Any] | None = None, *, ok: tuple[int, ...] = (200,)
    ) -> str:
        """For a command. Returns the message of the answer."""
        with self._working(path):
            answer = self._anew.post(path, json=body)
        self._check(answer, path, ok)
        return _message(answer)

    def delete(self, path: str, *, ok: tuple[int, ...], within_s: float = ANSWER_S) -> None:
        self._limit.begin(within_s)
        with self._reaching():
            answer = self._anew.delete(path)
        self._check(answer, path, ok)

    def ask[T](
        self,
        path: str,
        body: dict[str, Any],
        read: Callable[[Any], T],
        *,
        ok: tuple[int, ...] = (200,),
        within_s: float = ANSWER_S,
    ) -> T:
        """For a command that is answered at once. What `read` makes of the JSON answer. Only after
        a `Refused` it is certain that nothing was done."""
        return self.ask_which(path, body, read, ok=ok, within_s=within_s)[1]

    def ask_which[T](
        self,
        path: str,
        body: dict[str, Any],
        read: Callable[[Any], T],
        *,
        ok: tuple[int, ...],
        within_s: float = ANSWER_S,
    ) -> tuple[int, T]:
        """The same for a service that tells with the status what it did: which of `ok` it was
        comes first."""
        self._limit.begin(within_s)
        with self._reaching():
            answer = self._anew.post(path, json=body)
        self._check(answer, path, ok)
        with self.understanding(path):
            return answer.status_code, read(answer.json())

    @contextmanager
    def stream(
        self,
        path: str,
        body: dict[str, Any],
        headers: dict[str, str],
        check: Callable[[Mapping[str, str]], None] = lambda _: None,
    ) -> Iterator[Iterator[str]]:
        """The lines of the answer as they arrive. `check` gets its headers first, and raises a
        problem when they show that it is the wrong one."""
        with (
            self._working(path),
            self._anew.stream("POST", path, json=body, headers=headers) as answer,
        ):
            if answer.status_code != 200:
                answer.read()
            self._check(answer, path, (200,))
            check(answer.headers)
            yield _lines(answer.iter_bytes())

    @contextmanager
    def _working(self, path: str) -> Iterator[None]:
        """Around something that may take long, and be silent all the time."""
        self._limit.begin(WORK_S)
        with self._reaching():
            try:
                yield
            except httpx.ReadTimeout:
                raise Problem(
                    f"{self._who} took longer than {WORK_S / 60:.0f} minutes for {path} "
                    "and was stopped"
                ) from None

    @contextmanager
    def understanding(self, path: str) -> Iterator[None]:
        """Around reading an answer whose form is not certain."""
        try:
            yield
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            raise Problem(
                f"{self._who} answered {path} with something ModelKnots does not understand. "
                f"{self._unclear}"
            ) from None

    def failed(self, path: str, message: str) -> Problem:
        """For an error the service describes itself. It is stored, so the key is taken out."""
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
        if status in self._locked:
            raise Refused(f"{self._who} {self._refused}")
        if status == 429:
            cause = ". Several wrong keys cause this" if self._key else ""
            raise Refused(f"{self._who} asks to wait before trying again{cause}")
        if 300 <= status < 400:
            raise Problem(
                f"{self._who} answered {path} by leading elsewhere (status {status}), "
                "probably to a login"
            )
        if message := _message(answer):
            problem = self.failed(path, f"{message} (status {status})")
        else:
            problem = Problem(f"{self._who} answered {path} with status {status}")
        raise Refused(str(problem)) if 400 <= status < 500 else problem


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


class _Limit:
    """When the answer that is read at the moment has to be complete."""

    def __init__(self) -> None:
        self._until = 0.0

    def begin(self, seconds: float) -> None:
        self._until = time.monotonic() + seconds

    def left(self) -> float:
        return self._until - time.monotonic()


class _Transport(httpx.HTTPTransport):
    def __init__(self, network: httpcore.NetworkBackend, *, keeps_open: bool) -> None:
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(trust_env=False),
            max_keepalive_connections=None if keeps_open else 0,
            network_backend=network,
        )


class _Network(httpcore.NetworkBackend):
    """Goes straight to where a name led before. To look for it again would add to the time of each
    load and answer: Windows takes 2 seconds for `localhost` when only 127.0.0.1 listens."""

    def __init__(self, limit: _Limit) -> None:
        self._usual = httpcore.SyncBackend()
        self._limit = limit
        self._found: dict[tuple[str, int], str] = {}

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        def connect(to: str) -> httpcore.NetworkStream:
            return self._usual.connect_tcp(to, port, timeout, local_address, socket_options)

        try:
            stream = connect(self._found.get((host, port), host))
        except (httpcore.ConnectError, httpcore.ConnectTimeout):
            if self._found.pop((host, port), host) == host:
                raise
            stream = connect(host)
        self._found[host, port] = stream.get_extra_info("server_addr")[0]
        return _Stream(stream, self._limit)


class _Stream(httpcore.NetworkStream):
    """Reads until the limit. The usual timeout begins again with every part that arrives. It waits
    in short steps, because on Windows Ctrl+C has no effect before a wait is over. Data that
    arrives ends a step at once, so this adds nothing to a time."""

    def __init__(self, stream: httpcore.NetworkStream, limit: _Limit) -> None:
        self._stream = stream
        self._limit = limit

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        while (left := self._limit.left()) > 0:
            with suppress(httpcore.ReadTimeout):
                return self._stream.read(max_bytes, min(left, STEP_S))
        raise httpcore.ReadTimeout

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._stream.write(buffer, timeout)

    def close(self) -> None:
        self._stream.close()

    def start_tls(
        self,
        ssl_context: SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.NetworkStream:
        stream = self._stream.start_tls(ssl_context, server_hostname, timeout)
        return _Stream(stream, self._limit)

    def get_extra_info(self, info: str) -> Any:
        return self._stream.get_extra_info(info)
