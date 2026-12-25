"""Serves the web app from a thread beside the service."""

import re
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from ipaddress import ip_address
from pathlib import Path

import uvicorn

from modelknots.config import secret
from modelknots.problems import Problem
from modelknots.results import Place
from modelknots.service import Service
from modelknots.web.app import web_app

PASSWORD = "MODELKNOTS_WEB_PASSWORD"
TOKEN = "MODELKNOTS_API_TOKEN"
SHORTEST = 8
"""How long a password has to be at least."""


@contextmanager
def open_to(
    address: str, service: Service, config: Path, place: Place, say: Callable[[str], None]
) -> Iterator[None]:
    """`address` is a host and a port."""
    host, port = _parts(address)
    password, token = secret(PASSWORD), secret(TOKEN)
    if not password and not _is_only_here(host):
        raise Problem(
            f"other computers reach the web app at {address}, so it needs a password. Put one into "
            f"{PASSWORD}, or into a file that {PASSWORD}_FILE names"
        )
    if password and len(password) < SHORTEST:
        raise Problem(f"the password in {PASSWORD} is shorter than {SHORTEST} characters")
    with _listening(host, port, address) as listening:
        server = uvicorn.Server(uvicorn.Config(
            web_app(service, config, place, password, token),
            log_level="warning",
            access_log=False,
            server_header=False,
            proxy_headers=False,
            lifespan="off",
            # A page that is open asks again and again.
            timeout_graceful_shutdown=2,
        ))
        # It leaves the signals alone there. They are for the service.
        thread = threading.Thread(target=server.run, args=([listening],), daemon=True)
        thread.start()
        while not server.started and thread.is_alive():
            time.sleep(0.01)
        shown = f"[{host}]" if ":" in host else host
        say(f"The web app is at http://{shown}:{listening.getsockname()[1]}")
        try:
            yield
        finally:
            server.should_exit = True
            thread.join(10)


def _parts(address: str) -> tuple[str, int]:
    found = re.fullmatch(r"([\w.-]+|\[[\da-f:]+\]):(\d{1,5})", address, re.A | re.I)
    if not found or int(found[2]) > 65535:
        raise Problem(f"{address!r} is no host with a port, such as 127.0.0.1:8642")
    return found[1].strip("[]"), int(found[2])


def _is_only_here(host: str) -> bool:
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


@contextmanager
def _listening(host: str, port: int, address: str) -> Iterator[socket.socket]:
    try:
        [(family, kind, protocol, _, where), *_] = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM
        )
        listening = socket.socket(family, kind, protocol)
    except OSError as error:
        raise Problem(f"the web app cannot use {address} ({error.strerror})") from None
    with listening:
        try:
            if sys.platform == "win32":
                # Without this, two could have the same port there.
                listening.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                # Otherwise it could not start again right after it was stopped.
                listening.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listening.bind(where)
        except OSError as error:
            raise Problem(f"the web app cannot use {address} ({error.strerror})") from None
        yield listening
