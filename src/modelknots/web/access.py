"""Who may use the web app. Whoever starts a run with it unloads every model of a provider, so it is
not for everyone on a network."""

import asyncio
import re
import secrets
import time
from collections.abc import Mapping
from hmac import compare_digest
from urllib.parse import quote, urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

PASSWORD = "MODELKNOTS_WEB_PASSWORD"
TOKEN = "MODELKNOTS_API_TOKEN"
"""The names of the variables with them."""
COOKIE = "modelknots"
HEALTH = "/health"
"""Everyone may ask for it. It says one word, and nothing about models or results."""
LASTS_S = 12 * 60 * 60
"""How long a login does."""
WRONG_S = 1
"""How long everyone waits after a wrong password, so that nobody can try many."""
LARGEST = 5_000_000
"""How many bytes one may send at once. A prompt is by far the largest thing."""
THIS_COMPUTER = ("127.0.0.1", "localhost", "::1")
HEADERS = {
    # Nothing but its own files, and nothing within them that a model's name or answer brings along.
    "Content-Security-Policy": "default-src 'none'; style-src 'self'; script-src 'self'; "
    "img-src 'self'; connect-src 'self'; form-action 'self'; base-uri 'none'; "
    "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    # Not `no-referrer`: with that, a browser does not say where a form comes from.
    "Referrer-Policy": "same-origin",
}


class Access:
    """Lets only those through to the app who may use it."""

    def __init__(self, app: ASGIApp, password: str, token: str) -> None:
        """Without a password, everyone on this computer may do everything. The `token` is for
        another program, which may only read the latest results."""
        self._app = app
        self._password = password
        self._token = token
        self._logins: dict[str, float] = {}
        """When each ends."""
        self._trying = asyncio.Lock()

    @property
    def takes_password(self) -> bool:
        return bool(self._password)

    async def log_in(self, password: str) -> str | None:
        """What the browser has to show from now on. None when the password is wrong."""
        async with self._trying:
            if not compare_digest(password.encode(), self._password.encode()):
                await asyncio.sleep(WRONG_S)
                return None
        now = time.monotonic()
        self._logins = {login: end for login, end in self._logins.items() if end > now}
        login = secrets.token_urlsafe(32)
        self._logins[login] = now + LASTS_S
        return login

    def log_out(self, login: str | None) -> None:
        self._logins.pop(login or "", None)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in HEADERS.items():
                    headers[name] = value
                # A browser asks again for its own files, and mostly hears that they are the same.
                is_file = scope["path"].startswith("/static/")
                headers["Cache-Control"] = "no-cache" if is_file else "no-store"
            await send(message)

        refusal = self._refuse(HTTPConnection(scope), scope["method"])
        await (refusal or self._app)(scope, receive, send_with_headers)

    def _refuse(self, request: HTTPConnection, method: str) -> Response | None:
        # Not that of `request.url`, which is made of the Host header too.
        path: str = request.scope["path"]
        if not self._password and _host(request.headers) not in THIS_COMPUTER:
            # A page elsewhere can have a name of its own lead to this computer, and would then
            # count as the same site.
            return PlainTextResponse("Open it as localhost or 127.0.0.1", 403)
        if method not in ("GET", "HEAD"):
            if not _is_from_here(request.headers):
                return PlainTextResponse(
                    "This came from another site. Behind a proxy, that one has to pass on the "
                    "Host header", 403
                )
            size = request.headers.get("content-length", "")
            if not size.isdecimal():
                return PlainTextResponse("How long is it?", 411)
            if int(size) > LARGEST:
                return PlainTextResponse(f"That is more than {LARGEST:,} bytes", 413)
        if path.startswith("/static/") or path in ("/login", HEALTH) or self._is_known(request):
            return None
        if path.startswith("/api/"):
            return JSONResponse({"error": "a token or a login is needed"}, 401)
        if method == "GET" and not path.endswith(".json"):
            wanted = f"{path}?{request.url.query}" if request.url.query else path
            return RedirectResponse(f"/login?next={quote(wanted, safe='')}", 303)
        return PlainTextResponse("Log in again", 401)

    def _is_known(self, request: HTTPConnection) -> bool:
        if not self._password:
            return True
        if self._logins.get(request.cookies.get(COOKIE, ""), 0) > time.monotonic():
            return True
        shown = request.headers.get("authorization", "")
        return (
            bool(self._token)
            and request.scope["path"].startswith("/api/")
            and compare_digest(shown.encode(), f"Bearer {self._token}".encode())
        )


def _host(headers: Headers) -> str | None:
    try:
        return urlsplit(f"//{headers.get('host', '')}").hostname
    except ValueError:
        return None


def _is_from_here(headers: Mapping[str, str]) -> bool:
    """Whether a page of this app has sent it, and not one that the user has open beside it."""
    origin = headers.get("origin")
    if origin is None:
        return headers.get("sec-fetch-site") == "same-origin"
    return origin.partition("://")[2].lower() == headers.get("host", "").lower() != ""


def page_after_login(wanted: str) -> str:
    """Never one of another site."""
    return wanted if re.fullmatch(r"/(?![/\\])[^\\\s]*", wanted) else "/"
