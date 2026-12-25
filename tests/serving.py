"""What the simulated services have in common."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer
from typing import Any

NOBODY = "http://127.0.0.1:0"
"""An address where nothing listens. Windows takes 2 s to say so for any other port."""


@contextmanager
def serving(answer: Callable[[BaseHTTPRequestHandler], None]) -> Iterator[int]:
    """Gives every request to `answer`, whatever its method. Yields the port."""

    class Handler(BaseHTTPRequestHandler):
        # Keeps connections open like the real ones. Windows has only 16,384 ports for new ones, and
        # each stays taken for two minutes after its end.
        protocol_version = "HTTP/1.1"
        # Or the second part of an answer waits until the first has been acknowledged.
        disable_nagle_algorithm = True

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except ConnectionError:
                self.close_connection = True

        def __getattr__(self, name: str) -> Any:
            if name.startswith("do_"):
                return lambda: answer(self)
            raise AttributeError(name)

        def log_message(self, *_: Any) -> None:
            pass

    # Not HTTPServer: it looks up the host's name, which can take seconds.
    class Server(ThreadingTCPServer):
        daemon_threads = True
        block_on_close = False

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()
