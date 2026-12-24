"""What the user sees when a provider does not answer as it should."""

import threading

import pytest
from conftest import KEY_ENV
from fake_omlx import FakeOmlx

from modelknots.providers import http


def failed(result) -> str:
    assert result.code == 1
    assert result.out == ""
    assert result.err.startswith("error: ") and result.err.count("\n") == 1
    return result.err


def test_nothing_listens_at_the_address(run, omlx, studio):
    with FakeOmlx().running() as gone:
        address = gone.address

    error = failed(run("models", "studio", config=studio.replace(omlx.address, address)))

    assert "studio" in error and address in error and "did not answer" in error


def test_a_provider_that_hangs(run, omlx, studio, monkeypatch):
    monkeypatch.setattr(http, "ANSWER_S", 0.2)
    omlx.hangs = threading.Event()

    assert "did not answer" in failed(run("models", "studio", config=studio))


def test_a_refused_key_names_the_variable_and_never_the_key(run, omlx, studio, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "wrong-Secret-key")

    error = failed(run("models", "studio", config=studio))

    assert "refused" in error and KEY_ENV in error and "main key" in error
    assert "Secret" not in error


def test_a_provider_that_wants_a_key_when_none_is_set_up(run, omlx, studio):
    without = "\n".join(line for line in studio.splitlines() if "key_env" not in line)

    error = failed(run("models", "studio", config=without))

    assert "key_env" in error and "main key" in error


def test_a_lockout_after_wrong_keys_says_to_wait(run, omlx, studio):
    omlx.answers["/admin/api/models"] = (429, b'{"detail": "Too many wrong API keys"}')

    error = failed(run("models", "studio", config=studio))

    assert "wait" in error and "wrong keys" in error


@pytest.mark.parametrize(
    "answer",
    [
        (404, b"Not Found"),
        (500, b"broken"),
        (302, b""),
        (200, b"<html>a login page</html>"),
        (200, b"[]"),
        (200, b'{"models": {"a": 1}}'),
        (200, b'{"models": [{"name": "without an id"}]}'),
    ],
)
def test_something_other_than_the_expected_answer(run, omlx, studio, answer):
    omlx.answers["/admin/api/models"] = answer

    error = failed(run("models", "studio", config=studio))

    assert "studio" in error and "/admin/api/models" in error
    if answer[0] != 200:
        assert str(answer[0]) in error
