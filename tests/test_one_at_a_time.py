"""Two runs that test one provider at the same time would unload each other's models."""

from contextlib import closing, contextmanager

import pytest
from conftest import KEY_ENV
from keeping import place
from past import Past, past_run

from modelknots.config import ProviderConfig
from modelknots.results import Results


@contextmanager
def another(name: str, address: str):
    """Another ModelKnots that is testing this provider."""
    setup = ProviderConfig(name, "omlx", address, None, (), None, None, None)
    with closing(Results(place(), create=True)) as store:
        store.have_to_ourselves(setup)
        yield store


@pytest.fixture
def elsewhere(omlx) -> str:
    return "http://ai-02.example.lan:8000"


def test_a_second_run_of_the_same_provider_is_refused_before_the_question(start, omlx, elsewhere):
    with another("studio", elsewhere):
        result = start()

    assert result.code == 1 and start.asked == 0 and result.out == ""
    assert result.err == (
        "error: another ModelKnots is testing studio. Nothing was started\n"
    )
    assert omlx.chats == []
    # It has not begun one, so nothing is left of it.
    assert start().code == 0


def test_the_address_counts_when_the_name_is_another(start, omlx):
    with another("the-mac", omlx.address.upper()):
        result = start()

    assert result.code == 1 and "is testing studio" in result.err


def test_two_providers_can_be_tested_at_once(start, elsewhere):
    with another("laptop", elsewhere):
        assert start().code == 0


def test_the_run_that_is_going_on_is_named(start, run, omlx, studio, elsewhere):
    past_run(Past())
    with another("studio", elsewhere) as store:
        past_run(Past(), ended=False)
        assert store._storage.lock(2)

        result = start()

        assert result.code == 1 and "studio is being tested by run 2 since " in result.err
        # Reading goes on.
        assert run("show").code == 0 and run("models", "studio", config=studio).code == 0


def test_one_that_began_during_the_question_is_noticed(start, omlx, elsewhere):
    others = []

    def answer():
        other = another("studio", elsewhere)
        other.__enter__()
        others.append(other)
        return "y"

    result = start(answer=answer)
    others[0].__exit__(None, None, None)

    assert result.code == 1 and "is testing studio. Nothing was started" in result.err
    assert omlx.chats == [] and not any("unload" in line for line in omlx.log)


def test_a_run_has_its_provider_to_itself_until_its_end(start, omlx, studio):
    seen = []

    def look(number):
        setup = ProviderConfig("studio", "omlx", omlx.address, KEY_ENV, (), None, None, None)
        with closing(Results(place(), create=False)) as store:
            try:
                store.check_that_nobody_tests(setup)
            except Exception as problem:
                seen.append(str(problem))

    omlx.on_chat = look
    assert start().code == 0
    assert len(seen) == 4 and all("studio is being tested by run 1 since " in one for one in seen)

    omlx.on_chat = None
    assert start().code == 0
