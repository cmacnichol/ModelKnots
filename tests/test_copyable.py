"""`modelknots models <provider>`: what ModelHarbor could copy to the SSD for a test."""

import pytest
from fake_modelharbor import NAS, SSD, Artifact, Engine
from fake_omlx import Model

ARCHIVE = "archive"
GB = 1_000_000_000
QWEN = "Qwen3-30B-4bit"
ALSO = "ModelHarbor also has"


@pytest.fixture
def models(run, omlx, with_harbor):
    """Lists the models of the provider. ModelHarbor's serving tier has room for 433 GB: it may hold
    450 GB, and the one model there takes 17 GB."""
    omlx.models = [Model(QWEN)]
    return lambda **how: run("models", "studio", config=with_harbor(**how))


@pytest.fixture
def add(harbor):
    """Adds a model that is only on a colder tier, or somewhere else."""

    def add(alias: str = "glm-5", **more) -> Artifact:
        number = 100 + len(harbor.artifacts)
        given = {"copies": {NAS: "verified"}, "repo": f"someone/{alias}"}
        artifact = Artifact(number, alias, **({"revision": f"{number}" * 9} | given | more))
        harbor.artifacts.append(artifact)
        return artifact

    return add


def copyable(result) -> list[str]:
    [title] = [line for line in result.out.splitlines() if line.startswith("ModelHarbor can copy")]
    return result.section(title)


def test_lists_a_model_with_its_size_its_tier_and_the_room(models, add):
    add("glm-5", bytes=132_400_000_000)

    result = models()

    assert result.code == 0, result.err
    assert "\nModelHarbor can copy to ssd (room for 433.0 GB)\n" in result.out
    assert copyable(result) == ["glm-5 132.4 GB from nas"]
    assert ALSO not in result.out
    assert result.line(QWEN) == f"{QWEN} default"


def test_a_model_the_engine_lists_is_not_repeated(models, harbor):
    result = models()

    assert copyable(result) == ["none"]
    assert harbor.artifacts[0].alias not in result.out


def test_the_copy_comes_from_the_fastest_tier_that_has_the_model(models, harbor, add):
    harbor.roles[ARCHIVE] = "archive"
    add("half", copies={ARCHIVE: "verified", NAS: "partial"}, assigned=ARCHIVE)
    add("both", copies={ARCHIVE: "verified", NAS: "verified"})

    assert copyable(models()) == ["both 17.0 GB from nas", "half 17.0 GB from archive"]


@pytest.mark.parametrize(
    ("size", "says"),
    [
        (433 * GB, "433.0 GB from nas"),
        (433 * GB + 1, "433.0 GB from nas does not fit"),
        (None, "size unknown from nas"),
    ],
)
def test_says_when_a_model_does_not_fit(models, add, size, says):
    add("glm-5", bytes=size)

    assert copyable(models()) == [f"glm-5 {says}"]


def test_a_draft_model_needs_room_too(models, add):
    add("glm-5", bytes=430 * GB, needs=["glm-5-draft"])
    add("glm-5-draft", bytes=4 * GB, role="draft")

    assert copyable(models()) == ["glm-5 430.0 GB from nas with glm-5-draft, 4.0 GB, does not fit"]


def test_a_draft_model_that_fits_is_named(models, add):
    add("glm-5", bytes=429 * GB, needs=["glm-5-draft"])
    add("glm-5-draft", bytes=4 * GB, role="draft")

    assert copyable(models()) == ["glm-5 429.0 GB from nas with glm-5-draft, 4.0 GB"]


def test_what_a_draft_model_needs_comes_along_as_well(models, add):
    add("glm-5", needs=["draft"])
    add("draft", bytes=GB, needs=["words"], role="draft")
    add("words", bytes=2 * GB, needs=["draft"], role="draft")

    assert copyable(models()) == ["glm-5 17.0 GB from nas with draft, 1.0 GB, and words, 2.0 GB"]


def test_a_draft_model_that_is_there_already_needs_no_room(models, add):
    add("glm-5", bytes=431 * GB, needs=["glm-5-draft"])
    add("glm-5-draft", bytes=2 * GB, role="draft", copies={SSD: "verified"})

    assert copyable(models()) == ["glm-5 431.0 GB from nas"]


@pytest.mark.parametrize(
    ("budget", "free", "is_old", "room"),
    [
        (500 * GB, 300 * GB, False, "room for 300.0 GB"),  # The disk has less than the budget.
        (500 * GB, 300 * GB, True, "room for 433.0 GB"),
        (500 * GB, 460 * GB, False, "room for 433.0 GB"),
        (None, 300 * GB, False, "room for 300.0 GB"),
        (None, 300 * GB, True, "room unknown"),
        (None, None, False, "room unknown"),
        (10 * GB, None, False, "no room"),
    ],
)
def test_the_room_is_the_smaller_of_the_budget_and_the_disk(
    models, harbor, add, budget, free, is_old, room
):
    harbor.budget, harbor.free, harbor.free_is_old = budget, free, is_old
    add("glm-5")

    result = models()

    assert f"\nModelHarbor can copy to ssd ({room})\n" in result.out
    says = " does not fit" if room == "no room" else ""
    assert copyable(result) == [f"glm-5 17.0 GB from nas{says}"]


@pytest.mark.parametrize(
    ("known", "reason"),
    [
        ({"support": {"omlx": "incompatible"}}, "marked as incompatible with omlx"),
        ({"role": "draft"}, "draft model"),
        ({"role": "embedding"}, "embedding model"),
        ({"role": "reranker"}, "reranking model"),
        ({"model_type": "embedding"}, "embedding model"),
        ({"model_type": "reranker"}, "reranking model"),
        ({"model_type": "image"}, "image model"),
        ({"model_type": "other"}, "not a chat model"),
        ({"alias": "flux2-klein"}, "image model, by its name"),
        ({"copies": {}}, "no verified copy"),
        ({"copies": {NAS: "partial"}}, "no verified copy"),
        ({"copies": {NAS: "verified", SSD: "transferring"}}, "on its way to ssd"),
        ({"copies": {SSD: "verified"}}, "on ssd, but the engine does not list it"),
        ({"needs": ["gone"]}, "it needs gone, which has no verified copy"),
    ],
)
def test_a_model_that_could_not_be_tested_is_listed_apart(models, add, known, reason):
    alias = known.get("alias", "glm-5")
    add(**({"alias": alias} | known))

    result = models()

    assert copyable(result) == ["none"]
    assert result.section(ALSO) == [f"{alias} {reason}"]


def test_a_model_whose_draft_model_has_no_copy_is_listed_apart(models, add):
    add("glm-5", needs=["glm-5-draft"])
    add("glm-5-draft", role="draft", copies={NAS: "missing"})

    assert models().section(ALSO) == [
        "glm-5 it needs glm-5-draft, which has no verified copy", "glm-5-draft draft model",
    ]


@pytest.mark.parametrize("state", ["verified", "partial"])
def test_a_copy_that_would_replace_an_older_revision_is_not_offered(models, add, state):
    # Taking it off again would leave the SSD without the model that was there before.
    add("glm-5", superseded=True, repo="someone/glm-5", copies={SSD: state})
    add("glm-5", repo="someone/glm-5")

    result = models()

    assert copyable(result) == ["none"]
    reason = "an older revision is on ssd, and a copy would replace it"
    assert result.section(ALSO) == [f"glm-5 {reason}"]


def test_an_older_revision_elsewhere_is_no_obstacle_and_not_listed(models, add):
    add("glm-5", superseded=True)
    add("glm-5")
    add("gone", removed="removed")
    add("going", removed="removing")

    result = models()

    assert copyable(result) == ["glm-5 17.0 GB from nas"]
    assert ALSO not in result.out and "gone" not in result.out and "going" not in result.out


def test_models_for_other_engines_are_only_counted(models, add):
    for number in range(3):
        add(f"gguf-{number}", format="gguf", support={"llama-server": "verified"})
    add("gguf-ocr", format="gguf", support={})
    add("gguf-image", format="gguf", support={}, model_type="image")
    # Nobody says of a draft model alone that it works with an engine.
    add("tuned-draft", role="draft", support={})

    result = models()

    assert "gguf" not in result.out
    assert result.section(ALSO) == ["tuned-draft draft model", "5 more not known to work with omlx"]


def test_it_goes_by_the_type_of_the_engine_that_modelharbor_watches(models, harbor, add):
    harbor.engines[0].type = "lm-studio"
    add("mlx-one")
    add("gguf-one", support={"lm-studio": "verified"})

    result = models(named="host-1/lm-studio")

    assert copyable(result) == ["gguf-one 17.0 GB from nas"]
    assert result.section(ALSO) == ["1 more not known to work with lm-studio"]


def test_only_reading_requests_are_sent(models, harbor, omlx, add):
    add("glm-5")

    models()

    assert {method for method, _ in harbor.received + omlx.received} == {"GET"}
    assert not any(omlx.key in str(headers) for headers in harbor.headers)


NOTE = "note: what ModelHarbor could copy is not listed: "


def test_without_modelharbor_the_list_is_as_before(run, omlx, studio):
    omlx.models = [Model(QWEN)]

    result = run("models", "studio", config=studio)

    assert result.code == 0
    assert result.line(QWEN) == f"{QWEN} default"
    assert result.out.endswith(f"\n\n{NOTE}ModelHarbor is not configured\n")


@pytest.mark.parametrize(
    ("trouble", "reason"),
    [
        ({"answers": (503, b"", {})}, "answered /api/engines with status 503"),
        ({"answers": (200, b"[]", {})}, "/api/engines"),
        ({"engines": []}, "ModelHarbor lists no engine host-1/omlx"),
        ({"engines": [Engine(status="stale")]}, "has no current report about this engine (stale)"),
        ({"roles": {SSD: "ready", NAS: "ready"}}, "ModelHarbor has no serving tier"),
    ],
)
def test_a_modelharbor_that_cannot_tell_leaves_the_list_as_before(
    models, harbor, add, trouble, reason
):
    add("glm-5")
    for name, value in trouble.items():
        setattr(harbor, name, value)

    result = models()

    assert result.code == 0
    assert result.line(QWEN) == f"{QWEN} default"
    assert "glm-5" not in result.out
    [note] = [line for line in result.out.splitlines() if line.startswith(NOTE)]
    assert reason in note
