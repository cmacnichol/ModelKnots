"""All models to choose from for a new run, as the page has them. What its script does with them was
looked at in a browser."""

import json
import re
from html import unescape

import pytest
from fake_front_door import COMMIT, Entry, FakeFrontDoor
from fake_modelharbor import NAS, SSD, Artifact

from modelknots import modelharbor
from modelknots.offers import SIZES, Offer, filters

QWEN = "Qwen3-30B-4bit"
READY, COPIED, NOT = "ready", "copied", "not"


def offered(page) -> dict[str, dict]:
    """What each row says and is, by the name of the model. None may be there twice."""
    found = {}
    for attributes, row in re.findall(
        r'<li class="offer"(.*?)>\n(.*?)</li>', page.html, re.DOTALL
    ):
        [name] = re.findall("<strong>(.*?)</strong>", row)
        assert name not in found, f"{name} is listed twice"
        [facts] = re.findall("data-facts='(.*?)'", attributes)
        found[unescape(name)] = {
            "kind": re.findall('data-show="(.*?)"', attributes)[0],
            "source": re.findall('data-source="(.*?)"', attributes)[0],
            "facts": json.loads(facts),
            "picks": [unescape(each) for each in re.findall('name="model" value="(.*?)"', row)],
            "says": unescape(" ".join(re.sub("<[^>]+>", " ", row).split())),
        }
    return found


def selects(page) -> list[str]:
    return re.findall('data-fact="(.*?)"', page.html)


def test_without_modelharbor_only_the_models_of_the_provider_are_there(app, omlx):
    page = app().get("/new")
    found = offered(page)
    assert list(found) == [model.id for model in sorted(omlx.models, key=_kind_and_name)]
    assert {each["source"] for each in found.values()} == {"provider"}
    assert found[QWEN]["kind"] == READY and QWEN in found[QWEN]["picks"]
    assert not selects(page) and 'name="source"' not in page.html
    assert "ModelHarbor" not in page.text


def _kind_and_name(model):
    return model.type not in ("llm", "vlm"), model.id.casefold()


def test_with_modelharbor_the_whole_catalog_is_there_and_each_model_once(
    app, harbor, with_harbor, glm, draft
):
    harbor.artifacts[0].tags = ("daily",)
    harbor.artifacts += [
        Artifact(20, "old-one", "someone/old-one", "2" * 40, support={}),
        Artifact(21, "qwen3-30b", "mlx-community/Qwen3-30B-4bit", "3" * 40, superseded=True),
        Artifact(22, "gone", "someone/gone", "4" * 40, removed="removed", copies={}),
    ]
    page = app(with_harbor()).get("/new")
    found = offered(page)

    assert found[QWEN]["kind"] == READY and found[QWEN]["source"] == "provider"
    assert "qwen3-30b, 17.0 GB, 4bit, mlx, on ssd and nas, daily" in found[QWEN]["says"]
    assert "qwen3-30b" not in found and "gone" not in found
    assert found["glm-5"]["kind"] == COPIED and found["glm-5"]["picks"] == ["glm-5"]
    assert "Copied from nas to ssd first, with glm-5-draft, 2.0 GB" in found["glm-5"]["says"]
    assert found["glm-5"]["source"] == "modelharbor"
    for name, reason in {"glm-5-draft": "draft model", "old-one": "not known to work with omlx"}\
            .items():
        assert found[name]["kind"] == NOT and found[name]["picks"] == []
        assert reason in found[name]["says"]

    assert selects(page) == ["Quantization", "Format", "Size", "Tier", "Tag"]
    assert found[QWEN]["facts"] == {
        "Quantization": ["4bit"], "Format": ["mlx"], "Size": ["10 to 50 GB"],
        "Tier": [SSD, NAS], "Tag": ["daily"],
    }
    kinds = [each["kind"] for each in found.values()]
    assert kinds == sorted(kinds, key=[READY, COPIED, NOT].index)


@pytest.mark.parametrize("change, why", [
    ({"bytes": 900_000_000_000}, "and ssd has room for"),
    ({"used_by": ("workload", "coding")}, "it is in use there"),
    ({"assigned": SSD}, "ModelHarbor copies it by itself"),
    ({"copies": {}}, "no verified copy"),
    ({"copies": {SSD: "verified", NAS: "verified"}}, "but the engine does not list it"),
    ({"support": {"omlx": "incompatible"}}, "marked as incompatible with omlx"),
    ({"alias": "Phi-5"}, "studio lists other files under this name"),
])
def test_what_a_run_would_refuse_cannot_be_picked(app, with_harbor, glm, change, why):
    for name, value in change.items():
        setattr(glm, name, value)
    page = app(with_harbor()).get("/new")
    [row] = [
        row for row in re.findall(r"<li class=.offer.*?</li>", page.html, re.DOTALL)
        if 'data-source="modelharbor"' in row
    ]
    assert why in unescape(row) and "Cannot be tested" in row and "checkbox" not in row


def test_a_model_that_a_run_only_skips_can_be_picked(app, with_harbor):
    text = with_harbor().replace("    type: omlx\n", "    type: omlx\n    skip: [Phi-5]\n")
    skipped = offered(app(text).get("/new"))["Phi-5"]
    assert skipped["kind"] == READY and "Phi-5" in skipped["picks"]
    assert "A run skips it unless you pick it: named under skip" in skipped["says"]


def test_a_pick_in_both_places_is_tested_once(app, with_harbor, glm, monkeypatch):
    browser = app(with_harbor())
    both = [QWEN, "glm-5", QWEN]
    saved = browser.press(browser.get("/new"), "Save job", name="both", model=both)
    assert f"Tests {QWEN} glm-5 Prompt" in saved.text

    begun = []
    monkeypatch.setattr(browser.service, "begin", lambda options, names: begun.append(names))
    browser.press(browser.get("/new"), "Show the plan", model=both)
    assert begun == [["studio", QWEN, "glm-5"]]


def test_looking_only_reads_and_sends_no_token(app, harbor, with_harbor, glm, omlx, monkeypatch):
    monkeypatch.setenv("MODELKNOTS_TEST_HARBOR", "the-admin-token")
    app(with_harbor(key_env="MODELKNOTS_TEST_HARBOR")).get("/new")
    assert harbor.received and {method for method, _ in harbor.received} == {"GET"}
    assert not any("the-admin-token" in str(sent) for sent in harbor.headers)
    assert harbor.asked == [] and omlx.log == []


def test_when_modelharbor_does_not_answer_the_models_of_the_provider_are_there(
    app, harbor, with_harbor, glm
):
    harbor.answers = (500, b"", {})
    page = app(with_harbor()).get("/new")
    assert page.code == 200 and "What else ModelHarbor has is not listed: " in page.text
    found = offered(page)
    assert found[QWEN]["kind"] == READY and "glm-5" not in found
    assert not selects(page)


def test_an_engine_that_nobody_can_find_says_so(app, harbor, with_harbor, glm):
    page = app(with_harbor("host-1/other")).get("/new")
    assert "is not listed: ModelHarbor lists no engine host-1/other" in page.text
    assert "glm-5" not in offered(page)


def test_a_catalog_without_tags_can_be_browsed(app, harbor, with_harbor, glm, monkeypatch):
    listed = Artifact.listed
    monkeypatch.setattr(Artifact, "listed", lambda self, assigned: {
        name: value for name, value in listed(self, assigned).items() if name != "tags"
    })
    page = app(with_harbor()).get("/new")
    assert "glm-5" in offered(page) and "Tag" not in selects(page)


# Through Berth


@pytest.fixture
def door(monkeypatch):
    with FakeFrontDoor(models=[Entry("phi-5-q4", revision=f"phi-5-q4@{COMMIT}")]).running() as fake:
        fake.reaches_omlx = False
        monkeypatch.setenv("MODELKNOTS_INFERENCE_KEY", fake.inference_key)
        monkeypatch.setenv("MODELKNOTS_ADMIN_KEY", fake.admin_key)
        yield fake


@pytest.fixture
def through_berth(app, door, harbor):
    harbor.artifacts = [
        Artifact(1, "phi-5-q4", "someone/phi-5-q4", COMMIT, format="gguf"),
        Artifact(2, "glm-5", "someone/GLM-5", "5" * 40, copies={NAS: "verified"}, assigned=NAS),
        Artifact(3, "free", "someone/free", "6" * 40),
    ]

    def through_berth():
        return app(f"""
providers:
  - name: front-door
    type: berth
    address: {door.address}
    key_env: MODELKNOTS_INFERENCE_KEY
    admin_key_env: MODELKNOTS_ADMIN_KEY
modelharbor:
  address: {harbor.address}
""").get("/new")

    return through_berth


def test_through_berth_only_what_it_lists_can_be_picked(through_berth, door):
    door.workloads = [Entry("coding", "phi-5-q4")]
    door.models.append(Entry("cold", revision=f"cold@{'7' * 40}", on_serving_tier=False))
    page = through_berth()
    found = offered(page)

    assert found["phi-5-q4"]["kind"] == READY
    assert found["phi-5-q4"]["picks"] == ["phi-5-q4", "phi-5-q4:coding"]
    assert found["phi-5-q4"]["facts"]["Format"] == ["gguf"]
    assert found["cold"]["kind"] == NOT and "are not on the SSD" in found["cold"]["says"]
    assert "Berth does not list it, and it is assigned to nas" in found["glm-5"]["says"]
    assert "Berth does not list it Cannot be tested" in found["free"]["says"]
    assert found["glm-5"]["picks"] == found["free"]["picks"] == []
    assert "Tier" in selects(page)


def test_a_model_that_only_a_workload_can_test_is_named_in_both_places(through_berth, door):
    door.models[0].reasons = ["it does not fit"]
    door.workloads = [Entry("coding", "phi-5-q4")]
    page = through_berth()
    assert offered(page)["phi-5-q4"]["picks"] == ["phi-5-q4:coding"]
    on_the_page = page.text.partition("Models for front-door")[0]
    assert "phi-5-q4 it does not fit. It can be tested as phi-5-q4:coding coding" in on_the_page


def test_a_local_artifact_is_the_same_model_through_berth(through_berth, door, harbor):
    door.models = [Entry("phi-5-q4", revision=f"phi-5-q4@lock-{'a' * 64}")]
    harbor.artifacts[0].revision = None
    found = offered(through_berth())
    assert found["phi-5-q4"]["kind"] == READY and "17.0 GB" in found["phi-5-q4"]["says"]


def test_berth_with_an_older_revision_is_no_second_model_to_pick(through_berth, door):
    door.models.append(Entry("free", revision=f"free@{'8' * 40}"))
    page = through_berth()
    picks = re.findall(r'<li class="offer".*?</li>', page.html, re.DOTALL)
    assert sum('value="free"' in row for row in picks) == 1
    assert "front-door lists other files under this name" in page.text


def test_a_berth_with_models_of_its_own_shows_only_those(through_berth, door):
    door.models = [Entry("phi-5-q4")]
    page = through_berth()
    assert list(offered(page)) == ["phi-5-q4"] and not selects(page)
    assert "is not listed: none of Berth's models come from ModelHarbor" in page.text


# The filters


def test_sizes_are_in_order_and_an_unknown_one_is_in_none():
    def offer(count):
        model = modelharbor.CatalogModel(1, "one", None, None, count, (), None, (), True)
        return Offer("one", "ready", "provider", model=model)

    giga = 10**9
    found = [offer(count) for count in (400 * giga, None, 10 * giga, 50 * giga)]
    assert filters(found) == {"Size": ["Up to 10 GB", "10 to 50 GB", "Over 150 GB"]}
    assert found[1].facts["Size"] == [] and "size unknown" in found[1].details
    assert SIZES[-1][0] is None


def test_what_a_filter_holds_is_not_sent(app, with_harbor, glm):
    form = app(with_harbor()).get("/new").form("Show the plan")
    assert not form.fields & {"show", "source", "search"}


def test_hundreds_of_models_fit_on_the_page(app, harbor, with_harbor, glm):
    harbor.artifacts += [
        Artifact(100 + number, f"model-{number}", f"someone/model-{number}", f"{number:040}",
                 copies={NAS: "verified"}, assigned=NAS)
        for number in range(500)
    ]
    assert len(offered(app(with_harbor()).get("/new"))) > 500
