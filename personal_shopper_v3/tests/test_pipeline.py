"""End-to-end tests with the mock backend (no model download needed).

    python -m pytest -q
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from personal_shopper import config, pipeline  # noqa: E402
from personal_shopper.agent import ActionParseError, parse_action  # noqa: E402
from personal_shopper.contracts import ContractError  # noqa: E402
from personal_shopper.db import Database, DuplicateItem  # noqa: E402
from personal_shopper.llm import make_backend  # noqa: E402
from personal_shopper.runlog import RunLogger  # noqa: E402
from personal_shopper.tools import FixtureRetailerSource, ToolBox  # noqa: E402
from personal_shopper.validation import ValidationError, validate_add_request  # noqa: E402

STANLEY = "https://www.amazon.com/Stanley-Quencher/dp/B0CJZMP7L1/ref=sr_1_1?keywords=stanley"
NINJA = "https://www.amazon.com/gp/product/B07FDJMC9Q"
LEGO = "https://www.amazon.com/dp/B00NHQFA1I"
SHEETS = "https://www.amazon.com/dp/B00Q7OAKQK"


@pytest.fixture
def env(tmp_path):
    def make(fault=None, guards=True, timeout=5.0, ask_fn=None):
        db = Database(tmp_path / "t.db")
        for d in db.list_sites():      # tests expect target.com only,
            db.remove_site(d)          # whatever DEFAULT_APPROVED_SITES says
        db.add_site("target.com")
        log_path = tmp_path / "runs.jsonl"
        logger = RunLogger("test", "mock", "mock", path=log_path, echo=False, guards=guards, fault=fault)
        ctx = pipeline.Context(db=db, backend=make_backend("mock", fault=fault, timeout_s=timeout),
                               source=FixtureRetailerSource(fault=fault), logger=logger, guards=guards,
                               fault=fault, timeout_s=timeout, ask_fn=ask_fn)
        return ctx
    return make


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("url,cat,field", [
    ("", "Need", "url"),
    (None, "Need", "url"),
    ("https://www.amazon.com/dp/B0CJZMP7L1", "Wish", "category"),
    ("https://www.amazon.com/dp/B0CJZMP7L1", "", "category"),
    ("https://amzn.to/abc", "Want", "url"),
    ("https://www.target.com/p/x/-/A-1", "Want", "url"),
    ("https://www.amazon.com/s?k=tumbler", "Want", "url"),
    ("ftp://www.amazon.com/dp/B0CJZMP7L1", "Want", "url"),
    ("https://www.amazon.com/dp/" + "A" * 3000, "Want", "url"),
])
def test_validation_rejects(url, cat, field):
    with pytest.raises(ValidationError) as e:
        validate_add_request(url, cat)
    assert e.value.field == field


def test_validation_normalizes():
    r = validate_add_request("  " + STANLEY + " ", " want ")
    assert (r.asin, r.category, r.url) == ("B0CJZMP7L1", "Want", "https://www.amazon.com/dp/B0CJZMP7L1")


# ---------------------------------------------------------------- happy paths
def test_add_finds_cheaper_exact_match(env):
    out = pipeline.add_item(env(), STANLEY, "Want")
    assert out["best_deal_site"] == "target.com" and out["best_deal_price"] == 35.0
    assert out["savings"] == 10.0
    kinds = {l["match_type"] for l in out["links"]}
    assert {"exact", "similar"} <= kinds


def test_amazon_cheapest_and_ties_keep_amazon(env):
    ctx = env()
    assert pipeline.add_item(ctx, NINJA, "Need")["best_deal_site"] == "amazon.com"
    assert pipeline.add_item(ctx, LEGO, "Gift")["best_deal_site"] == "amazon.com"


def test_no_match_gives_manual_search_link(env):
    out = pipeline.add_item(env(), SHEETS, "Need")
    assert out["best_deal_site"] == "amazon.com"
    assert out["links"][0]["match_type"] == "not_found"
    assert out["links"][0]["url"].startswith("https://www.target.com/s?searchTerm=")


def test_duplicate_rejected(env):
    ctx = env()
    pipeline.add_item(ctx, STANLEY, "Want")
    with pytest.raises(DuplicateItem):
        pipeline.add_item(ctx, "https://www.amazon.com/dp/B0CJZMP7L1", "Gift")


def test_database_has_six_fields(env):
    ctx = env()
    item_id = pipeline.add_item(ctx, STANLEY, "Want")["item_id"]
    row = ctx.db.get_item(item_id)
    for col in ("item_name", "date_added", "price", "category", "best_deal_price"):
        assert row[col] is not None
    assert {l["site"] for l in ctx.db.links(item_id)} == {"target.com"}


def test_run_log_written(env):
    ctx = env()
    pipeline.add_item(ctx, STANLEY, "Want")
    rec = ctx.logger.finish("ok")
    names = [s["name"] for s in rec["stages"]]
    assert names == ["validation", "dedupe", "tool:fetch_amazon", "model_inference:analyst", "model_inference:agent",
                     "model_inference:verifier", "postprocess", "storage"]
    assert rec["output"]["confidence"] == "HIGH"
    assert rec["input"]["size_chars"] > 0 and rec["total_latency_ms"] >= 0 and "output" in rec
    line = json.loads(ctx.logger.path.read_text().splitlines()[-1])
    assert line["run_id"] == rec["run_id"]


# ---------------------------------------------------------------- site policy
def test_unapproved_site_blocked_in_code():
    box = ToolBox(FixtureRetailerSource(), ["target.com"])
    r = box.run("search_retailer", {"domain": "walmart.com", "query": "stanley"})
    assert "not an approved site" in r["error"]
    r = box.run("get_listing", {"url": "https://www.walmart.com/ip/stanley-quencher-40oz/512345678"})
    assert "not on an approved site" in r["error"]


def test_adding_site_changes_best_deal(env):
    ctx = env()
    ctx.db.add_site("walmart.com")
    out = pipeline.add_item(ctx, STANLEY, "Want")
    assert out["best_deal_site"] == "walmart.com" and out["best_deal_price"] == 30.0


# ---------------------------------------------------------------- better / similar
@pytest.mark.skipif(not config.ENABLE_BETTER, reason="better feature is off")
def test_better_asks_user_then_ranks(env):
    asked = []
    ctx = env(ask_fn=lambda q, opts: asked.append((q, opts)) or "higher rated")
    item_id = pipeline.add_item(ctx, STANLEY, "Want")["item_id"]
    out = pipeline.better_item(ctx, item_id)
    assert asked, "agent should ask what 'better' means"
    assert out["criterion"] == "higher rated"
    assert out["suggestions"] and all(s["site"] == "target.com" for s in out["suggestions"])


@pytest.mark.skipif(not config.ENABLE_BETTER, reason="better feature is off")
def test_better_with_criterion_skips_question(env):
    ctx = env(ask_fn=lambda q, o: pytest.fail("should not ask"))
    item_id = pipeline.add_item(ctx, NINJA, "Need")["item_id"]
    out = pipeline.better_item(ctx, item_id, "larger size")
    assert "Instant Vortex" in out["suggestions"][0]["title"]


def test_similar_is_retrieval_only(env):
    ctx = env()
    item_id = pipeline.add_item(ctx, STANLEY, "Want")["item_id"]
    out = pipeline.similar_items(ctx, item_id)
    assert out["similar"] and all("Stanley" not in h["title"] for h in out["similar"])


# ---------------------------------------------------------------- failure modes
def test_hallucinated_url_dropped_with_guards(env):
    out = pipeline.add_item(env(fault="hallucinated_url"), STANLEY, "Want")
    assert out["best_deal_site"] == "amazon.com"
    assert any("possible hallucination" in n for n in out["notes"])


def test_hallucinated_url_passes_silently_without_guards(env):
    out = pipeline.add_item(env(fault="hallucinated_url", guards=False), STANLEY, "Want")
    assert out["best_deal_price"] == 9.99          # the silent wrong answer


def test_malformed_json_falls_back(env):
    out = pipeline.add_item(env(fault="malformed_json"), STANLEY, "Want")
    assert out["degraded"] and out["best_deal_price"] == 35.0


def test_timeout_falls_back(env):
    out = pipeline.add_item(env(fault="timeout", timeout=0.5), STANLEY, "Want")
    assert out["degraded"] and any("timeout" in n for n in out["notes"])


def test_empty_search_gives_not_found(env):
    out = pipeline.add_item(env(fault="empty_search"), STANLEY, "Want")
    assert [l["match_type"] for l in out["links"]] == ["not_found"]


def test_wrong_type_caught_at_boundary(env):
    with pytest.raises(ContractError) as e:
        pipeline.add_item(env(fault="wrong_type"), STANLEY, "Want")
    assert e.value.boundary == "FetchTool->Model"


def test_wrong_type_crashes_without_guards(env):
    with pytest.raises(TypeError):
        pipeline.add_item(env(fault="wrong_type", guards=False), STANLEY, "Want")


# ---------------------------------------------------------------- model output parsing
@pytest.mark.parametrize("text,action", [
    ('{"action": "finish", "args": {"matches": []}}', "finish"),
    ('<think>hmm</think>\n```json\n{"action":"search_retailer","args":{"domain":"target.com","query":"x"}}\n```',
     "search_retailer"),
    ('<tool_call>{"name": "get_listing", "arguments": {"url": "https://www.target.com/p/a"}}</tool_call>',
     "get_listing"),
])
def test_parse_action_variants(text, action):
    assert parse_action(text)[0] == action


@pytest.mark.parametrize("text", ["", "I found deals!", '{"args": {}}', '{"action": "x", "args": [1]}', "[1,2]"])
def test_parse_action_rejects(text):
    with pytest.raises(ActionParseError):
        parse_action(text)
