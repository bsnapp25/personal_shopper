"""Tests for the third agent: the Item Analyst (brand / item / type / quantity)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from personal_shopper import pipeline  # noqa: E402
from personal_shopper.agent import ActionParseError  # noqa: E402
from personal_shopper.analyst import ground, parse_spec, rule_fields  # noqa: E402
from personal_shopper.contracts import ContractError, ProductInfo, ProductSpec  # noqa: E402
from personal_shopper.db import Database  # noqa: E402
from personal_shopper.llm import make_backend  # noqa: E402
from personal_shopper.runlog import RunLogger  # noqa: E402
from personal_shopper.tools import FixtureRetailerSource  # noqa: E402
from personal_shopper.verifier import build_request  # noqa: E402

BATTERIES = ProductInfo(asin="B0035LCFNQ", title="Duracell Coppertop AA Batteries, 24 Count, 12-Year Shelf Life",
                        price=20.44, url="https://www.amazon.com/dp/B0035LCFNQ", brand="Duracell")
STANLEY = "https://www.amazon.com/dp/B0CJZMP7L1"


def ctx_for(tmp_path, fault=None):
    db = Database(tmp_path / "t.db")
    for d in db.list_sites():
        db.remove_site(d)
    db.add_site("target.com")
    logger = RunLogger("test", "mock", "x", path=tmp_path / "runs.jsonl", echo=False)
    return pipeline.Context(db=db, backend=make_backend("mock", fault=fault), source=FixtureRetailerSource(),
                            logger=logger, guards=True, fault=fault, timeout_s=5)


def stage(ctx, name):
    return [s for s in ctx.logger.record["stages"] if s["name"] == name][0]


def test_batteries_example():
    spec = ProductSpec(**rule_fields(BATTERIES.title, BATTERIES.brand))
    assert spec.fields() == {"brand": "Duracell", "item": "batteries", "type": "AA", "quantity": 24}
    assert spec.queries() == ["Duracell AA batteries 24 count", "AA batteries 24 count"]


def test_single_item_query_has_no_count():
    assert ProductSpec(brand="Ninja", item="air fryer", type="AF101 4 Qt", quantity=1).queries()[0] == \
        "Ninja AF101 4 Qt air fryer"


def test_grounding_removes_invented_fields():
    spec = ground(ProductSpec(brand="Energizer", item="batteries", type="AAA", quantity=48), BATTERIES)
    assert spec.fields() == {"brand": "Duracell", "item": "batteries", "type": None, "quantity": None}
    assert spec.confidence == "LOW" and len(spec.notes) == 3


def test_grounded_answer_stays_high():
    spec = ground(ProductSpec(brand="Duracell", item="batteries", type="AA", quantity=24), BATTERIES)
    assert spec.confidence == "HIGH" and spec.notes == []


@pytest.mark.parametrize("obj,expected", [
    ({"brand": "Duracell", "item": "batteries", "type": "AA", "quantity": "24"}, 24.0),
    ({"brand": "Ninja", "item": "air fryer", "type": "null", "quantity": 1}, 1.0),
])
def test_parse_spec(obj, expected):
    assert parse_spec(obj).quantity == expected


def test_parse_spec_rejects_bad_replies():
    with pytest.raises(ActionParseError):
        parse_spec({"action": "finish"})
    with pytest.raises(ActionParseError):
        parse_spec({"brand": "x", "quantity": True})
    with pytest.raises(ContractError):
        ProductSpec(brand="x" * 80, item="y", type=None, quantity=1).check()


def test_analyst_stage_feeds_the_finder(tmp_path):
    ctx = ctx_for(tmp_path)
    out = pipeline.add_item(ctx, STANLEY, "Want")
    st = stage(ctx, "model_inference:analyst")
    assert st["status"] == "ok" and st["details"]["spec"]["item"] == "tumbler"
    first_search = stage(ctx, "model_inference:agent")["details"]["tool_calls"][0]["args"]["query"]
    assert first_search == st["details"]["queries"][0] and out["confidence"] == "HIGH"


def test_analyst_down_falls_back_to_rules(tmp_path):
    ctx = ctx_for(tmp_path, "analyst_down")
    out = pipeline.add_item(ctx, STANLEY, "Want")
    st = stage(ctx, "model_inference:analyst")
    assert st["status"] == "degraded" and st["details"]["source"] == "rules" and st["details"]["parse_errors"] == 3
    assert out["best_deal_price"] == 35.0 and out["confidence"] == "LOW"     # still finds the deal


def test_analyst_invents_is_caught(tmp_path):
    ctx = ctx_for(tmp_path, "analyst_invents")
    out = pipeline.add_item(ctx, STANLEY, "Want")
    spec = stage(ctx, "model_inference:analyst")["details"]["spec"]
    assert spec["brand"] == "Stanley" and spec["quantity"] is None and spec["type"] is None
    assert any("analyst field removed" in n for n in out["notes"]) and out["confidence"] == "LOW"


def test_verifier_handoff_carries_the_attributes():
    from personal_shopper.contracts import AgentResult, MatchClaim
    src = FixtureRetailerSource()
    listing = src.search("target.com", "Stanley Quencher 40 oz")[0]
    product = ProductInfo(asin="B0CJZMP7L1", title="Stanley Quencher 40 oz", price=45.0,
                          url="https://www.amazon.com/dp/B0CJZMP7L1", brand="Stanley")
    spec = ProductSpec(brand="Stanley", item="tumbler", type="40 oz", quantity=1)
    request, _ = build_request(product, AgentResult(status="finished", seen={listing.url: listing},
                                                    claims=[MatchClaim(url=listing.url, match_type="exact")]),
                               spec=spec)
    assert request.product["attributes"] == {"brand": "Stanley", "item": "tumbler", "type": "40 oz", "quantity": 1}


def test_analyst_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setattr("personal_shopper.config.ENABLE_ANALYST", False)
    ctx = ctx_for(tmp_path)
    pipeline.add_item(ctx, STANLEY, "Want")
    assert "model_inference:analyst" not in [s["name"] for s in ctx.logger.record["stages"]]
