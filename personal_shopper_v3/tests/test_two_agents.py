"""Tests for the two-agent design: the Deal Finder proposes, the Verifier checks.

A ScriptedBackend plays both agents with fixed replies, so each disagreement case is exact and repeatable.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from personal_shopper import pipeline  # noqa: E402
from personal_shopper.contracts import (AgentResult, Candidate, ContractError, MatchClaim,  # noqa: E402
                                        VerificationRequest)
from personal_shopper.db import Database  # noqa: E402
from personal_shopper.llm import LLMResponse, MockBackend, is_analyst_call, is_verifier_call, make_backend  # noqa: E402
from personal_shopper.runlog import RunLogger  # noqa: E402
from personal_shopper.tools import FixtureRetailerSource, fetch_amazon_product  # noqa: E402
from personal_shopper.verifier import build_request  # noqa: E402

LEGO = "https://www.amazon.com/dp/B00NHQFA1I"
STANLEY = "https://www.amazon.com/dp/B0CJZMP7L1"


class ScriptedBackend:
    """Deal Finder: searches like the mock, then finishes with `finder_matches` (ids by title word).
    Verifier: answers with `verdicts` (by title word), or garbage when verdicts is None."""
    name = "scripted"
    model_id = "scripted"

    def __init__(self, finder_matches, verdicts):
        self.finder_matches, self.verdicts, self.mock = finder_matches, verdicts, MockBackend()

    def generate(self, messages):
        if is_analyst_call(messages):
            return self.mock.generate(messages)       # the Item Analyst answers with the title rules
        if is_verifier_call(messages):
            if self.verdicts is None:
                return LLMResponse(text="not json at all", latency_ms=1.0)
            cands = json.loads(messages[1]["content"].split("VERIFY_JSON:", 1)[1])["candidates"]
            out = [{"id": c["id"], "verdict": v, "confidence": conf, "reason": "scripted"}
                   for c in cands for word, (v, conf) in self.verdicts.items() if word in c["title"]]
            return LLMResponse(text=json.dumps({"verdicts": out}), latency_ms=1.0)
        reply = json.loads(self.mock.generate(messages).text)
        if reply["action"] != "finish":
            return LLMResponse(text=json.dumps(reply), latency_ms=1.0)
        results = [json.loads(m["content"][len("TOOL_RESULT "):]) for m in messages
                   if m["role"] == "user" and m["content"].startswith("TOOL_RESULT ")]
        listings = [r for res in results for r in res.get("results", [])]
        matches = [{"id": l["id"], "match_type": label, "reason": "scripted"}
                   for l in listings for word, label in self.finder_matches.items() if word in l["title"]]
        return LLMResponse(text=json.dumps({"action": "finish", "args": {"matches": matches}}), latency_ms=1.0)


def ctx_with(tmp_path, backend, fault=None):
    db = Database(tmp_path / "t.db")
    for d in db.list_sites():
        db.remove_site(d)
    db.add_site("target.com")
    logger = RunLogger("test", backend.name, "x", path=tmp_path / "runs.jsonl", echo=False)
    return pipeline.Context(db=db, backend=backend, source=FixtureRetailerSource(), logger=logger,
                            guards=True, fault=fault, timeout_s=5)


def test_agents_agree_high_confidence(tmp_path):
    b = ScriptedBackend({"Large": "exact", "Medium": "similar"},
                        {"Large": ("exact", "HIGH"), "Medium": ("similar", "HIGH")})
    out = pipeline.add_item(ctx_with(tmp_path, b), LEGO, "Gift")
    assert out["confidence"] == "HIGH"
    assert {(l["title"][:20], l["match_type"]) for l in out["links"]} >= {("LEGO Classic Large C", "exact")}


def test_verifier_overrules_a_wrong_exact(tmp_path):
    """The finder calls the cheaper Medium box (10696) the same item; the verifier disagrees."""
    b = ScriptedBackend({"Medium": "exact"}, {"Medium": ("similar", "HIGH")})
    out = pipeline.add_item(ctx_with(tmp_path, b), LEGO, "Gift")
    assert out["best_deal_site"] == "amazon.com"                  # the $28.99 box did NOT become the best deal
    assert out["confidence"] == "LOW"
    assert any("agents disagreed" in n for n in out["notes"])


def test_exact_needs_both_agents(tmp_path):
    b = ScriptedBackend({"Large": "similar"}, {"Large": ("exact", "HIGH")})
    out = pipeline.add_item(ctx_with(tmp_path, b), LEGO, "Gift")
    assert [l["match_type"] for l in out["links"] if "Large" in (l["title"] or "")] == ["similar"]
    assert out["confidence"] == "LOW"


def test_verifier_removes_unrelated(tmp_path):
    b = ScriptedBackend({"Large": "exact", "Medium": "similar"},
                        {"Large": ("exact", "HIGH"), "Medium": ("unrelated", "HIGH")})
    out = pipeline.add_item(ctx_with(tmp_path, b), LEGO, "Gift")
    assert not any("Medium" in (l["title"] or "") for l in out["links"])
    assert any("verifier removed" in n for n in out["notes"])


def test_unsure_verifier_lowers_confidence(tmp_path):
    b = ScriptedBackend({"Large": "exact"}, {"Large": ("exact", "LOW")})
    out = pipeline.add_item(ctx_with(tmp_path, b), LEGO, "Gift")
    assert out["confidence"] == "LOW" and any("unsure" in n for n in out["notes"])


def test_verifier_failure_degrades_but_keeps_running(tmp_path):
    b = ScriptedBackend({"Large": "exact"}, None)
    ctx = ctx_with(tmp_path, b)
    out = pipeline.add_item(ctx, LEGO, "Gift")
    assert out["confidence"] == "LOW" and any("unverified" in n for n in out["notes"])
    stage = [s for s in ctx.logger.record["stages"] if s["name"] == "model_inference:verifier"][0]
    assert stage["status"] == "degraded" and stage["details"]["parse_errors"] == 3


def test_verifier_down_fault(tmp_path):
    ctx = ctx_with(tmp_path, make_backend("mock", fault="verifier_down"), fault="verifier_down")
    out = pipeline.add_item(ctx, STANLEY, "Want")
    assert out["confidence"] == "LOW" and out["best_deal_site"] == "target.com"   # finder's labels stand


def test_handoff_contract_catches_duplicate_ids():
    c = Candidate(id="C1", store="target.com", title="x", price=1.0, proposed="exact")
    with pytest.raises(ContractError, match="unique"):
        VerificationRequest(product={"title": "t"}, candidates=[c, c]).check()


def test_handoff_only_sends_real_listings_and_is_small():
    src = FixtureRetailerSource()
    product = fetch_amazon_product(src, "B0CJZMP7L1", STANLEY)
    real = src.search("target.com", "Stanley Quencher 40 oz")
    result = AgentResult(status="finished", seen={l.url: l for l in real},
                         claims=[MatchClaim(url=real[0].url, match_type="exact"),
                                 MatchClaim(url="https://www.target.com/p/invented/-/A-1", match_type="exact")])
    request, id_map = build_request(product, result)
    assert list(id_map.values()) == [real[0].url]                 # the invented link is never handed over
    assert request.check().candidates[0].id == "C1"


def test_mock_run_shows_verifier_stage(tmp_path):
    ctx = ctx_with(tmp_path, make_backend("mock"))
    pipeline.add_item(ctx, STANLEY, "Want")
    stage = [s for s in ctx.logger.record["stages"] if s["name"] == "model_inference:verifier"][0]
    assert stage["status"] == "ok" and stage["details"]["candidates"] >= 1 and stage["details"]["handoff_chars"] > 0
