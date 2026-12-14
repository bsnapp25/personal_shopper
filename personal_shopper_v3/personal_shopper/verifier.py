##Second agent: the Verifier

"""Agent 2: the Verifier.

The Deal Finder (agent.py) has tools: it searches the approved stores and PROPOSES
matches. The Verifier has no tools and no internet: it receives a compact handoff
(the Amazon item + up to VERIFIER_MAX_CANDIDATES real candidates) and returns a
verdict for each one.

    Deal Finder --VerificationRequest (B4a)--> Verifier --VerificationResult (B4b)--> Postprocess

Rules applied to the Finder's claims (apply_verdicts):
    * "exact" needs BOTH agents to agree; otherwise the match is kept as "similar"
    * a candidate the Verifier calls "unrelated" is removed
    * any disagreement, or an exact match the Verifier is unsure of, makes the item LOW confidence
    * if the Verifier fails (timeout, unreadable replies), the Finder's labels stand but the
      item is LOW confidence and marked unverified: the system degrades, it does not stop
"""

from __future__ import annotations
import json
import time
from typing import Optional

from . import config, prompts
from .agent import ActionParseError, extract_json
from .contracts import (CONFIDENCE, VERDICTS, AgentResult, Candidate, MatchClaim, ProductInfo,
                        VerificationRequest, VerificationResult, Verdict)
from .llm import LLMError, LLMTimeout, call_with_timeout
from .tools import sanitize_tool_text


##Building the handoff (context compression: only what the Verifier needs)
def build_request(product: ProductInfo, result: AgentResult, guards: bool = True, spec=None):
    """-> (VerificationRequest or None, {candidate id: url}). Only claims a tool really returned are sent."""
    real = [c for c in result.claims if c.url in result.seen and c.match_type in ("exact", "similar")]
    real.sort(key=lambda c: c.match_type != "exact")          # exact matches first: they matter most
    candidates, id_map = [], {}
    for i, c in enumerate(real[: config.VERIFIER_MAX_CANDIDATES], 1):
        listing = result.seen[c.url]
        cid = f"C{i}"
        id_map[cid] = c.url
        if guards:
            snippet, _ = sanitize_tool_text(listing.description or "")
        else:
            snippet = (listing.description or "")[: config.TOOL_TEXT_MAX_CHARS]
        candidates.append(Candidate(id=cid, store=listing.domain, title=listing.title[:120], price=listing.price,
                                    proposed=c.match_type, finder_reason=(c.reason or "")[:120], snippet=snippet))
    if not candidates:
        return None, {}
    view = {"title": product.title, "brand": product.brand, "price": product.price,
            "features": list(product.features[:3])}
    if spec is not None:
        view["attributes"] = spec.fields()      # brand / item / type / quantity from the Item Analyst
    return VerificationRequest(product=view, candidates=candidates), id_map


def request_payload(request: VerificationRequest) -> dict:
    return {"amazon_item": request.product, "candidates": [c.to_model_view() for c in request.candidates]}


##Reading the Verifier's reply
def parse_verdicts(obj: dict, known: set, notes: list) -> dict:
    raw = obj.get("verdicts")
    if not isinstance(raw, list):
        raise ActionParseError('"verdicts" must be a list')
    out = {}
    for v in raw:
        if not isinstance(v, dict):
            notes.append("verifier gave a verdict that was not an object; ignored")
            continue
        cid = str(v.get("id", "")).strip().upper()
        if cid not in known:
            notes.append(f"verifier gave a verdict for unknown candidate {cid!r}; ignored")
            continue
        verdict = str(v.get("verdict", "")).strip().lower()
        if verdict not in VERDICTS:
            notes.append(f"verifier verdict {v.get('verdict')!r} for {cid} not in {VERDICTS}; ignored")
            continue
        conf = str(v.get("confidence", "")).strip().upper()
        out[cid] = Verdict(id=cid, verdict=verdict, confidence=conf if conf in CONFIDENCE else "LOW",
                           reason=str(v.get("reason", ""))[:120])
    return out


##The agent
class Verifier:
    def __init__(self, backend, timeout_s: float = config.MODEL_TIMEOUT_S):
        self.backend = backend
        self.timeout_s = timeout_s
        self.model_calls: list[dict] = []
        self.parse_errors = 0
        self.bad_replies: list[str] = []

    def stats(self) -> dict:
        return {
            "model_calls": len(self.model_calls),
            "model_latency_ms_total": round(sum(c["latency_ms"] for c in self.model_calls), 1),
            "prompt_tokens_total": sum(c.get("prompt_tokens") or 0 for c in self.model_calls),
            "completion_tokens_total": sum(c.get("completion_tokens") or 0 for c in self.model_calls),
            "parse_errors": self.parse_errors,
            "bad_replies": self.bad_replies,
        }

    def run(self, request: VerificationRequest) -> VerificationResult:
        known = {c.id for c in request.candidates}
        messages = [{"role": "system", "content": prompts.VERIFIER_SYSTEM},
                    {"role": "user", "content": prompts.verifier_message(request_payload(request))}]
        notes: list = []
        for attempt in range(1, config.AGENT_MAX_PARSE_RETRIES + 2):
            try:
                resp = call_with_timeout(lambda: self.backend.generate(messages), self.timeout_s)
            except LLMTimeout as e:
                return VerificationResult(status="failed", error=f"timeout: {e}", notes=notes)
            except LLMError as e:
                return VerificationResult(status="failed", error=f"model error: {e}", notes=notes)
            self.model_calls.append({"attempt": attempt, "latency_ms": resp.latency_ms,
                                     "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens})
            messages.append({"role": "assistant", "content": resp.text})
            try:
                verdicts = parse_verdicts(extract_json(resp.text), known, notes)
            except ActionParseError as e:
                self.parse_errors += 1
                text = resp.text or ""
                self.bad_replies.append(text[:300] + (f" ...[{len(text)} chars]" if len(text) > 300 else ""))
                messages.append({"role": "user", "content": prompts.verifier_format_error(str(e))})
                continue
            return VerificationResult(status="finished", verdicts=verdicts, notes=notes)
        return VerificationResult(status="failed", notes=notes,
                                  error=f"verifier output was not valid JSON {self.parse_errors} times in a row")


##Combining the two agents' answers
def apply_verdicts(result: AgentResult, request: Optional[VerificationRequest], vres: Optional[VerificationResult],
                   id_map: dict):
    """-> (AgentResult with the agreed labels, notes, reasons for LOW confidence)."""
    if request is None or vres is None:
        return result, [], []
    if vres.status != "finished":
        return result, list(vres.notes) + [f"verifier failed ({vres.error}); matches are unverified"], \
            ["verifier failed; matches unverified"]
    notes, low = list(vres.notes), []
    by_url = {id_map[cid]: v for cid, v in vres.verdicts.items()}
    sent = set(id_map.values())
    titles = {id_map[c.id]: c.title for c in request.candidates}
    claims, disagreed, unsure, missing = [], 0, 0, 0
    for c in result.claims:
        if c.url not in sent:                      # invented (dropped later) or beyond the handoff limit
            claims.append(c)
            continue
        v = by_url.get(c.url)
        name = titles.get(c.url, c.url)[:60]
        if v is None:
            missing += 1
            label = "similar"
            if c.match_type == "exact":
                notes.append(f"verifier gave no verdict on {name!r}; kept as similar")
        elif v.verdict == "unrelated":
            notes.append(f"verifier removed {name!r}: {v.reason}")
            continue
        elif c.match_type == "exact" and v.verdict != "exact":
            disagreed += 1
            label = "similar"
            notes.append(f"agents disagreed on {name!r}: finder said exact, verifier said {v.verdict} ({v.reason})")
        elif c.match_type == "similar" and v.verdict == "exact":
            disagreed += 1
            label = "similar"
            notes.append(f"agents disagreed on {name!r}: verifier said exact; kept as similar (exact needs both)")
        else:
            label = c.match_type
            if label == "exact" and v.confidence == "LOW":
                unsure += 1
                notes.append(f"verifier unsure that {name!r} is the same product ({v.reason})")
        reason = c.reason if v is None else f"{c.reason} | verifier: {v.verdict}, {v.confidence}"
        claims.append(MatchClaim(url=c.url, match_type=label, reason=reason[:200], claimed_price=c.claimed_price))
    if disagreed:
        low.append(f"agents disagreed on {disagreed} match(es)")
    if unsure:
        low.append("verifier unsure about an exact match")
    if missing:
        low.append(f"verifier skipped {missing} candidate(s)")
    new = AgentResult(status=result.status, claims=claims, seen=result.seen, steps=result.steps, error=result.error,
                      clarification=result.clarification, notes=list(result.notes))
    return new, notes, low


def handoff_size(request: VerificationRequest) -> int:
    """Characters in the Verifier's task message (for the log: how small the handoff is)."""
    return len(json.dumps(request_payload(request)))
