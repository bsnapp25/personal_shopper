##Third agent: the Item Analyst

"""Agent 0: the Item Analyst (runs first, before any search).

Reads the Amazon item and splits it into four fields:
    brand     "Duracell"
    item      "batteries"
    type      "AA"
    quantity  24
Code (not the model) turns the fields into two searches, ProductSpec.queries():
    exact  "Duracell AA batteries 24 count"
    broad  "AA batteries 24 count"        (no brand: finds other brands too)

    Item Analyst --ProductSpec (B2a)--> Deal Finder --VerificationRequest--> Verifier

Grounding guard: every field must come from the product's own text (title, brand,
features). A brand, word or number the Analyst cannot point to is removed and the
spec is marked LOW, so an invented detail cannot send the search the wrong way.
If the Analyst fails, simple title rules fill the fields and the spec is LOW.
"""

from __future__ import annotations
import re
from typing import Optional

from . import config, prompts
from .agent import ActionParseError, extract_json
from .contracts import ContractError, ProductInfo, ProductSpec
from .llm import LLMError, LLMTimeout, call_with_timeout
from .parsing import parse_price
from .retrieval import tokens

##Common product words, used only by the rule fallback (and the mock) to find the "item"
ITEM_WORDS = ["air fryer", "tumbler", "water bottle", "batteries", "battery", "brick box", "art case",
              "sheet set", "headphones", "earbuds", "coffee maker", "blender", "vacuum", "backpack",
              "charger", "cable", "mug", "pan", "knife set", "toothbrush", "shampoo", "diapers", "wipes"]
COUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(?:count|ct|pack|pk|pcs)\b", re.I)
PACK_OF_RE = re.compile(r"pack of\s*(\d+)", re.I)
TYPE_RE = re.compile(r"\b(AAA|AA|C|D|9V)\b|\b([A-Z]{1,4}\d{2,}[A-Z0-9]*)\b|\b(\d{4,6})\b")
SIZE_TYPE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(oz|ounce|qt|quart|gb|tb|inch|in)\b", re.I)


##Grounding: is a value actually in the product's text?
def _source_text(product: ProductInfo) -> str:
    return " ".join([product.title or "", product.brand or ""] + list(product.features or []))


def _num(t: str) -> Optional[float]:
    try:
        return float(t)
    except ValueError:
        return None


def _token_in(tok: str, source: list, nums: set) -> bool:
    n = _num(tok)
    if n is not None:
        return n in nums
    return any(tok == s or (len(tok) >= 4 and len(s) >= 4 and (s.startswith(tok[:4]) or tok.startswith(s[:4])))
               for s in source)


def grounding_problems(spec: ProductSpec, product: ProductInfo) -> list[str]:
    src = tokens(_source_text(product))
    nums = {n for n in (_num(t) for t in src) if n is not None}
    problems = []
    for name in ("brand", "type"):
        v = getattr(spec, name)
        if v and not all(_token_in(t, src, nums) for t in tokens(v)):
            problems.append(f"{name} {v!r} is not in the product text")
    if spec.item and not any(_token_in(t, src, nums) for t in tokens(spec.item)):
        problems.append(f"item {spec.item!r} is not in the product text")
    if spec.quantity and spec.quantity != 1 and float(spec.quantity) not in nums:
        problems.append(f"quantity {spec.quantity:g} is not in the product text")
    return problems


def ground(spec: ProductSpec, product: ProductInfo) -> ProductSpec:
    """Remove invented fields (the brand falls back to the page's brand). Any removal -> LOW."""
    problems = grounding_problems(spec, product)
    if not problems:
        return spec
    fixed = {"brand": spec.brand, "item": spec.item, "type": spec.type, "quantity": spec.quantity}
    for p in problems:
        name = p.split(" ", 1)[0]
        fixed[name] = product.brand if name == "brand" else None
    return ProductSpec(**fixed, confidence="LOW", source=spec.source,
                       notes=list(spec.notes) + [f"analyst field removed: {p}" for p in problems])


##Rule fallback (also what the mock backend answers with)
def rule_fields(title: str, brand: Optional[str]) -> dict:
    low = (title or "").lower()
    item = next((w for w in ITEM_WORDS if w in low), None)
    m = COUNT_RE.search(title or "") or PACK_OF_RE.search(title or "")
    quantity = float(m.group(1)) if m else 1.0
    kinds = []
    for t in TYPE_RE.finditer(title or ""):
        word = next(g for g in t.groups() if g)
        if word not in kinds:
            kinds.append(word)
    size = SIZE_TYPE_RE.search(title or "")
    if size:
        kinds.append(f"{size.group(1)} {size.group(2)}")
    return {"brand": brand or (title.split()[0] if title else None), "item": item,
            "type": " ".join(kinds[:2]) or None, "quantity": quantity}


def rule_spec(product: ProductInfo, why: str) -> ProductSpec:
    f = rule_fields(product.title, product.brand)
    return ProductSpec(**f, confidence="LOW", source="rules", notes=[f"analyst unavailable ({why}); title rules used"])


##Reading the Analyst's reply
def parse_spec(obj: dict) -> ProductSpec:
    def text(key):
        v = obj.get(key)
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a")):
            return None
        if not isinstance(v, (str, int, float)):
            raise ActionParseError(f'"{key}" must be text or null')
        return str(v).strip()[:60]

    q = obj.get("quantity")
    if isinstance(q, bool):
        raise ActionParseError('"quantity" must be a number')
    quantity = float(q) if isinstance(q, (int, float)) else parse_price(q) if isinstance(q, str) else None
    if not any(k in obj for k in ("brand", "item", "type", "quantity")):
        raise ActionParseError("reply has none of brand, item, type, quantity")
    return ProductSpec(brand=text("brand"), item=text("item"), type=text("type"),
                       quantity=quantity if quantity and quantity > 0 else None)


##The agent
class ItemAnalyst:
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

    def run(self, product: ProductInfo, guards: bool = True) -> ProductSpec:
        payload = {"title": product.title, "brand": product.brand, "features": list(product.features[:5])}
        messages = [{"role": "system", "content": prompts.ANALYST_SYSTEM},
                    {"role": "user", "content": prompts.analyst_message(payload)}]
        for attempt in range(1, config.AGENT_MAX_PARSE_RETRIES + 2):
            try:
                resp = call_with_timeout(lambda: self.backend.generate(messages), self.timeout_s)
            except LLMTimeout as e:
                return rule_spec(product, f"timeout: {e}")
            except LLMError as e:
                return rule_spec(product, f"model error: {e}")
            self.model_calls.append({"attempt": attempt, "latency_ms": resp.latency_ms,
                                     "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens})
            messages.append({"role": "assistant", "content": resp.text})
            try:
                spec = parse_spec(extract_json(resp.text))
                if guards:
                    spec.check()
            except (ActionParseError, ContractError) as e:
                self.parse_errors += 1
                text = resp.text or ""
                self.bad_replies.append(text[:300] + (f" ...[{len(text)} chars]" if len(text) > 300 else ""))
                messages.append({"role": "user", "content": prompts.analyst_format_error(str(e))})
                continue
            spec = ground(spec, product) if guards else spec
            if guards and not spec.item:
                spec.confidence = "LOW"
                spec.notes.append("analyst could not name the item")
            return spec
        return rule_spec(product, f"reply was not valid JSON {self.parse_errors} times in a row")
