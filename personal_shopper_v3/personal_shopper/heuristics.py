##Checks to see if they're the same product
##Even if some data is off, only used if model doesn't work
"""Deterministic product-matching rules.

Used in two places:
  * the MockBackend (a stand-in for the LLM so the pipeline can be tested
    without loading Qwen), and
  * the retrieval-only fallback that runs if the real model fails, so the
    system degrades to "less smart" instead of "no answer".
"""
from __future__ import annotations
import re
from typing import Optional
from . import config
from .retrieval import tokens

SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(oz|ounce|qt|quart|ct|count|pc|pieces?)\b", re.I)
UNIT_NORMAL = {"ounce": "oz", "quart": "qt", "count": "ct", "pc": "ct", "piece": "ct", "pieces": "ct"}
COLOR_WORDS = {"black", "white", "grey", "gray", "charcoal", "blue", "red", "green", "pink", "silver"}

##builds search from long title
def short_query(title: str, max_words: int = 7) -> str:
    """Search query from a long Amazon title: first words + any size like '40 oz'."""
    words = re.split(r"\s+", re.sub(r"[,()|]", " ", title or "").strip())
    head = " ".join(words[:max_words])
    sizes = [f"{m.group(1)} {m.group(2)}" for m in SIZE_RE.finditer(title or "")]
    extra = " ".join(s for s in sizes if s.lower() not in head.lower())
    return (head + (" " + extra if extra else "")).strip()

##searches for alternatives
def category_query(title: str, brand: Optional[str] = None) -> str:
    """Query for *alternatives*: drop the brand, model numbers and colours."""
    brand_toks = set(tokens(brand or "")) | ({tokens(title)[0]} if tokens(title) else set())
    keep = [t for t in tokens(title)
            if t not in brand_toks and not re.fullmatch(r"\d+(\.\d+)?", t)
            and t not in COLOR_WORDS and len(t) > 1]
    return " ".join(keep[:8])

##returns size of object
def size_of(title: str) -> Optional[tuple[float, str]]:
    m = SIZE_RE.search(title or "")
    if not m:
        return None
    unit = m.group(2).lower()
    return float(m.group(1)), UNIT_NORMAL.get(unit, unit)

##makes sure only numbers are returned
def _numbers(toks: set) -> set:
    return {t for t in toks if re.fullmatch(r"\d+(\.\d+)?", t)}

##exact, similar, none
def classify(product_title: str, listing_title: str, score: float) -> Optional[str]:
    """'exact' | 'similar' | None."""
    a, b = set(tokens(product_title)), set(tokens(listing_title))
    if not a or not b:
        return None
    overlap = len(a & b) / min(len(a), len(b))
    brand = tokens(product_title)[0]
    na, nb = _numbers(a), _numbers(b)
    numbers_agree = not (na and nb) or na <= nb or nb <= na
    if overlap >= config.EXACT_MIN_OVERLAP and brand in b and numbers_agree:
        return "exact"
    if score >= config.NEAR_PEER_MIN_SCORE:
        return "similar"
    return None

##clarifies what better means
def normalize_criterion(text: Optional[str]) -> str:
    t = (text or "").lower()
    if any(k in t for k in ("rat", "review", "star", "quality")):
        return "higher rated"
    if any(k in t for k in ("size", "big", "larg", "capac", "more")):
        return "larger size"
    return "cheaper"

##choose better alternatives
def choose_better(criterion: str, product: dict, listings: list[dict], limit: int = 3) -> list[dict]:
    """Pick alternatives (never the same product) that beat `product` on the criterion.

    `product` and `listings` are the model-view dicts the agent sees.
    Returns [{url, reason}].
    """
    crit = normalize_criterion(criterion)
    alts = [l for l in listings
            if classify(product["title"], l["title"], l.get("similarity", 0)) == "similar"]
    picked = []
    if crit == "cheaper":
        alts = [l for l in alts if l.get("price") is not None and l["price"] < product["price"]]
        alts.sort(key=lambda l: l["price"])
        for l in alts[:limit]:
            picked.append({"id": l.get("id"), "url": l.get("url"), "reason": f"${l['price']:.2f} vs ${product['price']:.2f} on Amazon"})
    elif crit == "higher rated":
        base = product.get("rating") or 0
        alts = [l for l in alts if (l.get("rating") or 0) > base]
        alts.sort(key=lambda l: -(l.get("rating") or 0))
        for l in alts[:limit]:
            picked.append({"id": l.get("id"), "url": l.get("url"), "reason": f"rated {l['rating']} vs {base or 'unrated'}"})
    else:
        base = size_of(product["title"])
        scored = []
        for l in alts:
            s = size_of(l["title"])
            if s and base and s[1] == base[1] and s[0] > base[0]:
                scored.append((s[0], l))
        scored.sort(key=lambda x: -x[0])
        for size, l in scored[:limit]:
            picked.append({"id": l.get("id"), "url": l.get("url"), "reason": f"{size:g} {base[1]} vs {base[0]:g} {base[1]}"})
    return picked


##Guard for "exact" claims: is there evidence on the listing itself that it is the same product?
def _num_values(toks: set) -> set:
    return {float(t) for t in _numbers(toks)}


def exact_problem(product_title: str, product_brand: Optional[str], listing_title: str,
                  listing_brand: Optional[str] = None) -> Optional[str]:
    """None if an 'exact' label is believable, else the reason it is not.

    Checks two things the listing must show for itself (not what its description claims):
    the product's brand appears in the listing, and the model/size numbers do not conflict.
    """
    brand_toks = tokens(product_brand or "") or tokens(product_title)[:1]
    listing_toks = set(tokens(listing_title)) | set(tokens(listing_brand or ""))
    if brand_toks and brand_toks[0] not in listing_toks:
        return f"listing does not show the brand {brand_toks[0]!r}"
    na, nb = _num_values(set(tokens(product_title))), _num_values(listing_toks)
    if na and nb and not (na <= nb or nb <= na):
        return "model or size numbers differ from the Amazon item"
    return None
