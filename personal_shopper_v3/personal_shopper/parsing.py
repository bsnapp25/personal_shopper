##Gets the HTML data from the website and organizes the data

"""HTML -> product fields, using only the standard library.

Two strategies, tried in order:
  1. schema.org JSON-LD <script type="application/ld+json"> Product blocks
     (most big-box retailers, including Target and Walmart, publish these).
  2. Amazon's page layout: #productTitle, .a-price .a-offscreen, #feature-bullets.

The parser returns raw values; turning them into a validated ProductInfo /
Listing is the tool's job (tools.py), so a parsing bug shows up as a contract
error at the boundary rather than as a wrong price downstream.
"""
from __future__ import annotations
import json
import re
from html.parser import HTMLParser
from typing import Optional

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
        "param", "source", "track", "wbr"}

##Page Reader, gets the data from website
class _PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, Optional[str]]] = []
        self.jsonld_raw: list[str] = []
        self._jsonld_buf: list[str] = []
        self.title: list[str] = []
        self.prices: list[str] = []
        self.features: list[str] = []
        self.rating: Optional[str] = None
        self.brand: Optional[str] = None
        self.canonical: Optional[str] = None

    def _roles(self) -> set:
        return {r for _, r in self.stack if r}

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        classes = a.get("class", "").split()
        roles = self._roles()
        role = None
        if tag == "script" and a.get("type", "").lower() == "application/ld+json":
            role = "jsonld"
            self._jsonld_buf = []
        elif a.get("id") == "productTitle":
            role = "title"
        elif a.get("id") == "feature-bullets":
            role = "bullets"
        elif tag == "li" and "bullets" in roles:
            role = "li"
            self.features.append("")
        elif "a-offscreen" in classes and "price" in roles:
            role = "offscreen"
            self.prices.append("")
        elif "a-price" in classes or a.get("id") in ("corePrice_feature_div", "priceblock_ourprice"):
            role = "price"
        elif a.get("id") == "bylineInfo":
            role = "brand"
        if a.get("id") == "acrPopover" and a.get("title"):
            self.rating = a["title"]
        if tag == "link" and a.get("rel") == "canonical":
            self.canonical = a.get("href")
        if tag not in VOID:
            self.stack.append((tag, role))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                if any(r == "jsonld" for _, r in self.stack[i:]):
                    self.jsonld_raw.append("".join(self._jsonld_buf))
                del self.stack[i:]
                return

    def handle_data(self, data):
        roles = self._roles()
        if "jsonld" in roles:
            self._jsonld_buf.append(data)
        if "title" in roles:
            self.title.append(data)
        if "offscreen" in roles and self.prices:
            self.prices[-1] += data
        if "li" in roles and self.features:
            self.features[-1] += data
        if "brand" in roles:
            self.brand = (self.brand or "") + data

##text to number
def parse_price(value) -> Optional[float]:
    """'$1,299.99' -> 1299.99 ; 35 -> 35.0 ; garbage -> None."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str):
        return None
    m = re.search(r"\d[\d,]*(?:\.\d+)?", value)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None

##item rating into a number
def parse_rating(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    m = re.search(r"\d+(?:\.\d+)?", str(value))
    return float(m.group(0)) if m else None

##text cleaning
def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


##"Visit the Stanley Store" / "Brand: Stanley" -> "Stanley" (used by the saved and live sources)
def clean_brand(text) -> Optional[str]:
    if not isinstance(text, str):
        return None
    b = _clean(text)
    b = re.sub(r"^(Visit the|Brand:)\s*", "", b)
    b = re.sub(r"\s*Store$", "", b)
    return b or None

##find the correct info in website json
def _find_product_jsonld(raw_blocks: list[str]) -> Optional[dict]:
    for raw in raw_blocks:
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        candidates = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for c in candidates:
            if isinstance(c, dict) and str(c.get("@type", "")).lower() == "product":
                return c
    return None

##takes html and returns the needed dictionary
def extract_product(html: str) -> dict:
    """Return raw fields: title, price_raw, price, currency, url, brand, rating, features, description."""
    p = _PageParser()
    p.feed(html)
    p.close()
    out = {"title": None, "price_raw": None, "price": None, "currency": "USD", "url": p.canonical,
           "brand": None, "rating": None, "features": [], "description": ""}

    ld = _find_product_jsonld(p.jsonld_raw)
    if ld:
        offers = ld.get("offers") or {}
        if isinstance(offers, list):
            offers = offers[0] if offers else {}
        brand = ld.get("brand")
        if isinstance(brand, dict):
            brand = brand.get("name")
        rating = (ld.get("aggregateRating") or {}).get("ratingValue")
        out.update(
            title=_clean(ld.get("name", "")) or None,
            price_raw=offers.get("price"),
            price=parse_price(offers.get("price")),
            currency=offers.get("priceCurrency", "USD") or "USD",
            url=offers.get("url") or ld.get("url") or p.canonical,
            brand=_clean(brand) if brand else None,
            rating=parse_rating(rating),
            description=_clean(ld.get("description", "")),
        )

    ##Amazon layout (fills anything JSON-LD did not provide)
    if not out["title"] and p.title:
        out["title"] = _clean("".join(p.title)) or None
    if out["price"] is None and p.prices:
        raw = _clean(p.prices[0])
        out["price_raw"] = raw
        out["price"] = parse_price(raw)
    if out["rating"] is None and p.rating:
        out["rating"] = parse_rating(p.rating)
    if not out["brand"] and p.brand:
        out["brand"] = clean_brand(p.brand)
    feats = [_clean(f) for f in p.features if _clean(f)]
    if feats:
        out["features"] = feats
    return out
