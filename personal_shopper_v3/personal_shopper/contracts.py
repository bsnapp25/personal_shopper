##What is allowed to cross each stage boundary

"""Early data contracts: what is allowed to cross each stage boundary.

Each dataclass is the *only* thing that passes between two stages, and each has
a `check()` method that raises ContractError if the data is missing or invalid.
Calling check() at the boundary is what stops a bad value in one stage from
silently becoming a wrong answer in the next.

Boundary 1  Validation  -> Fetch tool      AddRequest
Boundary 2  Fetch tool  -> Model/agent     ProductInfo
Boundary 3  Retailer tool -> Model/agent   Listing (one per search result)
Boundary 4  Model/agent -> Postprocess     AgentResult
Boundary 5  Postprocess -> Storage         DealReport
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Optional
from . import config

MATCH_TYPES_DEAL = ("exact", "similar")
MATCH_TYPES_BETTER = ("better",)
LINK_TYPES = ("exact", "similar", "better", "not_found")

##Custom error for testing, records which boundary failed
class ContractError(ValueError):
    """Raised when data crossing a stage boundary breaks its contract."""
    def __init__(self, boundary: str, problems: list[str]):
        self.boundary = boundary
        self.problems = problems
        super().__init__(f"[{boundary}] " + "; ".join(problems))

##Helps ContractError with typing
def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)

##Boundary 1: Validation -> Fetch tool
@dataclass
class AddRequest:
    url: str            #Valid link
    category: str       #A Valid Category
    asin: str           #Valid ASIN
    original_url: str = "" #Starts w nothing
    ##Rechecks
    def check(self) -> "AddRequest":
        p = []
        if not (isinstance(self.asin, str) and len(self.asin) == 10 and self.asin.isalnum()
                and self.asin == self.asin.upper()):
            p.append(f"asin must be 10 uppercase alphanumerics, got {self.asin!r}")
        if self.category not in config.ALLOWED_CATEGORIES:
            p.append(f"category must be one of {config.ALLOWED_CATEGORIES}, got {self.category!r}")
        if not (isinstance(self.url, str) and self.url.startswith("https://www.amazon.com/dp/")):
            p.append("url must be a canonical amazon.com/dp/ link")
        if p:
            raise ContractError("Validation->FetchTool", p)
        return self

##Boundary 2: Fetch tool -> Model
@dataclass
class ProductInfo:
    asin: str       #Data to be pulled
    title: str      #Data to be pulled
    price: float    #USD, > 0. Comes from the page, NEVER from the model.
    url: str
    currency: str = "USD"
    brand: Optional[str] = None
    rating: Optional[float] = None   #0-5 stars, optional
    features: list = field(default_factory=list)   #<= MAX_FEATURES short strings

    def check(self) -> "ProductInfo":
        p = []
        if not isinstance(self.title, str) or not self.title.strip():
            p.append("title is missing")
        elif len(self.title) > config.MAX_TITLE_LEN:
            p.append(f"title longer than {config.MAX_TITLE_LEN} chars")
        if not _is_num(self.price):
            p.append(f"price must be a number, got {type(self.price).__name__} {self.price!r}")
        elif not (0 < self.price < config.MAX_PRICE):
            p.append(f"price {self.price} outside (0, {config.MAX_PRICE})")
        if self.currency != "USD":
            p.append(f"currency must be USD, got {self.currency!r}")
        if self.rating is not None and (not _is_num(self.rating) or not 0 <= self.rating <= 5):
            p.append(f"rating must be 0-5 or null, got {self.rating!r}")
        if not isinstance(self.features, list) or not all(isinstance(f, str) for f in self.features):
            p.append("features must be a list of strings")
        elif len(self.features) > config.MAX_FEATURES:
            p.append(f"more than {config.MAX_FEATURES} features")
        if p:
            raise ContractError("FetchTool->Model", p)
        return self

    def to_model_view(self) -> dict:
        """The compact form placed in the prompt (keeps the context small on 16 GB)."""
        return {
            "title": self.title, "brand": self.brand, "price": self.price,
            "rating": self.rating, "features": self.features,
        }

##Boundary 2a: Item Analyst -> Deal Finder (and Verifier)
@dataclass
class ProductSpec:
    brand: Optional[str]        # the maker, e.g. "Duracell"
    item: Optional[str]         # what it is, 1-3 words, e.g. "batteries"
    type: Optional[str]         # the variant that matters, e.g. "AA", "40 oz", "AF101 4 Qt"
    quantity: Optional[float]   # units in the pack, e.g. 24 (1 for a single item)
    confidence: str = "HIGH"    # LOW when a field was missing, invented, or the rule fallback ran
    source: str = "analyst"     # "analyst" (the model) or "rules" (fallback)
    notes: list = field(default_factory=list)

    def check(self) -> "ProductSpec":
        p = []
        for name in ("brand", "item", "type"):
            v = getattr(self, name)
            if v is not None and (not isinstance(v, str) or not v.strip() or len(v) > 60):
                p.append(f"{name} must be 1-60 characters of text or null, got {v!r}")
        if self.quantity is not None and (not _is_num(self.quantity) or not 0 < self.quantity <= 10_000):
            p.append(f"quantity must be a number from 1 to 10000 or null, got {self.quantity!r}")
        if self.confidence not in ("HIGH", "LOW"):
            p.append(f"confidence must be HIGH or LOW, got {self.confidence!r}")
        if p:
            raise ContractError("ItemAnalyst->DealFinder", p)
        return self

    def fields(self) -> dict:
        q = self.quantity
        return {"brand": self.brand, "item": self.item, "type": self.type,
                "quantity": int(q) if isinstance(q, float) and q.is_integer() else q}

    def queries(self) -> list:
        """Search texts built in code from the fields: exact first, then broad (no brand)."""
        count = f"{self.fields()['quantity']} count" if self.quantity and self.quantity > 1 else None
        exact = " ".join(x for x in (self.brand, self.type, self.item, count) if x)
        broad = " ".join(x for x in (self.type, self.item, count) if x) if self.item else ""
        out = []
        for q in (exact, broad):
            if q and q.lower() not in [o.lower() for o in out] and len(q.split()) >= 2:
                out.append(q[:200])
        return out


##Boundary 3: Retailer tool -> Model (one Listing per search hit)
@dataclass
class Listing:
    domain: str
    title: str
    url: str
    price: Optional[float]
    score: float = 0.0               #retrieval similarity to the query, 0-1
    rating: Optional[float] = None
    brand: Optional[str] = None
    description: str = ""

    def check(self) -> "Listing":
        p = []
        if not self.title:
            p.append("title missing")
        if not (isinstance(self.url, str) and self.url.startswith("https://")):
            p.append(f"url must be https, got {self.url!r}")
        if self.price is not None and (not _is_num(self.price) or self.price <= 0):
            p.append(f"price must be positive number or null, got {self.price!r}")
        if not (_is_num(self.score) and 0.0 <= self.score <= 1.0 + 1e-9):
            p.append(f"score must be in [0,1], got {self.score!r}")
        if p:
            raise ContractError("RetailerTool->Model", p)
        return self

    def to_model_view(self, detail: bool = False) -> dict:
        view = {"url": self.url, "title": self.title[:120], "price": self.price,
                "rating": self.rating, "similarity": round(self.score, 3)}
        if detail:
            view["brand"] = self.brand
            view["description"] = self.description[:400]
        return view

##Boundary 4: Model/agent -> Postprocess
@dataclass
class MatchClaim:
    url: str
    match_type: str
    reason: str = ""
    claimed_price: Optional[float] = None   #what the model *said*; ignored when guards are on

@dataclass
class AgentResult:
    status: str                          #"finished" | "failed"
    claims: list                         #list[MatchClaim]
    seen: dict                           #url -> Listing actually returned by a tool this run
    steps: int = 0
    error: Optional[str] = None
    clarification: Optional[str] = None  #what the user said "better" means (better task)
    notes: list = field(default_factory=list)

    def check(self, allowed_types=MATCH_TYPES_DEAL) -> "AgentResult":
        p = []
        if self.status not in ("finished", "failed"):
            p.append(f"status must be finished|failed, got {self.status!r}")
        if self.status == "failed" and not self.error:
            p.append("failed result must carry an error message")
        for c in self.claims:
            if not isinstance(c, MatchClaim):
                p.append(f"claim has wrong type {type(c).__name__}")
            elif c.match_type not in allowed_types:
                p.append(f"match_type {c.match_type!r} not in {allowed_types}")
        if p:
            raise ContractError("Model->Postprocess", p)
        return self

##Boundary 4a / 4b: the handoff between the two agents
VERDICTS = ("exact", "similar", "unrelated")
CONFIDENCE = ("HIGH", "LOW")


@dataclass
class Candidate:
    id: str                     # C1, C2... (the Verifier's own ids)
    store: str                  # approved domain
    title: str                  # <= 120 chars
    price: Optional[float]
    proposed: str               # the Deal Finder's label: exact | similar
    finder_reason: str = ""     # <= 120 chars
    snippet: str = ""           # store text, cleaned of instructions, <= 160 chars

    def to_model_view(self) -> dict:
        return {"id": self.id, "store": self.store, "title": self.title, "price": self.price,
                "snippet": self.snippet, "finder_label": self.proposed, "finder_reason": self.finder_reason}


@dataclass
class VerificationRequest:
    product: dict               # title, brand, price, up to 3 features
    candidates: list            # list[Candidate], 1..VERIFIER_MAX_CANDIDATES

    def check(self) -> "VerificationRequest":
        p = []
        if not isinstance(self.product, dict) or not self.product.get("title"):
            p.append("product title missing")
        if not self.candidates:
            p.append("no candidates to verify")
        elif len(self.candidates) > config.VERIFIER_MAX_CANDIDATES:
            p.append(f"more than {config.VERIFIER_MAX_CANDIDATES} candidates")
        ids = [c.id for c in self.candidates if isinstance(c, Candidate)]
        if len(ids) != len(self.candidates):
            p.append("every candidate must be a Candidate")
        if len(set(ids)) != len(ids):
            p.append(f"candidate ids must be unique, got {ids}")
        for c in self.candidates:
            if isinstance(c, Candidate):
                if c.proposed not in MATCH_TYPES_DEAL:
                    p.append(f"{c.id}: proposed label {c.proposed!r} not in {MATCH_TYPES_DEAL}")
                if not c.title:
                    p.append(f"{c.id}: title missing")
                if c.price is not None and (not _is_num(c.price) or c.price <= 0):
                    p.append(f"{c.id}: price must be positive or null")
        if p:
            raise ContractError("DealFinder->Verifier", p)
        return self


@dataclass
class Verdict:
    id: str
    verdict: str                # exact | similar | unrelated
    confidence: str             # HIGH | LOW
    reason: str = ""


@dataclass
class VerificationResult:
    status: str                 # finished | failed
    verdicts: dict = field(default_factory=dict)   # candidate id -> Verdict
    error: Optional[str] = None
    notes: list = field(default_factory=list)

    def check(self, request: "VerificationRequest") -> "VerificationResult":
        p = []
        if self.status not in ("finished", "failed"):
            p.append(f"status must be finished|failed, got {self.status!r}")
        if self.status == "failed" and not self.error:
            p.append("failed result must carry an error message")
        known = {c.id for c in request.candidates}
        for cid, v in self.verdicts.items():
            if cid not in known:
                p.append(f"verdict for unknown candidate {cid!r}")
            elif not isinstance(v, Verdict) or v.verdict not in VERDICTS or v.confidence not in CONFIDENCE:
                p.append(f"{cid}: malformed verdict")
        if p:
            raise ContractError("Verifier->Postprocess", p)
        return self


##Boundary 5: Postprocess -> Storage
@dataclass
class SiteLink:
    site: str
    url: str
    match_type: str                  #exact | similar | better | not_found
    title: Optional[str] = None
    price: Optional[float] = None
    reason: str = ""

@dataclass
class DealReport:
    asin: str
    item_name: str
    price: float
    category: str
    amazon_url: str
    best_deal_price: float
    best_deal_site: str
    best_deal_url: str
    links: list = field(default_factory=list)     #list[SiteLink]
    degraded: bool = False                        #True if the model step failed and fallback ran
    notes: list = field(default_factory=list)
    confidence: str = "HIGH"                      #LOW when a guard, fallback or failed search was involved

    def check(self, approved_sites: list[str]) -> "DealReport":
        p = []
        if self.confidence not in ("HIGH", "LOW"):
            p.append(f"confidence must be HIGH or LOW, got {self.confidence!r}")
        if self.category not in config.ALLOWED_CATEGORIES:
            p.append(f"bad category {self.category!r}")
        if not _is_num(self.price) or self.price <= 0:
            p.append(f"bad price {self.price!r}")
        if not _is_num(self.best_deal_price) or self.best_deal_price <= 0:
            p.append(f"bad best_deal_price {self.best_deal_price!r}")
        elif _is_num(self.price) and self.best_deal_price > self.price + 1e-9:
            p.append("best deal is more expensive than the Amazon price")
        if not self.best_deal_url.startswith("https://"):
            p.append("best_deal_url must be https")
        for link in self.links:
            if link.match_type not in LINK_TYPES:
                p.append(f"link match_type {link.match_type!r} invalid")
            if not link.url.startswith("https://"):
                p.append(f"link url {link.url!r} must be https")
        covered = {l.site for l in self.links}
        missing = [s for s in approved_sites if s not in covered]
        if missing:
            p.append(f"no manual-check link for approved site(s) {missing}")
        if p:
            raise ContractError("Postprocess->Storage", p)
        return self

    def to_dict(self) -> dict:
        return asdict(self)
