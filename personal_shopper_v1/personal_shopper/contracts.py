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

    def check(self, approved_sites: list[str]) -> "DealReport":
        p = []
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
