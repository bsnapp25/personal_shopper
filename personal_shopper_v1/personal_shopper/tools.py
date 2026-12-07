##tools that bridge the final product and the system

"""Tools: the only way the system (and the model) touches product data.

* fetch_amazon_product  - code calls this before the model runs (Fetch stage).
* ToolBox               - the tools the *model* may call in the agent loop:
                          search_retailer, get_listing, ask_user.
                          Every call is checked against the approved-site list
                          here, in code, so the policy does not depend on the
                          model obeying its prompt.

Data source: option (a) from the design discussion. Saved product pages under
fixtures/ stand in for the live web. `SerpApiRetailerSource` marks where
option (b), a live shopping-search API, plugs in later behind the same methods.
"""

from __future__ import annotations
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse
from . import config
from .contracts import Listing, ProductInfo
from .parsing import extract_product
from .retrieval import rank
from .validation import ValidationError, host_matches, normalize_domain

##Not enough data for Tool to run
class ToolError(RuntimeError):
    """A tool could not produce data (missing page, unparseable page...)."""

##Tried to break the policy
class PolicyError(RuntimeError):
    """A tool call tried to leave the approved-site list."""

##Data sources
class FixtureRetailerSource:
    """Reads saved HTML pages from fixtures/ (offline, repeatable)."""

    name = "fixtures"

    def __init__(self, root: Path = config.FIXTURES_DIR, fault: Optional[str] = None):
        self.root = Path(root)
        self.fault = fault
        self._catalogs: dict[str, list[Listing]] = {}

    def amazon_page(self, asin: str) -> str:
        path = self.root / "amazon" / f"{asin}.html"
        if not path.exists():
            raise ToolError(
                f"no saved Amazon page for ASIN {asin} (offline fixture mode: add "
                f"fixtures/amazon/{asin}.html)")
        return path.read_text(encoding="utf-8")

    def _catalog(self, domain: str) -> list[Listing]:
        if domain not in self._catalogs:
            listings = []
            folder = self.root / "retailers" / domain
            for path in sorted(folder.glob("*.html")) if folder.is_dir() else []:
                raw = extract_product(path.read_text(encoding="utf-8"))
                if not raw["title"] or not raw["url"]:
                    continue  # unparseable page: skip, never guess
                listings.append(Listing(domain=domain, title=raw["title"], url=raw["url"],
                                        price=raw["price"], rating=raw["rating"],
                                        brand=raw["brand"], description=raw["description"]))
            self._catalogs[domain] = listings
        return self._catalogs[domain]

    def search(self, domain: str, query: str, k: int = config.SEARCH_TOP_K) -> list[Listing]:
        if self.fault == "empty_search":
            return []
        docs = self._catalog(domain)
        scores = rank(query, [f"{l.title} {l.brand or ''} {l.description}" for l in docs])
        hits = sorted(zip(scores, docs), key=lambda x: -x[0])
        out = []
        for s, l in hits[:k]:
            if s >= config.SEARCH_MIN_SCORE:
                out.append(Listing(**{**l.__dict__, "score": round(s, 4)}).check())
        return out

    def get_listing(self, url: str) -> Optional[Listing]:
        host = urlparse(url).hostname or ""
        domain = host[4:] if host.startswith("www.") else host
        for l in self._catalog(domain):
            if l.url == url:
                return l
        return None

##Placeholder for Live Search
class SerpApiRetailerSource:
    """Placeholder for a live shopping-search API (e.g. SerpAPI Google Shopping).
    Implement `amazon_page`, `search` and `get_listing` with the same return
    types and the rest of the pipeline does not change.
    """

    name = "serpapi"

    def __init__(self, api_key: str):
        raise NotImplementedError("Live search is planned (option b). Use the fixture source for now.")

##Fetch stage (code-called tool)
def fetch_amazon_product(source, asin: str, url: str, guards: bool = True,
                         fault: Optional[str] = None) -> ProductInfo:
    raw = extract_product(source.amazon_page(asin))
    if not raw["title"]:
        raise ToolError(f"could not find a product title on the Amazon page for {asin}")
    price = raw["price"]
    if fault == "wrong_type":
        price = raw["price_raw"]          # simulate a parser that forgot to convert "$45.00"
    product = ProductInfo(asin=asin, title=raw["title"], price=price, url=url,
                          currency=raw["currency"], brand=raw["brand"], rating=raw["rating"],
                          features=[f[:160] for f in raw["features"][:config.MAX_FEATURES]])
    return product.check() if guards else product

##Model-callable tools
TOOL_SPECS = {
    "search_retailer": {
        "args": {"domain": "one approved domain, e.g. target.com", "query": "short search text"},
        "returns": "up to 4 listings: url, title, price, rating, similarity (0-1)",
    },
    "get_listing": {
        "args": {"url": "a url returned by search_retailer"},
        "returns": "the listing with brand and description",
    },
    "ask_user": {
        "args": {"question": "one short question", "options": "list of 2-4 short answers"},
        "returns": "the user's answer",
    },
}

##Menu shown to the model
class ToolBox:
    def __init__(self, source, approved_domains: list[str],
                 ask_fn: Optional[Callable[[str, list], Optional[str]]] = None,
                 allow_ask: bool = False):
        self.source = source
        self.approved = list(approved_domains)
        self.ask_fn = ask_fn
        self.allow_ask = allow_ask
        self.seen: dict[str, Listing] = {}      # every listing a tool actually returned
        self.calls: list[dict] = []             # for the run log
        self.clarification: Optional[str] = None

    def available(self) -> list[str]:
        names = ["search_retailer", "get_listing"]
        return names + (["ask_user"] if self.allow_ask else [])

    def run(self, action: str, args: dict) -> dict:
        t0 = time.perf_counter()
        entry = {"tool": action, "args": args}
        try:
            if action not in self.available():
                raise PolicyError(f"unknown or unavailable tool {action!r}; available: {self.available()}")
            if not isinstance(args, dict):
                raise TypeError("args must be an object")
            result = getattr(self, f"_tool_{action}")(**args)
            entry["ok"] = True
            entry["n_results"] = len(result.get("results", [])) if "results" in result else None
        except (PolicyError, ValidationError, ToolError) as e:
            result = {"error": str(e)}
            entry["ok"] = False
            entry["error"] = str(e)
        except TypeError as e:
            result = {"error": f"bad arguments for {action}: {e}"}
            entry["ok"] = False
            entry["error"] = result["error"]
        entry["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        self.calls.append(entry)
        return result

    def _check_domain(self, domain: str) -> str:
        d = normalize_domain(domain)
        if d not in self.approved:
            raise PolicyError(f"{d} is not an approved site. Approved: {', '.join(self.approved) or 'none'}")
        return d

    def _tool_search_retailer(self, domain, query):
        d = self._check_domain(domain)
        if not isinstance(query, str) or not query.strip() or len(query) > 200:
            raise ToolError("query must be 1-200 characters of text")
        hits = self.source.search(d, query.strip())
        for h in hits:
            self.seen[h.url] = h
        return {"domain": d, "query": query.strip(), "results": [h.to_model_view() for h in hits]}

    def _tool_get_listing(self, url):
        host = urlparse(str(url)).hostname or ""
        if not any(host_matches(host, d) for d in self.approved):
            raise PolicyError(f"{host or url!r} is not on an approved site")
        listing = self.seen.get(url) or self.source.get_listing(url)
        if listing is None:
            raise ToolError(f"no listing found at {url}")
        self.seen[url] = listing
        return listing.to_model_view(detail=True)

    def _tool_ask_user(self, question, options=None):
        opts = [str(o) for o in options][:4] if isinstance(options, list) else []
        answer = self.ask_fn(str(question), opts) if self.ask_fn else None
        if not answer:
            answer = opts[0] if opts else "cheaper"
            note = "user not available; defaulted to first option"
        else:
            note = None
        self.clarification = answer
        out = {"answer": answer}
        if note:
            out["note"] = note
        return out
