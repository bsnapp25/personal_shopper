##Live searches through SerpApi: Google Shopping for the stores, Amazon Product API for the item

"""Live data source (a real tool call over the network).

SerpApiSource offers the same methods as the saved-page source, so the agent,
the guards and the database do not change:

    amazon_product(asin)   -> engine=amazon_product   (title, price, brand, rating, bullet points)
    search(domain, query)  -> engine=google_shopping  (results kept only for the approved store)
    get_listing(url)       -> a listing returned earlier in this run

Reliability (PA3 section 4.4):
    * timeout on every request (HTTP_TIMEOUT_S)
    * retries with exponential backoff + jitter, only for retriable errors
      (timeouts, connection errors, HTTP 429 and 5xx); a bad key or bad request is not retried
    * a circuit breaker per endpoint (google_shopping, amazon_product): after BREAKER_FAIL_THRESHOLD
      failed requests in a row it opens and requests fail fast for BREAKER_COOLDOWN_S, then one trial
      request is let through. Per endpoint, because a working Amazon lookup between failed store
      searches would otherwise reset the count and the breaker would never open.
    * identical requests in one run are answered from memory (searching Target and Walmart
      with the same query costs one API call)

"simulated" mode answers the same requests from the saved pages, so the whole live
code path can be tested and failure-injected without an API key or internet.
"""

from __future__ import annotations
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from . import config
from .contracts import Listing
from .parsing import clean_brand, extract_product, parse_price, parse_rating
from .retrieval import rank
from .tools import FixtureRetailerSource, PoisonedSource, ToolError


##Errors
class HttpError(Exception):
    def __init__(self, message: str, status: Optional[int] = None, retriable: bool = True):
        self.status = status
        self.retriable = retriable
        super().__init__(message)


class SourceUnavailable(ToolError):
    """The search service failed after retries (transient) or the circuit breaker is open."""


class CircuitOpen(SourceUnavailable):
    pass


##Circuit breaker
class CircuitBreaker:
    def __init__(self, threshold: int = config.BREAKER_FAIL_THRESHOLD,
                 cooldown_s: float = config.BREAKER_COOLDOWN_S, clock: Callable[[], float] = time.monotonic):
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.failures = 0
        self.opened_at: Optional[float] = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "open" if self.clock() - self.opened_at < self.cooldown_s else "half_open"

    def before_call(self):
        if self.state == "open":
            wait = self.cooldown_s - (self.clock() - self.opened_at)
            raise CircuitOpen(f"search service circuit breaker is open after {self.failures} failed "
                              f"requests; not calling it for another {wait:.0f} s")

    def record_success(self):
        self.failures = 0
        self.opened_at = None

    def record_failure(self):
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = self.clock()   # (re)open; a failed half-open trial reopens it


##The real network call
def urllib_get(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "personal-shopper/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read().decode("utf-8")).get("error", "")
        except Exception:  # noqa: BLE001
            pass
        raise HttpError(f"HTTP {e.code} {detail}".strip(), status=e.code,
                        retriable=e.code == 429 or e.code >= 500) from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise HttpError(f"network error: {getattr(e, 'reason', e)}", retriable=True) from e
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise HttpError("response was not JSON", retriable=False) from e


def store_matches(source_name, domain: str) -> bool:
    """Google Shopping's 'source' ('Target', 'Walmart - SellerName') -> approved domain?"""
    s = (source_name or "").strip().lower()
    names = config.STORE_NAMES.get(domain) or [domain.split(".")[0]]
    return any(s == n or s.startswith(n + " ") or s.startswith(n + "-") or s.startswith(n + ".") for n in names)


##The live source
class SerpApiSource:
    name = "live"

    def __init__(self, api_key: str, http_get: Callable[[str, float], dict] = urllib_get,
                 sleep: Callable[[float], None] = time.sleep, breaker: Optional[CircuitBreaker] = None,
                 fault: Optional[str] = None, name: str = "live"):
        if not api_key:
            raise ToolError("live search needs a SerpApi key: copy .env.example to .env and set SERPAPI_KEY "
                            "(or use --source saved / --source simulated)")
        self.api_key = api_key
        self.http_get = http_get
        self.sleep = sleep
        self._fixed_breaker = breaker           # tests can pass one breaker for every endpoint
        self.breakers: dict[str, CircuitBreaker] = {}
        self.fault = fault
        self.name = name
        self._cache: dict[str, dict] = {}
        self._listings: dict[str, Listing] = {}
        self._stats = {"api_calls": 0, "retries": 0, "failed_requests": 0, "cache_hits": 0}

    @property
    def stats(self) -> dict:
        return {"source": self.name, **self._stats,
                "breakers": {engine: b.state for engine, b in self.breakers.items()}}

    def _breaker(self, engine: str) -> CircuitBreaker:
        if self._fixed_breaker is not None:
            return self._fixed_breaker
        return self.breakers.setdefault(engine, CircuitBreaker())

    def _request(self, params: dict) -> dict:
        key = urllib.parse.urlencode(sorted(params.items()))
        if key in self._cache:
            self._stats["cache_hits"] += 1
            return self._cache[key]
        breaker = self._breaker(params.get("engine", ""))
        breaker.before_call()
        url = config.SERPAPI_URL + "?" + urllib.parse.urlencode({**params, "api_key": self.api_key})
        last = None
        for attempt in range(1, config.RETRY_MAX_ATTEMPTS + 1):
            self._stats["api_calls"] += 1
            try:
                data = self.http_get(url, config.HTTP_TIMEOUT_S)
            except HttpError as e:
                last = e
                if not e.retriable or attempt == config.RETRY_MAX_ATTEMPTS:
                    break
                self._stats["retries"] += 1
                self.sleep(config.RETRY_BASE_DELAY_S * 2 ** (attempt - 1)
                           + random.uniform(0, config.RETRY_BASE_DELAY_S / 2))
                continue
            err = data.get("error") if isinstance(data, dict) else "response was not a JSON object"
            if err and "hasn't returned any results" not in str(err):
                ##SerpApi reports problems like a bad key in the body; these are not worth retrying
                breaker.record_failure()
                self._stats["failed_requests"] += 1
                raise ToolError(f"search service error: {err}")
            breaker.record_success()
            self._cache[key] = data if isinstance(data, dict) else {}
            return self._cache[key]
        breaker.record_failure()
        self._stats["failed_requests"] += 1
        if last is not None and not last.retriable:
            raise ToolError(f"search service error: {last}")
        raise SourceUnavailable(f"search service unavailable after {config.RETRY_MAX_ATTEMPTS} attempts: {last}")

    def amazon_product(self, asin: str) -> dict:
        data = self._request({"engine": "amazon_product", "asin": asin, "amazon_domain": "amazon.com"})
        pr = data.get("product_results") or {}
        price_raw = pr.get("price")
        price = pr.get("extracted_price")
        if not isinstance(price, (int, float)) or isinstance(price, bool):
            price = parse_price(price_raw)
        about = data.get("about_item") or pr.get("about_item") or []
        features = [str(f) for f in about if isinstance(f, (str, int, float))] if isinstance(about, list) else []
        return {"title": (pr.get("title") or "").strip() or None, "price_raw": price_raw, "price": price,
                "currency": "USD", "url": f"https://www.amazon.com/dp/{asin}",
                "brand": clean_brand(pr.get("brand")), "rating": parse_rating(pr.get("rating")),
                "features": features, "description": ""}

    def search(self, domain: str, query: str, k: int = config.SEARCH_TOP_K) -> list[Listing]:
        if self.fault == "empty_search":
            return []
        data = self._request({"engine": "google_shopping", "q": query, "gl": "us", "hl": "en"})
        listings = []
        for item in data.get("shopping_results") or []:
            if not isinstance(item, dict) or not store_matches(item.get("source"), domain):
                continue
            url = item.get("product_link") or item.get("link")
            if isinstance(url, str):
                ##Google's links arrive with raw spaces ("q=Duracell Coppertop ..."): encode them so they open
                url = urllib.parse.quote(url, safe=":/?&=%#+,;|@!$'()*[]~")
            title = (item.get("title") or "").strip()
            if not (isinstance(url, str) and url.startswith("https://") and title):
                continue
            price = item.get("extracted_price")
            if not isinstance(price, (int, float)) or isinstance(price, bool) or price <= 0:
                price = parse_price(item.get("price"))
            listings.append(Listing(domain=domain, title=title, url=url, price=price,
                                    rating=parse_rating(item.get("rating")), brand=None,
                                    description=str(item.get("snippet") or "")))
        scores = rank(query, [l.title for l in listings])
        hits = sorted(zip(scores, listings), key=lambda x: -x[0])
        out = []
        for s, l in hits[:k]:
            if s >= config.SEARCH_MIN_SCORE:
                hit = Listing(**{**l.__dict__, "score": round(s, 4)}).check()
                self._listings[hit.url] = hit
                out.append(hit)
        return out

    def get_listing(self, url: str) -> Optional[Listing]:
        return self._listings.get(url)


##Simulated SerpApi: same JSON shapes, answered from the saved pages
STORE_DISPLAY = {"target.com": "Target", "walmart.com": "Walmart", "bestbuy.com": "Best Buy",
                 "kohls.com": "Kohl's", "costco.com": "Costco"}


def fixture_http(root: Path = config.FIXTURES_DIR) -> Callable[[str, float], dict]:
    saved = FixtureRetailerSource(root)

    def get(url: str, timeout: float) -> dict:
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        if q.get("engine") == "amazon_product":
            path = Path(root) / "amazon" / f"{q.get('asin')}.html"
            if not path.exists():
                return {"error": "Amazon hasn't returned any results for this ASIN."}
            raw = extract_product(path.read_text(encoding="utf-8"))
            return {"product_results": {"title": raw["title"], "price": raw["price_raw"],
                                        "extracted_price": raw["price"], "brand": raw["brand"],
                                        "rating": raw["rating"]},
                    "about_item": raw["features"]}
        if q.get("engine") == "google_shopping":
            folder = Path(root) / "retailers"
            results = []
            for d in sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []:
                for l in saved.search(d, q.get("q", ""), k=10):
                    results.append({"title": l.title, "source": STORE_DISPLAY.get(d, d),
                                    "product_link": l.url, "price": f"${l.price:.2f}" if l.price else None,
                                    "extracted_price": l.price, "rating": l.rating,
                                    "snippet": l.description})
            return {"shopping_results": results}
        return {"error": f"unknown engine {q.get('engine')!r}"}

    return get


##Failure injection for the network layer (transient infrastructure)
def faulty_http(inner: Callable[[str, float], dict], fault: Optional[str]) -> Callable[[str, float], dict]:
    if fault == "search_down":
        ##every store search times out; the Amazon lookup still works
        def get(url, timeout):
            if "engine=google_shopping" in url:
                raise HttpError("simulated timeout: search service did not answer", retriable=True)
            return inner(url, timeout)
        return get
    if fault == "api_flaky":
        ##the first two requests fail, then the service recovers: retries should hide this
        state = {"n": 0}

        def get(url, timeout):
            state["n"] += 1
            if state["n"] <= 2:
                raise HttpError("simulated HTTP 503 Service Unavailable", status=503, retriable=True)
            return inner(url, timeout)
        return get
    return inner


SOURCES = ("saved", "live", "simulated")
SOURCE_FAULTS = ("search_down", "api_flaky")


def make_source(name: str = config.DEFAULT_SOURCE, fault: Optional[str] = None,
                sleep: Callable[[float], None] = time.sleep):
    """Build the data source for a run, with any failure injection wrapped around it."""
    if name == "saved":
        if fault in SOURCE_FAULTS:
            raise ToolError(f"--fault {fault} tests the live search path; add --source simulated (or live)")
        source = FixtureRetailerSource(fault=fault)
    elif name == "live":
        source = SerpApiSource(config.SERPAPI_KEY, http_get=faulty_http(urllib_get, fault), sleep=sleep,
                               fault=fault)
    elif name == "simulated":
        source = SerpApiSource("simulated", http_get=faulty_http(fixture_http(), fault), sleep=sleep,
                               fault=fault, name="simulated")
    else:
        raise ValueError(f"unknown source {name!r}; use one of {SOURCES}")
    return PoisonedSource(source) if fault == "poisoned_listing" else source
