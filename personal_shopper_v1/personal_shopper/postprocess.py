##Hopefully fix the hallucinations

"""Stage: Postprocessing. Turns the agent's claims into a database-ready DealReport.

The key rule (the Part 1 hallucination fix): the model only *points at* listings.
Every URL it claims must have been returned by a tool in this run, and every
price comes from that tool data, never from the model's text. Claims that fail
this check are dropped and logged.
"""
from __future__ import annotations
from urllib.parse import quote_plus, urlparse
from . import config, heuristics
from .contracts import AgentResult, DealReport, Listing, ProductInfo, SiteLink
from .validation import host_matches

##builds links when item cannot be found
def manual_search_url(domain: str, title: str) -> str:
    q = quote_plus(heuristics.short_query(title, max_words=6))
    tpl = config.SEARCH_URL_TEMPLATES.get(domain)
    return tpl.format(q=q) if tpl else config.GENERIC_SEARCH_TEMPLATE.format(domain=domain, q=q)

##which link is associated with which site
def _domain_of(url: str, approved: list[str]) -> str:
    host = urlparse(url).hostname or ""
    for d in approved:
        if host_matches(host, d):
            return d
    return host[4:] if host.startswith("www.") else host

##hallucination check
def verify_claims(result: AgentResult, approved: list[str], guards: bool = True):
    """-> (list of (claim, Listing)), list of dropped-claim notes."""
    kept, dropped = [], []
    seen_pairs = set()
    for c in result.claims:
        listing = result.seen.get(c.url)
        if listing is None:
            if guards:
                dropped.append(f"dropped {c.url}: not returned by any tool this run (possible hallucination)")
                continue
            # UNSAFE path (guards off, for the failure test): trust the model's word.
            listing = Listing(domain=_domain_of(c.url, approved), title="(claimed by model)",
                              url=c.url, price=c.claimed_price)
        if guards and not any(host_matches(urlparse(listing.url).hostname or "", d) for d in approved):
            dropped.append(f"dropped {c.url}: not on an approved site")
            continue
        if (c.url, c.match_type) in seen_pairs:
            continue
        seen_pairs.add((c.url, c.match_type))
        kept.append((c, listing))
    return kept, dropped

##creates the title for the database
def short_name(title: str, limit: int = config.STORED_NAME_LEN) -> str:
    """Shorten a title to at most `limit` characters, cutting at a word boundary."""
    if len(title) <= limit:
        return title
    cut = title[:limit - 3].rsplit(" ", 1)[0]   #leave room for "...", then drop the partial last word
    return cut.rstrip(" ,;:-") + "..."

##best deal and report
def build_deal_report(product: ProductInfo, category: str, result: AgentResult,
                      approved: list[str], guards: bool = True, degraded: bool = False) -> DealReport:
    kept, dropped = verify_claims(result, approved, guards)
    notes = list(result.notes) + dropped
    best_price, best_site, best_url = product.price, "amazon.com", product.url
    links: list[SiteLink] = []
    for domain in approved:
        exacts = [(c, l) for c, l in kept if c.match_type == "exact" and l.domain == domain]
        peers = [(c, l) for c, l in kept if c.match_type == "similar" and l.domain == domain]
        exacts.sort(key=lambda cl: (cl[1].price is None, cl[1].price or 0))
        for c, l in exacts:
            links.append(SiteLink(domain, l.url, "exact", l.title, l.price, c.reason))
            if l.price is not None and l.price < best_price:   # strict: ties keep Amazon
                best_price, best_site, best_url = l.price, domain, l.url
        for c, l in peers:
            links.append(SiteLink(domain, l.url, "similar", l.title, l.price, c.reason))
        if not exacts:
            links.append(SiteLink(domain, manual_search_url(domain, product.title), "not_found",
                                  reason="no exact match found; manual search link"))
    #Unsafe path can produce links for unapproved domains; keep them visible so the failure shows.
    if not guards:
        for c, l in kept:
            if l.domain not in approved:
                links.append(SiteLink(l.domain, l.url, c.match_type, l.title, l.price, c.reason))
                if c.match_type == "exact" and l.price is not None and l.price < best_price:
                    best_price, best_site, best_url = l.price, l.domain, l.url
    report = DealReport(
        asin=product.asin, item_name=short_name(product.title), price=product.price, category=category,
        amazon_url=product.url, best_deal_price=round(best_price, 2) if isinstance(best_price, float) else best_price,
        best_deal_site=best_site, best_deal_url=best_url, links=links, degraded=degraded, notes=notes)
    return report.check(approved) if guards else report

##links for better products
def build_better_links(product: ProductInfo, result: AgentResult, approved: list[str],
                       guards: bool = True, limit: int = 3):
    kept, dropped = verify_claims(result, approved, guards)
    links = [SiteLink(l.domain, l.url, "better", l.title, l.price, c.reason)
             for c, l in kept if c.match_type == "better"][:limit]
    return links, list(result.notes) + dropped

##plan b if everything else fails
def retrieval_fallback(product: ProductInfo, toolbox, approved: list[str]) -> AgentResult:
    """If the model step failed: search every approved site in code and classify with rules."""
    from .contracts import MatchClaim
    for d in approved:
        toolbox.run("search_retailer", {"domain": d, "query": heuristics.short_query(product.title)})
    claims = []
    for url, l in toolbox.seen.items():
        kind = heuristics.classify(product.title, l.title, l.score)
        if kind:
            claims.append(MatchClaim(url=url, match_type=kind, reason=f"fallback rule match ({kind})"))
    return AgentResult(status="finished", claims=claims, seen=dict(toolbox.seen), steps=0,
                       notes=["model step failed; used retrieval + rule fallback"])
