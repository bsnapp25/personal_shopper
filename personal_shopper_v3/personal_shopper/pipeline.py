##Full pipeline for the project

"""The end-to-end pipeline, one function per user action.

    add:     Input -> Validation -> Dedupe -> Fetch tool -> [Model load] ->
             Model inference (agent: tool calls + retrieval) -> (Fallback) ->
             Postprocess -> Storage -> Output
    refresh: same, for an item already on the list
    better:  agent loop that may ask the user what "better" means
    similar: retrieval only (near-peer search, no model)

These functions are plain Python so a future PWA backend can call them directly.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Optional
from . import config, heuristics
from .agent import Agent
from .analyst import ItemAnalyst, rule_spec
from .contracts import ContractError, VerificationResult
from .verifier import Verifier, apply_verdicts, build_request, handoff_size
from .contracts import MATCH_TYPES_BETTER, MATCH_TYPES_DEAL, AgentResult, ProductInfo
from .db import Database, DuplicateItem
from .postprocess import build_better_links, build_deal_report, retrieval_fallback
from .runlog import RunLogger
from .tools import ToolBox, fetch_amazon_product
from .validation import validate_add_request

##Needed info together
@dataclass
class Context:
    db: Database
    backend: object
    source: object
    logger: RunLogger
    guards: bool = True
    fault: Optional[str] = None
    timeout_s: float = config.MODEL_TIMEOUT_S
    max_steps: int = config.AGENT_MAX_STEPS
    ask_fn: Optional[Callable[[str, list], Optional[str]]] = None
    extra: dict = field(default_factory=dict)

##make sure the model is loaded
def _ensure_model(ctx: Context):
    if getattr(ctx.backend, "loaded", True) is False:
        with ctx.logger.stage("model_load") as st:
            st.details.update(ctx.backend.load())

##get the data from Amazon
def _fetch(ctx: Context, asin: str, url: str) -> ProductInfo:
    with ctx.logger.stage("tool:fetch_amazon", asin=asin) as st:
        product = fetch_amazon_product(ctx.source, asin, url, guards=ctx.guards, fault=ctx.fault)
        st.details.update(title=product.title[:80], price=product.price, n_features=len(product.features))
    return product

##Model searches for deals
def _analyze(ctx: Context, product: ProductInfo):
    """Agent 0: split the item into brand / item / type / quantity (or title rules if switched off)."""
    if not config.ENABLE_ANALYST:
        return None
    _ensure_model(ctx)
    with ctx.logger.stage("model_inference:analyst") as st:
        analyst = ItemAnalyst(ctx.backend, ctx.timeout_s)
        spec = analyst.run(product, guards=ctx.guards)
        st.details.update(analyst.stats(), spec=spec.fields(), queries=spec.queries(), source=spec.source,
                          confidence=spec.confidence, notes=spec.notes)
        if spec.confidence == "LOW":
            st.set_status("degraded")
    return spec


def _deal_search(ctx: Context, product: ProductInfo, category: str):
    log = ctx.logger
    approved = ctx.db.list_sites()
    spec = _analyze(ctx, product) if approved else None
    toolbox = ToolBox(ctx.source, approved, sanitize=ctx.guards)
    fb_box = None
    if not approved:
        log.skip("model_inference:agent", "no approved sites")
        result = AgentResult(status="finished", claims=[], seen={}, notes=["no approved sites"])
    else: ##Normal path
        _ensure_model(ctx)
        agent = Agent(ctx.backend, toolbox, ctx.max_steps, ctx.timeout_s)
        payload = {"task": "deal", "product": product.to_model_view(), "approved_domains": approved}
        if spec is not None:
            payload["spec"] = spec.fields()
            ##if the guard removed too much to build a search, fall back to the start of the title
            payload["suggested_queries"] = spec.queries() or [heuristics.short_query(product.title)]
        with log.stage("model_inference:agent") as st:
            result = agent.run("deal", payload)
            if ctx.guards:
                result.check(MATCH_TYPES_DEAL)
            st.details.update(agent.stats(), agent_status=result.status, steps=result.steps,
                              claims=len(result.claims), error=result.error)
            if result.status != "finished":
                st.set_status("degraded")
    degraded = result.status != "finished"
    if degraded: ##Fallback path
        with log.stage("fallback:retrieval_rules") as st:
            fb_box = ToolBox(ctx.source, approved, sanitize=ctx.guards)
            fb = retrieval_fallback(product, fb_box, approved)
            fb.notes.insert(0, f"model failure: {result.error}")
            result = fb
            st.details.update(claims=len(result.claims), tool_calls=fb_box.calls)
    ##Agent 2: the Verifier checks every real match the Deal Finder (or the fallback) proposed
    ver_notes, ver_low = [], []
    if config.ENABLE_VERIFIER and approved:
        request, id_map = build_request(product, result, guards=ctx.guards, spec=spec)
        if request is None:
            log.skip("model_inference:verifier", "no candidates to check")
        else:
            _ensure_model(ctx)
            with log.stage("model_inference:verifier") as st:
                verifier = Verifier(ctx.backend, ctx.timeout_s)
                try:
                    if ctx.guards:
                        request.check()
                    vres = verifier.run(request)
                    if ctx.guards:
                        vres.check(request)
                except ContractError as e:
                    vres = VerificationResult(status="failed", error=str(e))
                st.details.update(verifier.stats(), candidates=len(request.candidates),
                                  handoff_chars=handoff_size(request), status=vres.status, error=vres.error,
                                  verdicts={cid: f"{v.verdict}/{v.confidence}" for cid, v in vres.verdicts.items()})
                if vres.status != "finished":
                    st.set_status("degraded")
            result, ver_notes, ver_low = apply_verdicts(result, request, vres, id_map)

    ##what the tools saw: stores whose search failed, listings that carried instructions, unreadable pages
    boxes = [b for b in (toolbox, fb_box) if b is not None]
    outcomes = [b.search_outcomes() for b in boxes]
    failed_sites = sorted(set().union(*[bad for _, bad in outcomes]) - set().union(*[ok for ok, _ in outcomes]))
    sanitized = sorted({u for b in boxes for u in b.sanitized})
    source_stats = dict(getattr(ctx.source, "stats", {}) or {})
    extra = [f"{len(files)} saved page(s) for {d} could not be read: {', '.join(files)}"
             for d, files in (source_stats.get("skipped_pages") or {}).items()]
    with log.stage("postprocess") as st:
        report = build_deal_report(product, category, result, approved, guards=ctx.guards, degraded=degraded,
                                   failed_sites=failed_sites, sanitized=sanitized,
                                   extra_notes=(spec.notes if spec else []) + extra + ver_notes,
                                   extra_low=(["item details unclear (Item Analyst)"]
                                              if spec is not None and spec.confidence == "LOW" else []) + ver_low)
        st.details.update(links=len(report.links), best_deal_site=report.best_deal_site,
                          best_deal_price=report.best_deal_price, confidence=report.confidence,
                          notes=report.notes, source=source_stats)
        if report.confidence == "LOW":
            st.set_status("degraded")
    return report

##build the report
def _summary(item_id: int, report) -> dict:
    savings = None
    try:
        savings = round(report.price - report.best_deal_price, 2)
    except TypeError:
        pass
    return {
        "item_id": item_id, "item_name": report.item_name, "category": report.category,
        "amazon_price": report.price, "best_deal_price": report.best_deal_price,
        "best_deal_site": report.best_deal_site, "best_deal_url": report.best_deal_url,
        "savings": savings, "degraded": report.degraded, "confidence": getattr(report, "confidence", "HIGH"),
        "links": [{"site": l.site, "match_type": l.match_type, "price": l.price, "url": l.url,
                   "title": l.title} for l in report.links],
        "notes": report.notes,
    }

##add item to database
def add_item(ctx: Context, url, category) -> dict:
    log = ctx.logger
    log.set_input(url=url, category=category)
    with log.stage("validation"):
        req = validate_add_request(url, category)
    with log.stage("dedupe") as st:
        existing = ctx.db.get_item_by_asin(req.asin)
        if existing:
            raise DuplicateItem(existing["id"])
        st.details["asin"] = req.asin
    product = _fetch(ctx, req.asin, req.url)
    report = _deal_search(ctx, product, req.category)
    with log.stage("storage") as st:
        item_id = ctx.db.insert_item(report)
        st.details["item_id"] = item_id
    out = _summary(item_id, report)
    log.set_output(out)
    return out

##validation stage for functions that require a number
def _load_item(ctx: Context, item_id):
    with ctx.logger.stage("validation") as st:
        if not isinstance(item_id, int) or item_id <= 0:
            raise ValueError("item id must be a positive integer")
        row = ctx.db.get_item(item_id)
        if row is None:
            raise LookupError(f"no item #{item_id}")
        st.details["asin"] = row["asin"]
    return row

##refreshes the items on the list
def refresh_item(ctx: Context, item_id: int) -> dict:
    ctx.logger.set_input(item_id=item_id)
    row = _load_item(ctx, item_id)
    product = _fetch(ctx, row["asin"], row["amazon_url"])
    report = _deal_search(ctx, product, row["category"])
    with ctx.logger.stage("storage"):
        ctx.db.update_item_deal(item_id, report)
    out = _summary(item_id, report)
    ctx.logger.set_output(out)
    return out

##searches for a better item
def better_item(ctx: Context, item_id: int, criterion: Optional[str] = None) -> dict:
    if not config.ENABLE_BETTER:
        raise ValueError("the better feature is turned off (config.ENABLE_BETTER = False)")

    log = ctx.logger
    log.set_input(item_id=item_id, criterion=criterion)
    row = _load_item(ctx, item_id)
    product = _fetch(ctx, row["asin"], row["amazon_url"])
    approved = ctx.db.list_sites()
    toolbox = ToolBox(ctx.source, approved, ask_fn=ctx.ask_fn, allow_ask=True, sanitize=ctx.guards)
    _ensure_model(ctx)
    agent = Agent(ctx.backend, toolbox, ctx.max_steps, ctx.timeout_s)
    payload = {"task": "better", "product": product.to_model_view(), "approved_domains": approved,
               "criterion": (criterion or "").strip()}
    with log.stage("model_inference:agent") as st:
        result = agent.run("better", payload)
        if ctx.guards:
            result.check(MATCH_TYPES_BETTER)
        st.details.update(agent.stats(), agent_status=result.status, clarification=result.clarification,
                          error=result.error)
        if result.status != "finished":
            st.set_status("degraded")
    with log.stage("postprocess") as st:
        links, notes = build_better_links(product, result, approved, ctx.guards)
        if result.status != "finished":
            notes.insert(0, f"model failure: {result.error}")
        st.details.update(links=len(links), notes=notes)
    with log.stage("storage"):
        ctx.db.replace_better_links(item_id, links)
    out = {"item_id": item_id, "item_name": product.title, "amazon_price": product.price,
           "criterion": criterion or result.clarification,
           "suggestions": [{"site": l.site, "title": l.title, "price": l.price, "url": l.url,
                            "reason": l.reason} for l in links],
           "notes": notes}
    log.set_output(out)
    return out

##Similarity search without the model
def similar_items(ctx: Context, item_id: int) -> dict:
    """Similar search: retrieval only, no model."""
    log = ctx.logger
    log.set_input(item_id=item_id)
    row = _load_item(ctx, item_id)
    product = _fetch(ctx, row["asin"], row["amazon_url"])
    approved = ctx.db.list_sites()
    with log.stage("retrieval:similar") as st:
        query = heuristics.category_query(product.title, product.brand)
        hits = []
        for d in approved:
            for l in ctx.source.search(d, query):
                kind = heuristics.classify(product.title, l.title, l.score)
                if kind == "similar":
                    hits.append({"site": d, "title": l.title, "price": l.price, "rating": l.rating,
                                 "similarity": l.score, "url": l.url})
        hits.sort(key=lambda h: -h["similarity"])
        st.details.update(query=query, n_hits=len(hits))
    out = {"item_id": item_id, "item_name": product.title, "query": query, "similar": hits}
    log.set_output(out)
    return out
