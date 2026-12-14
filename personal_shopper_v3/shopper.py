#!/usr/bin/env python3
##Personal Shopper command line interface
##What I type into pipeline calls and prints results

"""Digital Shopper command-line interface.

Examples
  python shopper.py add "https://www.amazon.com/dp/B0CJZMP7L1" --category Want
  python shopper.py list
  python shopper.py show 1
  python shopper.py better 1                 #asks what "better" means
  python shopper.py similar 1                #similar search
  python shopper.py sites add walmart.com
  python shopper.py queue <url> -c Gift ; python shopper.py run
  python shopper.py --backend mock add ...   # run without loading Qwen
"""
from __future__ import annotations
import argparse
import json
import sys

##Recent mlx-lm needs Python 3.10+; on Apple's Python 3.9, pip quietly installs an old mlx-lm
##that cannot load Qwen3.5 ("Model type qwen3_5 not supported"). Fail early with the real reason.
if sys.version_info < (3, 10):
    sys.exit(f"Personal Shopper needs Python 3.10 or newer (this is {sys.version.split()[0]}). "
             "Rebuild the virtual environment, e.g.: python3.12 -m venv .venv")

from personal_shopper import config, pipeline
from personal_shopper.contracts import ContractError
from personal_shopper.db import Database, DuplicateItem
from personal_shopper.llm import LLMError, make_backend
from personal_shopper.runlog import RunLogger, read_runs
from personal_shopper.live import SOURCES, make_source
from personal_shopper.tools import ToolError
from personal_shopper.validation import ValidationError, normalize_category, normalize_domain, validate_add_request

##Fault list and expected errors
FAULTS = ["empty_search", "wrong_type", "malformed_json", "hallucinated_url", "timeout",
          "poisoned_listing", "search_down", "api_flaky", "verifier_down", "analyst_down", "analyst_invents"]
EXPECTED_ERRORS = (ValidationError, ContractError, ToolError, DuplicateItem, LookupError, ValueError, LLMError)

##formats the prices
def money(x) -> str:
    return f"${x:,.2f}" if isinstance(x, (int, float)) else str(x)

##asks what does better mean in terminal
def ask_in_terminal(question: str, options: list) -> str | None:
    if not sys.stdin.isatty():
        return None
    print(f"\n? {question}", file=sys.stderr)
    for i, o in enumerate(options, 1):
        print(f"  {i}) {o}", file=sys.stderr)
    raw = input("  answer (number or text): ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(options):
        return options[int(raw) - 1]
    return raw or None

##Prints after added item or refresh
def print_deal(out: dict):
    print(f"\n#{out['item_id']}  {out['item_name']}")
    print(f"  Category:   {out['category']}")
    print(f"  Amazon:     {money(out['amazon_price'])}")
    if out["best_deal_site"] != "amazon.com":
        tag = ""
    elif out.get("confidence", "HIGH") == "HIGH":
        tag = "  (Amazon is already the best price found)"
    else:
        tag = "  (no cheaper exact match confirmed; see notes)"
    print(f"  Best deal:  {money(out['best_deal_price'])} at {out['best_deal_site']}{tag}")
    print(f"  Confidence: {out.get('confidence', 'HIGH')}")
    if out.get("savings"):
        print(f"  Savings:    {money(out['savings'])}")
    print("  Links for manual check:")
    for l in out["links"]:
        price = money(l["price"]) if l["price"] is not None else "-"
        print(f"    {l['site']:<13} {l['match_type']:<10} {price:>9}  {l['url']}")
    if out.get("degraded"):
        print("  NOTE: the model step failed; results come from the retrieval fallback.")
    for n in out.get("notes", []):
        print(f"  note: {n}")

##prints the table
def print_list(db: Database, with_links: bool):
    rows = db.list_items()
    if not rows:
        print("The list is empty. Add an item with: python shopper.py add <amazon-url> --category Need|Want|Gift")
        return
    print(f"{'ID':>3}  {'Item':<50} {'Date Added':<11} {'Price':>9}  {'Type':<5} {'Best Deal':>9}  Site")
    for r in rows:
        name = r["item_name"] if len(r["item_name"]) <= 50 else r["item_name"][:47] + "..."
        print(f"{r['id']:>3}  {name:<50} {r['date_added'][:10]:<11} {money(r['price']):>9}  "
              f"{r['category']:<5} {money(r['best_deal_price']):>9}  {r['best_deal_site']}")
        if with_links:
            for l in db.links(r["id"]):
                price = money(l["price"]) if l["price"] is not None else "-"
                print(f"       - {l['site']:<12} {l['match_type']:<10} {price:>9}  {l['url']}")

##prints an item in detail
def print_show(db: Database, item_id: int):
    r = db.get_item(item_id)
    if r is None:
        raise LookupError(f"no item #{item_id}")
    print(f"#{r['id']}  {r['item_name']}")
    print(f"  Date added:   {r['date_added']}")
    print(f"  Category:     {r['category']}")
    print(f"  Amazon price: {money(r['price'])}   {r['amazon_url']}")
    print(f"  Best deal:    {money(r['best_deal_price'])} at {r['best_deal_site']}   {r['best_deal_url']}")
    print(f"  Last checked: {r['last_checked']}" + ("   (fallback used)" if r["degraded"] else ""))
    print(f"  Confidence:   {r['confidence']}")
    print("  Links:")
    for l in db.links(item_id):
        price = money(l["price"]) if l["price"] is not None else "-"
        print(f"    {l['site']:<13} {l['match_type']:<10} {price:>9}  {l['title'] or ''}")
        print(f"      {l['url']}" + (f"   ({l['reason']})" if l["reason"] else ""))

##Commands that run the pipeline
def run_logged(args, command: str, fn, printer):
    backend = make_backend(args.backend, args.model, args.fault, args.timeout)
    logger = RunLogger(command, backend.name, getattr(backend, "model_id", "?"),
                       guards=not args.no_guards, fault=args.fault, echo=not args.quiet)
    logger.record["source"] = args.source
    try:
        source = make_source(args.source, args.fault)
    except EXPECTED_ERRORS as e:
        logger.finish("error", e)
        print(f"error: {e}", file=sys.stderr)
        return 2
    db = Database(args.db)
    ctx = pipeline.Context(db=db, backend=backend, source=source,
                           logger=logger, guards=not args.no_guards, fault=args.fault,
                           timeout_s=args.timeout, ask_fn=ask_in_terminal)
    try:
        out = fn(ctx)
    except EXPECTED_ERRORS as e:
        logger.finish("error", e)
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  #unexpected: log it, then let the traceback show (that is a crash)
        logger.finish("crash", e)
        raise
    finally:
        db.close()
    logger.finish("ok")
    print(json.dumps(out, indent=2, default=str)) if args.json else printer(out)
    return 0

##reads what I inputed
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="shopper.py", description="Personal Shopper for my wife, tracks an Amazon list and find deals.")
    ap.add_argument("--backend", choices=["mlx", "mock"], default=config.DEFAULT_BACKEND,
                    help="mlx = Qwen3.5-9B on Apple Silicon (default); mock = rule-based stand-in for testing")
    ap.add_argument("--model", default=config.MODEL, help="MLX model repo id or local path")
    ap.add_argument("--db", default=str(config.DB_PATH), help="SQLite database path")
    ap.add_argument("--timeout", type=float, default=config.MODEL_TIMEOUT_S, help="seconds per model call")
    ap.add_argument("--source", choices=SOURCES, default=config.DEFAULT_SOURCE,
                    help="saved = saved pages (default); live = Google Shopping + Amazon via SerpApi "
                         "(needs SERPAPI_KEY in .env); simulated = the live code path answered from saved pages")
    ap.add_argument("--fault", choices=FAULTS, help="inject a failure (for the failure test)")
    ap.add_argument("--no-guards", action="store_true",
                    help="UNSAFE: turn off contract checks and claim verification (failure test only)")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    ap.add_argument("-q", "--quiet", action="store_true", help="hide the stage trace")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("add", help="add an Amazon item and search approved sites for deals")
    p.add_argument("url")
    p.add_argument("-c", "--category", required=True, help="Need, Want or Gift")
    p = sub.add_parser("refresh", help="re-check prices for an item")
    p.add_argument("item_id", type=int)
    
    if config.ENABLE_BETTER:
        p = sub.add_parser("better", help="suggest better alternatives (asks what 'better' means)")
        p.add_argument("item_id", type=int)
        p.add_argument("--criterion", help="skip the question: cheaper | higher rated | larger size | ...")
        
    p = sub.add_parser("similar", help="similar products on approved sites (retrieval only)")
    p.add_argument("item_id", type=int)
    p = sub.add_parser("list", help="show the shopping list")
    p.add_argument("--links", action="store_true", help="include every site link")
    p = sub.add_parser("show", help="show one item with all links")
    p.add_argument("item_id", type=int)
    p = sub.add_parser("remove", help="delete an item")
    p.add_argument("item_id", type=int)
    p = sub.add_parser("sites", help="manage approved retailer domains")
    p.add_argument("action", choices=["list", "add", "remove"])
    p.add_argument("domain", nargs="?")
    p = sub.add_parser("queue", help="queue an item to process later with `run`")
    p.add_argument("url")
    p.add_argument("-c", "--category", required=True)
    sub.add_parser("pending", help="show the queue")
    sub.add_parser("run", help="process every queued item (loads the model once)")
    p = sub.add_parser("logs", help="show recent run logs")
    p.add_argument("--last", type=int, default=5)
    p.add_argument("--full", action="store_true", help="print full JSON records")

    args = ap.parse_args(argv)

    if args.cmd == "add":
        return run_logged(args, "add", lambda ctx: pipeline.add_item(ctx, args.url, args.category), print_deal)
    if args.cmd == "refresh":
        return run_logged(args, "refresh", lambda ctx: pipeline.refresh_item(ctx, args.item_id), print_deal)
    if args.cmd == "better":
        def show_better(out):
            print(f"\nBetter than #{out['item_id']} {out['item_name']} ({money(out['amazon_price'])} on Amazon)"
                  f" - criterion: {out['criterion']}")
            if not out["suggestions"]:
                print("  No better option found on the approved sites.")
            for s in out["suggestions"]:
                print(f"  {s['site']:<12} {money(s['price']):>9}  {s['title']}\n      {s['url']}  ({s['reason']})")
            for n in out["notes"]:
                print(f"  note: {n}")
        return run_logged(args, "better", lambda ctx: pipeline.better_item(ctx, args.item_id, args.criterion),
                          show_better)
    if args.cmd == "similar":
        args.backend = "mock"  # no model needed; avoids loading Qwen
        def show_similar(out):
            print(f"\nSimilar for #{out['item_id']} {out['item_name']}  (query: {out['query']!r})")
            if not out["similar"]:
                print("  none found on the approved sites")
            for h in out["similar"]:
                print(f"  {h['site']:<12} {money(h['price']):>9}  sim={h['similarity']:.2f}  {h['title']}\n"
                      f"      {h['url']}")
        return run_logged(args, "similar", lambda ctx: pipeline.similar_items(ctx, args.item_id), show_similar)

    db = Database(args.db)
    try:
        if args.cmd == "list":
            print_list(db, args.links)
        elif args.cmd == "show":
            print_show(db, args.item_id)
        elif args.cmd == "remove":
            print("removed" if db.delete_item(args.item_id) else f"no item #{args.item_id}")
        elif args.cmd == "sites":
            if args.action == "list":
                print("\n".join(db.list_sites()) or "(no approved sites)")
            else:
                d = normalize_domain(args.domain or "")
                if d.endswith("amazon.com"):
                    raise ValidationError("domain", "amazon.com is the source list, not a comparison site")
                ok = db.add_site(d) if args.action == "add" else db.remove_site(d)
                print(f"{args.action} {d}: {'done' if ok else 'no change'}")
        elif args.cmd == "queue":
            req = validate_add_request(args.url, args.category)   # validate before queueing
            pid = db.enqueue(req.original_url, normalize_category(args.category))
            print(f"queued as pending #{pid}; run `python shopper.py run` when ready")
        elif args.cmd == "pending":
            rows = db.pending()
            print("\n".join(f"#{r['id']} {r['category']:<5} {r['url']}"
                            + (f"  (failed {r['attempts']}x: {r['last_error']})" if r["attempts"] else "")
                            for r in rows) or "(queue empty)")
        elif args.cmd == "run":
            return run_queue(args, db)
        elif args.cmd == "logs":
            for rec in read_runs(config.LOG_PATH, args.last):
                if args.full:
                    print(json.dumps(rec, indent=2))
                    continue
                stages = ", ".join(f"{s['name']}={s['status']}({s['latency_ms']}ms)" for s in rec["stages"])
                print(f"{rec['timestamp']} {rec['run_id']} {rec['command']:<7} {rec['status']:<6} "
                      f"in={rec['input'].get('size_chars')}ch total={rec.get('total_latency_ms')}ms\n    {stages}")
    except EXPECTED_ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        db.close()
    return 0

##loads the model and then finds the item
def run_queue(args, db: Database) -> int:
    """Process the queue with ONE backend instance so the model is loaded once"""
    rows = db.pending()
    if not rows:
        print("(queue empty)")
        return 0
    backend = make_backend(args.backend, args.model, args.fault, args.timeout)
    try:
        source = make_source(args.source, args.fault)
    except EXPECTED_ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    failures = 0
    for r in rows:
        logger = RunLogger("run:add", backend.name, getattr(backend, "model_id", "?"),
                           guards=not args.no_guards, fault=args.fault, echo=not args.quiet)
        logger.record["source"] = args.source
        ctx = pipeline.Context(db=db, backend=backend, source=source, logger=logger,
                               guards=not args.no_guards, fault=args.fault, timeout_s=args.timeout)
        try:
            out = pipeline.add_item(ctx, r["url"], r["category"])
        except EXPECTED_ERRORS as e:
            logger.finish("error", e)
            failures += 1
            if isinstance(e, DuplicateItem):
                db.dequeue(r["id"])
                print(f"pending #{r['id']}: already on the list, removed from queue", file=sys.stderr)
            else:
                db.mark_failed(r["id"], str(e))
                print(f"pending #{r['id']}: error: {e}", file=sys.stderr)
            continue
        logger.finish("ok")
        db.dequeue(r["id"])
        print_deal(out)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
