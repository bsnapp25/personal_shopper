#!/usr/bin/env python3
"""Clear the TEST list (and its log) so you can start fresh.

    python scripts/clear_test_data.py            # asks before deleting
    python scripts/clear_test_data.py --yes      # no question
    python scripts/clear_test_data.py --keep-log # keep logs/testruns.jsonl

It only ever touches test-mode files. It refuses to run in real mode, so your
wife's list (data/emmas_wish_list.db) is never deleted by this script.
"""
import argparse
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_DB = ROOT / "data" / "shopper.db"
TEST_LOG = ROOT / "logs" / "testruns.jsonl"


def count_items(db: Path) -> str:
    try:
        with sqlite3.connect(db) as c:
            return f"{c.execute('SELECT COUNT(*) FROM items').fetchone()[0]} item(s)"
    except sqlite3.Error:
        return "unknown size"


def main() -> int:
    ap = argparse.ArgumentParser(description="Clear the test list and its log.")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--keep-log", action="store_true", help="keep logs/testruns.jsonl")
    args = ap.parse_args()

    if os.environ.get("MODE", "test") != "test":
        print("Refusing: MODE is set to something other than 'test'. This script only clears test data.")
        return 1

    targets = [TEST_DB] + ([] if args.keep_log else [TEST_LOG])
    existing = [p for p in targets if p.exists()]
    if not existing:
        print("Nothing to clear: the test list and log are already empty.")
        return 0

    for p in existing:
        size = count_items(p) if p == TEST_DB else f"{sum(1 for _ in p.open())} run(s)"
        print(f"  will delete {p.relative_to(ROOT)}  ({size})")
    if not args.yes and input("Delete these? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing deleted.")
        return 0

    for p in existing:
        p.unlink()
    print("Cleared. The next command creates a fresh, empty test list (Target and Walmart approved).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
