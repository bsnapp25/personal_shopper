##Using SQLLite

"""Stage: Storage. SQLite database holding the shopping list.

items       - one row per Amazon item: the six fields from the design
              (item name, date added, price, Need/Want/Gift, best deal found,
              links per approved site -> site_links table) plus bookkeeping.
site_links  - one or more links per approved site for manual checking.
approved_sites - the editable list of domains the agent may search.
pending     - the request queue ("upload now, run later" from Part 1).
"""
from __future__ import annotations
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from . import config
from .contracts import DealReport, SiteLink

##Creates the table if it hasn't been created
SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    item_name       TEXT    NOT NULL,
    date_added      TEXT    NOT NULL,
    price           REAL    NOT NULL,
    category        TEXT    NOT NULL CHECK (category IN ('Need','Want','Gift')),
    best_deal_price REAL,
    best_deal_site  TEXT,
    best_deal_url   TEXT,
    amazon_url      TEXT    NOT NULL,
    asin            TEXT    NOT NULL UNIQUE,
    last_checked    TEXT,
    degraded        INTEGER NOT NULL DEFAULT 0,
    confidence      TEXT    NOT NULL DEFAULT 'HIGH' CHECK (confidence IN ('HIGH','LOW'))
);
CREATE TABLE IF NOT EXISTS site_links (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id     INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    site        TEXT    NOT NULL,
    url         TEXT    NOT NULL,
    match_type  TEXT    NOT NULL CHECK (match_type IN ('exact','similar','better','not_found')),
    title       TEXT,
    price       REAL,
    reason      TEXT,
    checked_at  TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS approved_sites (
    domain   TEXT PRIMARY KEY,
    added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pending (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    url        TEXT NOT NULL,
    category   TEXT NOT NULL,
    queued_at  TEXT NOT NULL,
    attempts   INTEGER NOT NULL DEFAULT 0,
    last_error TEXT
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

##Time
def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

##Checks for duplicate items
class DuplicateItem(RuntimeError):
    def __init__(self, item_id: int):
        self.item_id = item_id
        super().__init__(f"this item is already on the list as #{item_id}; use `refresh {item_id}` to re-check prices")

##Creating and opening the database
class Database:
    def __init__(self, path: Path = config.DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        ##databases made before the confidence column existed get it added (old items count as HIGH)
        ##databases made before the near_peer -> similar rename only accept the old label: rebuild that table
        sql = self.conn.execute("SELECT sql FROM sqlite_master WHERE name='site_links'").fetchone()
        if sql and "near_peer" in sql[0]:
            self.conn.execute("PRAGMA foreign_keys = OFF")    # standard SQLite practice while rebuilding a table
            with self.conn:
                self.conn.execute("ALTER TABLE site_links RENAME TO site_links_old")
                self.conn.executescript(SCHEMA)
                self.conn.execute(
                    "INSERT INTO site_links (id, item_id, site, url, match_type, title, price, reason, checked_at) "
                    "SELECT id, item_id, site, url, CASE match_type WHEN 'near_peer' THEN 'similar' "
                    "ELSE match_type END, title, price, reason, checked_at FROM site_links_old")
                self.conn.execute("DROP TABLE site_links_old")
            self.conn.execute("PRAGMA foreign_keys = ON")
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(items)")]
        if "confidence" not in cols:
            with self.conn:
                self.conn.execute("ALTER TABLE items ADD COLUMN confidence TEXT NOT NULL DEFAULT 'HIGH'")
        if not self.conn.execute("SELECT 1 FROM meta WHERE key='seeded'").fetchone():
            with self.conn:
                for d in config.DEFAULT_APPROVED_SITES:
                    self.conn.execute("INSERT OR IGNORE INTO approved_sites VALUES (?,?)", (d, now()))
                self.conn.execute("INSERT INTO meta VALUES ('seeded','1')")

    def close(self):
        self.conn.close()

    ##approved sites
    def list_sites(self) -> list[str]:
        return [r["domain"] for r in self.conn.execute("SELECT domain FROM approved_sites ORDER BY domain")]

    def add_site(self, domain: str) -> bool:
        with self.conn:
            cur = self.conn.execute("INSERT OR IGNORE INTO approved_sites VALUES (?,?)", (domain, now()))
        return cur.rowcount == 1

    def remove_site(self, domain: str) -> bool:
        with self.conn:
            cur = self.conn.execute("DELETE FROM approved_sites WHERE domain=?", (domain,))
        return cur.rowcount == 1

    ##items
    def get_item(self, item_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()

    def get_item_by_asin(self, asin: str) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM items WHERE asin=?", (asin,)).fetchone()

    def list_items(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM items ORDER BY id"))

    def links(self, item_id: int) -> list[sqlite3.Row]:
        return list(self.conn.execute(
            "SELECT * FROM site_links WHERE item_id=? ORDER BY site, "
            "CASE match_type WHEN 'exact' THEN 0 WHEN 'not_found' THEN 1 WHEN 'similar' THEN 2 ELSE 3 END, price",
            (item_id,)))

    def _insert_links(self, item_id: int, links: list[SiteLink], ts: str):
        self.conn.executemany(
            "INSERT INTO site_links (item_id, site, url, match_type, title, price, reason, checked_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [(item_id, l.site, l.url, l.match_type, l.title, l.price, l.reason, ts) for l in links])

    def insert_item(self, r: DealReport) -> int:
        ts = now()
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO items (item_name, date_added, price, category, best_deal_price, best_deal_site, "
                "best_deal_url, amazon_url, asin, last_checked, degraded, confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (r.item_name, ts, r.price, r.category, r.best_deal_price, r.best_deal_site, r.best_deal_url,
                 r.amazon_url, r.asin, ts, int(r.degraded), r.confidence))
            item_id = cur.lastrowid
            self._insert_links(item_id, r.links, ts)
        return item_id

    def update_item_deal(self, item_id: int, r: DealReport):
        ts = now()
        with self.conn:
            self.conn.execute(
                "UPDATE items SET item_name=?, price=?, best_deal_price=?, best_deal_site=?, best_deal_url=?, "
                "last_checked=?, degraded=?, confidence=? WHERE id=?",
                (r.item_name, r.price, r.best_deal_price, r.best_deal_site, r.best_deal_url, ts,
                 int(r.degraded), r.confidence, item_id))
            self.conn.execute("DELETE FROM site_links WHERE item_id=? AND match_type != 'better'", (item_id,))
            self._insert_links(item_id, r.links, ts)

    def replace_better_links(self, item_id: int, links: list[SiteLink]):
        ts = now()
        with self.conn:
            self.conn.execute("DELETE FROM site_links WHERE item_id=? AND match_type='better'", (item_id,))
            self._insert_links(item_id, links, ts)

    def delete_item(self, item_id: int) -> bool:
        with self.conn:
            cur = self.conn.execute("DELETE FROM items WHERE id=?", (item_id,))
        return cur.rowcount == 1

    ##request queue
    def enqueue(self, url: str, category: str) -> int:
        with self.conn:
            cur = self.conn.execute("INSERT INTO pending (url, category, queued_at) VALUES (?,?,?)",
                                    (url, category, now()))
        return cur.lastrowid

    def pending(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM pending ORDER BY id"))

    def dequeue(self, pending_id: int):
        with self.conn:
            self.conn.execute("DELETE FROM pending WHERE id=?", (pending_id,))

    def mark_failed(self, pending_id: int, error: str):
        with self.conn:
            self.conn.execute("UPDATE pending SET attempts=attempts+1, last_error=? WHERE id=?",
                              (error[:500], pending_id))
