"""SQLite schema and connection helpers.

Storage choice: SQLite.

The catalogue is ~369 rows today and will stay in the low thousands for the
foreseeable future (a browse catalogue of series *definitions*, not a store
of time-series observations). At that scale a client/server database buys
nothing: no concurrent-writer problem to solve, no need for a running
service the reviewer has to install, and SQLite's FTS5 extension gives BM25
lexical ranking out of the box. If this ever became a write-heavy,
multi-tenant, or much larger corpus, Postgres + a real search engine
(OpenSearch/Elasticsearch) would be the right call -- but that is not this
problem.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

DDL = """
CREATE TABLE IF NOT EXISTS series (
    identifier          TEXT PRIMARY KEY,
    title                TEXT NOT NULL,        -- cleaned (whitespace-normalised) title
    raw_title             TEXT NOT NULL,        -- title exactly as it appeared in the CSV
    category              TEXT,
    subcategory           TEXT,
    subset                TEXT,
    frequency             TEXT,
    unit                  TEXT,
    currency              TEXT,
    discontinued          INTEGER NOT NULL DEFAULT 0,
    parent_id             TEXT REFERENCES series(identifier),
    metric                TEXT,   -- derived: e.g. Merchandise Exports / On Time Performance
    subject_canonical     TEXT,   -- derived: commodity name or airline name, canonicalised
    subject_raw           TEXT,   -- derived: the qualifier text as parsed, before canonicalisation
    city_canonical        TEXT,   -- derived: aviation only, canonicalised city name
    period_type           TEXT,   -- derived: 'Monthly' (point-in-time) vs 'Cumulative', trade only
    is_rollup             INTEGER NOT NULL DEFAULT 0,  -- has children (a Total / Metro Airports node)
    row_order             INTEGER NOT NULL,     -- position in the source CSV (fallback tie-break)
    tree_order            INTEGER               -- position within the parent's ChildTree list
);

CREATE TABLE IF NOT EXISTS series_children (
    parent_id   TEXT NOT NULL REFERENCES series(identifier),
    child_id    TEXT NOT NULL REFERENCES series(identifier),
    level       INTEGER NOT NULL,   -- 1 = ChildTree1, 2 = ChildTree2
    group_name  TEXT,               -- ChildTree1_Name / ChildTree2_Name
    position    INTEGER NOT NULL,   -- order within the comma-separated list
    PRIMARY KEY (parent_id, child_id, level)
);

CREATE TABLE IF NOT EXISTS vocabulary (
    term       TEXT NOT NULL,   -- lowercased raw term or alias, as a user might type it
    canonical  TEXT NOT NULL,   -- canonical form stored on series.*_canonical
    dimension  TEXT NOT NULL,   -- airline | city | commodity | metric | currency | period | category
    source     TEXT NOT NULL,   -- 'mined' (found in the data) or 'seed' (hand-added synonym)
    PRIMARY KEY (term, dimension)
);

CREATE VIRTUAL TABLE IF NOT EXISTS series_fts USING fts5(
    identifier UNINDEXED,
    title,
    category,
    subcategory,
    subset,
    metric,
    subject_canonical,
    city_canonical,
    aliases,
    tokenize = 'porter unicode61'
);
"""


def connect(db_path: str | Path, read_only: bool = False) -> sqlite3.Connection:
    if read_only:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    else:
        con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def build_schema(con: sqlite3.Connection) -> None:
    con.executescript(DDL)
