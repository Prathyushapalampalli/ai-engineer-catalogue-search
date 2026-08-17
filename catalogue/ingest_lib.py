"""Ingestion pipeline: raw CSV -> cleaned, normalised SQLite store.

Refresh strategy: full rebuild, not incremental. At 369 rows a full rebuild
takes well under a second, so there is no reason to build upsert-by-Identifier
logic yet (see README for what changes at 10,000+ rows).

To avoid a query ever seeing a half-rebuilt database, ingestion writes to a
brand-new file (`<db>.tmp-<pid>`) and only `os.replace()`s it over the live
path once the entire rebuild has committed successfully. Any reader that
opened a connection to the old file keeps reading a fully consistent old
snapshot for the lifetime of that connection; any reader that opens a new
connection after the replace sees a fully consistent new snapshot. There is
no moment where a query sees a partially-populated table.
"""
from __future__ import annotations

import csv
import os
import re
import sqlite3
from pathlib import Path

from catalogue import schema
from catalogue.clean import SEED_SYNONYMS, normalise_whitespace, parse_title
from catalogue.vocabulary import rebuild_vocabulary

SEED_MAP: dict[str, tuple[str, str]] = {
    term: (canonical, dimension) for term, canonical, dimension in SEED_SYNONYMS
}


def _canonicalise(raw: str | None, dimension: str) -> str | None:
    if raw is None:
        return None
    hit = SEED_MAP.get(raw.strip().lower())
    if hit and hit[1] == dimension:
        return hit[0]
    return raw.strip()


def _split_children(cell: str) -> list[str]:
    return [c.strip() for c in cell.split(",") if c.strip()]


def load_rows(csv_path: str | Path) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ingest(csv_path: str | Path, db_path: str | Path, verbose: bool = True) -> dict:
    """Run the full ingest pipeline. Returns a small summary dict."""
    csv_path = Path(csv_path)
    db_path = Path(db_path)
    tmp_path = db_path.with_suffix(db_path.suffix + f".tmp-{os.getpid()}")
    if tmp_path.exists():
        tmp_path.unlink()

    rows = load_rows(csv_path)

    con = schema.connect(tmp_path)
    try:
        schema.build_schema(con)
        con.execute("PRAGMA defer_foreign_keys = ON")
        con.execute("BEGIN")

        unparsed = 0
        for row_order, row in enumerate(rows):
            identifier = row["Identifier"].strip()
            raw_title = row["Title"]
            clean_title = normalise_whitespace(raw_title)
            category = (row.get("Category") or "").strip() or None
            subcategory = (row.get("SubCategory") or "").strip() or None
            subset = (row.get("Subset") or "").strip() or None
            frequency = (row.get("Frequency") or "").strip() or None
            unit = (row.get("Unit") or "").strip() or None
            currency = (row.get("Currency") or "").strip() or None
            discontinued = 1 if (row.get("Discontinued") or "").strip().upper() == "Y" else 0
            parent_id = (row.get("Parent") or "").strip() or None

            child1 = _split_children(row.get("ChildTree1") or "")
            child2 = _split_children(row.get("ChildTree2") or "")
            is_rollup = 1 if (child1 or child2) else 0

            parsed = parse_title(clean_title, category or "")
            if parsed.metric is None:
                unparsed += 1

            dimension = "airline" if category == "Civil Aviation" else "commodity"
            subject_canonical = _canonicalise(parsed.subject_raw, dimension)
            city_canonical = _canonicalise(parsed.city_raw, "city")

            con.execute(
                """
                INSERT INTO series (
                    identifier, title, raw_title, category, subcategory, subset,
                    frequency, unit, currency, discontinued, parent_id,
                    metric, subject_canonical, subject_raw, city_canonical,
                    period_type, is_rollup, row_order
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    identifier, clean_title, raw_title, category, subcategory, subset,
                    frequency, unit, currency, discontinued, parent_id,
                    parsed.metric, subject_canonical, parsed.subject_raw, city_canonical,
                    parsed.period_type, is_rollup, row_order,
                ),
            )

            for position, child_id in enumerate(child1):
                con.execute(
                    "INSERT OR REPLACE INTO series_children VALUES (?,?,1,?,?)",
                    (identifier, child_id, row.get("ChildTree1_Name") or None, position),
                )
            for position, child_id in enumerate(child2):
                con.execute(
                    "INSERT OR REPLACE INTO series_children VALUES (?,?,2,?,?)",
                    (identifier, child_id, row.get("ChildTree2_Name") or None, position),
                )

        # tree_order: this record's position within its declared parent's
        # ChildTree list (level 1 preferred over level 2 if somehow both match).
        con.execute(
            """
            UPDATE series SET tree_order = (
                SELECT MIN(sc.position) FROM series_children sc
                WHERE sc.child_id = series.identifier AND sc.parent_id = series.parent_id
            )
            """
        )

        rebuild_vocabulary(con)

        # Denormalised FTS index for read-speed lexical search. Built from
        # the normalised columns (not the raw CSV free text) plus every
        # known alias for this row's canonical values, so a query using a
        # synonym (e.g. "IndiGo", "Bengaluru", "dollars") still gets a
        # lexical hit even before slot extraction runs.
        con.execute("DELETE FROM series_fts")
        vocab_by_canonical: dict[str, list[str]] = {}
        for term, canonical, _dim in con.execute("SELECT term, canonical, dimension FROM vocabulary"):
            vocab_by_canonical.setdefault(canonical, []).append(term)

        for row in con.execute(
            "SELECT identifier, title, category, subcategory, subset, metric, "
            "subject_canonical, city_canonical FROM series"
        ):
            aliases: set[str] = set()
            for val in (row["subject_canonical"], row["city_canonical"], row["metric"]):
                if val:
                    aliases.update(vocab_by_canonical.get(val, []))
            con.execute(
                "INSERT INTO series_fts (identifier, title, category, subcategory, subset, "
                "metric, subject_canonical, city_canonical, aliases) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    row["identifier"], row["title"], row["category"], row["subcategory"],
                    row["subset"], row["metric"], row["subject_canonical"], row["city_canonical"],
                    " ".join(sorted(aliases)),
                ),
            )

        con.commit()
    finally:
        con.close()

    os.replace(tmp_path, db_path)

    summary = {
        "rows_ingested": len(rows),
        "rows_unparsed_title": unparsed,
        "db_path": str(db_path),
    }
    if verbose:
        print(f"Ingested {summary['rows_ingested']} rows into {summary['db_path']}")
        if unparsed:
            print(
                f"  {unparsed} row(s) did not match a known title pattern; "
                "they are still stored and lexically searchable via raw_title, "
                "just without derived subject/city/period fields."
            )
    return summary
