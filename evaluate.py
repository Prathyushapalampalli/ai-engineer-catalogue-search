#!/usr/bin/env python3
"""Ablation: run the acceptance-case queries under lexical-only, vector-only
(TF-IDF cosine) and the structured hybrid mode, side by side. Used to
produce the comparison table in the README -- this is the evidence for
"evaluate hybrid against keyword-only and vector-only rather than assuming
it wins" (guideline #3), rather than just asserting it.

Usage:
    python evaluate.py [--db catalogue.db] [--top 5]
"""
from __future__ import annotations

import argparse

from catalogue.search_api import search

CASES = [
    ("IndiGo on-time performance at Delhi", "Exactly one record: IFCAOTPIND11M"),
    ("monthly cashew exports in dollars", "EXMTXDCHWQ11M ranked first"),
    ("IndiGo punctuality", "All 12 IndiGo on-time records"),
    ("how were flights in December?", "Open call -- no data is tagged to a month"),
    ("Chennai cargo tonnage", "No cargo tonnage data exists"),
]

MODES = ["lexical", "vector", "hybrid"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="catalogue.db")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    for query, expectation in CASES:
        print("=" * 100)
        print(f"QUERY: {query!r}")
        print(f"EXPECTATION: {expectation}")
        print("-" * 100)
        for mode in MODES:
            results = search(query, k=args.top, db_path=args.db, mode=mode)
            ids = ", ".join(r["Identifier"] for r in results) if results else "(none)"
            print(f"  {mode:<8} (top {args.top}): {ids}")
        print()


if __name__ == "__main__":
    main()
