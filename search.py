#!/usr/bin/env python3
"""search(query, k=10, filters=None) -- CLI wrapper around catalogue.search_api.

Usage:
    python search.py "IndiGo on-time performance at Delhi"
    python search.py "monthly cashew exports in dollars" --k 5
    python search.py "on time" --filters '{"Frequency": "Monthly"}'
    python search.py "IndiGo punctuality" --mode lexical

Also importable as a library:
    from search import search
    search("IndiGo punctuality", k=10)
"""
from __future__ import annotations

import argparse
import json

from catalogue.search_api import search  # re-exported


def _print_results(results: list[dict], show_debug: bool) -> None:
    if not results:
        print("No matching records.")
        return
    for i, r in enumerate(results, 1):
        print(f"{i:>2}. {r['Identifier']:<16} {r['Title']}")
        print(
            f"      Category={r['Category']}  SubCategory={r['SubCategory']}  "
            f"Frequency={r['Frequency']}  Unit={r['Unit']}"
        )
        if show_debug:
            print(f"      debug={r['_debug']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--db", default="catalogue.db")
    parser.add_argument("--filters", default=None, help="JSON dict, e.g. '{\"Frequency\": \"Monthly\"}'")
    parser.add_argument("--mode", choices=["hybrid", "lexical", "vector"], default="hybrid")
    parser.add_argument("--json", action="store_true", help="print raw JSON instead of a formatted list")
    parser.add_argument("--debug", action="store_true", help="show scoring debug info per result")
    args = parser.parse_args()

    filters = json.loads(args.filters) if args.filters else None
    results = search(args.query, k=args.k, filters=filters, db_path=args.db, mode=args.mode)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        _print_results(results, show_debug=args.debug)


if __name__ == "__main__":
    main()
