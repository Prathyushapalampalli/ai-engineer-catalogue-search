#!/usr/bin/env python3
"""Load the raw series catalogue CSV into the SQLite store.

Usage:
    python ingest.py --input series_catalogue_raw.csv [--db catalogue.db]
"""
from __future__ import annotations

import argparse

from catalogue.ingest_lib import ingest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to series_catalogue_raw.csv")
    parser.add_argument("--db", default="catalogue.db", help="Path to the SQLite store to (re)build")
    args = parser.parse_args()

    ingest(args.input, args.db)


if __name__ == "__main__":
    main()
