"""Did-you-mean over the catalogue's own vocabulary. Deliberately simple:
difflib's sequence-matcher ratio against every known vocabulary term, no ML
-- this is a closed, small vocabulary (~150 terms across all dimensions),
so a fuzzy string match is fast, deterministic, and good enough. Used only
as a suggestion; it never substitutes itself into the actual query.
"""
from __future__ import annotations

import difflib
import sqlite3

from catalogue import schema


def suggest(query: str, db_path: str, cutoff: float = 0.72, max_suggestions: int = 3) -> list[str]:
    con = schema.connect(db_path, read_only=True)
    try:
        terms = [r["term"] for r in con.execute("SELECT DISTINCT term FROM vocabulary")]
    finally:
        con.close()

    tokens = query.lower().split()
    candidates: set[str] = set()
    for n in (1, 2, 3):
        for i in range(len(tokens) - n + 1):
            candidates.add(" ".join(tokens[i:i + n]))

    suggestions: list[str] = []
    for candidate in candidates:
        matches = difflib.get_close_matches(candidate, terms, n=1, cutoff=cutoff)
        if matches and matches[0] != candidate and matches[0] not in suggestions:
            suggestions.append(matches[0])
    return suggestions[:max_suggestions]
