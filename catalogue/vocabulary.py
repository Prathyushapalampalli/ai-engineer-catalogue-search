"""Controlled vocabulary: the closed set of airlines, cities, commodities,
metrics, currencies and periods that actually appear in the catalogue,
plus hand-added synonyms for how a user might phrase them.

Why a vocabulary table instead of a general NER/entity-linking model: the
domain is small and closed (9 airlines, 10 cities, ~68 commodity/qualifier
values, 3 metrics). A rule-based slot extractor against a known,
data-derived vocabulary is exact and auditable for a closed domain like
this; a general NER model would be solving a harder problem than the one
we have, and would be wrong in ways that are much harder to debug than "the
alias table is missing an entry".

The vocabulary is populated two ways:
  - 'mined': every canonical value that ingestion actually derived from the
    data (so a new airline/commodity that follows the existing title
    convention is auto-registered on the next ingest run, zero code change).
  - 'seed': a short hand-written synonym list (catalogue.clean.SEED_SYNONYMS)
    for spellings/phrasings that don't literally appear in the data.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

from catalogue.clean import SEED_SYNONYMS

DIMENSIONS = ("airline", "city", "commodity", "metric", "currency", "period", "category")


def rebuild_vocabulary(con: sqlite3.Connection) -> None:
    """Rebuild the vocabulary table from the current contents of `series`
    plus the seed synonym list. Called once per ingest run, inside the same
    transaction as the rest of the rebuild."""
    con.execute("DELETE FROM vocabulary")

    mined: set[tuple[str, str, str]] = set()

    for row in con.execute(
        "SELECT DISTINCT subject_canonical, city_canonical, metric, category "
        "FROM series"
    ):
        if row["category"] == "Civil Aviation" and row["subject_canonical"]:
            mined.add((row["subject_canonical"].lower(), row["subject_canonical"], "airline"))
        if row["category"] == "Foreign Trade" and row["subject_canonical"]:
            mined.add((row["subject_canonical"].lower(), row["subject_canonical"], "commodity"))
        if row["city_canonical"]:
            mined.add((row["city_canonical"].lower(), row["city_canonical"], "city"))
        if row["metric"]:
            mined.add((row["metric"].lower(), row["metric"], "metric"))
        if row["category"]:
            mined.add((row["category"].lower(), row["category"], "category"))

    for row in con.execute("SELECT DISTINCT currency FROM series WHERE currency IS NOT NULL AND currency != 'NA'"):
        mined.add((row["currency"].lower(), row["currency"], "currency"))
    for row in con.execute("SELECT DISTINCT unit FROM series WHERE unit IS NOT NULL"):
        mined.add((row["unit"].lower(), row["unit"], "currency"))
    for row in con.execute("SELECT DISTINCT period_type FROM series WHERE period_type IS NOT NULL"):
        mined.add((row["period_type"].lower(), row["period_type"], "period"))
    for row in con.execute("SELECT DISTINCT frequency FROM series WHERE frequency IS NOT NULL"):
        mined.add((row["frequency"].lower(), row["frequency"], "period"))

    for term, canonical, dimension in mined:
        con.execute(
            "INSERT OR IGNORE INTO vocabulary (term, canonical, dimension, source) VALUES (?, ?, ?, 'mined')",
            (term, canonical, dimension),
        )
    for term, canonical, dimension in SEED_SYNONYMS:
        con.execute(
            "INSERT OR REPLACE INTO vocabulary (term, canonical, dimension, source) VALUES (?, ?, ?, 'seed')",
            (term.lower(), canonical, dimension),
        )


@dataclass
class VocabularyIndex:
    """In-memory copy of the vocabulary table, longest-term-first, for fast
    slot extraction against query text without hitting the DB per token."""
    terms_by_dimension: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    @classmethod
    def load(cls, con: sqlite3.Connection) -> "VocabularyIndex":
        idx = cls()
        for row in con.execute("SELECT term, canonical, dimension FROM vocabulary"):
            idx.terms_by_dimension.setdefault(row["dimension"], []).append(
                (row["term"], row["canonical"])
            )
        for dim in idx.terms_by_dimension:
            idx.terms_by_dimension[dim].sort(key=lambda t: len(t[0]), reverse=True)
        return idx

    def extract_slots_with_terms(self, query: str) -> dict[str, tuple[str, str]]:
        """Longest-match-first substring matching, case-insensitive, one
        (matched_term, canonical) pair per dimension (the longest/most
        specific match wins if several terms in the same dimension appear
        in the query). matched_term is the literal alias as it appears in
        the query, which callers can use to know exactly which words were
        "consumed" by slot extraction."""
        q = f" {re.sub(r'[^a-z0-9 ]', ' ', query.lower())} "
        slots: dict[str, tuple[str, str]] = {}
        for dimension, terms in self.terms_by_dimension.items():
            for term, canonical in terms:
                if dimension in slots:
                    break
                pattern = f" {re.escape(term)} "
                if pattern in q or q.strip().startswith(term + " ") or q.strip() == term:
                    slots[dimension] = (term, canonical)
        return slots

    def extract_slots(self, query: str) -> dict[str, str]:
        return {dim: canonical for dim, (_term, canonical) in self.extract_slots_with_terms(query).items()}
