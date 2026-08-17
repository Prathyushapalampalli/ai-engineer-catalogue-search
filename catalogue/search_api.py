"""search(query, k=10, filters=None) -- the required entry point.

See catalogue/ranking.py for the scoring function and catalogue/vocabulary.py
for the slot extractor this leans on.
"""
from __future__ import annotations

import re
import sqlite3
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from catalogue import schema
from catalogue.ranking import ScoredRow, slot_score_for_row, sort_key
from catalogue.vocabulary import VocabularyIndex

RESULT_COLUMNS = (
    "identifier", "title", "raw_title", "category", "subcategory", "subset",
    "frequency", "unit", "currency", "discontinued", "parent_id", "metric",
    "subject_canonical", "city_canonical", "period_type", "is_rollup",
    "row_order", "tree_order",
)

FILTERABLE_COLUMNS = {
    "Identifier": "identifier", "Title": "title", "Category": "category",
    "SubCategory": "subcategory", "Subset": "subset", "Frequency": "frequency",
    "Unit": "unit", "Currency": "currency", "Discontinued": "discontinued",
    "Metric": "metric", "Airline": "subject_canonical", "Commodity": "subject_canonical",
    "City": "city_canonical", "PeriodType": "period_type",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


class _VectorSpace:
    """A tiny, process-local TF-IDF index over the same denormalised text
    used by the FTS table. Rebuilt lazily and cached per db_path+mtime."""

    def __init__(self, con: sqlite3.Connection):
        rows = con.execute(
            "SELECT identifier, title, category, subcategory, subset, metric, "
            "subject_canonical, city_canonical, aliases FROM series_fts"
        ).fetchall()
        self.identifiers = [r["identifier"] for r in rows]
        docs = [
            " ".join(
                str(r[c]) for c in
                ("title", "category", "subcategory", "subset", "metric",
                 "subject_canonical", "city_canonical", "aliases")
                if r[c]
            )
            for r in rows
        ]
        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
        self.matrix = self.vectorizer.fit_transform(docs) if docs else None

    def scores(self, query: str) -> dict[str, float]:
        if self.matrix is None:
            return {}
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        return dict(zip(self.identifiers, sims))


@lru_cache(maxsize=8)
def _cached_vector_space(db_path: str, mtime: float) -> _VectorSpace:
    con = schema.connect(db_path, read_only=True)
    try:
        return _VectorSpace(con)
    finally:
        con.close()


@lru_cache(maxsize=8)
def _cached_vocabulary(db_path: str, mtime: float) -> VocabularyIndex:
    con = schema.connect(db_path, read_only=True)
    try:
        return VocabularyIndex.load(con)
    finally:
        con.close()


def _fts_scores(con: sqlite3.Connection, query: str) -> dict[str, float]:
    tokens = TOKEN_RE.findall(query.lower())
    if not tokens:
        return {}
    match_expr = " OR ".join(f'"{t}"' for t in tokens)
    scores: dict[str, float] = {}
    try:
        for row in con.execute(
            "SELECT identifier, bm25(series_fts) AS score FROM series_fts "
            "WHERE series_fts MATCH ?",
            (match_expr,),
        ):
            scores[row["identifier"]] = -row["score"]  # FTS5 bm25: lower is better
    except sqlite3.OperationalError:
        return {}
    return scores


def _apply_filters(rows: list[dict], filters: dict | None) -> list[dict]:
    if not filters:
        return rows
    out = []
    for row in rows:
        keep = True
        for key, value in filters.items():
            col = FILTERABLE_COLUMNS.get(key, key.lower())
            row_val = row.get(col)
            if col == "discontinued":
                row_val = bool(row_val)
                if isinstance(value, str) and value.lower() == "any":
                    continue
                value = bool(value)
            if row_val != value:
                keep = False
                break
        if keep:
            out.append(row)
    return out


def detect_slots_with_terms(query: str, db_path: str = "catalogue.db") -> dict[str, tuple[str, str]]:
    """Expose the vocabulary slot extractor (term, canonical) pairs for
    callers (like agent.py) that need to know exactly which literal words
    in the query were recognised, not just the resulting canonical values."""
    import os
    mtime = os.path.getmtime(db_path)
    vocab = _cached_vocabulary(db_path, mtime)
    return vocab.extract_slots_with_terms(query)


def search(
    query: str,
    k: int = 10,
    filters: dict | None = None,
    db_path: str = "catalogue.db",
    mode: str = "hybrid",
    include_discontinued: bool = False,
) -> list[dict]:
    """Return up to k catalogue records ranked by relevance to `query`.

    mode: 'hybrid' (default, structured slots + lexical + vector),
          'lexical' (BM25 only, ignores slots/vector -- for ablation),
          'vector' (TF-IDF cosine only -- for ablation).

    Each result carries at least Identifier, Title, Category, SubCategory,
    Frequency, Unit -- plus the derived fields and a `_debug` block
    explaining why it ranked where it did.
    """
    con = schema.connect(db_path, read_only=True)
    try:
        mtime = __import__("os").path.getmtime(db_path)
        vocab = _cached_vocabulary(db_path, mtime)
        vector_space = _cached_vector_space(db_path, mtime)

        slots = vocab.extract_slots(query)

        rows = [dict(r) for r in con.execute(
            f"SELECT {', '.join(RESULT_COLUMNS)} FROM series"
        )]
        if not include_discontinued and not (filters and str(filters.get("Discontinued", "")).lower() == "any"):
            rows = [r for r in rows if not r["discontinued"]]
        rows = _apply_filters(rows, filters)

        bm25_scores = _fts_scores(con, query)
        tfidf_scores = vector_space.scores(query)

        scored: list[ScoredRow] = []
        for row in rows:
            slot_score, matched = slot_score_for_row(row, slots)
            bm25 = bm25_scores.get(row["identifier"], 0.0)
            tfidf = tfidf_scores.get(row["identifier"], 0.0)
            specificity_rank = 0 if row.get("city_canonical") is None else 1
            scored.append(ScoredRow(row, slot_score, matched, bm25, tfidf, specificity_rank))

        query_has_city_slot = "city" in slots

        # Confidence gate: nothing to go on at all -> return nothing rather
        # than force-rank arbitrary records as if they were relevant.
        has_any_signal = any(sr.slot_score > 0 or sr.bm25 > 0 or sr.tfidf > 0 for sr in scored)
        if not has_any_signal:
            return []

        if mode == "hybrid":
            # drop rows with zero signal on every axis before ranking
            scored = [sr for sr in scored if sr.slot_score > 0 or sr.bm25 > 0 or sr.tfidf > 0]
        elif mode == "lexical":
            scored = [sr for sr in scored if sr.bm25 > 0]
        elif mode == "vector":
            scored = [sr for sr in scored if sr.tfidf > 0]

        scored.sort(key=lambda sr: sort_key(sr, mode, query_has_city_slot))

        # Confidence-based truncation (hybrid mode only): if the top slot_score
        # is >=2 (at least two independent structured constraints from the
        # query agree) and that's a clear maximum, narrow the result set to
        # just the records tied at that maximum rather than padding with
        # strictly-worse partial matches -- a record sharing only one of
        # several named attributes usually isn't what the user meant. Below
        # that confidence level (a single weak constraint, or lexical-only),
        # the "correct" result-set size is genuinely ambiguous, so the full
        # ranked list up to k is returned instead of an arbitrary cut.
        if mode == "hybrid" and scored and scored[0].slot_score >= 2:
            top = scored[0].slot_score
            scored = [sr for sr in scored if sr.slot_score == top]

        total_candidates = len(scored)
        results = []
        for sr in scored[:k]:
            r = sr.row
            results.append({
                "Identifier": r["identifier"],
                "Title": r["title"],
                "Category": r["category"],
                "SubCategory": r["subcategory"],
                "Subset": r["subset"],
                "Frequency": r["frequency"],
                "Unit": r["unit"],
                "Currency": r["currency"],
                "Discontinued": bool(r["discontinued"]),
                "Metric": r["metric"],
                "Subject": r["subject_canonical"],
                "City": r["city_canonical"],
                "PeriodType": r["period_type"],
                "_debug": {
                    "slot_score": sr.slot_score,
                    "matched_slots": sr.matched_slots,
                    "bm25": round(sr.bm25, 4),
                    "tfidf_cosine": round(float(sr.tfidf), 4),
                    "detected_query_slots": slots,
                    "total_candidates": total_candidates,
                },
            })
        return results
    finally:
        con.close()
