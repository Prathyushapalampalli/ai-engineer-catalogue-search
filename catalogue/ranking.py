"""Scoring and ranking.

Three signals, combined (or isolated, for the mode= ablation used by
evaluate.py):

1. slot_score (int) -- how many of the structured constraints detected in
   the query (airline/commodity, city, metric, currency, period, category,
   frequency) this record actually satisfies. This is the primary signal:
   deterministic, exact, and directly explainable ("this record won because
   it matched currency=US Dollar and period=Monthly, the other three
   candidates each matched only one of those").

2. bm25 (float, from SQLite FTS5) -- lexical relevance over the
   denormalised title/category/subcategory/subset/metric/subject/city/alias
   text. Used as the sole signal when no structured slot fires at all (a
   genuinely free-text query), and as a tie-break under slot_score.

3. tfidf cosine (float) -- a lightweight "vector" signal (sparse TF-IDF over
   the same denormalised text, not a dense neural embedding -- see
   README for why). Used for the vector-only ablation and as a secondary
   tie-break; in hybrid mode it contributes far less weight than slot_score
   or bm25 because, empirically on this catalogue, it rarely disagrees with
   bm25 and never resolves a case bm25/slot_score doesn't already resolve
   (see the ablation table in the README).

Tie-break, once scores are equal (this is the answer to "how do you break
ties between records that differ in only one attribute"):
    (a) prefer the broader/aggregate record over a city-level drill-down,
        when the query itself did not name a specific city
    (b) among records at the same specificity, preserve the order the
        source data's own ChildTree columns encode (tree_order) -- the one
        place the maintainer explicitly recorded an intended sequence
    (c) fall back to the original CSV row order
    (d) fall back to Identifier, purely to guarantee a total, reproducible
        order
"""
from __future__ import annotations

from dataclasses import dataclass

# Dimension -> the series column(s) it should be checked against.
# 'period' is deliberately checked against two columns: seed vocabulary
# maps both period_type values (Monthly/Cumulative, trade-only) and
# frequency values (Monthly/Daily) into the same 'period' dimension, since
# a user typing "monthly" could mean either "published monthly" or "the
# non-cumulative monthly figure" -- crediting a match against either
# column is the right call given how rarely this dimension is the
# discriminating one anyway.
SLOT_TO_COLUMNS = {
    "airline": ("subject_canonical",),
    "commodity": ("subject_canonical",),
    "city": ("city_canonical",),
    "metric": ("metric",),
    "currency": ("unit",),
    "category": ("category",),
    "period": ("period_type", "frequency"),
    "frequency": ("frequency",),
}


@dataclass
class ScoredRow:
    row: dict
    slot_score: int
    matched_slots: list[str]
    bm25: float
    tfidf: float
    specificity_rank: int  # 0 = broad/aggregate, 1 = city-level drill-down


def slot_score_for_row(row: dict, slots: dict[str, str]) -> tuple[int, list[str]]:
    score = 0
    matched: list[str] = []
    for dimension, canonical in slots.items():
        if dimension == "period":
            # period_type (Monthly point-estimate vs Cumulative) is the
            # meaningful axis for trade rows; frequency (Monthly vs Daily)
            # is meaningful for aviation rows. A trade row's frequency is
            # almost always 'Monthly' regardless of whether the *value* is
            # the monthly figure or a cumulative-to-date figure, so once a
            # row actually has a period_type, that -- and only that -- is
            # what "monthly"/"cumulative" in a query should be checked
            # against; falling back to frequency would make every trade
            # row match "monthly" and defeat the whole point of this slot.
            check_col = "period_type" if row.get("period_type") is not None else "frequency"
            if row.get(check_col) == canonical:
                score += 1
                matched.append(f"{dimension}={canonical}")
            continue
        columns = SLOT_TO_COLUMNS.get(dimension, ())
        if any(row.get(col) == canonical for col in columns):
            score += 1
            matched.append(f"{dimension}={canonical}")
    return score, matched


def sort_key(sr: ScoredRow, mode: str, query_has_city_slot: bool):
    specificity = sr.specificity_rank if not query_has_city_slot else 0
    row = sr.row
    tree_order = row.get("tree_order")
    tree_key = tree_order if tree_order is not None else 10_000 + row.get("row_order", 0)

    if mode == "lexical":
        return (-sr.bm25, specificity, tree_key, row.get("row_order", 0), row["identifier"])
    if mode == "vector":
        return (-sr.tfidf, specificity, tree_key, row.get("row_order", 0), row["identifier"])
    # hybrid (default). Once records tie on slot_score, prefer the
    # structural signals (specificity, then the source's own tree order)
    # over bm25/tfidf: those continuous lexical scores vary with title
    # length and wording in ways that are not a meaningful relevance
    # difference once several records already satisfy the same set of
    # named constraints equally well. bm25/tfidf are kept as a final
    # tie-break for the (currently unseen) case where specificity and tree
    # order are also identical.
    return (
        -sr.slot_score,
        specificity,
        tree_key,
        row.get("row_order", 0),
        -sr.bm25,
        -sr.tfidf,
        row["identifier"],
    )
