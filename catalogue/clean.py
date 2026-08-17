"""Cleaning layer: turn the two free-text title conventions in the raw CSV
into structured fields, without ever discarding the original text.

Design principle: parse *generously*, fail *quietly*. Every row keeps its
raw_title verbatim (the source of truth). If a title doesn't match either
known convention, the derived fields are simply left NULL and the record
still ends up in the lexical index via its raw title -- ingestion never
throws away a row because it doesn't understand it.

Two title conventions exist in the raw file today:

Civil Aviation (three shapes for the same subject area):
    "Monthly on time performance at Metro Airports - {Airline}"        (rollup)
    "Monthly on time performance of {Airline} at {City} airport"       (leaf)
    "Daily On Time Performance (%) - {Airline}"                        (standalone)

Foreign Trade (one shape, three metrics):
    "{Metric} - {Commodity or exclusion phrase} (Quick Estimate, {Period}, {Currency unit})"
    "{Metric}: {exclusion phrase} (Quick Estimate, {Period}, {Currency unit})"
    "{Metric} (Quick Estimate, {Period}, {Currency unit})"              (bare Trade Balance)

A brand-new row that already follows one of these shapes (a new airline, a
new commodity) is picked up automatically the next time ingest.py runs --
no code change. A code change is only needed if a new subject area
introduces a genuinely new title shape (see the README's answer to the
cargo-tonnage extension question for exactly this case).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

WHITESPACE_RE = re.compile(r"\s+")

ROLLUP_RE = re.compile(
    r"^Monthly on time performance at Metro Airports\s*-\s*(?P<airline>.+)$"
)
LEAF_RE = re.compile(
    r"^Monthly on time performance of (?P<airline>.+?) at (?P<city>.+?) airport$"
)
DAILY_RE = re.compile(
    r"^Daily On Time Performance \(%\)\s*-\s*(?P<airline>.+)$"
)

TRADE_RE = re.compile(
    r"^(?P<metric>Merchandise Exports|Merchandise Imports|Merchandise Trade Balance)"
    r"[\s:\-]*(?P<subject>.*?)\s*"
    r"\((?P<estimate>Quick Estimate),\s*(?P<period>Monthly|Cumulative),\s*"
    r"(?P<currency_unit>Rupees|US Dollar)\)$"
)


def normalise_whitespace(text: str) -> str:
    """Collapse embedded newlines / repeated spaces (some raw titles are
    multi-line, e.g. long commodity descriptions with a line break baked
    into the CSV cell) into single spaces, and strip a stray trailing comma
    some multi-line titles were exported with."""
    return WHITESPACE_RE.sub(" ", text).strip().rstrip(",").strip()


@dataclass
class ParsedTitle:
    metric: str | None = None
    subject_raw: str | None = None      # airline or commodity/qualifier, as parsed
    city_raw: str | None = None         # aviation leaf records only
    period_type: str | None = None      # 'Monthly' or 'Cumulative', trade only
    is_rollup: bool = False


def parse_title(clean_title: str, category: str) -> ParsedTitle:
    """Extract structured fields from an already-whitespace-normalised title.
    Returns an all-None ParsedTitle if nothing matches -- the caller falls
    back to lexical-only indexing for that row."""

    if category == "Civil Aviation":
        m = LEAF_RE.match(clean_title)
        if m:
            return ParsedTitle(
                metric="On Time Performance",
                subject_raw=m.group("airline").strip(),
                city_raw=m.group("city").strip(),
            )
        m = ROLLUP_RE.match(clean_title)
        if m:
            return ParsedTitle(
                metric="On Time Performance",
                subject_raw=m.group("airline").strip(),
                is_rollup=True,
            )
        m = DAILY_RE.match(clean_title)
        if m:
            return ParsedTitle(
                metric="On Time Performance",
                subject_raw=m.group("airline").strip(),
            )
        return ParsedTitle()

    if category == "Foreign Trade":
        m = TRADE_RE.match(clean_title)
        if m:
            subject = m.group("subject").strip() or "Total"
            return ParsedTitle(
                metric=m.group("metric").strip(),
                subject_raw=subject,
                period_type=m.group("period").strip(),
            )
        return ParsedTitle()

    return ParsedTitle()


# ---------------------------------------------------------------------------
# Hand-added synonyms. This is DATA, not code: extending coverage for a new
# way users phrase an existing entity (e.g. someone types "IndiGo" instead
# of the data's "Indigo", or "Bengaluru" instead of "Banglore") means adding
# a line here or, more commonly, a row in the `vocabulary` table -- it does
# not require touching the parsing logic above.
#
# Two things are deliberately NOT unified even though the words are similar:
#   - "Excluding Petroleum" (an Exports/Imports commodity-slot qualifier)
#     vs "excl Gold and Net Petroleum Imports" (a Trade Balance scope
#     modifier). These are not the same real-world thing -- one is a
#     commodity substitute, the other is a definitional scope on a
#     completely different metric -- so canonicalising them together would
#     be wrong, not just untidy.
#   - "Spice Jet" (used in the per-city monthly titles) IS the same airline
#     as "SpiceJet" (used in the metro-rollup and daily titles) -- these ARE
#     the same real-world thing named inconsistently, so they are unified
#     below.
# ---------------------------------------------------------------------------
SEED_SYNONYMS: list[tuple[str, str, str]] = [
    # (term as a user/source might type it, canonical form, dimension)
    ("spice jet", "SpiceJet", "airline"),
    ("spicejet", "SpiceJet", "airline"),
    ("indigo", "Indigo", "airline"),
    ("go air", "Go Air", "airline"),
    ("goair", "Go Air", "airline"),
    ("air india express", "Air India Express", "airline"),
    ("aix connect", "AIX Connect", "airline"),
    ("air asia", "Air Asia", "airline"),
    ("airasia", "Air Asia", "airline"),
    ("banglore", "Bangalore", "city"),
    ("bangalore", "Bangalore", "city"),
    ("bengaluru", "Bangalore", "city"),
    ("mumbai", "Mumbai", "city"),
    ("bombay", "Mumbai", "city"),
    ("delhi", "Delhi", "city"),
    ("new delhi", "Delhi", "city"),
    ("cashew", "Cashew", "commodity"),
    ("cashews", "Cashew", "commodity"),
    ("cashew nuts", "Cashew", "commodity"),
    ("dollar", "US Dollar", "currency"),
    ("dollars", "US Dollar", "currency"),
    ("usd", "US Dollar", "currency"),
    ("us dollar", "US Dollar", "currency"),
    ("rupee", "Rupees", "currency"),
    ("rupees", "Rupees", "currency"),
    ("inr", "Rupees", "currency"),
    ("rs", "Rupees", "currency"),
    ("export", "Merchandise Exports", "metric"),
    ("exports", "Merchandise Exports", "metric"),
    ("import", "Merchandise Imports", "metric"),
    ("imports", "Merchandise Imports", "metric"),
    ("trade balance", "Merchandise Trade Balance", "metric"),
    ("balance", "Merchandise Trade Balance", "metric"),
    ("cumulative", "Cumulative", "period"),
    ("punctuality", "Civil Aviation", "category"),
    ("on time", "Civil Aviation", "category"),
    ("on-time", "Civil Aviation", "category"),
    ("flights", "Civil Aviation", "category"),
    ("flight", "Civil Aviation", "category"),
    ("airline", "Civil Aviation", "category"),
]
