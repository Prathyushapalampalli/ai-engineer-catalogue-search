# 🔎 Series Catalogue Search

Turn a plain-English question into ranked catalogue records — ingest → store → index → search → agent, over `series_catalogue_raw.csv` (369 rows, two subject areas: **Civil Aviation** on-time performance, **Foreign Trade** quick estimates).

| | |
|---|---|
| **Storage** | SQLite (3 tables + 1 FTS5 index) |
| **Ranking** | Structured slot-matching → BM25 → TF-IDF, in that order |
| **Vector layer** | Sparse TF-IDF (not a neural embedding — see [§3](#3-vector-vs-hybrid-retrieval)) |
| **Agent** | Grounded optional LLM response layer over `search()`; deterministic offline fallback |
| **Entry points** | `ingest.py`, `search.py` (CLI), `serve.py` (HTTP), `agent.py` |

### Optional grounded LLM mode

The project runs without an API key. To enable the thin LLM response layer:

```bash
# PowerShell
$env:OPENAI_API_KEY="your-key"
$env:OPENAI_MODEL="gpt-4o-mini"

python agent.py "IndiGo on-time performance at Delhi"
```

The LLM only receives records returned by `search()` and its output is rejected
if it cites an Identifier outside that result set. If the key is absent or the
API call fails, the deterministic offline formatter is used automatically.
```bash
python ingest.py --input series_catalogue_raw.csv --db catalogue.db
python search.py "IndiGo punctuality" --k 15
python agent.py "Chennai cargo tonnage"
python evaluate.py          # lexical vs vector vs hybrid, side by side
```

**Jump to:** [Schema](#1-storage--schema) · [Ranking](#2-ranking) · [Vector vs Hybrid](#3-vector-vs-hybrid-retrieval) · [Agent](#4-agent-layer) · [Acceptance cases](#5-acceptance-cases) · [Extension question](#6-extension-question-airport-cargo-tonnage) · [Assumptions](#7-assumptions) · [Not done](#8-what-i-didnt-do)

---

## 1. Storage & Schema

```mermaid
flowchart LR
    A[series_catalogue_raw.csv] -->|ingest.py, full rebuild| B[(series)]
    B --> C[(series_children)]
    B --> D[(vocabulary)]
    B --> E[(series_fts)]
    D -. slot extraction .-> F{search}
    E -. BM25 / TF-IDF .-> F
    C -. tie-break order .-> F
    F --> G[agent.py]
```

**Why SQLite, not Postgres/Mongo/Elasticsearch?** 369 rows, low thousands at most — a catalogue of series *definitions*, not observations. No concurrent writers, no service to stand up, and FTS5 gives BM25 for free.

| Table | Holds | Why |
|---|---|---|
| `series` | CSV columns + derived `metric`, `subject_canonical`, `city_canonical`, `period_type` | one row per Identifier; `raw_title` always kept verbatim as source of truth |
| `series_children` | ChildTree1/2 comma-lists → real parent→child edges | a comma-string isn't a normalized one-to-many relationship |
| `vocabulary` | airlines, cities, commodities, metrics ↔ canonical form | powers query-time slot extraction *and* "add a new airline with zero code" |
| `series_fts` (FTS5) | denormalized title+category+aliases | the one place I traded normalization for read speed |

<details>
<summary><b>Cleaning layer — inconsistencies, discontinued handling, new-airline story</b> (click to expand)</summary>

- **Same thing, named inconsistently**: daily/rollup titles say **"SpiceJet"**, the 10 per-city titles say **"Spice Jet"** — both canonicalize via the vocabulary table. Some long commodity titles also have a raw newline baked into the CSV cell; whitespace gets normalized before any regex sees it.
- **Not unified on purpose**: "Excluding Petroleum" (Exports/Imports) and "excl Gold and Net Petroleum Imports" (Trade Balance) look similar but aren't the same concept — one substitutes a commodity, the other scopes a different metric. Forcing them together would be wrong, not just untidy.
- **Discontinued**: rows are kept, never deleted, flagged with a boolean. `search()` excludes them by default (`filters={"Discontinued": "any"}` to include). Checked *per record*, never hard-coded per airline — even though in this snapshot it's all-or-nothing within an airline, I don't bake in an assumption the data doesn't guarantee.
- **Tree columns**: parsed into `series_children` edges at ingest time, not kept as strings. A record's position in its parent's list (`tree_order`) becomes the main tie-break signal (§2).
- **New airline / commodity**: the parser matches two *title shapes*, not a hardcoded name list. A new row in an existing shape is auto-picked-up on the next ingest — zero code change. A code change is only needed for a genuinely new shape (see [§6](#6-extension-question-airport-cargo-tonnage)).

</details>

## 2. Ranking

**Three signals, in priority order:**

1. **`slot_score`** — extract structured constraints from the query (airline, city, commodity, currency, period, metric) against the vocabulary table; score = how many a record actually satisfies. Deterministic and explainable.
2. **BM25** (FTS5) — used only when no slot fires, or as a tie-break.
3. **TF-IDF cosine** — same fallback role (§3).

**Confidence cut:** if the top `slot_score` ≥ 2 and it's a clear max, narrow to just the records tied at that max — a record sharing one of several named attributes usually isn't the answer.

**Tie-break order:** broader/aggregate record first (if query didn't name a city) → the source data's own `ChildTree` order → original CSV row order → Identifier (total determinism).

<details>
<summary><b>Refresh strategy + a real bug I hit and fixed</b></summary>

**Refresh:** full rebuild each run (sub-second at 369 rows) — write to a temp file, commit in one transaction, `os.replace()` it over the live file. A query never sees a half-written table, only the complete old or complete new version. At 10k+ rows I'd switch to incremental upsert-by-Identifier, same swap-file mechanism.

**Bug:** I assumed `Frequency` would separate "monthly cashew exports" from cumulative ones. Testing showed *all four* cashew rows have `Frequency=Monthly` — that field means "published monthly," not "this is the monthly figure." Fixed by deriving a separate `period_type` field from the title. Also fixed a scoring bug where `period` slot-matching OR'd across `period_type` and `frequency`, letting "monthly" match every trade row regardless of real period type.

</details>

## 3. Vector vs. Hybrid Retrieval

I use **sparse TF-IDF cosine similarity**, not a dense neural embedding — the vocabulary is small & closed (9 airlines, 10 cities, ~68 commodities), titles are short template phrases, and the real challenge is *entity disambiguation*, which a rule-based extractor solves exactly. Skips a model download too, so grading stays offline and fast.

**Evaluated, not assumed** — `python evaluate.py`, top 5 per mode:

| Query | Lexical | Vector | Hybrid |
|---|---|---|---|
| IndiGo @ Delhi | ✅ right #1 | ✅ right #1 | ✅ **exactly 1** |
| cashew, monthly, $ | ✅ right #1 | ❌ **wrong #1** (Rupees, not $) | ✅ **exactly 1** |
| IndiGo punctuality | right set, noisy order | right set, noisy order | ✅ **defensible order** |
| flights, December | (none) | (none) | ✅ broad fallback |
| Chennai cargo tonnage | agree | agree | agree |

<details>
<summary><b>What this table actually proves (the honest reading)</b></summary>

- **Delhi**: lexical/vector already nail #1 — hybrid's value isn't a better #1, it's the *confidence* to say "exactly one" via AND-matching two named constraints.
- **Cashew — vector-only is genuinely wrong**: query says "dollars" (plural), doc text says "Dollar" (singular); TF-IDF doesn't stem, so it can't discriminate currency and falls back to noise. Reproduced, not hypothetical.
- **IndiGo punctuality**: lexical/vector get the right *set* in an order driven by title length, not relevance — hybrid's explicit tie-break rule is what makes the order defensible.
- **December**: lexical/vector return nothing (correct — no lexical overlap); hybrid's rule-based "flights→Civil Aviation" slot is the only signal giving a reasonable fallback.
- **Chennai cargo tonnage**: all three agree — no real disagreement to manufacture here.
- Net claim: hybrid wins on **precision** (exact-count answers) and **recall-on-structure** (fallback when text is silent), not on raw top-1 accuracy — lexical alone was already fine for that on 3/5 cases.

</details>

## 4. Agent Layer

`agent.py` wraps `search()` and keeps retrieval separate from generation. The
search layer is always the source of truth: the agent never invents a record.

When `OPENAI_API_KEY` is configured, a small optional LLM response layer is
used **after** `search()` returns. The model receives only the returned
catalogue fields plus the deterministic fallback message. It is instructed to
return JSON containing a message and the Identifiers it used. `_validate_llm_output`
rejects the response if it mentions an Identifier that was not returned by
`search()`. A failed/missing API call falls back automatically to the same
deterministic formatter, so offline grading still works without credentials.

This keeps the architecture:

`question → search() → grounded records → optional LLM phrasing`

rather than allowing the LLM to answer from general knowledge.

| Confidence | Trigger | Behavior |
|---|---|---|
| `none` | search() returns nothing | says so, explains catalogue scope, offers `difflib` did-you-mean |
| `high` | top slot_score ≥ 2 | states which constraints matched, lists record(s) |
| `low` | one weak signal / lexical-only / ambiguous | shows the broad candidate set **and names the exact words** it couldn't place (e.g. `'cargo', 'tonnage'`), plus a specific note if it looks like a calendar month |

The LLM is deliberately optional rather than required for basic execution.
This avoids making a reviewer depend on a network connection or API key, while
still providing the requested thin LLM layer when credentials are available.
The important boundary is that the LLM does not perform retrieval and cannot
introduce an Identifier outside the `search()` result set.

## 5. Acceptance Cases

| # | Query | Result | Confidence |
|---|---|---|---|
| 1 | "IndiGo on-time performance at Delhi" | **exactly 1**: `IFCAOTPIND11M` | high |
| 2 | "monthly cashew exports in dollars" | **exactly 1**: `EXMTXDCHWQ11M` | high |
| 3 | "IndiGo punctuality" | **all 12**, rollup+daily first, then cities in source tree order | high |
| 4 | "how were flights in December?" | broad Civil Aviation fallback, explicit "no month data" note | low (by design) |
| 5 | "Chennai cargo tonnage" | 5 Chennai OTP records, explicitly flagged as **not** cargo data | low (by design) |

<details>
<summary><b>Full terminal transcripts + reasoning per case</b></summary>

**1 — Delhi**
```
$ python agent.py "IndiGo on-time performance at Delhi"
Found exactly one matching series (matched city=Delhi, airline=Indigo):
  - IFCAOTPIND11M: Monthly on time performance of Indigo at Delhi airport
```
`city` and `airline` are both structured slots; IFCAOTPIND11M is the only row satisfying both.

**2 — Cashew**
```
$ python agent.py "monthly cashew exports in dollars"
Found exactly one matching series (matched commodity=Cashew, currency=US Dollar,
metric=Merchandise Exports, period=Monthly):
  - EXMTXDCHWQ11M: Merchandise Exports - Cashew (Quick Estimate, Monthly, US Dollar)
```
All 4 cashew rows share `Frequency=Monthly` — that alone can't separate them. What does: `currency` × `period_type` (a title-derived field, not the same as Frequency — see §2's bug note). EXMTXDCHWQ11M is the only one that's simultaneously Dollar *and* non-cumulative.

**3 — IndiGo punctuality**
```
$ python agent.py "IndiGo punctuality" --k 15
Found 12 series ... :
  IFCAOTPINA11M  Metro rollup
  IFCAOTPIDG11D  Standalone daily
  IFCAOTPINM11M..IFCAOTPINL11M   10 cities, in ChildTree1 order
```
(`k=15` because default `k=10` would silently cut the last two — the agent explicitly says "showing X of Y" whenever that happens.) Rollup + daily rank first because neither names a city; the 10 cities preserve the source data's own intended order rather than my own alphabetical guess.

**4 — December**
```
$ python agent.py "how were flights in December?"
... The word(s) 'flights', 'december' don't correspond to anything in the
catalogue's vocabulary or text ...
This catalogue holds series definitions, not month-by-month observations --
no record is tagged to a specific calendar month like 'December' ...
```
The catalogue indexes definitions, never observed values — no field encodes "December." Rather than silently returning nothing or hallucinating a number, it names exactly which word it couldn't place and offers the closest series to *query* for that figure.

**5 — Chennai cargo tonnage**
```
$ python agent.py "Chennai cargo tonnage"
... The word(s) 'cargo', 'tonnage' don't correspond to anything in the
catalogue's vocabulary or text, so the results below are a partial match at best.
```
Confirmed zero rows mention "cargo" or "tonnage" anywhere. The 5 records returned matched on "Chennai" alone and are on-time-performance rows, not cargo — explicitly labeled a partial match so nobody mistakes one for the other.

This is a deliberate recall-oriented choice: the system surfaces useful Chennai
records but does **not** claim that they answer the cargo-tonnage question. In a
production setting where precision is more important than recall, I would
instead return no direct answer and offer a did-you-mean/category suggestion.

</details>

## 6. Extension Question: Airport Cargo Tonnage

*(design only — not built)*

New data: monthly, by **Airport × CargoType** (international/domestic/total) — two crossed dimensions on one series. My current design (one nullable subject axis, one nullable city axis) doesn't generalize to that without bolting on more one-off columns.

<details>
<summary><b>What I'd change</b></summary>

- **EAV table** — `series_attributes(identifier, attribute_name, attribute_value)` instead of more bespoke `series` columns. Cargo rows get `("Airport","Chennai")` / `("CargoType","International")`; nothing else changes.
- **`dimension_registry`** — scopes which attribute names are valid per Category/SubCategory, so "Chennai" doesn't leak between aviation-city and cargo-airport matching just because it's already a known term.
- **Ingestion** — a config-driven title-pattern registry (regex → attribute mapping) instead of hardcoded `if category ==` branches. Adding cargo becomes *adding a config row*, not *adding a branch*.
- **Index** — `filters={"Airport": "Chennai", "CargoType": "International"}` extends the existing filter mechanism with zero API change.
- **What I'd do differently from day one**: build the EAV table + config-driven parser before this ever came up — retrofitting now, before a 3rd crossed-dimension area lands, is far cheaper than retrofitting after.

</details>

## 7. Assumptions

| Assumption | Why |
|---|---|
| "Named inconsistently" ⊆ {SpiceJet/Spice Jet, whitespace} | Excluding-Petroleum-style qualifiers are genuinely different concepts, not unified |
| `Frequency=Monthly` ≠ "this is the monthly figure" | That's `period_type`, derived separately from the title |
| Discontinued excluded from `search()` by default | Matches what a present-tense question almost certainly wants; escape hatch exists |
| "Banglore" (misspelled in source) aliases to "Bangalore" | Only the *vocabulary* is corrected for matching — the raw title stays as-is |
| LLM optional rather than mandatory | Keeps offline grading deterministic; when enabled it is grounded and validated |

## 8. What I Didn't Do

- **No dense embeddings** — TF-IDF still needs shared word roots (see the "dollars"/"Dollar" miss in §3); a real paraphrase like "aircraft delays" would be missed today. Next thing I'd add if the corpus grew.
- **No production-scale did-you-mean** — `difflib` works for typos I tried; a real system would want this backed by query logs.
- **No proof hybrid beats lexical in production** — I'd run an online interleaving test, guardrail metric: **zero-result-rate must not increase**, **precision@1 must not regress**.
- **No automated regression tests** — verified interactively against the 5 acceptance cases + `evaluate.py` instead of building a test harness, to keep scope honest. First thing I'd turn into `pytest` with another day.
- **No admin UI / streaming pagination** — not asked for; CLI + dependency-free stdlib HTTP endpoint (`serve.py`) cover both required entry points.
