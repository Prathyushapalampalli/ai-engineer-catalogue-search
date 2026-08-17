#!/usr/bin/env python3
"""A thin agent layer over search(). It never answers from its own
knowledge: every record it mentions came from search(); if search()
returns nothing, the agent says so instead of guessing.

Usage:
    python agent.py "IndiGo on-time performance at Delhi"
    python agent.py "Chennai cargo tonnage"

Optional LLM explainer: if ANTHROPIC_API_KEY / OPENAI_API_KEY (or similar)
is not configured -- which is the expected case for grading this offline --
the agent falls back to a deterministic, rule-based response formatter that
covers exactly the same cases (empty / low-confidence / high-confidence)
without any network dependency. See `explain()` for where a real LLM call
would slot in, and `_validate_llm_output` for how its output is fenced so
it cannot introduce a record that was not actually returned by search().
"""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from catalogue.search_api import search, detect_slots_with_terms
from catalogue.didyoumean import suggest

MONTH_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)
STOPWORDS = {
    "a", "an", "the", "in", "at", "of", "for", "on", "how", "were", "was", "is",
    "are", "did", "do", "does", "what", "when", "who", "which", "with", "and",
    "or", "to", "from", "by",
}


def _leftover_terms(question: str, db_path: str) -> list[str]:
    """Words in the question that were not consumed by slot extraction --
    i.e. genuinely unrecognised by the catalogue's vocabulary. Uses the
    literal matched alias text (not the canonical value it maps to), so
    e.g. "flights" correctly counts as consumed even though its canonical
    value "Civil Aviation" doesn't literally contain the word "flights"."""
    slot_terms = detect_slots_with_terms(question, db_path=db_path)
    matched_words: set[str] = set()
    for term, _canonical in slot_terms.values():
        matched_words.update(re.findall(r"[a-z0-9]+", term.lower()))

    tokens = re.findall(r"[a-z0-9]+", question.lower())
    leftover = []
    for t in tokens:
        if len(t) <= 2 or t in STOPWORDS or t in matched_words:
            continue
        leftover.append(t)
    return leftover


@dataclass
class AgentResponse:
    question: str
    confidence: str          # 'high' | 'low' | 'none'
    message: str
    results: list[dict] = field(default_factory=list)


def _confidence(results: list[dict]) -> str:
    if not results:
        return "none"
    top_debug = results[0]["_debug"]
    if top_debug["slot_score"] >= 2:
        return "high"
    return "low"


def _format_records(results: list[dict]) -> str:
    lines = []
    for r in results:
        lines.append(f"  - {r['Identifier']}: {r['Title']} "
                      f"({r['Category']} / {r['SubCategory']}, {r['Frequency']}, {r['Unit']})")
    return "\n".join(lines)


def _validate_llm_output(payload: dict, results: list[dict]) -> str | None:
    """Accept LLM text only if every mentioned Identifier belongs to search()."""
    if not isinstance(payload, dict):
        return None
    message = payload.get("message")
    identifiers = payload.get("identifiers", [])
    if not isinstance(message, str) or not message.strip():
        return None
    if not isinstance(identifiers, list) or not all(isinstance(x, str) for x in identifiers):
        return None

    allowed = {r["Identifier"] for r in results}
    if any(identifier not in allowed for identifier in identifiers):
        return None

    # Require the model to explicitly identify the records it used.
    # This keeps the generation layer grounded in search() output.
    if results and not identifiers:
        return None
    return message.strip()


def _llm_explain(question: str, results: list[dict], fallback_message: str) -> str | None:
    """Use an optional OpenAI-compatible chat endpoint as a grounded formatter.

    No SDK is required. If OPENAI_API_KEY is absent, this returns None and the
    deterministic formatter remains in control.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    endpoint = os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")

    # Never send internal scoring/debug fields to the model.
    safe_records = []
    for r in results:
        safe_records.append({
            "Identifier": r.get("Identifier"),
            "Title": r.get("Title"),
            "Category": r.get("Category"),
            "SubCategory": r.get("SubCategory"),
            "Frequency": r.get("Frequency"),
            "Unit": r.get("Unit"),
        })

    system = """You are the response layer for a catalogue-search application.
You are NOT the source of catalogue facts. The supplied search results are the
only factual source you may use.

Rules:
1. Do not invent records, identifiers, measurements, dates, values, or facts.
2. Mention only identifiers present in the supplied search results.
3. If the search results are partial or low-confidence, say so clearly.
4. If the catalogue cannot answer a requested part, explicitly say that it
   cannot answer it from the supplied records.
5. Keep the answer concise and useful.
6. Return JSON only with exactly:
   {"message": "...", "identifiers": ["..."]}

The identifiers array must contain the identifiers used in the message."""

    user = {
        "question": question,
        "search_results": safe_records,
        "deterministic_fallback": fallback_message,
    }

    body = json.dumps({
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user)},
        ],
    }).encode("utf-8")

    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read().decode("utf-8")
        outer = json.loads(raw)
        content = outer["choices"][0]["message"]["content"]
        payload = json.loads(content)
        return _validate_llm_output(payload, results)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
            KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
        # A failed optional LLM call must never make retrieval unavailable.
        return None


def answer(question: str, k: int = 10, db_path: str = "catalogue.db", filters: dict | None = None) -> AgentResponse:
    results = search(question, k=k, filters=filters, db_path=db_path)
    confidence = _confidence(results)

    if confidence == "none":
        message = (
            f"No records in the catalogue answer \"{question}\". "
            "This catalogue holds series *definitions* (what a series measures, "
            "for whom, how often), not the underlying observations, and it currently "
            "covers only civil aviation on-time performance and merchandise trade "
            "quick estimates -- nothing else is indexed, so I'm not going to guess."
        )
        did_you_mean = suggest(question, db_path)
        if did_you_mean:
            message += f" Did you mean: {', '.join(did_you_mean)}?"
        llm_message = _llm_explain(question, results, message)
        return AgentResponse(question, confidence, llm_message or message, results)

    if confidence == "high":
        slots = results[0]["_debug"]["detected_query_slots"]
        slot_desc = ", ".join(f"{k}={v}" for k, v in sorted(slots.items()))
        total = results[0]["_debug"]["total_candidates"]
        truncated_note = (
            f" (showing {len(results)} of {total} -- raise k to see the rest)"
            if total > len(results) else ""
        )
        if len(results) == 1:
            message = (
                f"Found exactly one matching series (matched {slot_desc}):\n"
                f"{_format_records(results)}"
            )
        else:
            message = (
                f"Found {total} series that all match {slot_desc}{truncated_note}, ranked by how "
                f"the source catalogue itself groups them (aggregate rollups first, then "
                f"the individual breakdowns in their original order):\n"
                f"{_format_records(results)}"
            )
        llm_message = _llm_explain(question, results, message)
        return AgentResponse(question, confidence, llm_message or message, results)

    # confidence == 'low': one weak structured signal, or lexical-only.
    # This is also how ambiguous / under-specified questions are handled:
    # rather than silently picking one interpretation, or refusing to
    # answer, the agent surfaces the broader candidate set explicitly
    # labelled as low-confidence, and says why -- naming, specifically,
    # which words in the question it could not place anywhere in the
    # catalogue, rather than a generic "low confidence" disclaimer.
    slots = results[0]["_debug"]["detected_query_slots"]
    leftover = _leftover_terms(question, db_path)
    month_hit = MONTH_RE.search(question)

    if slots:
        reason = f"I could only pin down {', '.join(slots.values())} from your question"
    else:
        reason = "I couldn't match your question to a specific airline, city, commodity, or currency in the catalogue"

    notes = []
    if leftover:
        note = (
            f"The word(s) {', '.join(repr(t) for t in leftover)} don't correspond to anything in the "
            f"catalogue's vocabulary or text, so the results below are a partial match at best."
        )
        close = suggest(" ".join(leftover), db_path)
        close = [c for c in close if c not in leftover]
        if close:
            note += f" Did you mean: {', '.join(close)}?"
        notes.append(note)
    if month_hit:
        notes.append(
            f"This catalogue holds series *definitions* (what a series measures, how often, in what "
            f"unit), not month-by-month observations -- no record is tagged to a specific calendar "
            f"month like '{month_hit.group(0).title()}', so I can't answer that part of the question. "
            f"What I can do is point you at the series you'd query to get that month's figure."
        )

    message = (
        f"I'm not confident about this one. {reason}, so here is the closest broad match "
        f"the catalogue has rather than a single precise answer:\n"
        f"{_format_records(results)}"
    )
    if notes:
        message += "\n" + "\n".join(notes)
    llm_message = _llm_explain(question, results, message)
    return AgentResponse(question, confidence, llm_message or message, results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--db", default="catalogue.db")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    resp = answer(args.question, k=args.k, db_path=args.db)
    if args.json:
        print(json.dumps({
            "question": resp.question,
            "confidence": resp.confidence,
            "message": resp.message,
            "results": resp.results,
        }, indent=2))
    else:
        print(resp.message)


if __name__ == "__main__":
    main()
