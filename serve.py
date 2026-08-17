#!/usr/bin/env python3
"""Minimal HTTP endpoint for search(), stdlib only (no Flask/FastAPI
dependency -- one less thing a reviewer needs to install to see this run).

Usage:
    python serve.py --port 8000
    curl 'http://localhost:8000/search?q=IndiGo+punctuality&k=12'
    curl 'http://localhost:8000/search?q=cashew+exports&filters={"Frequency":"Monthly"}'
    curl 'http://localhost:8000/agent?q=Chennai+cargo+tonnage'
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from agent import answer
from catalogue.search_api import search

DB_PATH = "catalogue.db"


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (stdlib method name)
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        q = (params.get("q") or [""])[0]

        if parsed.path == "/search":
            if not q:
                self._send_json({"error": "missing required query param 'q'"}, 400)
                return
            k = int((params.get("k") or ["10"])[0])
            filters_raw = (params.get("filters") or [None])[0]
            filters = json.loads(filters_raw) if filters_raw else None
            mode = (params.get("mode") or ["hybrid"])[0]
            results = search(q, k=k, filters=filters, db_path=DB_PATH, mode=mode)
            self._send_json({"query": q, "results": results})
            return

        if parsed.path == "/agent":
            if not q:
                self._send_json({"error": "missing required query param 'q'"}, 400)
                return
            k = int((params.get("k") or ["10"])[0])
            resp = answer(q, k=k, db_path=DB_PATH)
            self._send_json({
                "question": resp.question,
                "confidence": resp.confidence,
                "message": resp.message,
                "results": resp.results,
            })
            return

        self._send_json({"error": f"unknown path {parsed.path}", "routes": ["/search", "/agent"]}, 404)

    def log_message(self, format: str, *args) -> None:  # quieter default logging
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default="catalogue.db")
    args = parser.parse_args()

    global DB_PATH
    DB_PATH = args.db

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"Serving on http://localhost:{args.port}  (routes: /search, /agent)")
    server.serve_forever()


if __name__ == "__main__":
    main()
