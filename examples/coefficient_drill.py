"""Command-line rehearsal for the integer coefficient export / board trial.

Usage:
    python examples/coefficient_drill.py --base-url http://127.0.0.1:8000
    python examples/coefficient_drill.py            # in-process TestClient

The script exports a coefficient package for a fractional decimal model,
replays several readings with the board's ``A*x + B`` then arithmetic-right-
shift rule, and finally demonstrates the no-solution and overflow error paths.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def export_body() -> dict:
    return {
        "slope": "1.5",
        "intercept": "0.25",
        "error_limit": "0.6",
        "reading_min": 0,
        "reading_max": 4095,
    }


def post(base_url: str | None, path: str, body: dict, *, allow_failure: bool = False):
    if base_url:
        import urllib.error
        import urllib.request

        request = urllib.request.Request(
            base_url.rstrip("/") + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if not allow_failure:
                raise
            return exc.code, json.loads(exc.read())
    from fastapi.testclient import TestClient

    from app.main import app

    response = TestClient(app).post(path, json=body)
    return response.status_code, response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=None, help="Running server; omit for in-process")
    args = parser.parse_args()

    print("=== export a deployable coefficient package ===")
    status, result = post(args.base_url, "/coefficients/export", export_body())
    print(f"HTTP {status}")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    package = result["package"]

    print("\n=== board trial at selected readings ===")
    for reading in (0, 1, 100, 2047, 4095):
        status, trial = post(
            args.base_url,
            "/coefficients/trial",
            {"package": package, "reading": reading},
        )
        print(f"x={reading:>4} -> HTTP {status} {trial}")

    print("\n=== no-solution export (slope exceeds int16) ===")
    status, failure = post(
        args.base_url,
        "/coefficients/export",
        {
            "slope": "100000",
            "intercept": "0",
            "error_limit": "0.5",
            "reading_min": 0,
            "reading_max": 4095,
        },
        allow_failure=True,
    )
    print(f"HTTP {status}: {failure}")

    print("\n=== trial overflow (hand-built out-of-range package) ===")
    overflow_package = {
        "reading_min": 0,
        "reading_max": 4095,
        "a": 32767,
        "b": 2147483647,
        "shift": 0,
    }
    status, failure = post(
        args.base_url,
        "/coefficients/trial",
        {"package": overflow_package, "reading": 4095},
        allow_failure=True,
    )
    print(f"HTTP {status}: {failure}")


if __name__ == "__main__":
    main()
