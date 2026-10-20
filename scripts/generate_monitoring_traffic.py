from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class TrafficStats:
    success_count: int = 0
    failed_count: int = 0


def http_json(method: str, url: str, body: dict | None = None, timeout: float = 10.0):
    data = None
    headers = {"Content-Type": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
            return response.status, json.loads(payload) if payload else {}
    except urllib.error.HTTPError as err:
        payload = err.read().decode("utf-8")
        try:
            parsed = json.loads(payload) if payload else {}
        except json.JSONDecodeError:
            parsed = {"error": payload}
        return err.code, parsed


def build_synthetic_payload(valid_options: dict) -> dict:
    year_min = valid_options["year_range"]["min"]
    year_max = valid_options["year_range"]["max"]

    return {
        "species": random.choice(valid_options["species"]),
        "family": random.choice(valid_options["family"]),
        "country": random.choice(valid_options["country"]),
        "age_group": random.choice(valid_options["age_group"]),
        "source": random.choice(valid_options["source"]),
        "year": random.randint(year_min, year_max),
        "phenotype": random.choice(valid_options["phenotype"]),
        "in_out_patient": "unknown",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic DIGAMS monitoring traffic.")
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="FastAPI base URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=30,
        help="Number of synthetic valid /recommend requests to send (default: 30).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.1,
        help="Delay between requests in seconds (default: 0.1).",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    stats = TrafficStats()

    print(f"Using base URL: {base_url}")

    for endpoint in ("/health/live", "/health/ready"):
        status, payload = http_json("GET", f"{base_url}{endpoint}")
        print(f"{endpoint} -> HTTP {status}: {payload}")

    status, valid_options = http_json("GET", f"{base_url}/valid-options")
    if status != 200:
        print(f"Failed to load valid options. HTTP {status}: {valid_options}")
        return 1

    for _ in range(args.requests):
        payload = build_synthetic_payload(valid_options)
        status, _ = http_json("POST", f"{base_url}/recommend", body=payload)
        if status == 200:
            stats.success_count += 1
        else:
            stats.failed_count += 1
        time.sleep(max(args.delay_seconds, 0.0))

    invalid_payload = build_synthetic_payload(valid_options)
    invalid_payload["year"] = valid_options["year_range"]["max"] + 50
    invalid_payload["species"] = "invalid-species-synthetic"

    status, invalid_response = http_json(
        "POST", f"{base_url}/recommend", body=invalid_payload
    )
    if status >= 400:
        stats.failed_count += 1
    else:
        stats.success_count += 1

    print("Synthetic traffic complete.")
    print(f"Successful requests: {stats.success_count}")
    print(f"Failed requests: {stats.failed_count}")
    print(f"Invalid request status: {status}")
    print(f"Invalid request response: {invalid_response}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
