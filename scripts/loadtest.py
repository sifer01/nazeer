"""Send the benchmark queries to a running Nazeer from several clients at once and report throughput and latency.

python scripts/loadtest.py eval/queries.jsonl --url http://127.0.0.1:8000 --clients 1 4 16 --requests 200
"""

from __future__ import annotations

import argparse
import itertools
import json
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p / 100 * len(ordered)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("queries", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--mode", default="hybrid")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.queries.read_text(encoding="utf-8").splitlines() if line.strip()]

    def send(row: dict) -> tuple[float, bool]:
        params = {"q": row["query"][:500], "mode": args.mode} | (
            {"jurisdiction": row["jurisdiction"]} if row.get("jurisdiction") else {}
        )
        start = perf_counter()
        try:
            with urllib.request.urlopen(f"{args.url}/search?{urllib.parse.urlencode(params)}", timeout=120) as response:
                response.read()
            ok = True
        except (urllib.error.URLError, TimeoutError):
            ok = False
        return (perf_counter() - start) * 1000, ok

    send(rows[0])  # load the models before timing
    print("| clients | requests | failed | requests/s | p50 ms | p95 ms | p99 ms |\n|---:|---:|---:|---:|---:|---:|---:|")
    for clients in args.clients:
        batch = list(itertools.islice(itertools.cycle(rows), args.requests))
        start = perf_counter()
        with ThreadPoolExecutor(clients) as pool:
            results = list(pool.map(send, batch))
        seconds = perf_counter() - start
        times = [t for t, _ in results]
        failed = sum(not ok for _, ok in results)
        print(
            f"| {clients} | {len(batch)} | {failed} | {len(batch) / seconds:.1f} | {percentile(times, 50):.0f} "
            f"| {percentile(times, 95):.0f} | {percentile(times, 99):.0f} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
