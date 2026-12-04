from __future__ import annotations

import random
from collections.abc import Sequence
from time import perf_counter

from nazeer.application.search import Mode, SearchService
from nazeer.domain.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank


def bootstrap_interval(values: Sequence[float], rounds: int = 1000, seed: int = 7) -> tuple[float, float]:
    """95% interval for the mean, by resampling queries."""
    rng = random.Random(seed)
    means = [sum(rng.choices(values, k=len(values))) / len(values) for _ in range(rounds)]
    return percentile(means, 2.5), percentile(means, 97.5)


def evaluate(service: SearchService, queries: Sequence[dict], k: int = 10) -> dict[str, dict[str, float]]:
    """Score every mode. Each mode runs one untimed query first, to load models."""
    table = {}
    for mode in Mode:
        service.search(queries[0]["query"], mode, k)
        rows, times = [], []
        for q in queries:
            start = perf_counter()
            found = service.search(q["query"], mode, k, q.get("jurisdiction"))
            times.append((perf_counter() - start) * 1000)
            ids, rel = [r.document_id for r in found], q["relevant"]
            recalls = [recall_at_k(ids, rel, n) for n in (1, 5, 10)]
            rows.append((*recalls, reciprocal_rank(ids, rel), ndcg_at_k(ids, rel, k)))
        columns = list(zip(*rows, strict=True))
        names = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")
        low, high = bootstrap_interval(columns[3])
        table[mode.value] = {n: sum(c) / len(c) for n, c in zip(names, columns, strict=True)} | {
            "mrr_low": low,
            "mrr_high": high,
            "p50_ms": percentile(times, 50),
            "p95_ms": percentile(times, 95),
        }
    return table
