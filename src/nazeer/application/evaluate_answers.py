"""Measure answers: does it answer what it can, refuse what it cannot, and say only what its quotes support?"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from time import perf_counter

from nazeer.application.answer import AnswerService
from nazeer.domain.answers import normalise
from nazeer.domain.metrics import percentile, wilson

# (question, claim, quote, passage) -> True when the passage supports the claim, None when it could not tell
Judge = Callable[[str, str, str, str], bool | None]


def evaluate_answers(service: AnswerService, rows: Sequence[dict], judge: Judge | None = None) -> tuple[list[dict], dict]:
    details = []
    for row in rows:
        start = perf_counter()
        answer = service.answer(row["question"], row.get("jurisdiction"))
        details.append(
            row
            | {
                "refusal": answer.refusal and answer.refusal.value,
                "relevance": answer.relevance,
                "dropped": list(answer.dropped),
                "claims": [
                    {"text": c.text, "quote": c.quote, "case": c.source.document_id, "passage": c.source.passage}
                    for c in answer.claims
                ],
                "ms": (perf_counter() - start) * 1000,
            }
        )
    # Judge last, so that the two models do not swap in and out of memory.
    for d in details:
        for c in d["claims"]:
            if judge:
                c["supported"] = judge(d["question"], c["text"], c["quote"], c["passage"])
    return details, summarise(details)


def own_words(row: dict, claim: dict) -> bool:
    return claim["case"] == row["case"] and normalise(claim["quote"]) in normalise(row["holding"])


def summarise(details: Sequence[dict]) -> dict:
    claims = [c for d in details for c in d["claims"]]
    answerable = [d for d in details if d.get("case")]
    with_holding = [d for d in answerable if d.get("holding")]
    unanswerable = [d for d in details if "case" in d and d["case"] is None]
    asked = [c for c in claims if "supported" in c]
    judged = [c for c in asked if c["supported"] is not None]
    counts = {
        "answerable questions answered": (sum(bool(d["claims"]) for d in answerable), len(answerable)),
        "answers citing the right case": (
            sum(any(c["case"] == d["case"] for c in d["claims"]) for d in answerable),
            sum(bool(d["claims"]) for d in answerable),
        ),
        "answers with a quote from the court's own reasons or order": (
            sum(any(own_words(d, c) for c in d["claims"]) for d in with_holding),
            sum(bool(d["claims"]) for d in with_holding),
        ),
        "quotes that are the court's own reasons or order": (
            sum(own_words(d, c) for d in with_holding for c in d["claims"]),
            sum(len(d["claims"]) for d in with_holding),
        ),
        "unanswerable questions refused": (sum(not d["claims"] for d in unanswerable), len(unanswerable)),
        "claims dropped by the quote check": (n := sum(len(d["dropped"]) for d in details), n + len(claims)),
        "shown claims judged unsupported": (sum(not c["supported"] for c in judged), len(judged)),
        "shown claims the judge could not assess": (len(asked) - len(judged), len(asked)),
    }
    table = {name: (k, n, *wilson(k, n)) for name, (k, n) in counts.items() if n}
    times = [d["ms"] for d in details]
    return table | {"p50_ms": percentile(times, 50), "p95_ms": percentile(times, 95)}
