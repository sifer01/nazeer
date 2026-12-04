"""Make training and tuning data for the reranker: what hybrid search returns for each plain-English question.

    python scripts/build_known_item_queries.py data/us/cases.jsonl qwen2.5:14b    # tests first (also in, pk)
    python scripts/build_question_data.py qwen2.5:14b                             # training and tuning questions
    python scripts/build_reranker_data.py          # needs the database with the us, in and pk sets loaded

Each candidate case keeps up to four passages, the one search showed and then those closest to the question, chosen
the same way for every case. Writes data/reranker_data/.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nazeer.application.search import Mode
from nazeer.bootstrap import Container

DATA = Path(__file__).resolve().parent.parent / "data"
QUESTIONS = DATA / "questions"
POOL, PASSAGES = 50, 4


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    sets = {"train": read(QUESTIONS / "train.jsonl")}
    for path in sorted(QUESTIONS.glob("dev_*.jsonl")):
        sets[path.stem] = read(path)
    container = Container()
    search, repository = container.search, container.search.repository
    search.pool = POOL

    def candidates(row: dict) -> dict:
        found = search.search(row["query"], Mode.HYBRID, POOL, row["jurisdiction"])
        embedding = search.embedder.embed_query(row["query"])
        wanted = [r.document_id for r in found]
        if row["relevant"] not in wanted:  # search missed it: it is still needed to learn from
            wanted.append(row["relevant"])
        closest = repository.closest_passages(wanted, embedding, PASSAGES)

        def entry(document_id: str, title: str, year: int, shown: str) -> dict:
            passages = [shown, *(p for p in closest[document_id] if p != shown)][:PASSAGES]
            return {"id": document_id, "heading": f"{title[:120]} ({year}). ", "passages": passages}

        listed = [entry(r.document_id, r.title, r.decided_on.year, r.passage) for r in found]
        positive = next((c for c in listed if c["id"] == row["relevant"]), None)
        if positive is None:
            with repository.pool.connection() as conn:
                title, year = conn.execute(
                    "SELECT title, extract(year FROM decided_on)::int FROM documents WHERE id = %s", (row["relevant"],)
                ).fetchone()
            positive = entry(row["relevant"], title, year, closest[row["relevant"]][0])
        return row | {"positive": positive, "candidates": listed}

    out = DATA / "reranker_data"
    out.mkdir(exist_ok=True)
    search.embedder.embed_query("warm up")
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "4"))) as workers:
        for name, rows in sets.items():
            done = list(workers.map(candidates, rows))
            with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps(r) + "\n" for r in done)
            found = sum(any(c["id"] == r["relevant"] for c in r["candidates"]) for r in done)
            print(f"{name}: right case among {POOL} candidates for {found}/{len(done)}", flush=True)
    container.close()


if __name__ == "__main__":
    main()
