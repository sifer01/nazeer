"""Have a model write plain-English questions for training the reranker, for the US, India and Pakistan.

    NAZEER_LLM_URL=http://127.0.0.1:11434/v1/ python scripts/build_question_data.py qwen2.5:14b

Citations teach the reranker to match judges' prose; these teach it what a person types. No case that a test
question points to is used. Writes data/questions/.
Then run build_reranker_data.py to add search candidates.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_known_item_queries import INSTRUCTIONS, SCHEMA, extract, problem

from nazeer.bootstrap import llm
from nazeer.data.writers import WriterUnavailable

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "questions"
SEED = 20261204
# jurisdiction: cases used, questions per training case, development cases, questions per development case
PLAN = {"us": (1800, 1, 150, 1), "in": (2500, 1, 100, 1), "pk": (10_000, 1, 100, 1)}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(name: str, rows: list[dict]) -> None:
    with (OUT / name).open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)


def tested_cases() -> set[str]:
    used = {r["case"] for r in read(ROOT / "eval" / "answers_us.jsonl") if r["case"]}
    for code in ("us", "in", "pk"):
        used |= {i for q in read(ROOT / "data" / code / "queries.jsonl") for i in q["relevant"]}
    return used


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--append", action="store_true", help="add questions only for cases that have none yet")
    parser.add_argument("--jurisdictions", nargs="+", choices=list(PLAN), default=list(PLAN))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model, tested = llm(args.model), tested_cases()
    rng = random.Random(SEED)
    train: list[dict] = []
    kept_dev: dict[str, list[dict]] = {}
    if args.append:
        train = read(OUT / "train.jsonl")
        kept_dev = {code: read(OUT / f"dev_{code}.jsonl") for code in PLAN if (OUT / f"dev_{code}.jsonl").exists()}
    done = {i for rows in (train, *kept_dev.values()) for r in rows for i in [r["relevant"]]}
    for code in args.jurisdictions:
        limit, per_train, dev_cases, per_dev = PLAN[code]
        cases = [c for c in read(ROOT / "data" / code / "cases.jsonl") if c["id"] not in tested | done]
        rng.shuffle(cases)
        cases = cases[:limit]
        jobs = []
        for number, case in enumerate(cases):
            split = "dev" if number < dev_cases else "train"
            for _ in range(per_dev if split == "dev" else per_train):
                jobs.append((split, case, extract(case["text"], rng)))

        def ask(job: tuple) -> tuple[str, dict] | None:
            split, case, text = job
            try:
                question = str(model.complete(INSTRUCTIONS, text, SCHEMA).get("question", "")).strip()
            except WriterUnavailable:
                return None
            if problem(question, case["title"]):
                return None
            return split, {"query": question, "relevant": case["id"], "jurisdiction": case["jurisdiction"]}

        rows, seen = {"train": [], "dev": []}, set()
        with ThreadPoolExecutor(args.workers) as workers:
            for number, made in enumerate(workers.map(ask, jobs), 1):
                if made and made[1]["query"].lower() not in seen:
                    seen.add(made[1]["query"].lower())
                    rows[made[0]].append(made[1])
                if number % 500 == 0:
                    print(f"{code}: {number}/{len(jobs)}", flush=True)
        write(f"dev_{code}.jsonl", kept_dev.get(code, []) + rows["dev"])
        train += rows["train"]
        print(
            f"{code}: {len(cases)} cases, {len(rows['train'])} training and {len(rows['dev'])} development questions", flush=True
        )
    write("train.jsonl", train)


if __name__ == "__main__":
    main()
