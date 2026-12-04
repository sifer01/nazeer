"""Build eval/queries.jsonl and eval/answers.jsonl for the demo cases. Case numbers are positions in corpus/cases.jsonl."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cases = [json.loads(x) for x in (ROOT / "corpus/cases.jsonl").read_text(encoding="utf-8").splitlines()]
ids = [c["id"] for c in cases]
# The court's own words: its reasons and order, not the facts, the lower court or the question.
holdings = [c["text"].split("Reasons. ")[1].split("Statutes. ")[0].strip() for c in cases]


def lines(name: str) -> list[list[str]]:
    return [x.split("|") for x in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines()]


def write(name: str, rows: list[dict]) -> None:
    with (ROOT / "eval" / name).open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)


write(
    "queries.jsonl",
    [
        {"query": q.strip(), "relevant": [ids[int(n) - 1] for n in numbers.split(",")], "jurisdiction": "demo"}
        for numbers, q in lines("queries.txt")
    ],
)
# 0 means that no case answers the question. Odd lines are for development, even lines for the reported results.
write(
    "answers.jsonl",
    [
        {
            "question": q.strip(),
            "case": ids[int(n) - 1] if int(n) else None,
            "holding": holdings[int(n) - 1] if int(n) else None,
            "jurisdiction": "demo",
            "split": "test" if i % 2 else "dev",
        }
        for i, (n, q) in enumerate(lines("answers.txt"))
    ],
)

# The same for real US judgments (build_us_corpus.py). No holding is recorded: only the right case is checked.
# Questions come in pairs about one case, so the split keeps a pair together.
write(
    "answers_us.jsonl",
    [
        {
            "question": q.strip(),
            "case": None if case.strip() == "0" else case.strip(),
            "jurisdiction": "us",
            "split": "test" if (i // 2) % 2 else "dev",
        }
        for i, (case, q) in enumerate(lines("answers_us.txt"))
    ],
)
