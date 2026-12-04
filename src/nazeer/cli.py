from __future__ import annotations

import argparse
import json
from pathlib import Path

from nazeer.application.evaluate import evaluate
from nazeer.application.evaluate_answers import Judge, evaluate_answers
from nazeer.bootstrap import Container, llm
from nazeer.data.postgres import migrate
from nazeer.data.writers import llm_judge


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(prog="nazeer")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate")
    commands.add_parser("ingest").add_argument("path", type=Path)
    commands.add_parser("evaluate").add_argument("path", type=Path)
    answers = commands.add_parser("evaluate-answers")
    answers.add_argument("path", type=Path)
    answers.add_argument("--split", choices=["dev", "test"])
    answers.add_argument("--judge", help="model that checks each claim; use a different one from NAZEER_LLM_MODEL")
    answers.add_argument("--details", type=Path, help="write every question, claim and verdict here")
    args = parser.parse_args()
    container = Container()
    try:
        if args.command == "migrate":
            with container.pool.connection() as conn:
                print(migrate(conn) or "up to date")
        elif args.command == "ingest":
            print(container.ingest.run(read_jsonl(args.path)))
        elif args.command == "evaluate":
            table = evaluate(container.search, read_jsonl(args.path))
            columns = list(next(iter(table.values())))
            print("| mode | " + " | ".join(columns) + " |")
            print("|---|" + "---:|" * len(columns))
            for mode, row in table.items():
                cells = [f"{row[c]:.0f}" if c.endswith("ms") else f"{row[c]:.3f}" for c in columns]
                print(f"| {mode} | " + " | ".join(cells) + " |")
        else:
            rows = [r for r in read_jsonl(args.path) if not args.split or r.get("split") == args.split]
            judge: Judge | None = llm_judge(llm(args.judge)) if args.judge else None
            details, summary = evaluate_answers(container.answer, rows, judge)
            if args.details:
                with args.details.open("w", encoding="utf-8", newline="\n") as out:
                    out.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in details)
            print("| measure | result | 95% interval |\n|---|---:|---:|")
            for name, value in summary.items():
                if isinstance(value, tuple):
                    k, n, low, high = value
                    print(f"| {name} | {k}/{n} ({k / n:.1%}) | {low:.1%}-{high:.1%} |")
                else:
                    print(f"| {name} | {value:.0f} | |")
    finally:
        container.close()


if __name__ == "__main__":
    main()
