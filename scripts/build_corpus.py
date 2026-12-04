"""Turn corpus/cases.txt (fictional) into corpus/cases.jsonl.

Tags, Q&A and the editorial lesson are left out, so search sees only the judgment.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "corpus"
COURTS = ["Superior Court of Norvabad", "Zelkot Appellate Bench", "Tarvand High Tribunal", "Mehrun Review Court"]

cases: list[dict] = []
for line in (ROOT / "cases.txt").read_text(encoding="utf-8").splitlines():
    if line.startswith("@"):
        number, area, party, versus, dated, outcome = [p.strip() for p in line[1:].split("|")]
        cases.append(dict(number=int(number), area=area, party=party, versus=versus, dated=dated, outcome=outcome))
    elif ":" in line and not line.startswith("#"):
        key, value = line.split(":", 1)
        cases[-1][key] = value.strip()


def cite(case: dict) -> str:
    return f"SYN {case['dated'][:4]} {case['number'] - 900000 + 100}"


with (ROOT / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as out:
    for i, c in enumerate(cases):
        earlier = cases[i - 1] if i and cases[i - 1]["area"] == c["area"] else None
        text = "\n\n".join(
            [
                "FICTIONAL SAMPLE - NOT A REAL JUDGMENT",
                c["facts"],
                f"Proceedings below. {c['lower']}",
                f"Question. {c['issue']}",
                f"Reasons. {c['reason']}" + (f" Compare {cite(earlier)}." if earlier else ""),
                f"Order. {c['order']}",
                f"Statutes. {c['statutes']}.",
            ]
        )
        record = {
            "id": cite(c),
            "title": f"{c['party']} v. {c['versus']}",
            "court": COURTS[c["number"] % 4] + " (fictional)",
            "decided_on": c["dated"],
            "jurisdiction": "demo",
            "source": "corpus/cases.txt",
            "licence": "Fictional, written for this project",
            "text": text,
        }
        out.write(json.dumps(record) + "\n")
print(len(cases), "fictional cases")
