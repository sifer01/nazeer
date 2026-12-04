"""Build data/us/cases.jsonl: US Supreme Court opinions from Harvard's COLD Cases (CC0-1.0).

    pip install -e ".[corpus]"
    python scripts/build_us_corpus.py            # 10 of 32 shards, about 1.1 GB each, read remotely

The shards are split by id, so a fixed set of them is a reproducible sample. Finished shards are cached.
Source: https://huggingface.co/datasets/harvard-lil/cold-cases
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import duckdb

OUT = Path(__file__).resolve().parent.parent / "data" / "us"
URL = (
    "https://huggingface.co/datasets/harvard-lil/cold-cases/resolve/main/"
    "part-{:05d}-bd7b5d85-e1bd-440b-8817-95ec234884f3-c000.gz.parquet"
)
LICENCE = "CC0-1.0"
MAIN_OPINIONS = ("010combined", "015unamimous", "020lead", "025plurality")
MIN_CHARS = 3000
# Leave out topics where naming people does most harm. This is a keyword screen, so it is approximate.
SENSITIVE_NAME = re.compile(r"(?i)^(in re|ex parte|matter of)\b|adoption|guardianship|\b[A-Z]\. ?[A-Z]\.(?= |,|$)")
SENSITIVE_TEXT = re.compile(
    r"(?i)\b(juvenile|delinquen\w+|child custody|parental rights|"
    r"rape[ds]?|rapist|sexual\w*|molest\w*|incest|obscen\w+|abortion\w*)\b"
)
MAX_SENSITIVE_TERMS = 2

QUERY = """
SELECT id, case_name, date_filed, citations, opinions
FROM read_parquet(?)
WHERE court_full_name = 'Supreme Court of the United States' AND precedential_status = 'Published'
  AND date_filed >= DATE '1925-01-01' AND citation_count >= 5
ORDER BY id
"""


def convert(row: tuple) -> dict | str:
    """Return a record, or the reason it was left out."""
    number, name, decided, citations, opinions = row
    us = [c for c in citations or [] if re.fullmatch(r"\d+ U\.S\. \d+", c)]
    if not name or not us:
        return "no U.S. citation"
    chosen = [o for o in opinions or [] if o["type"] in MAIN_OPINIONS] or opinions or []
    text = "\n\n".join(o["opinion_text"] for o in chosen if o["opinion_text"])
    if len(text) < MIN_CHARS:
        return "too short"
    if SENSITIVE_NAME.search(name) or len(SENSITIVE_TEXT.findall(text)) > MAX_SENSITIVE_TERMS:
        return "sensitive topic"
    return {
        "id": us[0],
        "title": name,
        "court": "Supreme Court of the United States",
        "decided_on": decided.isoformat(),
        "jurisdiction": "us",
        "source": f"https://www.courtlistener.com/opinion/{number}/",
        "licence": LICENCE,
        "text": text,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=10)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("INSTALL httpfs; LOAD httpfs; SET http_timeout=600000; SET http_retries=6")
    left_out: dict[str, int] = {}
    seen: dict[str, dict] = {}
    for shard in range(args.shards):
        cache = OUT / f"shard-{shard:02d}.jsonl"
        if not cache.exists():
            rows = db.execute(QUERY, [URL.format(shard)])
            names = [d[0] for d in rows.description]
            assert names == ["id", "case_name", "date_filed", "citations", "opinions"]
            partial = cache.with_suffix(".tmp")
            with partial.open("w", encoding="utf-8", newline="\n") as out:
                for row in rows.fetchall():
                    out.write(json.dumps(convert(row)) + "\n")
            partial.rename(cache)
        for line in cache.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if isinstance(item, str):
                left_out[item] = left_out.get(item, 0) + 1
            elif item["id"] in seen:
                left_out["duplicate citation"] = left_out.get("duplicate citation", 0) + 1
            else:
                seen[item["id"]] = item
        print(f"shard {shard}: {len(seen)} cases so far", flush=True)
    with (OUT / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for item in sorted(seen.values(), key=lambda r: (r["decided_on"], r["id"])):
            out.write(json.dumps(item) + "\n")
    print(len(seen), "cases; left out:", left_out)


if __name__ == "__main__":
    main()
