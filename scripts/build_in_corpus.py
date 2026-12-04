"""Build data/in/cases.jsonl: Supreme Court of India judgments, by year.

    pip install -e ".[corpus]"
    python scripts/build_in_corpus.py                        # 2023, about 400 MB, resumes if interrupted
    python scripts/build_in_corpus.py --years 2018 2019 2023  # several years into one file

Source: "Indian Supreme Court Judgments", https://registry.opendata.aws/indian-supreme-court-judgments (CC-BY-4.0),
which takes them from the eCourts website. The PDFs are read from the archive without unpacking it.
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
import urllib.request
from datetime import datetime
from pathlib import Path

import duckdb
import pymupdf

OUT = Path(__file__).resolve().parent.parent / "data" / "in"
BUCKET = "https://indian-supreme-court-judgments.s3.amazonaws.com"
SOURCE = "https://registry.opendata.aws/indian-supreme-court-judgments"
LICENCE = "CC-BY-4.0, Indian Supreme Court Judgments (AWS Open Data)"
MIN_WORDS = 400
SENSITIVE = re.compile(
    r"(?i)\b(juvenile|child custody|custody of (?:the )?(?:minor|child)|guardian\w*|rape[ds]?|rapist|sexual\w*|sodomy"
    r"|molest\w*|incest|dowry death|dissolution of marriage|maintenance allowance|family court)\b"
)
MAX_SENSITIVE_TERMS = 2
# Page furniture of the printed law report: running heads, page numbers and the margin letters A to H.
NOISE = re.compile(
    r"(?m)^\s*(?:[A-H]|\d{1,4}|SUPREME COURT REPORTS.*|\[\d{4}\].{0,20}S\.C\.R\..{0,10}|Digital Supreme Court Reports)\s*$"
)


def fetch(url: str, path: Path) -> None:
    """Download to path, continuing a partial file."""
    if path.exists():
        return
    partial = path.with_name(path.name + ".part")
    have = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(request, timeout=600) as response, partial.open("ab" if response.status == 206 else "wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    partial.rename(path)


def record(meta: dict, text: str) -> dict | str:
    """A case, or the reason it was left out."""
    text = NOISE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text.split()) < MIN_WORDS:
        return "too short or unreadable"
    if len(SENSITIVE.findall(text)) > MAX_SENSITIVE_TERMS:
        return "sensitive topic"
    identifier = meta["case_id"] or meta["citation"]
    title = " ".join((meta["title"] or "").split()).replace(" versus ", " v. ")
    if not identifier or not title or not meta["decision_date"]:
        return "incomplete metadata"
    return {
        "id": identifier,
        "title": title[:160],
        "court": "Supreme Court of India",
        "decided_on": datetime.strptime(meta["decision_date"], "%d-%m-%Y").date().isoformat(),
        "jurisdiction": "in",
        "source": SOURCE,
        "licence": LICENCE,
        "text": text,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=[2023])
    years = parser.parse_args().years
    cases: dict[str, dict] = {}
    left_out: dict[str, int] = {}
    for year in years:
        raw = OUT / "raw" / str(year)
        raw.mkdir(parents=True, exist_ok=True)
        fetch(f"{BUCKET}/metadata/parquet/year={year}/metadata.parquet", raw / "metadata.parquet")
        fetch(f"{BUCKET}/data/tar/year={year}/english/english.tar", raw / "english.tar")

        rows = duckdb.connect().execute(
            "SELECT path, title, case_id, citation, decision_date FROM read_parquet(?)", [str(raw / "metadata.parquet")]
        )
        names = [d[0] for d in rows.description]
        metadata = {row[0]: dict(zip(names, row, strict=True)) for row in rows.fetchall()}

        with tarfile.open(raw / "english.tar") as archive:
            for member in archive:
                meta = metadata.get(Path(member.name).name.removesuffix("_EN.pdf"))
                if not member.isfile() or meta is None:
                    result: dict | str = "no metadata"
                else:
                    try:
                        with pymupdf.open(stream=archive.extractfile(member).read(), filetype="pdf") as pdf:
                            result = record(meta, "\n".join(page.get_text() for page in pdf))
                    except (pymupdf.FileDataError, ValueError):
                        result = "unreadable file"
                if isinstance(result, str):
                    left_out[result] = left_out.get(result, 0) + 1
                else:
                    cases[result["id"]] = result
        print(year, "done:", len(cases), "cases so far", flush=True)
    with (OUT / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(c) + "\n" for c in sorted(cases.values(), key=lambda c: (c["decided_on"], c["id"])))
    print(len(cases), "cases; left out:", left_out)


if __name__ == "__main__":
    main()
