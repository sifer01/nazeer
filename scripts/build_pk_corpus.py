"""Build data/pk/cases.jsonl from judgment PDFs downloaded by hand from official Pakistani court sites.

    pip install -e ".[corpus]"
    python scripts/build_pk_corpus.py path/to/folder-of-pdfs path/to/supreme-court.parquet

The parquet form reads https://huggingface.co/datasets/Ibtehaj10/supreme-court-of-pak-judgments (marked MIT).

Reads the folder without changing it. Writes cases.jsonl, manifest.csv (what was kept) and left_out.csv (what was
not, and why) to data/pk, which Git ignores. data/pk/overrides.json can correct a title or date:
{"file.pdf": {"title": "A v. B", "decided_on": "2026-01-31"}}
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import date
from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parent.parent / "data" / "pk"
COURTS = {
    "SCP": (
        "Supreme Court of Pakistan",
        "SUPREME COURT OF PAKISTAN",
        "https://huggingface.co/datasets/Ibtehaj10/supreme-court-of-pak-judgments",
    ),
    "FCC": ("Federal Constitutional Court of Pakistan", "FEDERAL CONSTITUTIONAL COURT", "https://www.fccp.gov.pk/judgments"),
    "BHC": ("High Court of Balochistan", "HIGH COURT OF BALOCHISTAN", "https://portal.bhc.gov.pk/judgments"),
    "IHC": ("Islamabad High Court", "ISLAMABAD HIGH COURT", "https://mis.ihc.gov.pk/"),
    "PHC": (
        "Peshawar High Court",
        "PESHAWAR HIGH COURT",
        "https://www.peshawarhighcourt.gov.pk/PHCCMS/reportedJudgments.php",
    ),
}
LICENCE = "Court judgment; Copyright Ordinance 1962 (Pakistan) s.57(1)(q)(ii). Local use, not redistributed"
MIN_WORDS = 400
MIN_READABLE = 0.60  # share of common words, relative to ordinary English; party lists lower it
NOISE = re.compile(r"(?im)^\s*(only for viewing purpose\.?.*|contact office for certified copy\.?|[-\[(: ]*\d{1,3}[-\]): ]*)\s*$")
SENSITIVE = re.compile(
    r"(?i)\b(juvenile|child custody|custody of (?:the )?(?:minor|child)|guardian\w*|rape[ds]?|rapist|sexual\w*|zina|sodomy"
    r"|blasphem\w*|dissolution of marriage|dower|maintenance allowance|family court)\b"
)
MAX_SENSITIVE_TERMS = 2
MONTHS = "january february march april may june july august september october november december".split()
DATE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b|\b(\d{1,2})(?:st|nd|rd|th)? ([A-Z][a-z]+),? (\d{4})\b")
ANNOUNCED = re.compile(r"(?i)announced(?: in (?:the )?open court)?(?:\s*on|\s*dt)?")
HEARING = re.compile(r"(?i)dates? of (?:hearing|short order|decision|announcement)")
SIGNED = re.compile(r"(?i)\b(?:islamabad|dated|quetta|peshawar|karachi)\b[,:]?")
CASE_NO = re.compile(
    r"(?i)\b((?:F\.?C\.?P\.?L\.?A|F\.?C\.?R\.?P|C\.?P\.?L\.?A|C\.?R\.?P|C\.?M\.?A"
    r"|Civil Miscl?\.? Appeal|Civil Appeal|Civil Revision"
    r"|Criminal Appeal|Crl?\.? ?A(?:ppeal)?|Cr\.? ?R|C\.? ?R|C\.? ?A|R\.?F\.?A|I\.?C\.?A|W\.? ?P|C\.? ?P|Writ Petition"
    r"|Const\w* Petition|Company Original|Cr: ?Misc: ?B\.?A|Review|F\.?A\.?O|Institution)\.?)\s*\(?(?:Nos?\.?|#)?\s*[:.]?\s*"
    r"([\dA-Z][\w ,&/().-]{0,24}?(?:/| of )\s?\d{4})"
)
COMMON = set("the of and to in is that was by for on as with be this it not has been which or from an are at have court".split())


def read(path: Path) -> str:
    with pymupdf.open(path) as pdf:
        return "\n".join(page.get_text() for page in pdf)


def readable(text: str) -> float:
    """Rough OCR check: share of common words relative to ordinary English (about 35%)."""
    words = re.findall(r"[a-z]+", text.lower())
    return min(1.0, sum(w in COMMON for w in words) / max(1, len(words)) / 0.30)


def documents(source: Path):
    """(file name, text) for every judgment in a folder of PDFs or in the Supreme Court parquet file."""
    if source.suffix != ".parquet":
        for pdf in sorted(source.glob("*.pdf")):
            try:
                yield pdf.name, read(pdf)
            except (pymupdf.FileDataError, ValueError):
                yield pdf.name, ""
        return
    import duckdb

    rows = duckdb.connect().execute("SELECT case_details, text FROM read_parquet(?)", [str(source)]).fetchall()
    for details, text in sorted(rows):
        found = re.search(r"'id': '([^']+)'", details or "")
        if found:
            yield found[1], text or ""


def court_of(text: str) -> str | None:
    head = " ".join(text[:1500].upper().split())
    found = [(head.index(key), code) for code, (_, key, _) in COURTS.items() if key in head]
    return min(found)[1] if found else None


def dates(text: str) -> list[date]:
    out = []
    for m in DATE.finditer(text):
        try:
            if m[1]:
                out.append(date(int(m[3]), int(m[2]), int(m[1])))
            elif m[5].lower() in MONTHS:
                out.append(date(int(m[6]), MONTHS.index(m[5].lower()) + 1, int(m[4])))
        except ValueError:
            continue
    return out


def decided(text: str) -> date | None:
    """Announcement date if given, else the hearing date in the heading, else the date by the signature."""
    for part, label in ((text[-400:], ANNOUNCED), (text[:3000], ANNOUNCED), (text[:6000], HEARING), (text[-500:], SIGNED)):
        for m in label.finditer(part):
            if found := dates(" ".join(part[m.end() : m.end() + 60].split())):
                return found[0]
    tail = dates(text[-300:])
    return tail[-1] if tail else None


def title_of(text: str) -> str | None:
    head = text[:3500]
    versus = re.search(r"(?im)(?:^|\s)(?:v\s?e\s?r\s?s\s?u\s?s|vs?)\.?(?=\s|$)", head)
    if not versus:
        return None
    before = [x.strip() for x in head[: versus.start()].splitlines() if x.strip()]
    after = [x.strip() for x in head[versus.end() :].splitlines() if x.strip()]
    stop = re.compile(r"(?i)\d{4}|\]|jurisdiction|department|present|court|petition no|appeal no|^\(?s?\)?$|no\.")
    left: list[str] = []
    for line in reversed(before):
        if stop.search(line) and not re.search(r"(?i)others?|petitioner", line):
            break
        left.insert(0, line)
        if len(left) == 4:
            break
    right = []
    for line in after[:4]:
        if re.search(
            r"(?i)^(for |present|petitioner|appellant|respondents? by|date|j ?u ?d ?g|order|research|s\. ?no|crim|const)", line
        ):
            break
        right.append(line)
        if re.search(r"(?i)respondent|others|another|etc", line):
            break

    def tidy(lines: list[str]) -> str:
        s = " ".join(lines)
        s = re.sub(r"(?i)\(?in (?:both|all)(?: the)? (?:cases|petitions)\)?", " ", s)
        s = re.sub(r"(?i)\(?\b(?:petitioner|respondent|appellant|applicant)s?(?:\s?\(s\)|\s?/s)?\)?", " ", s)
        return re.sub(r"\s+", " ", re.sub(r"[.……_=*]{2,}|�+", " ", s)).strip(" .,-:()…")

    a, b = tidy(left), tidy(right)
    return f"{a} v. {b}"[:160] if len(a) > 2 and len(b) > 2 else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path, nargs="+", help="folders of PDFs, or the parquet file")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "overrides.json"
    overrides = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    kept, left_out, seen, ids = [], [], {}, set()
    found_in = ((name, raw, source.suffix == ".parquet") for source in args.sources for name, raw in documents(source))
    for name, raw, supreme in found_in:
        text = NOISE.sub("", raw)
        fingerprint = hashlib.sha256(re.sub(r"\W+", "", text).lower().encode()).hexdigest()
        fix = overrides.get(name, {})
        words, quality = len(text.split()), readable(text)
        code = fix.get("court") or ("SCP" if supreme else court_of(text))
        reason = None
        if words < MIN_WORDS:
            reason = f"too short ({words} words)"
        elif fingerprint in seen:
            reason = f"duplicate of {seen[fingerprint]}"
        elif fix.get("skip"):
            reason = fix["skip"]
        elif quality < MIN_READABLE:
            reason = f"unreadable scan ({quality:.2f})"
        elif len(SENSITIVE.findall(text)) > MAX_SENSITIVE_TERMS:
            reason = "sensitive topic"
        elif not code:
            reason = "court not recognised"
        seen.setdefault(fingerprint, name)
        if reason:
            left_out.append({"file": name, "reason": reason})
            continue
        stem = Path(name).stem.replace("_", " of ")
        title = fix.get("title") or title_of(text)
        if not title and supreme:
            title = stem
        day = date.fromisoformat(fix["decided_on"]) if "decided_on" in fix else decided(text)
        number = CASE_NO.search(text[:2500])
        case_no = (
            fix.get("case_no")
            or (stem if supreme else None)
            or (" ".join(f"{number[1]} {number[2]}".split()) if number else Path(name).stem[:24])
        )
        filed = re.findall(r"\d{4}", case_no)
        if day and filed and day.year < int(filed[-1]):
            day = None  # picked up a date from the judgment under appeal
        if not title or not day:
            left_out.append({"file": name, "reason": "needs an override: " + ("title" if not title else "date")})
            continue
        identifier = f"{code} {case_no}"
        while identifier in ids:
            identifier += " (2)"
        ids.add(identifier)
        reporting = re.search(r"(?i)\b(not )?approved for reporting", text[-2500:])
        status = "" if not reporting else "not approved for reporting" if reporting[1] else "approved for reporting"
        court, _, site = COURTS[code]
        kept.append(
            {
                "row": {"file": name, "id": identifier, "title": title, "decided_on": day.isoformat(), "words": words}
                | {"readable": f"{quality:.2f}", "reporting": status, "source": site},
                "case": {"id": identifier, "title": title, "court": court, "decided_on": day.isoformat(), "jurisdiction": "pk"}
                | {"source": site, "licence": LICENCE, "text": text},
            }
        )
    kept.sort(key=lambda k: (k["case"]["court"], k["case"]["decided_on"], k["case"]["id"]))
    with (out_dir / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(k["case"], ensure_ascii=False) + "\n" for k in kept)
    for name, rows in (("manifest.csv", [k["row"] for k in kept]), ("left_out.csv", left_out)):
        with (out_dir / name).open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]) if rows else ["file"])
            writer.writeheader()
            writer.writerows(rows)
    print(f"kept {len(kept)}, left out {len(left_out)}")


if __name__ == "__main__":
    main()
