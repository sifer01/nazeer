"""What differs between jurisdictions. Adding one means adding a profile here."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from .models import Metadata

NAME = r"(?:[A-Z][\w'-]*|\([A-Z][\w' -]*\))"
# "Contract Act 1872", "Code of Criminal Procedure 1898": the style shared by Pakistan and other common-law countries.
COMMONWEALTH_STATUTES = re.compile(
    rf"(?<![\w(])(?:(?!The |Under |Section )({NAME}(?:\s+(?:of|and|{NAME}))*?"
    rf",?\s+(?:Act|Ordinance|Code|Order|Rules),?\s+(?:of\s+)?\d{{4}})"
    r"|(Code of (?:Criminal|Civil) Procedure,? (?:\(?Act V of )?\d{4}|(?:Pakistan )?Penal Code,? \d{4}"
    r"|Constitution(?: of (?:the )?Islamic Republic of Pakistan)?,? \d{4}))"
)
US_STATUTES = re.compile(r"\b\d+ U\. ?S\. ?C\. ?(?:A\. ?)?§§? ?\d+[a-z]{0,2}(?:-\d+)?")
US_CITATIONS = re.compile(r"\b\d{1,3} U\. ?S\. \d{1,4}\b")
PK_CITATIONS = re.compile(
    r"\b(?:PLD \d{4} (?:SC|FSC|FCC|Supreme Court|Lahore|Karachi|Sindh|Peshawar|Quetta|Balochistan|Islamabad) \d+"
    r"|\d{4} (?:SCMR|CLC|YLR|MLD|PTD|CLD|PLC ?\(C\.? ?S\.?\)|PLC|P\.? ?Cr\.? ?L\.? ?J\.?) \d+)\b"
)
DEMO_CITATIONS = re.compile(r"\bSYN \d{4} \d+\b")
IN_CITATIONS = re.compile(
    r"\(\d{4}\) \d{1,2} (?:SCC|S\.C\.C\.) \d{1,4}\b"
    r"|\[\d{4}\] (?:Supp\.? )?(?:\(?\d{1,2}\)? )?(?:SCR|S\.C\.R\.) \d{1,4}\b"
    r"|\bAIR \d{4} (?:SC|S\.C\.) \d{1,5}\b"
    r"|\b\d{4} INSC \d{1,5}\b"
)


def _us_spacing(value: str) -> str:
    """'42 U. S. C. § 1983' and '42 U.S.C. §1983' become one value."""
    value = re.sub(r"U\. ?S\. ?C\. ?(?:A\. ?)?", "U.S.C. ", value)
    value = re.sub(r"U\. ?S\. (?=\d)", "U.S. ", value)
    return re.sub(r"(§+) ?", r"\1 ", value)


def _plain_year(value: str) -> str:
    """'Contract Act, 1872' and 'Contract Act of 1872' become 'Contract Act 1872'."""
    value = re.sub(r",? (?:of )?(?=\d{4}$)", " ", value)
    value = re.sub(r"^Constitution of .* (?=\d{4}$)", "Constitution ", value)
    return value.replace("Pakistan Penal Code", "Penal Code")


def _pk_names(value: str) -> str:
    """One spelling for each reporter: 'PLD 2016 Supreme Court 808' and 'PLD 2016 SC 808' are the same citation."""
    value = re.sub(r"(?<=^PLD \d{4} )Supreme Court", "SC", value)
    value = re.sub(r"P\.? ?Cr\.? ?L\.? ?J\.?", "PCrLJ", value)
    return _plain_year(re.sub(r"PLC ?\(C\.? ?S\.?\)", "PLC (CS)", value))


def _in_names(value: str) -> str:
    """'(2019) 5 S.C.C. 1' and '(2019) 5 SCC 1' are one citation; statutes get the plain year."""
    value = value.replace("S.C.C.", "SCC").replace("S.C.R.", "SCR").replace("S.C.", "SC")
    return _plain_year(value)


@dataclass(frozen=True)
class Jurisdiction:
    code: str
    name: str
    statutes: re.Pattern[str]
    citations: re.Pattern[str]
    normalise: Callable[[str], str] = lambda value: value
    notice: str = ""

    def extract(self, text: str) -> Metadata:
        flat = " ".join(text.split())

        def find(pattern: re.Pattern[str]) -> tuple[str, ...]:
            return tuple(sorted({self.normalise(m.group()) for m in pattern.finditer(flat)}))

        return Metadata(find(self.statutes), find(self.citations))


JURISDICTIONS = {
    j.code: j
    for j in (
        Jurisdiction("us", "United States", US_STATUTES, US_CITATIONS, _us_spacing),
        Jurisdiction("pk", "Pakistan", COMMONWEALTH_STATUTES, PK_CITATIONS, _pk_names),
        Jurisdiction("in", "India", COMMONWEALTH_STATUTES, IN_CITATIONS, _in_names),
        Jurisdiction("demo", "Fictional demo", COMMONWEALTH_STATUTES, DEMO_CITATIONS, notice="Demo cases are fictional."),
    )
}
