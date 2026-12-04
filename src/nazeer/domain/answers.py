"""Rules that decide whether a drafted claim may be shown. Pure, so they are easy to test."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

MIN_QUOTE_WORDS = 4
_DASHES_AND_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


@dataclass(frozen=True)
class Draft:
    """A claim as written by the model. `source` is the 1-based passage number."""

    text: str
    source: int
    quote: str


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_DASHES_AND_QUOTES).casefold()
    return " ".join(text.split())


def problem(draft: Draft, passages: Sequence[str]) -> str | None:
    """Why a claim must be dropped, or None. The quote has to be in the passage it names, word for word."""
    if not draft.text.strip():
        return "empty claim"
    if any(unicodedata.category(c) == "Cs" for c in draft.text + draft.quote):
        return "unreadable characters"
    if not 1 <= draft.source <= len(passages):
        return "cites a passage that was not retrieved"
    quote = normalise(draft.quote).strip(" .\"'")
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return "quote too short"
    passage = normalise(passages[draft.source - 1])
    if not re.search(rf"(?<!\w){re.escape(quote)}(?!\w)", passage):
        return "quote not in the passage"
    missing = set(re.findall(r"\d+", draft.text)) - set(re.findall(r"\d+", passage))
    if missing:
        return "number not in the passage"
    return None
