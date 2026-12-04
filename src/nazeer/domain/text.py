"""Pure text steps of the ingestion pipeline."""

from __future__ import annotations

import html
import re
import unicodedata

STAR = re.compile(r"\*(\d+)")


def strip_page_markers(text: str) -> str:
    """Remove the page numbers that law reports print inside the text, such as "*149" or "[12]".

    Many are glued to a word ("de*149fendant"). A star and a number can also be a real citation to an old book
    ("Kent's Com. *26"), so in doubtful places it is removed only if a neighbouring page is also marked.
    """

    def certain(m: re.Match) -> bool:
        before, after = text[m.start() - 1 : m.start()], text[m.end() : m.end() + 1]
        standalone = (not before or before.isspace()) and after.isspace()
        return len(m[1]) <= 4 and (standalone or before.isalpha() or before == "]" or after.isalpha())

    pages = {int(m[1]) for m in STAR.finditer(text) if certain(m)}

    def replace(m: re.Match) -> str:
        if certain(m):
            return ""
        # The digits may run into a following year or volume: "*5541920" is page 554, then 1920.
        for size in range(min(len(m[1]), 4), 0, -1):
            page = int(m[1][:size])
            if pages & {page - 2, page - 1, page + 1, page + 2}:
                pages.add(page)
                return m[1][size:]
        return m[0]

    text = STAR.sub(replace, text)
    return re.sub(r"(?<!\S)\[\d{1,4}\](?=\s)", "", text)


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("\r\n", "\n")
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c)[0] != "C")
    text = strip_page_markers(text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r" ?\n ?", "\n", re.sub(r"\n{3,}", "\n\n", text)).strip()


def chunk(text: str, max_words: int = 180, overlap: int = 30) -> list[str]:
    """Pack paragraphs up to max_words. Long paragraphs are windowed with overlap."""
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be at least 0 and smaller than max_words")
    chunks: list[str] = []
    pending: list[str] = []
    count = 0

    def flush() -> None:
        nonlocal pending, count
        if pending:
            chunks.append("\n\n".join(pending))
        pending, count = [], 0

    for paragraph in filter(None, (p.strip() for p in text.split("\n\n"))):
        words = paragraph.split()
        if len(words) > max_words:
            flush()
            start = 0
            while True:
                chunks.append(" ".join(words[start : start + max_words]))
                if start + max_words >= len(words):
                    break
                start += max_words - overlap
            continue
        if count + len(words) > max_words:
            flush()
        pending.append(paragraph)
        count += len(words)
    flush()
    return chunks
