from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class SourceDocument:
    id: str
    title: str
    court: str
    decided_on: date
    text: str
    jurisdiction: str
    source: str
    licence: str


@dataclass(frozen=True)
class Metadata:
    statutes: tuple[str, ...] = ()
    citations: tuple[str, ...] = ()


@dataclass(frozen=True)
class Chunk:
    document_id: str
    ordinal: int
    text: str
    embedding: tuple[float, ...] = ()


@dataclass(frozen=True)
class SearchResult:
    document_id: str
    title: str
    court: str
    decided_on: date
    jurisdiction: str
    source: str
    passage: str
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
