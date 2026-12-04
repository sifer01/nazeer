"""Interfaces the application layer needs. The data layer implements them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .answers import Draft
from .models import Chunk, Metadata, SearchResult, SourceDocument


class Embedder(Protocol):
    def embed_passages(self, texts: Sequence[str]) -> list[tuple[float, ...]]: ...

    def embed_query(self, text: str) -> tuple[float, ...]: ...


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CaseRepository(Protocol):
    def checksum(self, document_id: str) -> str | None: ...

    def save(self, doc: SourceDocument, meta: Metadata, chunks: Sequence[Chunk], checksum: str) -> None: ...

    def refresh_statistics(self) -> None:
        """Recount words after cases change."""

    def lexical_search(self, query: str, limit: int, jurisdiction: str | None = None) -> list[SearchResult]: ...

    def vector_search(self, embedding: Sequence[float], limit: int, jurisdiction: str | None = None) -> list[SearchResult]: ...

    def closest_passages(self, document_ids: Sequence[str], embedding: Sequence[float], limit: int) -> dict[str, list[str]]:
        """Up to `limit` passages of each case, the closest to the embedding first."""


class AnswerWriter(Protocol):
    def write(self, question: str, passages: Sequence[str]) -> list[Draft]: ...
