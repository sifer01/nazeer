"""Ingestion: validate, clean, chunk, extract metadata, embed, store. Re-running is safe."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date

from nazeer.domain.jurisdictions import JURISDICTIONS
from nazeer.domain.models import Chunk, SourceDocument
from nazeer.domain.ports import CaseRepository, Embedder
from nazeer.domain.text import chunk, clean

# Bump when cleaning, chunking, metadata or the embedding model changes, so stored cases are rebuilt.
PIPELINE_VERSION = "4"


class InvalidDocument(ValueError):
    pass


@dataclass
class IngestReport:
    stored: int = 0
    unchanged: int = 0
    rejected: list[str] = field(default_factory=list)


def validate(raw: Mapping) -> SourceDocument:
    for key in ("id", "title", "court", "decided_on", "text", "jurisdiction", "source", "licence"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise InvalidDocument(f"missing or empty field: {key}")
    try:
        decided = date.fromisoformat(raw["decided_on"])
    except ValueError as exc:
        raise InvalidDocument("decided_on is not an ISO date") from exc
    if raw["jurisdiction"] not in JURISDICTIONS:
        raise InvalidDocument(f"unknown jurisdiction: {raw['jurisdiction']}")
    return SourceDocument(
        raw["id"], raw["title"], raw["court"], decided, raw["text"], raw["jurisdiction"], raw["source"], raw["licence"]
    )


class IngestService:
    def __init__(self, repository: CaseRepository, embedder: Embedder):
        self.repository, self.embedder = repository, embedder

    def run(self, records: Iterable[Mapping]) -> IngestReport:
        report = IngestReport()
        for number, raw in enumerate(records, 1):
            try:
                doc = validate(raw)
                doc = replace(doc, text=clean(doc.text))
                if not doc.text:
                    raise InvalidDocument("text is empty after cleaning")
            except InvalidDocument as exc:
                report.rejected.append(f"record {number}: {exc}")
                continue
            fields = (doc.title, doc.court, doc.decided_on.isoformat(), doc.text, doc.jurisdiction, doc.source, doc.licence)
            payload = "\x1f".join((PIPELINE_VERSION, *fields))
            checksum = hashlib.sha256(payload.encode()).hexdigest()
            if self.repository.checksum(doc.id) == checksum:
                report.unchanged += 1
                continue
            texts = chunk(doc.text)
            vectors = self.embedder.embed_passages(texts)
            chunks = [Chunk(doc.id, i, t, v) for i, (t, v) in enumerate(zip(texts, vectors, strict=True))]
            self.repository.save(doc, JURISDICTIONS[doc.jurisdiction].extract(doc.text), chunks, checksum)
            report.stored += 1
        if report.stored:
            self.repository.refresh_statistics()
        return report
