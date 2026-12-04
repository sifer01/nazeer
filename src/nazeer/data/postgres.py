from __future__ import annotations

from collections.abc import Sequence
from importlib.resources import files

from pgvector import Vector
from psycopg import Connection
from psycopg_pool import ConnectionPool

from nazeer.domain.models import Chunk, Metadata, SearchResult, SourceDocument

# OR the query's rarest words: a natural-language question rarely has every word in one passage, and its common words
# match most of the corpus. Words not counted yet come last, so made-up words cannot crowd out real ones.
MAX_TERMS = 8
RAREST = """
SELECT string_agg('''' || replace(replace(word, '\\', '\\\\'), '''', '''''') || '''', ' | ') FROM (
    SELECT w.word FROM unnest(tsvector_to_array(to_tsvector('english', %(query)s))) AS w(word)
    LEFT JOIN terms t USING (word) ORDER BY t.ndoc NULLS LAST, w.word LIMIT %(terms)s
) rarest
"""

LEXICAL = """
WITH scored AS (
    SELECT c.document_id, c.ordinal, ts_rank(c.tsv, %(tsq)s::tsquery, 1)::float8 AS score
    FROM chunks c
    WHERE c.tsv @@ %(tsq)s::tsquery AND (%(jurisdiction)s::text IS NULL OR c.jurisdiction = %(jurisdiction)s)
),
hits AS (
    SELECT DISTINCT ON (document_id) * FROM scored ORDER BY document_id, score DESC, ordinal
)
SELECT d.id, d.title, d.court, d.decided_on, d.jurisdiction, d.source, c.body, h.score
FROM (SELECT * FROM hits ORDER BY score DESC, document_id LIMIT %(limit)s) h
JOIN documents d ON d.id = h.document_id
JOIN chunks c ON c.document_id = h.document_id AND c.ordinal = h.ordinal
ORDER BY h.score DESC, d.id
"""

# Over-fetch chunks so that several from one case still leave enough distinct cases.
VECTOR = """
WITH near AS (
    SELECT document_id, body, embedding <=> %(vec)s::vector AS distance
    FROM chunks WHERE %(jurisdiction)s::text IS NULL OR jurisdiction = %(jurisdiction)s
    ORDER BY embedding <=> %(vec)s::vector LIMIT %(chunks)s
), hits AS (
    SELECT DISTINCT ON (document_id) document_id, body, distance FROM near ORDER BY document_id, distance
)
SELECT d.id, d.title, d.court, d.decided_on, d.jurisdiction, d.source, h.body, 1 - h.distance
FROM hits h JOIN documents d ON d.id = h.document_id
ORDER BY h.distance, d.id LIMIT %(limit)s
"""


PASSAGES = """
SELECT document_id, body FROM (
    SELECT document_id, body, ordinal,
           row_number() OVER (PARTITION BY document_id ORDER BY embedding <=> %(vec)s::vector, ordinal) AS place
    FROM chunks WHERE document_id = ANY(%(ids)s)
) ranked
WHERE place <= %(limit)s ORDER BY document_id, place
"""


def migrate(conn: Connection) -> list[str]:
    """Apply pending migrations in name order, all or nothing."""
    applied = []
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(727001)")
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY)")
        done = {r[0] for r in conn.execute("SELECT name FROM schema_migrations")}
        for path in sorted(files("nazeer.data").joinpath("migrations").iterdir(), key=lambda p: p.name):
            if path.name.endswith(".sql") and path.name not in done:
                conn.execute(path.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_migrations VALUES (%s)", (path.name,))
                applied.append(path.name)
    return applied


class PostgresCaseRepository:
    def __init__(self, pool: ConnectionPool):
        self.pool = pool

    def checksum(self, document_id: str) -> str | None:
        with self.pool.connection() as conn:
            row = conn.execute("SELECT checksum FROM documents WHERE id = %s", (document_id,)).fetchone()
        return row[0] if row else None

    def save(self, doc: SourceDocument, meta: Metadata, chunks: Sequence[Chunk], checksum: str) -> None:
        refs = [(doc.id, "statute", v) for v in meta.statutes] + [(doc.id, "citation", v) for v in meta.citations]
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id = %s", (doc.id,))
            cur.execute(
                "INSERT INTO documents (id, title, court, decided_on, checksum, jurisdiction, source, licence) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (doc.id, doc.title, doc.court, doc.decided_on, checksum, doc.jurisdiction, doc.source, doc.licence),
            )
            cur.executemany("INSERT INTO document_references VALUES (%s, %s, %s)", refs)
            cur.executemany(
                "INSERT INTO chunks (document_id, ordinal, body, embedding, jurisdiction) VALUES (%s, %s, %s, %s::vector, %s)",
                [(c.document_id, c.ordinal, c.text, Vector(list(c.embedding)).to_text(), doc.jurisdiction) for c in chunks],
            )

    def refresh_statistics(self) -> None:
        with self.pool.connection() as conn:
            conn.execute("REFRESH MATERIALIZED VIEW terms")
            conn.execute("ANALYZE chunks, terms")

    def lexical_search(self, query: str, limit: int, jurisdiction: str | None = None) -> list[SearchResult]:
        with self.pool.connection() as conn:
            (tsq,) = conn.execute(RAREST, {"query": query, "terms": MAX_TERMS}).fetchone()
        return self._search(LEXICAL, {"tsq": tsq, "limit": limit, "jurisdiction": jurisdiction}) if tsq else []

    def vector_search(self, embedding: Sequence[float], limit: int, jurisdiction: str | None = None) -> list[SearchResult]:
        vec = Vector(list(embedding)).to_text()
        # A case has many passages, so fetch far more passages than the cases wanted.
        return self._search(VECTOR, {"vec": vec, "limit": limit, "chunks": min(limit * 20, 1000), "jurisdiction": jurisdiction})

    def closest_passages(self, document_ids: Sequence[str], embedding: Sequence[float], limit: int) -> dict[str, list[str]]:
        params = {"ids": list(document_ids), "vec": Vector(list(embedding)).to_text(), "limit": limit}
        found: dict[str, list[str]] = {}
        with self.pool.connection() as conn:
            for document_id, body in conn.execute(PASSAGES, params):
                found.setdefault(document_id, []).append(body)
        return found

    def _search(self, sql: str, params: dict) -> list[SearchResult]:
        with self.pool.connection() as conn, conn.transaction():
            # Chosen by comparing with exact search on about 244,000 passages. A jurisdiction filter discards most of the
            # nearest neighbours, so the index has to keep scanning, with room to do it. The query re-sorts the results.
            conn.execute("SET LOCAL hnsw.ef_search = 1000")
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            conn.execute("SET LOCAL hnsw.max_scan_tuples = 100000")
            conn.execute("SET LOCAL hnsw.scan_mem_multiplier = 4")
            # A shared generic plan cannot see how common the words are.
            rows = conn.execute(sql, params, prepare=False).fetchall()
        return [SearchResult(*row) for row in rows]
