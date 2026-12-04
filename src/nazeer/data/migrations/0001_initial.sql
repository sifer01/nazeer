CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id          text PRIMARY KEY,
    title       text NOT NULL,
    court       text NOT NULL,
    decided_on  date NOT NULL,
    checksum    text NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE document_references (
    document_id text NOT NULL REFERENCES documents ON DELETE CASCADE,
    kind        text NOT NULL CHECK (kind IN ('statute', 'citation')),
    value       text NOT NULL,
    PRIMARY KEY (document_id, kind, value)
);

CREATE TABLE chunks (
    document_id text NOT NULL REFERENCES documents ON DELETE CASCADE,
    ordinal     integer NOT NULL,
    body        text NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED,
    embedding   vector(384) NOT NULL,
    PRIMARY KEY (document_id, ordinal)
);

CREATE INDEX chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
