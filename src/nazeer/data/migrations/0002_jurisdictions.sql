-- Existing rows can only be the fictional demo cases; re-ingesting refreshes them.
ALTER TABLE documents
    ADD COLUMN jurisdiction text NOT NULL DEFAULT 'demo',
    ADD COLUMN source text NOT NULL DEFAULT '',
    ADD COLUMN licence text NOT NULL DEFAULT '';
ALTER TABLE documents
    ALTER COLUMN jurisdiction DROP DEFAULT,
    ALTER COLUMN source DROP DEFAULT,
    ALTER COLUMN licence DROP DEFAULT;

-- Copied onto chunks so that a vector search can filter without a join.
ALTER TABLE chunks ADD COLUMN jurisdiction text;
UPDATE chunks c SET jurisdiction = d.jurisdiction FROM documents d WHERE d.id = c.document_id;
ALTER TABLE chunks ALTER COLUMN jurisdiction SET NOT NULL;

CREATE INDEX chunks_jurisdiction ON chunks (jurisdiction);
