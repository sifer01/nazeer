-- How many chunks contain each word, so that keyword search can use only a query's rarest words.
CREATE MATERIALIZED VIEW terms AS SELECT word, ndoc FROM ts_stat('SELECT tsv FROM public.chunks');
CREATE UNIQUE INDEX terms_word ON terms (word);
