# Design

## Layers

```mermaid
flowchart TB
  API[api: FastAPI] --> APP[application: ingest, search, answer, evaluate]
  APP --> DOM[domain: text, fusion, metrics, ports]
  DATA[data: PostgreSQL, local models, answer writers] -. implements ports .-> DOM
  BOOT[bootstrap] --> API & APP & DATA
```

`domain` has no database or web code. `application` talks to the database and the models only through the interfaces in `domain/ports.py`, so the tests can swap in stand-ins. `telemetry.py` holds the metrics and tracing that the layers share.

## Ingestion

Six steps: validate, clean, chunk, extract metadata, embed, store.

- Cleaning removes control characters, extra space and the page numbers that law reports print inside the text. Many of those are glued to words (`de*149fendant`). A star followed by a number can also be a real citation to an old book, so in doubtful places it is removed only if a neighbouring page is also marked.
- Chunks are up to 180 words. Longer paragraphs are cut with a 30-word overlap.
- Each case has a checksum that covers its fields and the pipeline version. Unchanged cases are skipped, and a changed case is replaced in one transaction.

## Search

| Mode | Method |
|---|---|
| `lexical` | PostgreSQL full-text search on the query's 8 rarest words |
| `vector` | pgvector cosine search, `bge-small-en-v1.5`, with an HNSW index |
| `hybrid` | Both, combined by reciprocal-rank fusion. The default |
| `reranked` | Hybrid, then a cross-encoder: the trained copy for US, India and Pakistan searches if installed, otherwise `ms-marco-MiniLM-L-6-v2` |

**Trained reranker.** `scripts/train_reranker.py` fine-tunes the small cross-encoder on plain-English questions. It reads the first 30 combined results and up to four passages of each, headed by the title and year, and a case scores the mean of its two best passages. Depth and passages are settings kept beside the model, chosen on tuning questions. It is used only for searches filtered to a jurisdiction it was trained on. The answer rules keep the original model, whose relevance threshold they were set for.

**Rarest words.** Keyword search first matched any word of the query and took 8 seconds or more per query on the US set. It now uses the 8 rarest words.

**Filtering by jurisdiction** can make an approximate index lose results. With the first settings, vector search returned only 71% (Pakistan) and 77% (India) of what an exact search returns. The index settings and the number of passages fetched were widened. On the current collection of 568,552 passages this gives 99% (Pakistan), 100% (India) and 99% (United States) on 30 queries.

## Answers

1. Retrieve six passages and score how relevant the best one is. Below a threshold, refuse.
2. Draft claims, each with a passage number and a quote. Passages are sent to the model as data, and its drafts are not trusted.
3. Drop any claim whose quote is not in that passage word for word, or that contains a number the passage does not. If none are left, refuse.

The check proves that a quote exists. It cannot prove that the claim reads the quote correctly, or that the quote comes from the court's ruling and not from a dissent.

## Jurisdictions

| Code | Statutes | Citations |
|---|---|---|
| `us` | 42 U.S.C. § 1983 | 365 U.S. 167 |
| `pk` | Contract Act 1872 | PLD 2001 SC 1, 2015 SCMR 9 |
| `in` | Indian Penal Code 1860 | (2019) 5 SCC 1, AIR 1973 SC 1461 |
| `demo` | Contract Act 1872 | SYN 2015 101 |

Search covers all of them unless you pass one. Adding a jurisdiction means adding a profile to `src/nazeer/domain/jurisdictions.py`.

## What is not recorded

Neither the metrics nor the traces hold what anyone typed: their labels carry names, counts and outcomes only. FastAPI's built-in tracing is switched off because it records whole query strings. Rejected input is not echoed back in error messages.
