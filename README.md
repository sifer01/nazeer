# Nazeer

> [!IMPORTANT]
> **Nazeer is a showcase model with shortcomings and does not come with any data except the 40 fictional cases for demo purposes and is frankly useless without a dataset, refer to [data.md](docs/data.md) for help with building your own dataset.**

Nazeer is a case-law search engine for English-language judgments, with support for multiple jurisdictions. This is a public rebuild of a project I co-developed in one of my internships as a showcase for my github. That code is private. This is built from scratch with AI assistance, using none of the original code or data but using the same ideas and technologies I implemented in my internship with one change of increasing the scope from only Pakistani case law to create an appropriate difference and satisfy a pent up itch.

Nothing here is legal advice.

![The search page answering a question from the fictional demo cases](docs/screenshot.png)

## What it does

- **Searches judgments** by keywords, by meaning, or both combined, with a reranker trained for case law.
- **Answers questions with citations.** Every claim carries a quote that is checked word for word against the retrieved passage. If nothing relevant is found, it refuses.
- **Handles several jurisdictions**, each with its own statute and citation formats: United States, Pakistan, India and a fictional demo set.
- **Runs locally.** The search models run on your own computer, so no API keys are needed. A language model for writing answers is optional.
- **Measures itself**, with Recall@k, MRR, nDCG, latency and load tests, and reports where it does badly.

## Quick start

You need Docker.

```bash
docker compose --profile app up -d --build --wait                  # app and database
docker compose --profile app exec app nazeer ingest corpus/cases.jsonl   # 40 fictional cases
```

This gives you the fictional demo only; [load real judgments](docs/data.md) for anything more. Open http://127.0.0.1:8000 to search, or http://127.0.0.1:8000/docs for the API. To work on the code instead, see [Running it](docs/running.md).

## How it works

```mermaid
flowchart LR
  subgraph Ingestion
    direction LR
    V[validate] --> C[clean] --> K[chunk] --> M[metadata] --> E[embed] --> S[(PostgreSQL + pgvector)]
  end
  Q[query] --> L[full-text search]
  Q --> N[vector search]
  S --- L
  S --- N
  L --> F[rank fusion]
  N --> F
  F --> R[results]
  R --> A[draft claims] --> G{quote in passage?}
  G -- yes --> OK[cited answer]
  G -- no --> NO[drop or refuse]
```

Built with Python, FastAPI, PostgreSQL (full-text search and pgvector), local ONNX models, Docker, Kubernetes (Helm and Terraform), Prometheus and OpenTelemetry. The code has four layers: `api`, `application`, `domain` and `data`.

## Results

All three countries are tested the same way. A model reads a case and writes one question about it, and search has to find that case among all the country's judgments. No training question was written about a tested case.

**Right case ranked first**

| Search | United States | India | Pakistan |
|---|---:|---:|---:|
| Keywords | 64.2% | 59.0% | 59.3% |
| Meaning (vectors) | 62.8% | 53.8% | 47.7% |
| Both combined (default) | 72.6% | 63.2% | 60.6% |
| Combined, off-the-shelf reranker | 66.4% | 56.8% | 57.9% |
| **Combined, trained reranker** | **82.0%** | **74.0%** | **75.9%** |

**MRR@10** (higher is better; 1.0 means the right case is always first)

| Search | United States | India | Pakistan |
|---|---:|---:|---:|
| Keywords | 0.740 | 0.683 | 0.679 |
| Meaning (vectors) | 0.720 | 0.636 | 0.581 |
| Both combined (default) | 0.802 | 0.724 | 0.704 |
| Combined, off-the-shelf reranker | 0.759 | 0.668 | 0.683 |
| **Combined, trained reranker** | **0.882** | **0.808** | **0.824** |
| Questions | 500 | 500 | 216 |
| Judgments searched | 3,638 | 5,303 | 1,813 |

- The trained reranker is a small model fine-tuned for this project. [Download it](https://github.com/sifer01/nazeer/releases) to switch it on ([how](docs/running.md#the-trained-reranker)).
- Without a graphics card a reranked search takes about 10 seconds, so combined search is the default.

[Benchmarks](docs/benchmarks.md) explains the tests, answer quality and load.

## Documentation

| Page | Contents |
|---|---|
| [Running it](docs/running.md) | Setup, settings, API, answer model, GPU, reranker, tests |
| [Design](docs/design.md) | Layers, ingestion, search, answers, jurisdictions |
| [Data](docs/data.md) | Sources, licences and how to build each set |
| [Benchmarks](docs/benchmarks.md) | Methods, results and their limits |
| [Deployment](docs/deployment.md) | Containers, metrics, tracing, Kubernetes, CI |

## Limits

- There is no sign-in and no rate limit. Do not expose it to the internet as it is.
- No lawyer has judged the search results or the answers.
- US opinions are often stored together with concurrences and dissents, so a quoted passage may not be the court's ruling.
