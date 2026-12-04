# Running it

## For development

You need Docker and Python 3.11 or newer. It is developed and tested on 3.13.

```bash
docker compose up -d --wait                           # database only
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
export NAZEER_DATABASE_URL=postgresql://nazeer:local-dev-only@127.0.0.1:54329/nazeer
                                                      # PowerShell: $env:NAZEER_DATABASE_URL="..."
nazeer migrate
nazeer ingest corpus/cases.jsonl
uvicorn nazeer.api.app:app
```

Open http://127.0.0.1:8000. The search models download on first use.

The database password above is for local development. The database listens only on your own computer.

## Commands

| Command | Does |
|---|---|
| `nazeer migrate` | Creates or updates the database tables |
| `nazeer ingest FILE.jsonl` | Loads cases; unchanged ones are skipped |
| `nazeer evaluate QUERIES.jsonl` | Measures the four search modes |
| `nazeer evaluate-answers FILE.jsonl` | Measures answers and refusals; takes `--split`, `--judge` and `--details` |

## Settings

| Variable | Meaning |
|---|---|
| `NAZEER_DATABASE_URL` | PostgreSQL with pgvector. Required |
| `NAZEER_LLM_URL` | An OpenAI-compatible endpoint ending in `/v1/` |
| `NAZEER_LLM_MODEL` | Model that writes answers. Without it, answers are quotes |
| `NAZEER_LLM_KEY` | Key for that endpoint, if it needs one |
| `NAZEER_GPU` | Set to `1` to run the search models on a GPU |
| `NAZEER_RERANKER_DIR` | Folder with a trained reranker, used for searches of the jurisdiction it was trained on |
| `FASTEMBED_CACHE_PATH` | Where the search models are kept |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Turns tracing on |

## API

Interactive documentation is at `/docs`.

| Request | Returns |
|---|---|
| `GET /search?q=...` | Matching cases. Optional `mode` (`hybrid`, `lexical`, `vector`, `reranked`), `jurisdiction` and `limit` (1 to 50) |
| `POST /answers` | `{"question": "...", "jurisdiction": "us"}` gives cited claims, or the reason for refusing |
| `GET /jurisdictions` | Codes and names |
| `GET /health`, `GET /ready` | Process up; database reachable |
| `GET /metrics` | Prometheus metrics |

## Answers written by a model

By default there is no language model: the answer is the closest quotes from the best passage. To have claims written, point Nazeer at any OpenAI-compatible endpoint. A local [Ollama](https://ollama.com) works:

```bash
export NAZEER_LLM_URL=http://127.0.0.1:11434/v1/
export NAZEER_LLM_MODEL=qwen2.5:14b          # needs about 10 GB of GPU memory
```

From the app container, Ollama on your computer is `http://host.docker.internal:11434/v1/`.

## GPU

Install `fastembed-gpu` in place of `fastembed` and set `NAZEER_GPU=1`. This mostly speeds up loading a large set.

## The trained reranker

It is not stored in the repository because of its size. Download `nazeer-reranker.zip` from the [Releases page](https://github.com/sifer01/nazeer/releases), unzip it into `data/reranker`, and set:

```bash
export NAZEER_RERANKER_DIR=data/reranker
```

In containers, add the extra Compose file instead:

```bash
docker compose -f compose.yml -f compose.reranker.yml --profile app up -d --build --wait
```

Then choose "Combined, then reranked" with the United States, India or Pakistan selected, or pass `mode=reranked&jurisdiction=us` to the API. Without a graphics card a reranked search takes about 10 seconds. [Benchmarks](benchmarks.md#reranking) has the results.

### How it was built

These steps are for reference; you do not need them to use the model. They need the US, India and Pakistan sets loaded ([Data](data.md)), a local language model and a GPU, and take a few hours on an RTX 3090. A rebuild will not match the published model or numbers exactly ([why](benchmarks.md#reranking)).

```bash
python scripts/build_known_item_queries.py data/us/cases.jsonl qwen2.5:14b --count 500    # test questions first
python scripts/build_known_item_queries.py data/in/cases.jsonl qwen2.5:14b --count 500
python scripts/build_known_item_queries.py data/pk/cases.jsonl qwen2.5:14b --count 200
python scripts/build_question_data.py qwen2.5:14b      # training and tuning questions, from other cases
python scripts/build_reranker_data.py                  # search results to learn from
pip install -e ".[train]"                              # install a CUDA build of PyTorch first
python scripts/train_reranker.py                       # writes data/reranker
```

## Tests

| Folder | Checks | Needs |
|---|---|---|
| `tests/unit` | Pipeline, ranking, answer rules, API, metrics and traces | Nothing |
| `tests/integration` | Migrations, storage and both searches | PostgreSQL |
| `tests/browser` | The search page, including markup in judgments and narrow screens | Playwright |
| `tests/adversarial` | Hostile queries, request bodies, file paths and model replies | Nothing |

```bash
pip install -e ".[dev,browser]" && playwright install chromium
docker compose exec db createdb -U nazeer nazeer_test
NAZEER_TEST_DATABASE_URL=postgresql://nazeer:local-dev-only@127.0.0.1:54329/nazeer_test pytest --cov=nazeer --cov-branch
```

Without the database or Playwright, the tests that need them are skipped. The integration tests drop tables, so they refuse any database whose name does not end in `_test`. Set `NAZEER_BROWSER_CHANNEL=msedge` or `chrome` to use an installed browser.

The adversarial tests also record a known limit: a claim that misreads a real quote passes the quote check.
