# Data

Every stored case keeps its source and licence. Only the fictional demo set is in this repository.

| Set | Source | Licence | Cases |
|---|---|---|---:|
| `demo` | `corpus/cases.txt`, written for this project | Fictional | 40 |
| `us` | [COLD Cases](https://huggingface.co/datasets/harvard-lil/cold-cases), Harvard Library Innovation Lab and Free Law Project | CC0-1.0 | 3,638 |
| `in` | [Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments), taken from the eCourts website | CC-BY-4.0 | 5,303 |
| `pk` | [Supreme Court of Pakistan judgments](https://huggingface.co/datasets/Ibtehaj10/supreme-court-of-pak-judgments) and PDFs from other courts' own sites | MIT (dataset); court judgments | 1,813 |

## Building each set

Install the extra tools first with `pip install -e ".[corpus]"`. Built files go to `data/`, which Git ignores.

**United States.** Supreme Court opinions since 1925 that have been cited at least five times, from a fixed 10 of the 32 parts of COLD Cases (about 11 GB read remotely).

```bash
python scripts/build_us_corpus.py
nazeer ingest data/us/cases.jsonl
```

**India.** English Supreme Court judgments, about 400 MB for each year.

```bash
python scripts/build_in_corpus.py --years 2018 2019 2020 2021 2022 2023 2024
nazeer ingest data/in/cases.jsonl
```

**Pakistan.** Judgments are not bundled. The Supreme Court set is one 25 MB parquet file from the dataset above. Other courts publish PDFs on their own sites: the Federal Constitutional Court, and the Islamabad, Peshawar and Balochistan High Courts. Check each site's terms. Put the PDFs in one folder. The script reads its input without changing it, removes duplicates, short orders and sensitive topics, and writes a review list.

```bash
python scripts/build_pk_corpus.py path/to/folder-of-pdfs supreme-court.parquet
nazeer ingest data/pk/cases.jsonl
```

## Your own judgments

Write one JSON object per line, with every field filled in:

```json
{"id": "CA 1 of 2020", "title": "A v. B", "court": "High Court", "decided_on": "2020-03-15", "jurisdiction": "pk", "source": "where it came from", "licence": "what allows you to use it", "text": "The full judgment."}
```

```bash
nazeer ingest my-cases.jsonl
```

`jurisdiction` is `us`, `in`, `pk` or `demo`. Another country needs a profile in `src/nazeer/domain/jurisdictions.py` first. The `id` must be unique. Nothing is screened out of your own file.

## Sensitive cases

The build scripts leave out family, juvenile and sexual offence cases, and other topics where naming people does most harm. This is a keyword screen, so it is approximate.
