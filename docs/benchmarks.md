# Benchmarks

All measured on one Windows PC with an i5-9400F processor and an RTX 3090.

MRR@10 is the average of 1/position of the right case in the top 10, counting 0 if it is not there, so 1.0 means always first. Intervals are 95%.

## Search

One method for all three countries. A model (`qwen2.5:14b`) read the opening and a middle stretch of a case and wrote one question about it. Questions containing a number or a party's name were thrown away. Search has to find that case among all of the country's judgments. No tested case was used to write training or tuning questions.

| | United States | India | Pakistan |
|---|---:|---:|---:|
| Questions | 500 | 500 | 216 |
| Judgments searched | 3,638 | 5,303 | 1,813 |

Pakistan has fewer questions because these were all the cases left that the reranker had never practised on and that gave a usable question.

| United States | Recall@1 | Recall@10 | MRR@10 | 95% interval | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| lexical | 0.642 | 0.920 | 0.740 | 0.708-0.772 | 0.784 |
| vector | 0.628 | 0.886 | 0.720 | 0.687-0.752 | 0.760 |
| hybrid | 0.726 | 0.942 | 0.802 | 0.774-0.833 | 0.837 |
| reranked, off-the-shelf | 0.664 | 0.930 | 0.759 | 0.729-0.791 | 0.801 |
| **reranked, trained** | 0.820 | 0.978 | **0.882** | 0.858-0.904 | 0.906 |

| India | Recall@1 | Recall@10 | MRR@10 | 95% interval | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| lexical | 0.590 | 0.866 | 0.683 | 0.650-0.718 | 0.728 |
| vector | 0.538 | 0.854 | 0.636 | 0.601-0.672 | 0.688 |
| hybrid | 0.632 | 0.904 | 0.724 | 0.691-0.756 | 0.768 |
| reranked, off-the-shelf | 0.568 | 0.884 | 0.668 | 0.634-0.702 | 0.720 |
| **reranked, trained** | 0.740 | 0.944 | **0.808** | 0.778-0.838 | 0.841 |

| Pakistan | Recall@1 | Recall@10 | MRR@10 | 95% interval | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| lexical | 0.593 | 0.866 | 0.679 | 0.627-0.733 | 0.724 |
| vector | 0.477 | 0.796 | 0.581 | 0.523-0.640 | 0.633 |
| hybrid | 0.606 | 0.912 | 0.704 | 0.652-0.754 | 0.755 |
| reranked, off-the-shelf | 0.579 | 0.894 | 0.683 | 0.630-0.736 | 0.734 |
| **reranked, trained** | 0.759 | 0.949 | **0.824** | 0.780-0.866 | 0.855 |

Trained reranker against `hybrid`, question by question:

| | MRR@10 | 95% interval |
|---|---:|---:|
| United States | +0.079 | +0.054 to +0.105 |
| India | +0.084 | +0.059 to +0.110 |
| Pakistan | +0.120 | +0.074 to +0.167 |

**How to read these.** The questions are easier than a real user's: each was written straight after reading the case it asks about. The same generator also wrote the training questions, which favours the trained reranker. Only one case counts as right, although others may answer a question too.

**Questions written separately.** On 36 plain-English US questions written without that generator, MRR@10 was 0.754 for `hybrid`, 0.834 for the trained reranker and 0.632 for the off-the-shelf one. The set is small.

The method is `scripts/build_known_item_queries.py`.

## Reranking

An off-the-shelf reranker (`ms-marco-MiniLM-L-6-v2`) did worse than no reranking in all three countries. A copy of the same small model, trained for this project, does better.

**What it reads.** The first 30 combined results, and up to four passages of each: the one search found and those closest to the question, each headed by the case's title and year. A case scores the mean of its two best passages. Reading several passages was the largest single gain. On the tuning questions, with the same model:

| Tuning questions, MRR@10 | United States | India | Pakistan |
|---|---:|---:|---:|
| `hybrid`, 50 candidates | 0.773 | 0.719 | 0.610 |
| One passage of each case | 0.800 | 0.762 | 0.719 |
| Four passages of each case | 0.865 | 0.800 | 0.775 |

**How it was trained.** In two rounds. The first used 5,905 fragments from US judges' citations and 4,977 plain-English questions written by `qwen2.5:14b` (1,312 US, 2,266 India, 1,399 Pakistan). The second continued on the questions alone, with titles added. The wrong answers it learned from are other cases that search actually returned. How many cases and passages to read was chosen on separate tuning questions (121 US, 115 India, 98 Pakistan). The test questions played no part.

The code for the first round's citation fragments is not included, so the published model cannot be rebuilt exactly. The training scripts here train on the questions alone, which scored slightly lower on the tuning questions.

**Where it is used.** Only for searches filtered to the US, India or Pakistan. The demo set keeps the off-the-shelf model, which does very well there (below).

## Demo set

48 hand-labelled queries over 40 fictional cases, on the processor. Reproduce with `nazeer evaluate eval/queries.jsonl`.

| Mode | Recall@1 | Recall@5 | MRR@10 | 95% interval | nDCG@10 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| lexical | 0.552 | 0.778 | 0.715 | 0.608-0.823 | 0.725 | 7 |
| vector | 0.812 | 0.993 | 0.936 | 0.875-0.986 | 0.942 | 12 |
| hybrid | 0.719 | 0.910 | 0.865 | 0.778-0.940 | 0.881 | 21 |
| reranked | 0.885 | 0.993 | 0.986 | 0.958-1.000 | 0.978 | 433 |

Here the off-the-shelf reranker helps, and fusion alone did worse than vector search: the queries are paraphrases that share few words with the cases. The same author wrote the cases and queries with AI assistance, so this set checks that the pipeline works and says little about real case law.

## Answers

Two sets of questions, each split in half. The development half was used for the threshold and the rules; the results below are from the other half. "Quotes" is the default mode. "Model" means `qwen2.5:14b` wrote the claims. A different model, `gemma3:12b`, then judged whether each shown claim is supported by its passage.

| Measure | Fictional, quotes | Fictional, model | US, quotes | US, model |
|---|---:|---:|---:|---:|
| Answerable questions answered | 20/20 | 19/20 | 17/18 | 14/18 |
| Answers citing the expected case | 20/20 | 19/19 | 7/17 | 10/14 |
| Unanswerable questions refused | 20/20 | 20/20 | 8/10 | 10/10 |
| Answers quoting the court's own reasons or order | 12/20 | 19/19 | not labelled | not labelled |
| Claims dropped by the quote check | 0/40 | 0/26 | 0/38 | 2/31 |
| Shown claims judged unsupported | not applicable | 1/26 | not applicable | 1/29 |

- A model that writes the claims fixes the main weakness of quote mode, which often quotes the facts or the lower court instead of the ruling. The page calls quote-mode results "Closest quotes" for that reason.
- On real cases the model is much better at citing the expected case. Of the 4 answers that cited another case, one used a later judgment applying the same test. The others were weaker, including one that answered a due process question with a factor from property takings law.
- The unsupported-claim rate was 3.8% and 3.4%, but on 26 and 29 claims the interval runs up to about 19%. The judge is a model too, not a lawyer.
- In quote mode a claim is its own quote, so "unsupported" cannot happen. That does not mean the quote answers the question.
- Most refusals come from the relevance threshold, before any model is asked. With the threshold off, on the development halves, the writing model alone also refused all 30 unanswerable questions.
- A US answer from the model took 2.1 s at the median and 5.6 s at the 95th percentile.
- The sets are small, and the questions were written with AI assistance by someone who knew which cases answer them.

```bash
nazeer evaluate-answers eval/answers.jsonl --split test        # quotes
NAZEER_LLM_URL=http://127.0.0.1:11434/v1/ NAZEER_LLM_MODEL=qwen2.5:14b \
  nazeer evaluate-answers eval/answers_us.jsonl --split test --judge gemma3:12b
```

## Load

The containerised app, without the GPU, `/search` in hybrid mode, with no failed requests. Reproduce with `python scripts/loadtest.py`.

| Clients | US: requests/s | US: p50 / p95 ms | Demo: requests/s | Demo: p50 / p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1.5 | 547 / 1682 | 31.6 | 30 / 52 |
| 4 | 4.7 | 674 / 2190 | 57.2 | 67 / 104 |
| 16 | 4.2 | 3475 / 6013 | 66.0 | 223 / 356 |

On the US set throughput stops growing at about 4 clients. Keyword search, which runs in PostgreSQL, is the largest part of each query.

A reranked search with the trained model, on the processor, took 9.6 s at the median (one client, 20 searches). It reads up to 120 passages.

## Not done yet

- Relevance judged by lawyers, especially for Pakistan and India
- A larger set of answer questions written by someone else
- Training and test questions written by people, or at least by a different model
- Other ideas for better ranking: use how often a case is cited, and learn how to combine the signals
