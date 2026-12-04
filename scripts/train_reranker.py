"""Fine-tune the cross-encoder, and choose on tuning questions how to use it in each jurisdiction.

    pip install -e ".[train]"                 # a CUDA build of torch is strongly advised
    python scripts/build_reranker_data.py
    python scripts/train_reranker.py          # writes data/reranker/

Then set NAZEER_RERANKER_DIR=data/reranker. The test questions are never read here.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

DATA = Path(__file__).resolve().parent.parent / "data"
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NEGATIVES, GROUPS, MAX_TOKENS, SEED = 11, 8, 384, 20261203
POOL, PASSAGES, TOP = 50, 4, 2  # passages read from each case, and how many of the best scores are averaged
DEPTHS = (10, 20, 30, 50)
# A weight of 0 leaves the search order alone, so a jurisdiction where the model does not help is left as it is.
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CODES = ("us", "in", "pk")


def read(name: str) -> list[dict]:
    path = DATA / "reranker_data" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def encode(tokenizer, queries: list[str], passages: list[str], device):
    batch = tokenizer(queries, passages, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    return batch.to(device)


@torch.no_grad()
def score_rows(model, tokenizer, rows: list[dict], device) -> list[list[float]]:
    """One score for each candidate case: the mean of its best passage scores."""
    model.eval()
    out = []
    for row in rows:
        texts = [(i, c["heading"] + p) for i, c in enumerate(row["candidates"]) for p in c["passages"]]
        values: list[list[float]] = [[] for _ in row["candidates"]]
        for start in range(0, len(texts), 128):
            part = texts[start : start + 128]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(**encode(tokenizer, [row["query"]] * len(part), [t for _, t in part], device)).logits
            for (owner, _), value in zip(part, logits[:, 0].float().tolist(), strict=True):
                values[owner].append(value)
        best = [sorted(v, reverse=True)[:TOP] for v in values]
        out.append([sum(v) / len(v) for v in best])
    return out


def mrr(rows: list[dict], scores: list[list[float]], depth: int, weight: float, k: int = 10) -> float:
    """MRR@k when the first `depth` hybrid results are reordered by a weighted blend of the two rank orders."""
    total = 0.0
    for row, row_scores in zip(rows, scores, strict=True):
        ids = [c["id"] for c in row["candidates"][:depth]]
        order = sorted(range(len(ids)), key=lambda i: (-row_scores[i], ids[i]))
        rerank_rank = {ids[i]: n for n, i in enumerate(order, 1)}
        blended = {d: weight / (60 + rerank_rank[d]) + (1 - weight) / (60 + n) for n, d in enumerate(ids, 1)}
        ranked = sorted(ids, key=lambda d: (-blended[d], d))[:k]
        if row["relevant"] in ranked:
            total += 1 / (ranked.index(row["relevant"]) + 1)
    return total / len(rows)


def choose(model, tokenizer, dev: dict[str, list[dict]], device) -> tuple[float, dict[str, dict]]:
    """For each jurisdiction, the depth and weight with the best MRR on its tuning questions."""
    chosen, gains = {}, []
    for code, rows in dev.items():
        scores = score_rows(model, tokenizer, rows, device)
        plain = mrr(rows, scores, POOL, 0.0)
        # Ties go to the smaller weight and depth.
        best, depth, weight = max(
            ((mrr(rows, scores, d, w), d, w) for d in DEPTHS for w in WEIGHTS), key=lambda x: (x[0], -x[2], -x[1])
        )
        chosen[code] = {"pool": POOL, "depth": depth, "weight": weight, "passages": PASSAGES, "top": TOP, "heading": True}
        chosen[code]["tuning MRR@10 (without, with)"] = (round(plain, 3), round(best, 3))
        gains.append(best - plain)
    return sum(gains) / len(gains), chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--rate", type=float, default=2e-5)
    parser.add_argument("--out", type=Path, default=DATA / "reranker")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = read("train")
    dev = {code: read(f"dev_{code}") for code in CODES}
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE).to(device)
    print(f"{len(train)} training queries")

    gain, chosen = choose(model, tokenizer, dev, device)
    print(f"untrained: mean tuning gain {gain:+.4f} {json.dumps(chosen)}", flush=True)

    steps = math.ceil(len(train) / GROUPS) * args.epochs
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimiser, steps // 10, steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best = (-1.0, {}, 0)
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        total = 0.0
        for start in range(0, len(train), GROUPS):
            batch = train[start : start + GROUPS]
            queries, passages = [], []
            for row in batch:
                wrong = [c for c in row["candidates"] if c["id"] != row["relevant"]]
                group = [row["positive"], *rng.sample(wrong, NEGATIVES)]
                queries += [row["query"]] * len(group)
                passages += [c["heading"] + c["passages"][0] for c in group]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(**encode(tokenizer, queries, passages, device)).logits.view(len(batch), NEGATIVES + 1)
                # The right case should beat the other candidates for the same query.
                loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=device))
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            optimiser.zero_grad()
            total += loss.item() * len(batch)
        gain, chosen = choose(model, tokenizer, dev, device)
        print(f"epoch {epoch}: loss {total / len(train):.3f}, mean tuning gain {gain:+.4f} {json.dumps(chosen)}", flush=True)
        if gain > best[0]:
            best = (gain, chosen, epoch)
            args.out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.out / "torch")
            tokenizer.save_pretrained(args.out)

    model = AutoModelForSequenceClassification.from_pretrained(args.out / "torch").eval()
    sample = tokenizer(["a query"], ["a passage"], return_tensors="pt")
    names = ["input_ids", "attention_mask", "token_type_ids"]
    torch.onnx.export(
        model,
        tuple(sample[n] for n in names),
        str(args.out / "model.onnx"),
        input_names=names,
        output_names=["logits"],
        dynamic_axes={n: {0: "batch", 1: "tokens"} for n in names} | {"logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    settings = {"max_tokens": MAX_TOKENS, "jurisdictions": best[1]}
    (args.out / "settings.json").write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")
    print(f"kept epoch {best[2]}: {json.dumps(settings)}", flush=True)


if __name__ == "__main__":
    main()
