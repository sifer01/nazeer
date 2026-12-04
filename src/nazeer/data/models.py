"""Local models through ONNX; no API keys. Weights download on first use."""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def providers() -> list[str] | None:
    """CUDA when NAZEER_GPU=1 (needs fastembed-gpu), else the default CPU provider."""
    if os.environ.get("NAZEER_GPU") != "1":
        return None
    import onnxruntime

    if hasattr(onnxruntime, "preload_dlls"):
        onnxruntime.preload_dlls()
    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        raise RuntimeError("NAZEER_GPU=1 but CUDA is not available to onnxruntime")
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


class LocalEmbedder:
    @cached_property
    def _model(self):
        from fastembed import TextEmbedding

        return TextEmbedding(EMBEDDING_MODEL, providers=providers())

    def embed_passages(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [tuple(map(float, v)) for v in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> tuple[float, ...]:
        return tuple(map(float, next(iter(self._model.query_embed(text)))))


class LocalReranker:
    @cached_property
    def _model(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(RERANK_MODEL, providers=providers())

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(passages))]


class FineTunedReranker:
    """A cross-encoder trained by scripts/train_reranker.py: model.onnx and tokenizer.json in one folder."""

    def __init__(self, folder: Path, max_tokens: int = 384):
        self.folder, self.max_tokens = folder, max_tokens

    @cached_property
    def _model(self):
        import onnxruntime
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        tokenizer.enable_truncation(self.max_tokens)
        tokenizer.enable_padding()
        chosen = providers() or ["CPUExecutionProvider"]
        return tokenizer, onnxruntime.InferenceSession(str(self.folder / "model.onnx"), providers=chosen)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        import numpy

        tokenizer, session = self._model
        scores: list[float] = []
        for start in range(0, len(passages), 32):
            batch = tokenizer.encode_batch([(query, p) for p in passages[start : start + 32]])
            feed = {
                "input_ids": numpy.array([e.ids for e in batch], dtype=numpy.int64),
                "attention_mask": numpy.array([e.attention_mask for e in batch], dtype=numpy.int64),
                "token_type_ids": numpy.array([e.type_ids for e in batch], dtype=numpy.int64),
            }
            scores += [float(s) for s in session.run(None, feed)[0][:, 0]]
        return scores
