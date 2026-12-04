"""Wires the layers together."""

from __future__ import annotations

import json
import os
from pathlib import Path

from psycopg_pool import ConnectionPool

from nazeer.application.answer import AnswerService
from nazeer.application.ingest import IngestService
from nazeer.application.search import Reranking, SearchService
from nazeer.data.models import FineTunedReranker, LocalEmbedder, LocalReranker
from nazeer.data.postgres import PostgresCaseRepository
from nazeer.data.writers import LLMWriter, QuoteWriter


def llm(model: str) -> LLMWriter:
    return LLMWriter(os.environ["NAZEER_LLM_URL"], model, os.environ.get("NAZEER_LLM_KEY", ""))


def trained_rerankers() -> dict[str, tuple[FineTunedReranker, Reranking]]:
    """The model in NAZEER_RERANKER_DIR, if set, with the settings chosen for each jurisdiction it was trained on."""
    folder = os.environ.get("NAZEER_RERANKER_DIR")
    if not folder:
        return {}
    settings = json.loads(Path(folder, "settings.json").read_text(encoding="utf-8"))
    model = FineTunedReranker(Path(folder), settings["max_tokens"])
    names = ("pool", "depth", "weight", "passages", "top", "heading")
    return {
        code: (model, Reranking(**{n: chosen[n] for n in names if n in chosen}))
        for code, chosen in settings["jurisdictions"].items()
    }


class Container:
    def __init__(self, url: str | None = None):
        url = url or os.environ.get("NAZEER_DATABASE_URL")
        if not url:
            raise RuntimeError("NAZEER_DATABASE_URL is not set")
        # A URL alone is fine: answers stay in quote mode, and the URL serves `evaluate-answers --judge`.
        if os.environ.get("NAZEER_LLM_MODEL") and not os.environ.get("NAZEER_LLM_URL"):
            raise RuntimeError("NAZEER_LLM_MODEL needs NAZEER_LLM_URL")
        self.pool = ConnectionPool(url, min_size=1, max_size=5, open=True)
        repository, embedder = PostgresCaseRepository(self.pool), LocalEmbedder()
        self.ingest = IngestService(repository, embedder)
        # The answer rules keep the stock model, whose relevance threshold they were set for.
        self.relevance = LocalReranker()
        self.search = SearchService(repository, embedder, self.relevance, specialists=trained_rerankers())
        model = os.environ.get("NAZEER_LLM_MODEL")
        self.answer = AnswerService(self.search, self.relevance, llm(model) if model else QuoteWriter(self.relevance))

    def warm_up(self) -> None:
        """Load the models before serving. Loading is not locked, so a burst of first requests could load several copies."""
        self.search.embedder.embed_query("warm up")
        for reranker in {self.relevance, *(r for r, _ in self.search.specialists.values())}:
            reranker.score("warm up", ["warm up"])

    def close(self) -> None:
        self.pool.close()
