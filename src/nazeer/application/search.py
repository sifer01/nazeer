from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

from nazeer.domain.fusion import reciprocal_rank_fusion
from nazeer.domain.models import SearchResult
from nazeer.domain.ports import CaseRepository, Embedder, Reranker
from nazeer.telemetry import stage


class Mode(StrEnum):
    LEXICAL = "lexical"
    VECTOR = "vector"
    HYBRID = "hybrid"
    RERANKED = "reranked"


@dataclass(frozen=True)
class Reranking:
    """How the reranked mode uses its model."""

    pool: int = 20  # candidates taken from each of the two searches
    depth: int = 20  # how many of the fused results are scored
    weight: float = 1.0  # share of the model's order in the final order; the rest is the fused order
    passages: int = 1  # passages the model reads from each case: the one found, then those closest to the query
    top: int = 1  # a case's score is the mean of this many of its best passage scores
    heading: bool = False  # put the case's title and year before each passage


class SearchService:
    def __init__(
        self,
        repository: CaseRepository,
        embedder: Embedder,
        reranker: Reranker,
        pool: int = 20,
        reranking: Reranking | None = None,
        specialists: Mapping[str, tuple[Reranker, Reranking]] | None = None,
    ):
        self.repository, self.embedder, self.reranker, self.pool = repository, embedder, reranker, pool
        self.reranking = reranking or Reranking(pool, pool)
        # Rerankers trained for one jurisdiction, used when a search is filtered to it.
        self.specialists = dict(specialists or {})

    def search(
        self,
        query: str,
        mode: Mode = Mode.HYBRID,
        limit: int = 10,
        jurisdiction: str | None = None,
    ) -> list[SearchResult]:
        """Search cases."""
        reranker, plan = self.specialists.get(jurisdiction, (self.reranker, self.reranking))
        pool = max(plan.pool if mode is Mode.RERANKED else self.pool, limit)

        def lexical(n: int) -> list[SearchResult]:
            with stage("search.lexical"):
                return self.repository.lexical_search(query, n, jurisdiction)

        def vector(n: int) -> list[SearchResult]:
            with stage("search.embed"):
                embedding = self.embedder.embed_query(query)
            with stage("search.vector"):
                return self.repository.vector_search(embedding, n, jurisdiction)

        if mode is Mode.LEXICAL:
            return lexical(limit)[:limit]
        if mode is Mode.VECTOR:
            return vector(limit)[:limit]
        lists = {"lexical": lexical(pool), "vector": vector(pool)}
        by_id = {r.document_id: r for name in ("lexical", "vector") for r in lists[name]}
        fused = reciprocal_rank_fusion({n: [r.document_id for r in rs] for n, rs in lists.items()})
        results = [replace(by_id[i], score=score, ranks=ranks) for i, score, ranks in fused]
        if mode is Mode.RERANKED and results:
            results = self._rerank(query, results, limit, reranker, plan)
        return results[:limit]

    def _rerank(
        self, query: str, fused: list[SearchResult], limit: int, reranker: Reranker, plan: Reranking
    ) -> list[SearchResult]:
        head = fused[: max(plan.depth, limit)]
        more: dict[str, list[str]] = {}
        if plan.passages > 1:
            with stage("search.passages"):
                embedding = self.embedder.embed_query(query)
                more = self.repository.closest_passages([r.document_id for r in head], embedding, plan.passages)
        texts, owners = [], []
        for number, r in enumerate(head):
            found = [r.passage, *(p for p in more.get(r.document_id, []) if p != r.passage)][: plan.passages]
            title = f"{r.title[:120]} ({r.decided_on.year}). " if plan.heading else ""
            texts += [title + p for p in found]
            owners += [number] * len(found)
        with stage("search.rerank"):
            values = reranker.score(query, texts)
        per_case: list[list[float]] = [[] for _ in head]
        for owner, value in zip(owners, values, strict=True):
            per_case[owner].append(value)
        best = [sorted(v, reverse=True)[: plan.top] for v in per_case]
        scored = [replace(r, score=sum(v) / len(v)) for r, v in zip(head, best, strict=True)]
        scored.sort(key=lambda r: (-r.score, r.document_id))
        if plan.weight >= 1:
            return scored
        by_id = {r.document_id: r for r in head}
        orders = {"rerank": [r.document_id for r in scored], "fused": [r.document_id for r in head]}
        blended = reciprocal_rank_fusion(orders, weights={"rerank": plan.weight, "fused": 1 - plan.weight})
        return [replace(by_id[i], score=s, ranks=by_id[i].ranks | {"rerank": ranks["rerank"]}) for i, s, ranks in blended]
