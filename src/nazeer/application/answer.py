"""Answer a question only from retrieved passages, or refuse."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from nazeer.application.search import Mode, SearchService
from nazeer.domain.answers import Draft, problem
from nazeer.domain.models import SearchResult
from nazeer.domain.ports import AnswerWriter, Reranker
from nazeer.telemetry import stage

PASSAGES = 6
# Chosen on the development half of eval/answers.jsonl. Below this the best passage is off topic.
MIN_RELEVANCE = 1.0


class Refusal(StrEnum):
    NO_EVIDENCE = "no_evidence"
    WEAK_EVIDENCE = "weak_evidence"
    NOT_ANSWERED = "not_answered"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class Claim:
    text: str
    quote: str
    source: SearchResult


@dataclass(frozen=True)
class Answer:
    claims: tuple[Claim, ...] = ()
    refusal: Refusal | None = None
    dropped: tuple[str, ...] = ()  # why each rejected claim was rejected
    relevance: float | None = None


class AnswerService:
    def __init__(self, search: SearchService, reranker: Reranker, writer: AnswerWriter, min_relevance: float = MIN_RELEVANCE):
        self.search, self.reranker, self.writer, self.min_relevance = search, reranker, writer, min_relevance

    def answer(self, question: str, jurisdiction: str | None = None) -> Answer:
        found = self.search.search(question, Mode.HYBRID, PASSAGES, jurisdiction)
        if not found:
            return Answer(refusal=Refusal.NO_EVIDENCE)
        passages = [r.passage for r in found]
        with stage("answer.relevance"):
            relevance = max(self.reranker.score(question, passages))
        if relevance < self.min_relevance:
            return Answer(refusal=Refusal.WEAK_EVIDENCE, relevance=relevance)
        with stage("answer.write"):
            drafts = self.writer.write(question, passages)
        if not drafts:
            return Answer(refusal=Refusal.NOT_ANSWERED, relevance=relevance)
        with stage("answer.check"):
            claims, dropped = self._check(drafts, found, passages)
        return Answer(claims, None if claims else Refusal.UNSUPPORTED, dropped, relevance)

    @staticmethod
    def _check(drafts: list[Draft], found: list[SearchResult], passages: list[str]) -> tuple[tuple[Claim, ...], tuple[str, ...]]:
        claims, dropped = [], []
        for d in drafts:
            if reason := problem(d, passages):
                dropped.append(reason)
            else:
                claims.append(Claim(" ".join(d.text.split()), " ".join(d.quote.split()), found[d.source - 1]))
        return tuple(claims), tuple(dropped)
