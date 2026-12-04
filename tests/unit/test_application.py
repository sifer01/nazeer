import json
from datetime import date

import pytest
from fastapi.testclient import TestClient

from nazeer.api.app import app, search_service
from nazeer.application.ingest import IngestService, InvalidDocument, validate
from nazeer.application.search import Mode, Reranking, SearchService
from nazeer.bootstrap import trained_rerankers
from nazeer.domain.models import SearchResult

RAW = {"id": "1", "title": "A v. B", "court": "C", "decided_on": "2020-01-02", "text": "Some facts."} | {
    "jurisdiction": "demo",
    "source": "s",
    "licence": "l",
}


def hit(i, score=1.0):
    return SearchResult(i, f"t{i}", "c", date(2020, 1, 1), "demo", "s", f"passage {i}", score)


class Repo:
    def __init__(self, lexical=(), vector=()):
        self.saved, self.sums, self.lex, self.vec = [], {}, list(lexical), list(vector)

    def checksum(self, i):
        return self.sums.get(i)

    def refresh_statistics(self):
        self.refreshed = getattr(self, "refreshed", 0) + 1

    def save(self, doc, meta, chunks, checksum):
        self.saved.append((doc, chunks))
        self.sums[doc.id] = checksum

    def lexical_search(self, q, n, j=None):
        return self.lex[:n]

    def vector_search(self, e, n, j=None):
        return self.vec[:n]


class Embed:
    def embed_passages(self, texts):
        return [(0.0,)] * len(texts)

    def embed_query(self, text):
        return (0.0,)


class Rerank:
    def score(self, q, passages):
        return [float(p.split()[-1] == "z") for p in passages]


@pytest.mark.parametrize("key", list(RAW))
def test_validation_rejects_missing_fields(key):
    with pytest.raises(InvalidDocument):
        validate(RAW | {key: " "})


def test_validation_rejects_bad_dates():
    with pytest.raises(InvalidDocument):
        validate(RAW | {"decided_on": "02/01/2020"})


def test_ingest_is_idempotent_updates_changes_and_reports_rejects():
    repo = Repo()
    service = IngestService(repo, Embed())
    assert service.run([RAW]).stored == 1
    assert service.run([RAW]).unchanged == 1
    for key, value in (("title", "New"), ("jurisdiction", "pk"), ("source", "new"), ("licence", "new")):
        assert service.run([RAW | {key: value}]).stored == 1
    report = service.run([{"id": "x"}, RAW | {"text": "\u0000"}])
    assert report.stored == 0 and len(report.rejected) == 2


def test_modes():
    service = SearchService(Repo([hit("x"), hit("y")], [hit("y"), hit("z")]), Embed(), Rerank())
    order = {m: [r.document_id for r in service.search("q", m)] for m in Mode}
    assert order == {"lexical": ["x", "y"], "vector": ["y", "z"], "hybrid": ["y", "x", "z"], "reranked": ["z", "x", "y"]}
    assert len(service.search("q", Mode.HYBRID, 1)) == 1


def test_reranking_can_blend_with_the_fused_order_and_stop_at_a_depth():
    repo = Repo([hit("x"), hit("y")], [hit("y"), hit("z")])  # fused order: y, x, z

    def order(limit=10, **settings):
        service = SearchService(repo, Embed(), Rerank(), reranking=Reranking(**settings))  # the model prefers z
        return [r.document_id for r in service.search("q", Mode.RERANKED, limit)]

    assert order(weight=1.0) == ["z", "x", "y"]
    assert order(weight=0.0) == ["y", "x", "z"]
    assert order(weight=0.9)[0] == "z"
    assert order(1, depth=2, weight=1.0) == ["x"]  # z is below the depth, so it is never scored
    found = SearchService(repo, Embed(), Rerank(), reranking=Reranking(weight=0.5)).search("q", Mode.RERANKED)
    assert all("rerank" in r.ranks for r in found)


def test_a_trained_reranker_is_used_only_for_its_jurisdiction():
    class PrefersX(Rerank):
        def score(self, q, passages):
            return [float(p.split()[-1] == "x") for p in passages]

    repo = Repo([hit("x"), hit("y")], [hit("y"), hit("z")])
    service = SearchService(repo, Embed(), Rerank(), specialists={"us": (PrefersX(), Reranking())})
    assert service.search("q", Mode.RERANKED, jurisdiction="us")[0].document_id == "x"
    for other in ("pk", None):
        assert service.search("q", Mode.RERANKED, jurisdiction=other)[0].document_id == "z"


def test_the_reranker_folder_gives_each_jurisdiction_its_own_settings(tmp_path, monkeypatch):
    chosen = {"us": {"pool": 50, "depth": 50, "weight": 0.8}, "pk": {"pool": 50, "depth": 10, "weight": 0.7}}
    (tmp_path / "settings.json").write_text(json.dumps({"max_tokens": 384, "jurisdictions": chosen}), encoding="utf-8")
    monkeypatch.setenv("NAZEER_RERANKER_DIR", str(tmp_path))
    found = trained_rerankers()
    assert set(found) == {"us", "pk"} and found["pk"][1] == Reranking(50, 10, 0.7)
    assert found["us"][0] is found["pk"][0]  # one model, loaded once
    monkeypatch.delenv("NAZEER_RERANKER_DIR")
    assert trained_rerankers() == {}


def test_reranking_can_read_several_passages_of_each_case():
    class Passages(Repo):
        def closest_passages(self, ids, embedding, limit):
            return {i: [f"passage {i}", "more about z" if i == "x" else f"other {i}"] for i in ids}

    seen = []

    class Reads(Rerank):
        def score(self, q, texts):
            seen.extend(texts)
            return [float(t.endswith("z")) for t in texts]

    repo = Passages([hit("x"), hit("y")], [hit("y")])
    service = SearchService(repo, Embed(), Reads(), reranking=Reranking(passages=2, top=1, heading=True))
    found = service.search("q", Mode.RERANKED)
    assert [r.document_id for r in found] == ["x", "y"]  # x wins on its second passage
    assert found[0].passage == "passage x"  # the passage shown is still the one search found
    assert "tx (2020). passage x" in seen and len(seen) == 4


def test_api():
    app.dependency_overrides[search_service] = lambda: SearchService(Repo([hit("x")]), Embed(), Rerank())
    try:
        client = TestClient(app)  # no lifespan, so no database
        body = client.get("/search", params={"q": "land"}).json()
        assert body["hits"][0]["id"] == "x" and "Not legal advice" in body["notice"]
        assert "fictional" in body["notice"]
        assert client.get("/jurisdictions").json()["pk"] == "Pakistan"
        assert client.get("/search", params={"q": "land", "jurisdiction": "us"}).status_code == 200
        assert client.get("/search", params={"q": "land", "jurisdiction": "zz"}).status_code == 422
        for bad in ({}, {"q": "ab"}, {"q": "   "}, {"q": "land", "limit": 0}, {"q": "land", "mode": "no"}):
            assert client.get("/search", params=bad).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_validation_rejects_unknown_jurisdictions():
    with pytest.raises(InvalidDocument):
        validate(RAW | {"jurisdiction": "zz"})


def test_gpu_is_opt_in_and_fails_loudly(monkeypatch):
    import onnxruntime

    from nazeer.data.models import providers

    monkeypatch.delenv("NAZEER_GPU", raising=False)
    assert providers() is None
    monkeypatch.setenv("NAZEER_GPU", "1")
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError):
        providers()


def test_word_counts_refresh_only_when_something_changed():
    repo = Repo()
    service = IngestService(repo, Embed())
    service.run([RAW])
    service.run([RAW])
    assert repo.refreshed == 1
