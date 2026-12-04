import os
from datetime import date

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from nazeer.data.postgres import MAX_TERMS, RAREST, PostgresCaseRepository, migrate
from nazeer.domain.models import Chunk, Metadata, SourceDocument

URL = os.environ.get("NAZEER_TEST_DATABASE_URL")
pytestmark = [pytest.mark.integration, pytest.mark.skipif(not URL, reason="NAZEER_TEST_DATABASE_URL not set")]


def vec(i):
    return tuple(1.0 if n == i else 0.0 for n in range(384))


@pytest.fixture(scope="module")
def pool():
    # Guard: the fixture drops tables.
    assert psycopg.conninfo.conninfo_to_dict(URL)["dbname"].endswith("_test")
    with ConnectionPool(URL, open=True) as p:
        with p.connection() as c:
            c.execute("DROP MATERIALIZED VIEW IF EXISTS terms")
            c.execute("DROP TABLE IF EXISTS chunks, document_references, documents, schema_migrations")
        with p.connection() as c:
            assert migrate(c) == ["0001_initial.sql", "0002_jurisdictions.sql", "0003_terms.sql"]
            assert migrate(c) == []
        yield p


@pytest.fixture
def repo(pool):
    with pool.connection() as c:
        c.execute("TRUNCATE documents CASCADE")
    r = PostgresCaseRepository(pool)
    add(r, "a", ["orchard compensation", "road"], 0)
    add(r, "b", ["bail and custody"], 10)
    return r


def add(r, i, bodies, axis, checksum="s", jurisdiction="demo"):
    doc = SourceDocument(i, f"title {i}", "court", date(2020, 1, 1), "", jurisdiction, "src", "lic")
    chunks = [Chunk(i, n, b, vec(axis + n)) for n, b in enumerate(bodies)]
    r.save(doc, Metadata(("Contract Act 1872",), ("SYN 2015 101",)), chunks, checksum)


def test_lexical_stems_and_ors_terms(repo):
    assert [h.document_id for h in repo.lexical_search("orchards unknownword", 5)] == ["a"]
    assert repo.lexical_search("the of", 5) == []


@pytest.mark.parametrize("nasty", ["'; DROP TABLE documents; --", "a & | ! ( ) :*", "\\", "''"])
def test_hostile_queries_are_harmless(repo, nasty):
    repo.lexical_search(nasty, 5)
    assert repo.checksum("a") == "s"


def test_vector_returns_each_case_once_nearest_first(repo):
    hits = repo.vector_search(vec(10), 5)
    assert hits[0].document_id == "b" and hits[0].score == pytest.approx(1)
    assert len({h.document_id for h in hits}) == len(hits) == 2


def test_long_cases_do_not_crowd_others_out_of_a_vector_search(repo):
    for n in range(4):
        add(repo, f"long{n}", ["part"], 20)
        near = [Chunk(f"long{n}", i, "part", vec(20)) for i in range(20)]
        repo.save(SourceDocument(f"long{n}", "t", "c", date(2020, 1, 1), "", "demo", "s", "l"), Metadata(), near, "s")
    for n in range(10):
        add(repo, f"short{n}", ["other"], 30 + n)
    assert len(repo.vector_search(vec(20), 10)) == 10


def test_save_replaces_old_chunks(repo, pool):
    add(repo, "a", ["only one now"], 0, "new")
    assert repo.checksum("a") == "new" and repo.lexical_search("orchard", 5) == []
    with pool.connection() as c:
        assert c.execute("SELECT count(*) FROM chunks WHERE document_id='a'").fetchone()[0] == 1


def test_failed_save_keeps_previous_version(repo):
    bad = [Chunk("a", 0, "x", (1.0, 2.0))]
    with pytest.raises(psycopg.Error):
        repo.save(SourceDocument("a", "t", "c", date(2020, 1, 1), "", "demo", "s", "l"), Metadata(), bad, "bad")
    assert repo.checksum("a") == "s"


def test_closest_passages_are_per_case_nearest_first(repo):
    found = repo.closest_passages(["a", "b"], vec(1), 5)
    assert found == {"a": ["road", "orchard compensation"], "b": ["bail and custody"]}
    assert repo.closest_passages(["a"], vec(1), 1) == {"a": ["road"]}
    assert repo.closest_passages([], vec(1), 2) == {}


def test_missing_document(repo):
    assert repo.checksum("nope") is None


def test_jurisdiction_filter_applies_to_both_searches(repo):
    for n in range(30):
        add(repo, f"us{n}", ["orchard damages"], 10, jurisdiction="us")
    for found in (repo.lexical_search("orchard", 50, "demo"), repo.vector_search(vec(10), 2, "demo")):
        assert found and {h.jurisdiction for h in found} == {"demo"}
    assert len(repo.lexical_search("orchard", 50, "us")) == 30
    assert len(repo.lexical_search("orchard", 50)) == 31


def test_lexical_uses_only_the_rarest_words(repo):
    common = [f"common{n}" for n in range(8)]
    for n in range(5):
        add(repo, f"c{n}", [" ".join(common)], 10)
    add(repo, "rare", ["zebra crossing"], 10)
    repo.refresh_statistics()
    found = [h.document_id for h in repo.lexical_search(" ".join([*common, "zebra"]), 50)]
    assert set(found) == {"rare", *(f"c{n}" for n in range(5))}
    assert "zebra" in found_query(repo, " ".join([*common, "zebra"]))
    assert "common7" not in found_query(repo, " ".join([*common, "zebra"]))
    # Unknown words come last, so they do not push out known ones.
    unknown = " ".join(f"unknown{n}" for n in range(20))
    assert [h.document_id for h in repo.lexical_search(unknown + " zebra", 5)] == ["rare"]


def found_query(repo, text):
    with repo.pool.connection() as c:
        return c.execute(RAREST, {"query": text, "terms": MAX_TERMS}).fetchone()[0]
