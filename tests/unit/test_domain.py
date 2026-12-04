import pytest

from nazeer.domain.fusion import reciprocal_rank_fusion
from nazeer.domain.jurisdictions import JURISDICTIONS
from nazeer.domain.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank
from nazeer.domain.text import chunk, clean


def test_clean_removes_control_characters_and_extra_space():
    assert clean("a\u0000b \t c\r\n\r\n\r\n\r\nd ") == "ab c\n\nd"


def test_chunk_keeps_every_word_and_overlaps_long_paragraphs():
    words = [f"w{i}" for i in range(200)]
    parts = chunk(" ".join(words), max_words=90, overlap=15)
    assert all(len(p.split()) <= 90 for p in parts)
    assert set(" ".join(parts).split()) == set(words)
    assert parts[0].split()[-15:] == parts[1].split()[:15]


def test_chunk_packs_short_paragraphs():
    assert chunk("one two\n\nthree four\n\nfive", max_words=4, overlap=0) == ["one two\n\nthree four", "five"]


def test_chunk_edge_cases():
    assert chunk("") == []
    with pytest.raises(ValueError):
        chunk("x", max_words=5, overlap=5)


def test_metadata():
    m = JURISDICTIONS["demo"].extract("Statutes. Contract Act 1872 s.73; Penal Code 1860 s.380. Compare SYN 2015 101.")
    assert "Contract Act 1872" in m.statutes and "Penal Code 1860" in m.statutes
    assert m.citations == ("SYN 2015 101",)


def test_rrf_scores_and_order():
    out = reciprocal_rank_fusion({"a": ["x", "y"], "b": ["y", "z"]}, k=60)
    assert [i for i, _, _ in out] == ["y", "x", "z"]
    assert out[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert out[0][2] == {"a": 2, "b": 1}


def test_rrf_ignores_duplicates_and_empty_lists():
    assert reciprocal_rank_fusion({"a": []}) == []
    assert reciprocal_rank_fusion({"a": ["x", "x"]})[0][1] == pytest.approx(1 / 61)


def test_metrics_against_hand_calculated_values():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, ["b", "z"], 2) == 0.5
    assert reciprocal_rank(ranked, ["b"]) == 0.5
    assert reciprocal_rank(ranked, ["z"]) == 0
    assert ndcg_at_k(ranked, ["a"], 3) == 1
    assert ndcg_at_k(ranked, ["b"], 3) == pytest.approx(0.6309, abs=1e-4)
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([1, 2, 3, 4], 95) == 4


@pytest.mark.parametrize(
    "name",
    [
        "Industrial and Commercial Employment (Standing Orders) Ordinance 1968",
        "Dissolution of Muslim Marriages Act 1939",
        "Workmen's Compensation Act 1923",
        "Code of Criminal Procedure 1898",
        "Constitution 1973",
    ],
)
def test_statute_names_are_extracted_whole(name):
    assert JURISDICTIONS["demo"].extract(f"Statutes. {name} s.1; Sales Tax Act 1990 s.7.").statutes == tuple(
        sorted([name, "Sales Tax Act 1990"])
    )


def test_statute_after_sentence_start_is_not_merged():
    assert JURISDICTIONS["demo"].extract("The court applied the Contract Act 1872.").statutes == ("Contract Act 1872",)


def test_us_references_are_normalised():
    m = JURISDICTIONS["us"].extract("See 42 U. S. C. § 1983, 42 U.S.C. §1983 and Monroe, 365 U. S. 167; 365 U.S. 167.")
    assert m.statutes == ("42 U.S.C. § 1983",)
    assert m.citations == ("365 U.S. 167",)


def test_pakistani_references():
    m = JURISDICTIONS["pk"].extract("PLD 2001 SC 1 and 2015 SCMR 9 applied the Contract Act 1872.")
    assert m.citations == ("2015 SCMR 9", "PLD 2001 SC 1")
    assert m.statutes == ("Contract Act 1872",)


def test_indian_citation_styles():
    text = "(2019) 5 S.C.C. 1, (2019) 5 SCC 1, [2023] 16 S.C.R. 872, AIR 1973 SC 1461, 2023 INSC 1043, Indian Penal Code, 1860"
    found = JURISDICTIONS["in"].extract(text)
    assert found.citations == ("(2019) 5 SCC 1", "2023 INSC 1043", "AIR 1973 SC 1461", "[2023] 16 SCR 872")
    assert found.statutes == ("Indian Penal Code 1860",)


def test_jurisdictions_do_not_read_each_others_citations():
    text = "365 U.S. 167, 2015 SCMR 9, SYN 2015 101"
    assert {c: j.extract(text).citations for c, j in JURISDICTIONS.items()} == {
        "us": ("365 U.S. 167",),
        "pk": ("2015 SCMR 9",),
        "in": (),
        "demo": ("SYN 2015 101",),
    }


def test_clean_removes_page_markers_and_entities():
    assert clean("served *621 upon &#8212; him\n [1212] again") == "served upon \u2014 him\nagain"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("the home of the de*149fendant, in", "the home of the defendant, in"),
        ("solely as *144a residence", "solely as a residence"),
        ("a statement[2]*30 which", "a statement[2] which"),
        ("an excise law. *239” Such *240 words", "an excise law. ” Such words"),
        ("see *553 the Ship Mortgage Act, *5541920, June 5", "see the Ship Mortgage Act, 1920, June 5"),
        ("one *151 two Holmes v. Jennison, *15214 Pet. 540", "one two Holmes v. Jennison, 14 Pet. 540"),
        ("*406 Mr. Adcock for *407 the city", "Mr. Adcock for the city"),
    ],
)
def test_clean_removes_glued_page_markers(raw, expected):
    assert clean(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "1 Kent's Com. *26; Hall, 7th ed.",
        "Commentaries *230-31, n. (c).",
        "Limitations *483-*484 (1871 ed.).",
        "2 * 3 = 6",
    ],
)
def test_clean_keeps_star_citations_to_old_books(text):
    assert clean(text + " The *900 tenant paid.") == text + " The tenant paid."


def test_pakistani_spellings_and_line_breaks_are_normalised():
    text = "PLD 2016\nSupreme Court 808, PLD 2016 SC 808, 2019 P Cr. L J 5, 2020 PLC (C.S.) 7"
    assert JURISDICTIONS["pk"].extract(text).citations == ("2019 PCrLJ 5", "2020 PLC (CS) 7", "PLD 2016 SC 808")


def test_pakistani_statutes_with_comma_before_the_year():
    text = "under the Consumers Protection Act, 1997, Section 115 of the Code of Civil Procedure, 1908, the "
    text += "Constitution of the Islamic Republic of Pakistan, 1973, the Supreme Court Rules, 2025 and Penal Code, 1860"
    assert JURISDICTIONS["pk"].extract(text).statutes == (
        "Code of Civil Procedure 1908",
        "Constitution 1973",
        "Consumers Protection Act 1997",
        "Penal Code 1860",
        "Supreme Court Rules 2025",
    )
