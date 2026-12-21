from src.config import REFUSAL_MESSAGE
from src.generation.answer import Generator

HITS = [{"citation": f"TS 38.331 clause {i}", "chunk_id": str(i), "text": "t"}
        for i in (1, 2, 3)]


def validate(data):
    return Generator.__new__(Generator)._validate(data, HITS)


def claim(text, passages, normative="none"):
    return {"text": text, "passages": passages, "normative": normative}


def test_citations_are_rendered_from_metadata_and_range_checked():
    ans = validate({"answerable": True, "answer": "x", "missing": "",
                    "claims": [claim("A", [1, 7, 3])]})
    assert ans.claims[0].passages == [1, 3]
    assert ans.claims[0].citations == ["TS 38.331 clause 1", "TS 38.331 clause 3"]
    assert ans.invalid_citations == [7]
    assert not ans.refused


def test_uncited_claims_are_dropped_not_served():
    ans = validate({"answerable": True, "answer": "x", "missing": "",
                    "claims": [claim("cited", [2]), claim("uncited", []),
                               claim("bogus", [9])]})
    assert [c.text for c in ans.claims] == ["cited"]
    assert ans.uncited_claims == 2
    assert not ans.refused


def test_booleans_are_not_passage_numbers():
    ans = validate({"answerable": True, "answer": "x", "missing": "",
                    "claims": [claim("A", [True, 2])]})
    assert ans.claims[0].passages == [2]


def test_all_uncited_refuses():
    ans = validate({"answerable": True, "answer": "x", "missing": "",
                    "claims": [claim("A", []), claim("B", [0])]})
    assert ans.refused and ans.refusal_reason == "no claim cited any passage"
    assert ans.text == REFUSAL_MESSAGE


def test_answerable_without_claims_refuses():
    ans = validate({"answerable": True, "answer": "a fluent paragraph", "missing": "",
                    "claims": []})
    assert ans.refused


def test_not_answerable_refuses_with_missing():
    ans = validate({"answerable": False, "answer": "", "missing": "no such message",
                    "claims": []})
    assert ans.refused and ans.missing == "no such message"


def test_normative_force_is_normalised():
    ans = validate({"answerable": True, "answer": "x", "missing": "",
                    "claims": [claim("A", [1], "SHALL"), claim("B", [1], "must")]})
    assert [c.normative for c in ans.claims] == ["shall", "none"]
