import pytest

from src.clauses import ClauseMap, find


@pytest.mark.parametrize("text, expected", [
    ("as described in clause 5.3.10.3.", [("38.331", "5.3.10.3")]),
    ("see subclause\u00a04.8.2 and 3GPP\u00a0TS\u00a024.301\u00a0[15]", [("38.331", "4.8.2")]),
    ("in clauses 5.1.4, 5.1.4a and 5.1.5:", [("38.331", c) for c in ("5.1.4", "5.1.4a", "5.1.5")]),
    # The document is named after the numbers, before them, or in brackets.
    ("clauses 4.3.2.2 and 4.3.3.2 of TS\u00a023.502\u00a0[3];",
     [("23.502", "4.3.2.2"), ("23.502", "4.3.3.2")]),
    ("(see TS 38.214 [19], clause 5.2.1.2 and 5.2.1.4.2). In TS 38.212",
     [("38.214", "5.2.1.2"), ("38.214", "5.2.1.4.2")]),
    ("defined in Clause 6.3 of [6, TS 38.214]", [("38.214", "6.3")]),
    ("in Clause 5.4.2.1 [5, TS 38.212]", [("38.212", "5.4.2.1")]),
    ("as in clause 4.2.2.2.2 step 14 of TS 23.502 [3]", [("23.502", "4.2.2.2.2")]),
    ("clause 6.3 of TS 38.300 and clause 5.4", [("38.300", "6.3"), ("38.331", "5.4")]),
    # Annexes and letters after a number.
    ("specified in clause I.10.3.1.", [("38.331", "I.10.3.1")]),
    ("(see TS 38.213 [13], clause 8.1A).", [("38.213", "8.1A")]),
    # The bare style of TS 38.331.
    ("2> perform the actions as specified in 5.7.8.1a;", [("38.331", "5.7.8.1a")]),
    ("according to 5.7.4.2 or 5.3.5.3:", [("38.331", "5.7.4.2"), ("38.331", "5.3.5.3")]),
    ("see TS 38.214 5.2.1.4.", [("38.214", "5.2.1.4")]),
])
def test_find(text, expected):
    refs = find(text, "38.331")
    assert [(r.spec, r.clause) for r in refs] == expected
    assert all(text[r.start:r.end] == r.clause for r in refs)


@pytest.mark.parametrize("text", [
    "policing as defined in clause 8.6.5.2.1 of IEEE Std 802.1Q [98]",
    "see clause 5.3 of RFC 5246 and clause 7.1 of [12]",
    "see IETF RFC 4303 [30], clause 3.1",
    "The objective of this clause is to describe the MAC architecture",
    "according to Table 9.1.2-2 and see 0.125 ms",
    "shift is 7.5 kHz, value 5.3.10.3 on its own",
])
def test_find_leaves_other_documents_and_numbers_alone(text):
    assert find(text, "38.331") == []


def chunk(spec, clause_id, text, title="T", breadcrumb="", order=0, **extra):
    return {"spec": spec, "clause_id": clause_id, "clause_title": title, "text": text,
            "citation": f"TS {spec} v18.0.0, clause {clause_id}", "breadcrumb": breadcrumb,
            "order": order, **extra}


@pytest.fixture()
def clauses():
    return ClauseMap([
        chunk("38.331", "5.3.5", "See 5.3.5.3 and clause 9.9.9. As specified in 5.3.5.",
              "RRC reconfiguration", "5 Procedures > 5.3 Connection control", 1,
              merged_clause_ids=["5.3.5.1"]),
        chunk("38.331", "5.3.5.3", "as specified in 5.3.5.1;", "Reception",
              "5 Procedures > 5.3 Connection control > 5.3.5 RRC reconfiguration", 2, part=1),
        chunk("38.331", "5.3.5.3", "see TS 38.321 [3], clause 5.1", "Reception",
              "5 Procedures > 5.3 Connection control > 5.3.5 RRC reconfiguration", 2, part=2),
        chunk("38.321", "5.1.1", "clause 5.3.5.3 of TS 38.331 [5]", "Initialization",
              "5 MAC procedures > 5.1 Random Access procedure", 1),
    ])


def test_links_only_lead_to_clauses_that_exist(clauses):
    text = "See 5.3.5.3 and clause 9.9.9. As specified in 5.3.5."
    # 9.9.9 is not indexed and 5.3.5 is the clause itself.
    assert [x["clause_id"] for x in clauses.links(text, "38.331", "5.3.5")] == ["5.3.5.3"]


def test_short_clause_leads_to_its_parent(clauses):
    assert clauses.home("38.331", "5.3.5.1") == "5.3.5"
    assert clauses.home("38.321", "5.3.5.1") is None
    link, = clauses.links("as specified in 5.3.5.1;", "38.331", "5.3.5.3")
    assert link["clause_id"] == "5.3.5" and link["clause_title"] == "RRC reconfiguration"


def test_headings_without_text_are_rebuilt(clauses):
    assert clauses.heading("38.321", "5.1") == {
        "spec": "38.321", "clause_id": "5.1", "clause_title": "Random Access procedure",
        "citation": "TS 38.321 v18.0.0, clause 5.1"}
    assert [c["clause_id"] for c in clauses.sections("38.321", "5.1")] == ["5.1.1"]
    assert [c["clause_id"] for c in clauses.sections("38.331", "5.3")] == ["5.3.5"]
    assert clauses.heading("38.331", "5.9") is None


def test_used_by_counts_each_clause_once_own_document_first(clauses):
    assert [(c["spec"], c["clause_id"]) for c in clauses.used_by("38.331", "5.3.5.3")] == [
        ("38.331", "5.3.5"), ("38.321", "5.1.1")]
    assert [c["clause_id"] for c in clauses.used_by("38.321", "5.1")] == ["5.3.5.3"]
