import pytest

from src.demo_backend import P_DETECT, P_RECOVER, P_REEST, P_RLF, SCENARIOS
from src.evidence import for_claim, locate


def texts(claim, hit):
    return [s["text"] for s in locate(claim, hit["text"])]


def test_picks_the_right_one_of_two_near_identical_branches():
    got = texts("The UE shall start T310 upon receiving N310 consecutive out-of-sync indications "
                "for the SpCell while neither T300, T301, T304, T311, T316 nor T319 are running.",
                P_DETECT)
    assert len(got) == 2
    assert "neither T300" in got[0] and "DAPS" not in got[0]
    assert got[1] == "2> start timer T310 for the corresponding SpCell."


def test_joins_a_listed_condition_with_the_action_further_down():
    got = texts("Upon T310 expiry in the PCell, the UE shall consider radio link failure to be "
                "detected for the MCG.", P_RLF)
    assert got[0] == "1> upon T310 expiry in PCell; or"
    assert got[1].startswith("2> consider radio link failure to be detected for the MCG")
    assert got[1].endswith("i.e. RLF;")
    assert len(got) == 2


def test_words_from_the_clause_title_may_be_missing_from_its_text():
    claim = ("On initiating RRC connection re-establishment, the UE shall stop T310 "
             "if it is running.")
    assert locate(claim, P_REEST["text"]) == []
    (found,) = for_claim(claim, [1], [P_REEST])
    assert [s["text"] for s in found["spans"]] == [
        "Upon initiation of the procedure, the UE shall:", "1> stop timer T310, if running;"]


def test_a_line_ending_in_a_colon_brings_its_action():
    got = texts("After N311 consecutive in-sync indications from lower layers T310 is stopped.",
                P_RECOVER)
    assert got[0].endswith("the UE shall:") and got[1].startswith("1> stop timer T310")


@pytest.mark.parametrize("claim", [
    "The UE then releases the RRC connection and enters RRC_IDLE.",
    "The network encrypts the paging message with AES.",
    "", "the of and",
])
def test_points_nowhere_when_the_passage_does_not_say_it(claim):
    assert locate(claim, P_RLF["text"]) == []


def test_empty_passage():
    assert locate("The UE stops T310.", "") == []


def test_spans_are_verbatim_ordered_and_reach_the_end_of_a_long_clause():
    filler = "\n".join(f"1> perform the unrelated housekeeping action number {i};" for i in range(80))
    text = f"General 📡 text.\n{filler}\n1> release the MCG SCell configuration, if configured."
    spans = locate("The UE shall release the MCG SCell configuration, if configured.", text)
    assert spans and spans[-1]["start"] > 1500
    for s in spans:
        assert text[s["start"]:s["end"]] == s["text"]
    assert spans == sorted(spans, key=lambda s: s["start"])


def test_out_of_range_passage_numbers_are_skipped():
    hits = [P_RECOVER]
    got = for_claim("The UE shall stop timer T310.", [0, 1, 7], hits)
    assert [e["passage"] for e in got] == [1]
    assert got[0]["citation"] == P_RECOVER["citation"]


@pytest.mark.parametrize("scenario", [s for s in SCENARIOS.values() if s.claim_scores])
def test_recorded_answers_cite_the_passages_that_support_them(scenario):
    scores = [h["rerank_score"] for h in scenario.hits]
    assert scores == sorted(scores, reverse=True), "passage numbers follow the reranked order"
    for claim, score in zip(scenario.model_output["claims"], scenario.claim_scores):
        found = for_claim(claim["text"], claim["passages"], scenario.hits)
        assert bool(found) == (score >= 0.6), claim["text"]
