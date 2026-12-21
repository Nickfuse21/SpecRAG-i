import pytest

from src.generation.answer import Answer, Claim
from src.verification.groundedness import LLMJudge, Verifier, apply, parse_judge_score


@pytest.mark.parametrize("text,expected", [
    ("0.9", 0.9), ("**0.9**", 0.9), ("Score: 1.0", 1.0), ("0.5.", 0.5),
    (".75", 0.75), ("0", 0.0), ("1", 1.0),
    ("", None), (None, None), ("high", None), ("2.5", None), ("10", None),
])
def test_parse_judge_score(text, expected):
    assert parse_judge_score(text) == expected


class Judge:
    def __init__(self, scores, contradicted=()):
        self.scores, self.contradicted = scores, set(contradicted)

    def score(self, passage, claim):
        return self.scores[claim], claim in self.contradicted


def verifier(scores, contradicted=()):
    v = Verifier.__new__(Verifier)
    v.nli, v.llm = Judge(scores, contradicted), None
    return v


def answer(*claims):
    hits = [{"text": "p1", "citation": "c1"}, {"text": "p2", "citation": "c2"}]
    return Answer(True, "draft text with everything in it",
                  [Claim(t, [p], "shall", [f"c{p}"]) for t, p in claims], hits=hits)


def test_all_strong_claims_are_grounded():
    a = answer(("A.", 1), ("B.", 2))
    v = verifier({"A.": 0.95, "B.": 0.99}).verify(a)
    assert v.label == "grounded" and v.dropped == []
    out = apply(a, v)
    assert out.text == "draft text with everything in it"


def test_partial_drops_weak_claim_from_claims_and_text():
    a = answer(("The UE shall stop T310.", 1), ("It enters RRC_IDLE.", 2))
    v = verifier({"The UE shall stop T310.": 0.97, "It enters RRC_IDLE.": 0.04}).verify(a)
    assert v.label == "partial" and v.kept == [0] and v.dropped == [1]
    out = apply(a, v)
    assert [c.text for c in out.claims] == ["The UE shall stop T310."]
    assert out.text == "The UE shall stop T310 [1]."
    assert "RRC_IDLE" not in out.text
    assert v.score == pytest.approx(0.97)


def test_contradiction_refuses_whole_answer():
    a = answer(("A.", 1), ("B.", 2))
    v = verifier({"A.": 0.99, "B.": 0.0}, contradicted={"B."}).verify(a)
    assert v.label == "refused"
    out = apply(a, v)
    assert out.refused and out.claims == []
    assert "contradicted" in out.refusal_reason


def test_nothing_above_bar_refuses():
    a = answer(("A.", 1))
    assert verifier({"A.": 0.2}).verify(a).label == "refused"


def test_no_claims_refuses():
    a = Answer(True, "x", [], hits=[])
    assert verifier({}).verify(a).label == "refused"


class _Resp:
    def __init__(self, text):
        self.text = text


class _Models:
    def __init__(self, text):
        self.text = text

    def generate_content(self, **kw):
        return _Resp(self.text)


class _Client:
    def __init__(self, text):
        self.models = _Models(text)


@pytest.mark.parametrize("reply,score,contra", [
    ("0.9", 0.9, False),
    ("0", 0.0, True),
    ("I think it is supported", 0.0, False),
])
def test_llm_judge_unreadable_reply_is_not_a_contradiction(reply, score, contra):
    pytest.importorskip("google.genai")
    j = LLMJudge.__new__(LLMJudge)
    j.client, j.model = _Client(reply), "m"
    assert j.score("passage", "claim") == (score, contra)
