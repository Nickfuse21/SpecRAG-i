import pytest

from src.ingest.download import SpecFile, decode_version, pick_version, version_string


def test_version_codes_decode():
    assert decode_version("i80") == (18, 8, 0)
    assert version_string("ia0") == "18.10.0"
    assert decode_version("J21") == (19, 2, 1)
    with pytest.raises(ValueError):
        decode_version("i8")


def sf(code):
    return SpecFile("38.331", code, f"38331-{code}.zip", "u")


def test_pick_version_prefers_newest_in_target_release():
    assert pick_version([sf("h90"), sf("i80"), sf("ia0"), sf("j10")], 18).code == "ia0"
    assert pick_version([], 18) is None


@pytest.fixture(scope="module")
def chunk():
    # chunk.py loads the tiktoken encoding at import, which needs network the
    # first time; skip rather than fail where it cannot be fetched.
    try:
        import src.ingest.chunk as module
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {exc}"[:120])
    return module


def clause(clause_id, title, breadcrumb, text, level=None):
    return {"clause_id": clause_id, "clause_title": title, "breadcrumb": breadcrumb,
            "level": level or clause_id.count(".") + 1,
            "blocks": [{"type": "prose", "text": text}]}


def merged(chunk, clauses):
    groups = chunk.build_groups(clauses, {"merged_up": 0})
    return {g.clause["clause_id"]: g.merged_ids for g in groups}


def test_short_clause_joins_its_parent(chunk):
    assert merged(chunk, [
        clause("5.3.5", "RRC reconfiguration", "5 Procedures > 5.3 Connection control",
               "The purpose of this procedure is to modify an RRC connection."),
        clause("5.3.5.1", "General",
               "5 Procedures > 5.3 Connection control > 5.3.5 RRC reconfiguration", "See below."),
    ]) == {"5.3.5": ["5.3.5.1"]}


def test_short_clause_skips_a_parent_without_text(chunk):
    # 5.3.5 is only a heading, so the nearest ancestor with text is 5.3.
    assert merged(chunk, [
        clause("5.3", "Connection control", "5 Procedures", "Covers the RRC connection."),
        clause("5.3.5.1", "General",
               "5 Procedures > 5.3 Connection control > 5.3.5 RRC reconfiguration", "See below."),
    ]) == {"5.3": ["5.3.5.1"]}


def test_short_clause_never_joins_a_clause_it_is_not_inside(chunk):
    # "5" and "5.1" have no text, so the parser drops them and the last clause
    # with a smaller heading level is 4.4, in another chapter.
    assert merged(chunk, [
        clause("4.4", "Functions", "4 General", "The following functions are supported."),
        clause("5.1.3", "RLC entity release", "5 Procedures > 5.1 RLC entity handling",
               "The UE shall discard all RLC SDUs."),
        # Same digits at the front, different clause.
        clause("4.40.1", "General", "4 General > 4.40 Other", "Short."),
    ]) == {"4.4": [], "5.1.3": [], "4.40.1": []}


def test_unnumbered_headings_keep_to_their_own_parent(chunk):
    messages = "6 PDUs > 6.2 RRC messages > 6.2.2 Message definitions"
    assert merged(chunk, [
        clause("6.2.2", "Message definitions", "6 PDUs > 6.2 RRC messages", "Text."),
        clause("RRCSetup", "RRCSetup", messages, "Short.", level=4),
        clause("SIB1", "SIB1", "6 PDUs > 6.3 Information elements > 6.3.1 SIBs", "Short.", level=4),
    ]) == {"6.2.2": ["RRCSetup"], "SIB1": []}


def test_orphaned_condition_is_detected(chunk):
    find_orphans = chunk.find_orphans
    ok = {"chunk_id": "ok", "text": "1> if X:\n2> the UE shall Y"}
    bad = {"chunk_id": "bad", "text": "2> the UE shall Y\n3> and Z"}
    assert find_orphans([ok]) == []
    assert [b[0] for b in find_orphans([ok, bad])] == ["bad"]
