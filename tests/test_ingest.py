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


def test_orphaned_condition_is_detected():
    # chunk.py loads the tiktoken encoding at import, which needs network the
    # first time; skip rather than fail where it cannot be fetched.
    try:
        from src.ingest.chunk import find_orphans
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {exc}"[:120])

    ok = {"chunk_id": "ok", "text": "1> if X:\n2> the UE shall Y"}
    bad = {"chunk_id": "bad", "text": "2> the UE shall Y\n3> and Z"}
    assert find_orphans([ok]) == []
    assert [b[0] for b in find_orphans([ok, bad])] == ["bad"]
