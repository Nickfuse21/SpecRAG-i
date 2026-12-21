from src.index.bm25_store import BM25Store, tokenize


def test_tokenizer_keeps_identifiers_and_adds_parts():
    toks = tokenize("RRCReconfiguration gNB-DU 38.331 SS/PBCH")
    assert "rrcreconfiguration" in toks
    assert {"rrc", "reconfiguration"} <= set(toks)
    assert {"gnb-du", "gnb", "du"} <= set(toks)
    assert "38.331" in toks
    assert {"ss/pbch", "pbch"} <= set(toks)


def test_tokenizer_keeps_normative_verbs():
    assert {"shall", "should", "may"} <= set(tokenize("the UE shall, should or may"))


def _chunks():
    texts = {
        "a": "Clause 5.3.10.1 the UE shall start timer T310 upon N310 out-of-sync indications",
        "b": "Clause 5.3.10.2 the UE shall stop timer T310 upon N311 in-sync indications",
        "c": "Clause 5.3.3 RRC connection establishment and RRCSetup message handling",
    }
    return [{"chunk_id": k, "embed_text": v} for k, v in texts.items()]


def test_search_prefers_exact_identifier():
    store = BM25Store()
    store.build(_chunks())
    ids = [cid for cid, _ in store.search("T311 in-sync N311", k=3)]
    assert ids[0] == "b"
    assert store.search("nothing matches this", k=3) == []


def test_save_and_load_roundtrip(tmp_path):
    store = BM25Store()
    store.build(_chunks())
    path = tmp_path / "bm25.pkl"
    store.save(path)
    again = BM25Store.load(path)
    assert again.search("RRCSetup", k=1) == store.search("RRCSetup", k=1)
