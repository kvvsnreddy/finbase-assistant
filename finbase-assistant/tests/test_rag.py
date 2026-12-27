from app import rag

def test_chunks_cover_all_documents():
    chunks = rag.load_chunks()
    assert len({c["source"] for c in chunks}) == 6
    assert all(c["page"] >= 1 and c["section"] for c in chunks)

def test_rupee_symbol_repaired():
    assert rag.clean("\u25a0 1,000") == "₹ 1,000"
    assert rag.clean("minimum n1,000") == "minimum ₹1,000"
