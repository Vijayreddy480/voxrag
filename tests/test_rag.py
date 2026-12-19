import json

import pytest

from voxrag.rag import HashEmbedder, HybridIndex, Page, chunk_pages, format_hits, load_documents, tokenize


def test_loader_reads_supported_files_only(docs_dir):
    pages = load_documents(docs_dir)
    assert sorted(p.source for p in pages) == ["fees.txt", "hostel.md"]


def test_loader_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")


def test_chunks_keep_their_section(docs_dir):
    chunks = chunk_pages(load_documents(docs_dir))
    by_section = {c.section: c.text for c in chunks if c.source == "hostel.md"}
    assert "10 pm" in by_section["Timings"]
    assert "7:30" in by_section["Mess"]
    assert all("#" not in c.text for c in chunks)


def test_long_text_is_split_with_overlap():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_pages([Page("long.txt", 1, " ".join(words))], max_words=100, overlap_words=20)
    assert len(chunks) >= 5
    assert all(len(c.text.split()) <= 100 for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]
    covered = set()
    for c in chunks:
        covered.update(c.text.split())
    assert covered == set(words)


def test_paragraphs_are_packed_until_full():
    text = "\n\n".join(" ".join(f"p{p}w{i}" for i in range(30)) for p in range(3))
    chunks = chunk_pages([Page("t.txt", 1, text)], max_words=100, overlap_words=10)
    assert len(chunks) == 1


def test_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        chunk_pages([], max_words=10, overlap_words=10)


def test_citation_format():
    pdf = chunk_pages([Page("rules.pdf", 3, "Some text here.")])[0]
    md = chunk_pages([Page("a.md", 1, "## Fees\n\nSome text.")])[0]
    assert pdf.citation == "rules.pdf, page 3"
    assert md.citation == "a.md / Fees"


def test_tokenize_drops_stopwords():
    assert tokenize("What is the fee for the hostel?") == ["fee", "hostel"]


def test_hybrid_search_finds_the_right_chunk(docs_dir):
    index = HybridIndex.build(chunk_pages(load_documents(docs_dir)), HashEmbedder())
    hits = index.search("when do hostel gates close", k=2)
    assert hits[0].chunk.section == "Timings"
    assert hits[0].bm25_rank == 1


def test_search_empty_inputs():
    index = HybridIndex.build([], HashEmbedder())
    assert index.search("anything") == []
    index2 = HybridIndex.build(chunk_pages([Page("a.txt", 1, "hello world")]), HashEmbedder())
    assert index2.search("   ") == []


def test_reranker_order_wins(docs_dir):
    class PreferMess:
        name = "prefer-mess"

        def score(self, query, texts):
            return [1.0 if "Dinner" in t else 0.0 for t in texts]

    chunks = chunk_pages(load_documents(docs_dir))
    index = HybridIndex.build(chunks, HashEmbedder(), PreferMess())
    assert index.search("hostel gates close")[0].chunk.section == "Mess"


def test_save_and_load_roundtrip(docs_dir, tmp_path):
    index = HybridIndex.build(chunk_pages(load_documents(docs_dir)), HashEmbedder())
    index.save(tmp_path / "idx")
    loaded = HybridIndex.load(tmp_path / "idx", HashEmbedder())
    assert [c.text for c in loaded.chunks] == [c.text for c in index.chunks]
    assert loaded.search("cash")[0].chunk.source == "fees.txt"


def test_load_refuses_a_different_embedder(docs_dir, tmp_path):
    HybridIndex.build(chunk_pages(load_documents(docs_dir)), HashEmbedder()).save(tmp_path / "idx")
    meta = json.loads((tmp_path / "idx" / "chunks.json").read_text(encoding="utf-8"))
    meta["embedder"] = "some-other-model"
    (tmp_path / "idx" / "chunks.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="rebuild"):
        HybridIndex.load(tmp_path / "idx", HashEmbedder())


def test_format_hits(docs_dir):
    index = HybridIndex.build(chunk_pages(load_documents(docs_dir)), HashEmbedder())
    out = format_hits(index.search("dinner time", k=1))
    assert out.startswith("[1] Source: hostel.md / Mess")
    assert format_hits([]) == "No passages in the documents match this question."
