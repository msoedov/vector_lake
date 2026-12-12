import pytest

pytest.importorskip("langchain_core")

from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402

from vector_lake.langchain import VectorLakeStore  # noqa: E402

TEXTS = [
    "vector lake stores vectors on s3",
    "bananas are yellow",
    "parquet files are columnar",
    "llamas live in the andes",
]


@pytest.fixture
def store(tmp_path):
    return VectorLakeStore.from_texts(
        TEXTS,
        DeterministicFakeEmbedding(size=32),
        metadatas=[{"n": i} for i in range(len(TEXTS))],
        location=str(tmp_path),
    )


def test_dimension_inferred_from_embedding(store):
    assert store.client.dimension == 32


def test_similarity_search_returns_documents(store):
    for i, text in enumerate(TEXTS):
        doc = store.similarity_search(text, k=1)[0]
        assert doc.page_content == text
        assert doc.metadata == {"n": i}
        assert doc.id


def test_scores_and_relevance(store):
    (doc, distance), *_ = store.similarity_search_with_score(TEXTS[1], k=2)
    assert doc.page_content == TEXTS[1]
    assert distance == pytest.approx(0.0, abs=1e-5)
    (_, relevance), *_ = store.similarity_search_with_relevance_scores(TEXTS[1], k=1)
    assert relevance == pytest.approx(1.0, abs=1e-5)


def test_mmr_and_retriever(store):
    docs = store.max_marginal_relevance_search(TEXTS[2], k=2, fetch_k=4)
    assert len(docs) == 2 and docs[0].page_content == TEXTS[2]
    retrieved = store.as_retriever(search_kwargs={"k": 1}).invoke(TEXTS[3])
    assert retrieved[0].page_content == TEXTS[3]


def test_ids_and_persistence(tmp_path):
    emb = DeterministicFakeEmbedding(size=16)
    store = VectorLakeStore(location=str(tmp_path), embedding=emb)
    ids = store.add_texts(iter(["a", "b"]), ids=["id-a", "id-b"])
    assert ids == ["id-a", "id-b"]
    reopened = VectorLakeStore(location=str(tmp_path), embedding=emb)
    assert reopened.similarity_search("b", k=1)[0].id == "id-b"


def test_search_is_exact_by_default(tmp_path):
    store = VectorLakeStore(
        location=str(tmp_path),
        embedding=DeterministicFakeEmbedding(size=8),
        approx_shards=64,
    )
    assert store.client.n_probes == store.client.num_shards
    approx = VectorLakeStore(
        location=str(tmp_path),
        embedding=DeterministicFakeEmbedding(size=8),
        approx_shards=64,
        n_probes=4,
    )
    assert approx.client.n_probes == 4


def test_filter(store):
    assert [
        d.metadata["n"] for d in store.similarity_search(TEXTS[0], k=4, filter={"n": 2})
    ] == [2]
    found = store.similarity_search(TEXTS[0], k=4, filter=lambda m: m["n"] >= 2)
    assert {d.metadata["n"] for d in found} == {2, 3}
    pairs = store.similarity_search_with_score(TEXTS[0], k=4, filter={"n": 1})
    assert [d.metadata["n"] for d, _ in pairs] == [1]
    assert [
        d.metadata["n"]
        for d in store.max_marginal_relevance_search(TEXTS[0], k=2, filter={"n": 3})
    ] == [3]


def test_delete_and_get_by_ids(store, tmp_path):
    ids = store.add_texts(["temporary"], ids=["tmp-1"])
    assert ids == ["tmp-1"]
    assert [d.page_content for d in store.get_by_ids(["tmp-1", "missing"])] == [
        "temporary"
    ]
    assert store.delete(["tmp-1"]) is True
    assert store.delete(["tmp-1"]) is False
    assert store.get_by_ids(["tmp-1"]) == []
    reopened = VectorLakeStore(
        location=str(tmp_path), embedding=DeterministicFakeEmbedding(size=32)
    )
    assert reopened.get_by_ids(["tmp-1"]) == []
    assert len(reopened.similarity_search("x", k=10)) == len(TEXTS)
