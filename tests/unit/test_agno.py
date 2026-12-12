import asyncio
import hashlib

import numpy as np
import pytest

pytest.importorskip("agno")

from agno.filters import AND, EQ, GT, IN, NOT, OR  # noqa: E402
from agno.knowledge.document import Document  # noqa: E402
from agno.knowledge.embedder.base import Embedder  # noqa: E402

from vector_lake.agno import VectorLakeDb  # noqa: E402

DIM = 32


class FakeEmbedder(Embedder):
    """Deterministic embedder: same text, same unit vector."""

    def __init__(self):
        super().__init__(dimensions=DIM)

    def get_embedding(self, text):
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        v = np.random.default_rng(seed).normal(size=DIM)
        return list(v / np.linalg.norm(v))

    def get_embedding_and_usage(self, text):
        return self.get_embedding(text), None

    async def async_get_embedding(self, text):
        return self.get_embedding(text)

    async def async_get_embedding_and_usage(self, text):
        return self.get_embedding(text), None


TEXTS = [
    "vector lakes on s3",
    "bananas are yellow",
    "parquet is columnar",
    "llamas in the andes",
]


def docs(texts=TEXTS, **kw):
    return [
        Document(
            content=t,
            name=f"doc{i}",
            meta_data={"n": i, "kind": "even" if i % 2 == 0 else "odd"},
            **kw,
        )
        for i, t in enumerate(texts)
    ]


@pytest.fixture
def db(tmp_path):
    db = VectorLakeDb(location=str(tmp_path), embedder=FakeEmbedder(), approx_shards=4)
    db.create()
    return db


def contents(results):
    return [d.content for d in results]


def test_insert_and_search(db):
    assert not db.exists()
    db.insert("h1", docs(content_id="c1"))
    assert db.exists()
    for i, text in enumerate(TEXTS):
        top, *_ = db.search(text, limit=2)
        assert top.content == text
        assert top.name == f"doc{i}"
        assert top.content_id == "c1"
        assert top.meta_data == {"n": i, "kind": "even" if i % 2 == 0 else "odd"}
        assert len(top.embedding) == DIM


def test_persists_across_instances(db, tmp_path):
    db.insert("h1", docs())
    again = VectorLakeDb(
        location=str(tmp_path), embedder=FakeEmbedder(), approx_shards=4
    )
    assert contents(again.search(TEXTS[2], limit=1)) == [TEXTS[2]]
    assert again.content_hash_exists("h1")


def test_insert_filters_are_stored_and_searchable(db):
    db.insert("h1", docs(), filters={"source": "wiki"})
    db.insert("h2", docs(["unrelated text"]))
    assert len(db.search(TEXTS[0], limit=10, filters={"source": "wiki"})) == 4


@pytest.mark.parametrize(
    "filters, expected",
    [
        ({"kind": "odd"}, {1, 3}),
        ([EQ("kind", "even")], {0, 2}),
        ([GT("n", 1)], {2, 3}),
        ([IN("n", [0, 3])], {0, 3}),
        ([NOT(EQ("n", 0))], {1, 2, 3}),
        ([OR(EQ("n", 0), AND(EQ("kind", "odd"), GT("n", 2)))], {0, 3}),
        ([EQ("missing", 1)], set()),
    ],
)
def test_search_filters(db, filters, expected):
    db.insert("h1", docs())
    found = {d.meta_data["n"] for d in db.search("anything", limit=10, filters=filters)}
    assert found == expected


def test_user_scoping(db):
    db.insert("shared", docs(["shared doc"]))
    db.insert("a", docs(["alice doc"]), user_id="alice")
    db.insert("b", docs(["bob doc"]), user_id="bob")
    assert set(contents(db.search("doc", limit=10, user_id="alice"))) == {
        "shared doc",
        "alice doc",
    }
    assert len(db.search("doc", limit=10)) == 3
    assert db.content_hash_exists("a", user_id="alice")
    assert not db.content_hash_exists("a", user_id="bob")
    assert not db.content_hash_exists("a")


def test_upsert_replaces_same_content_hash(db):
    db.insert("h1", docs())
    assert db.upsert_available()
    db.upsert("h1", docs(["only this now"]))
    assert contents(db.search("x", limit=10)) == ["only this now"]


def test_upsert_is_per_user(db):
    db.insert("h1", docs(["alice v1"]), user_id="alice")
    db.insert("h1", docs(["bob v1"]), user_id="bob")
    db.upsert("h1", docs(["alice v2"]), user_id="alice")
    assert set(contents(db.search("x", limit=10))) == {"alice v2", "bob v1"}


def test_deletes(db):
    db.insert("h1", docs(content_id="c1"))
    db.insert("h2", docs(["other"], content_id="c2"), user_id="alice")
    ids = {d.content: d.id for d in db.search("x", limit=10)}

    assert db.id_exists(ids[TEXTS[0]])
    assert db.delete_by_id(ids[TEXTS[0]])
    assert not db.id_exists(ids[TEXTS[0]])
    assert not db.delete_by_id("nope")

    assert db.name_exists("doc1")
    assert db.delete_by_name("doc1")
    assert not db.name_exists("doc1")

    assert db.delete_by_metadata({"n": 2})
    assert not db.delete_by_metadata({"n": 2})

    assert not db.delete_by_content_id("c2", user_id="bob")
    assert db.delete_by_content_id("c2", user_id="alice")
    assert contents(db.search("x", limit=10)) == [TEXTS[3]]

    assert db.delete_by_content_id("c1")
    assert not db.exists()


def test_update_metadata(db, tmp_path):
    db.insert("h1", docs(content_id="c1"))
    db.update_metadata("c1", {"reviewed": True})
    again = VectorLakeDb(
        location=str(tmp_path), embedder=FakeEmbedder(), approx_shards=4
    )
    assert all(d.meta_data["reviewed"] is True for d in again.search("x", limit=10))
    assert len(again.search("x", limit=10, filters={"reviewed": True})) == 4


def test_similarity_threshold(tmp_path):
    db = VectorLakeDb(
        location=str(tmp_path), embedder=FakeEmbedder(), similarity_threshold=0.99
    )
    db.insert("h1", docs())
    assert contents(db.search(TEXTS[1], limit=4)) == [TEXTS[1]]


def test_drop(db):
    db.insert("h1", docs())
    db.drop()
    assert not db.exists()
    assert db.search("x") == []
    db.insert("h1", docs())
    assert len(db.search("x", limit=10)) == 4


def test_async(db):
    async def run():
        await db.async_insert("h1", docs())
        await db.async_upsert("h1", docs(["fresh"]))
        assert await db.async_exists()
        return await db.async_search("fresh", limit=1)

    assert contents(asyncio.run(run())) == ["fresh"]


def test_dimension_mismatch_is_rejected(tmp_path):
    db = VectorLakeDb(location=str(tmp_path), embedder=FakeEmbedder(), dimension=8)
    with pytest.raises(ValueError):
        db.insert("h1", docs())


def test_with_agno_knowledge(tmp_path):
    from agno.knowledge.knowledge import Knowledge

    vdb = VectorLakeDb(location=str(tmp_path), embedder=FakeEmbedder())
    knowledge = Knowledge(vector_db=vdb)
    knowledge.insert(
        name="facts",
        text_content="Llamas live in the Andes.",
        metadata={"topic": "animals"},
    )
    results = knowledge.search("Llamas live in the Andes.", max_results=1)
    assert results and "Llamas" in results[0].content
    assert results[0].meta_data.get("topic") == "animals"


def test_search_is_exact_by_default(tmp_path):
    # Low-similarity matches (typical for question -> passage) must not be lost to LSH routing.
    rng = np.random.default_rng(0)

    class Fixed(FakeEmbedder):
        table = {}

        def get_embedding(self, text):
            return self.table[text]

    q = rng.normal(size=DIM)
    q /= np.linalg.norm(q)
    texts = []
    for i in range(200):
        r = rng.normal(size=DIM)
        r -= (r @ q) * q
        r /= np.linalg.norm(r)
        c = 0.35 if i == 0 else rng.uniform(-0.2, 0.25)
        Fixed.table[f"t{i}"] = list(c * q + np.sqrt(1 - c * c) * r)
        texts.append(f"t{i}")
    Fixed.table["q"] = list(q)
    db = VectorLakeDb(location=str(tmp_path), embedder=Fixed(), approx_shards=64)
    db.insert("h", [Document(content=t) for t in texts])
    assert db.search("q", limit=1)[0].content == "t0"
    assert db.client.n_probes == db.client.num_shards
