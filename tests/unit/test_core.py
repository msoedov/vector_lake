import numpy as np
import pytest

from vector_lake.core.index import make_granularity, make_nodes


class TestMakeGranularity:
    def test_D_is_1(self):
        D = 1
        M = 10
        levels = make_granularity(D, M)
        assert len(levels) == D
        assert np.prod(levels) == M
        assert all(isinstance(level, int) for level in levels)
        assert all(level > 0 for level in levels)
        assert all(level <= M for level in levels)
        assert sum(levels) == M

    def test_positive_integers(self):
        D = 3
        M = 10
        levels = make_granularity(D, M)
        assert isinstance(levels, list)
        assert all(isinstance(level, int) for level in levels)
        assert all(level > 0 for level in levels)


class TestMakeNodes:
    def test_levels_and_num_shards_as_1(self):
        levels = [1, 1]
        num_shards = 1
        nodes = make_nodes(levels, num_shards)
        assert nodes.shape == (1, 2)
        assert np.allclose(nodes, np.array([[0.0, 0.0]]))

    def test_default_values(self):
        levels = [2, 2]
        num_shards = 4
        nodes = make_nodes(levels, num_shards)
        assert nodes.shape == (4, 2)
        assert np.allclose(
            nodes, np.array([[0.0, 0.0], [0.0, 0.5], [0.5, 0.0], [0.5, 0.5]])
        )


class TestEndToEnd:
    def test_end_to_end(self, index_factory):
        index = index_factory(
            location="/tmp/cosine/empty",
            dimension=5,
            approx_shards=243,
            size=0,
            force_clean=True,
        )
        vector = np.random.rand(1, 5)[0]
        closest_vectors = index.query(vector, 4)
        assert len(closest_vectors) == 0
        index.add(vector, metadata={"id": 1}, document="unit test")
        closest_vectors = index.query(vector, 4)
        assert len(closest_vectors) == 1
        index.persist()
        # Reload the index
        index = index_factory(
            location="/tmp/cosine/empty",
            dimension=5,
            approx_shards=243,
            size=0,
        )
        closest_vectors = index.query(vector, 4)
        assert len(closest_vectors) == 1
        assert np.array_equal(closest_vectors[0]["vector"], vector)


class TestMetadataRoundtrip:
    def test_heterogeneous_metadata_survives_persist(self, tmp_path):
        from vector_lake import VectorLake

        db = VectorLake(location=str(tmp_path), dimension=4, approx_shards=1)
        v = np.ones(4)
        metas = [{"a": 1}, {"b": "x"}, {"a": "str now", "nested": {"k": [1, 2]}}]
        for m in metas:
            db.add(v, metadata=m, document="")
        db.persist()

        db = VectorLake(location=str(tmp_path), dimension=4, approx_shards=1)
        got = [r["metadata"] for r in db.query(v, n_results=3)]
        assert sorted(map(str, got)) == sorted(map(str, metas))


class TestPartition:
    def test_partition_add_query_local(self, tmp_path):
        from vector_lake.core.index import Partition

        p = Partition(location=str(tmp_path), partition_key="feat", dimension=4)
        vecs = np.random.default_rng(0).random((10, 4))
        for i, v in enumerate(vecs):
            p.add(v, metadata={"i": i}, document="")
        p.persist()
        p = Partition(location=str(tmp_path), partition_key="feat", dimension=4)
        assert p.query(vecs[4], 1)[0]["metadata"] == {"i": 4}


def _clustered(n, d, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(50, d))
    x = centers[rng.integers(0, 50, n)] + 0.35 * rng.normal(size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class TestSearchQuality:
    @pytest.mark.parametrize("approx_shards", [1, 16, 243])
    def test_recall_at_10_against_brute_force(self, tmp_path, approx_shards):
        from vector_lake import VectorLake

        data = _clustered(3100, 64)
        queries, X = data[:100], data[100:]
        db = VectorLake(
            location=str(tmp_path), dimension=64, approx_shards=approx_shards
        )
        for i, x in enumerate(X):
            db.add(x, metadata={"i": i})
        hits = 0
        for q in queries:
            truth = set(np.argsort(-(X @ q))[:10])
            hits += len(truth & {r["metadata"]["i"] for r in db.query(q, n_results=10)})
        assert hits / (len(queries) * 10) >= 0.95

    def test_scores_are_sorted_cosine_distances(self, tmp_path):
        from vector_lake import VectorLake

        X = _clustered(500, 16)
        db = VectorLake(location=str(tmp_path), dimension=16, approx_shards=4)
        for i, x in enumerate(X):
            db.add(x, metadata={"i": i})
        pairs = db.query_with_scores(X[3], n_results=5)
        assert pairs[0][0]["metadata"] == {"i": 3}
        assert pairs[0][1] == pytest.approx(0.0, abs=1e-5)
        distances = [d for _, d in pairs]
        assert distances == sorted(distances)

    def test_hnsw_mode_still_works(self, tmp_path):
        from vector_lake import VectorLake

        X = _clustered(300, 16)
        db = VectorLake(
            location=str(tmp_path), dimension=16, approx_shards=1, use_hnsw=True
        )
        for i, x in enumerate(X):
            db.add(x, metadata={"i": i})
        assert db.query(X[10], 1)[0]["metadata"] == {"i": 10}

    def test_zero_vector_does_not_crash(self, tmp_path):
        from vector_lake import VectorLake

        db = VectorLake(location=str(tmp_path), dimension=4, approx_shards=1)
        db.add(np.zeros(4), metadata={"z": 1})
        db.add(np.ones(4), metadata={"o": 1})
        assert len(db.query(np.zeros(4), 2)) == 2


class TestValidation:
    def test_wrong_dimension_rejected(self, tmp_path):
        from vector_lake import VectorLake
        from vector_lake.core.index import Partition

        db = VectorLake(location=str(tmp_path), dimension=4, approx_shards=4)
        with pytest.raises(ValueError, match="shape"):
            db.add(np.ones(7), metadata={})
        with pytest.raises(ValueError, match="shape"):
            db.query(np.ones(3))
        p = Partition(location=str(tmp_path), partition_key="p", dimension=4)
        with pytest.raises(ValueError, match="shape"):
            p.add(np.ones(7), metadata={})

    def test_unknown_argument_rejected(self, tmp_path):
        from vector_lake.core.index import Partition

        with pytest.raises(TypeError, match="key"):
            Partition(location=str(tmp_path), key="feature", dimension=4)

    @pytest.mark.parametrize("key", ["tenant/a", "../escape", ".hidden", "", "a\\b"])
    def test_invalid_partition_key_rejected(self, tmp_path, key):
        from vector_lake.core.index import Partition

        with pytest.raises(ValueError, match="partition_key"):
            Partition(location=str(tmp_path), partition_key=key, dimension=4)

    def test_empty_metadata_and_custom_id_roundtrip(self, tmp_path):
        from vector_lake import VectorLake

        db = VectorLake(location=str(tmp_path), dimension=4, approx_shards=1)
        uid = db.add(np.ones(4), metadata={}, document="d", id="my-id")
        assert uid == "my-id"
        db.persist()
        row = VectorLake(location=str(tmp_path), dimension=4, approx_shards=1).query(
            np.ones(4), 1
        )[0]
        assert row["metadata"] == {} and row["id"] == "my-id"


class TestRowOperations:
    def _lake(self, tmp_path, n=200, shards=16):
        from vector_lake import VectorLake

        X = _clustered(n, 16, seed=1)
        db = VectorLake(location=str(tmp_path), dimension=16, approx_shards=shards)
        for i, x in enumerate(X):
            db.add(x, metadata={"i": i, "odd": i % 2 == 1}, id=f"row-{i}")
        db.persist()
        return db, X

    def _reopen(self, tmp_path):
        from vector_lake import VectorLake

        return VectorLake(location=str(tmp_path), dimension=16, approx_shards=16)

    def test_delete_where_persists(self, tmp_path):
        db, X = self._lake(tmp_path)
        assert db.delete_where({"odd": True}) == 100
        db.persist()
        db = self._reopen(tmp_path)
        rows = list(db.rows())
        assert len(rows) == 100
        assert all(r["metadata"]["i"] % 2 == 0 for r in rows)
        assert db.query(X[3], n_results=1)[0]["metadata"]["i"] != 3

    def test_delete_then_append_then_reload(self, tmp_path):
        db, X = self._lake(tmp_path)
        db.delete_where(lambda r: r["id"] == "row-5")
        db.add(X[5], metadata={"i": "new"}, id="row-5b")
        db.persist()
        db = self._reopen(tmp_path)
        assert len(list(db.rows())) == 200
        assert db.query(X[5], n_results=1)[0]["id"] == "row-5b"

    def test_delete_everything_removes_shard_files(self, tmp_path):
        db, _ = self._lake(tmp_path)
        db.delete_where(lambda r: True)
        db.persist()
        assert not list(tmp_path.glob("*.parquet"))
        assert list(self._reopen(tmp_path).rows()) == []

    def test_update_where_persists(self, tmp_path):
        db, X = self._lake(tmp_path)

        def tag(row):
            row["metadata"] = {**row["metadata"], "tag": "x"}

        assert db.update_where({"i": 7}, tag) == 1
        db.persist()
        db = self._reopen(tmp_path)
        assert db.query(X[7], n_results=1)[0]["metadata"] == {
            "i": 7,
            "odd": True,
            "tag": "x",
        }

    def test_filtered_query_reaches_unprobed_shards(self, tmp_path):
        db, X = self._lake(tmp_path, shards=64)
        # The query vector routes far from row 0, but the filter must still find it.
        far = -X[0]
        rows = db.query(far, n_results=3, n_probes=1, where={"i": 0})
        assert [r["metadata"]["i"] for r in rows] == [0]

    def test_filtered_query_is_exact_within_filter(self, tmp_path):
        db, X = self._lake(tmp_path)
        q = X[10]
        even = np.array([i for i in range(len(X)) if i % 2 == 0])
        truth = list(even[np.argsort(-(X[even] @ q))[:5]])
        got = [
            r["metadata"]["i"]
            for r in db.query(q, n_results=5, where={"odd": False}, n_probes=16)
        ]
        assert got == truth

    def test_bad_where(self, tmp_path):
        db, X = self._lake(tmp_path, n=10)
        with pytest.raises(TypeError):
            db.query(X[0], where=["nope"])


def test_sparse_lake_returns_k_rows_when_it_has_them(tmp_path):
    from vector_lake import VectorLake

    X = _clustered(5, 16, seed=3)
    db = VectorLake(location=str(tmp_path), dimension=16, approx_shards=64, n_probes=1)
    for i, x in enumerate(X):
        db.add(x, metadata={"i": i})
    assert len(db.query(X[0], n_results=10)) == 5
    assert db.query(X[0], n_results=1)[0]["metadata"]["i"] == 0


def test_reads_legacy_gzip_shards(tmp_path):
    from vector_lake import VectorLake

    X = _clustered(50, 8, seed=4)
    db = VectorLake(location=str(tmp_path), dimension=8, approx_shards=1)
    for i, x in enumerate(X):
        db.add(x, metadata={"i": i})
    db.persist()
    shard = next(tmp_path.glob("*.parquet"))
    import pandas as pd

    pd.read_parquet(shard).to_parquet(
        shard, compression="gzip"
    )  # as written by <=0.0.5
    db = VectorLake(location=str(tmp_path), dimension=8, approx_shards=1)
    db.add(X[0], metadata={"i": "new"})
    db.persist()
    db = VectorLake(location=str(tmp_path), dimension=8, approx_shards=1)
    assert len(list(db.rows())) == 51


@pytest.mark.parametrize("approx_shards", [1, 2])
def test_rows_after_reopen_loads_every_shard(tmp_path, approx_shards):
    from vector_lake import VectorLake

    X = _clustered(20, 8, seed=5)
    db = VectorLake(location=str(tmp_path), dimension=8, approx_shards=approx_shards)
    for i, x in enumerate(X):
        db.add(x, metadata={"i": i})
    db.persist()
    db = VectorLake(location=str(tmp_path), dimension=8, approx_shards=approx_shards)
    for bucket in db.buckets[1:]:
        bucket._lazy_load()  # leave exactly one shard unloaded
    assert len(list(db.rows())) == 20
