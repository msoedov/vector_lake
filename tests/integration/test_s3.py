import logging
import shutil

import numpy as np
import pytest

from tests.conftest import S3_TEST_BUCKET
from vector_lake import VectorLake
from vector_lake.core.index import Partition

LOCATION = f"s3://{S3_TEST_BUCKET}"
LOCAL_CACHE = f"/tmp/vector_lake_{S3_TEST_BUCKET}"


def s3_keys(s3):
    return sorted(
        o["Key"] for o in s3.list_objects_v2(Bucket=S3_TEST_BUCKET).get("Contents", [])
    )


def drop_local_cache(suffix=""):
    """Simulate opening the lake from a different machine."""
    shutil.rmtree(LOCAL_CACHE + suffix, ignore_errors=True)


@pytest.fixture
def embeddings():
    return np.random.default_rng(0).random((200, 8))


class TestS3Integration:
    def test_end_to_end_s3(self, s3_index_factory):
        index = s3_index_factory(
            dimension=5, approx_shards=243, size=0, force_clean=True
        )
        vector = np.random.rand(1, 5)[0]
        assert len(index.query(vector, 4)) == 0
        index.add(vector, metadata={"id": 1}, document="unit test")
        assert len(index.query(vector, 4)) == 1
        index.persist()
        # Reload the index
        index = s3_index_factory(dimension=5, approx_shards=243, size=0)
        closest_vectors = index.query(vector, 4)
        assert len(closest_vectors) == 1
        assert np.array_equal(closest_vectors[0]["vector"], vector)
        index.delete_remote()

    def test_reload_from_cold_cache(self, s3, embeddings):
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=16)
        for i, e in enumerate(embeddings):
            db.add(e, metadata={"i": i}, document=f"doc{i}")
        db.persist()
        assert s3_keys(s3)

        drop_local_cache()
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=16)
        assert sum(len(b) for b in db.buckets) == len(embeddings)
        rows = db.query(embeddings[7], n_results=3)
        assert rows[0]["metadata"] == {"i": 7}
        assert rows[0]["document"] == "doc7"

    def test_append_after_reload(self, s3, embeddings):
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=16)
        for i, e in enumerate(embeddings[:50]):
            db.add(e, metadata={"i": i}, document="")
        db.persist()

        drop_local_cache()
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=16)
        extra = np.random.default_rng(1).random(8)
        db.add(extra, metadata={"i": "extra", "tag": ["x"]}, document="x")
        db.persist()

        drop_local_cache()
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=16)
        assert sum(len(b) for b in db.buckets) == 51
        assert db.query(extra, 1)[0]["metadata"] == {"i": "extra", "tag": ["x"]}

    def test_remote_deletion_is_not_masked_by_local_cache(self, s3, embeddings):
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=4)
        db.add(embeddings[0], metadata={"i": 0}, document="")
        db.persist()
        for key in s3_keys(s3):
            s3.delete_object(Bucket=S3_TEST_BUCKET, Key=key)

        db = VectorLake(location=LOCATION, dimension=8, approx_shards=4)
        assert db.query(embeddings[0], 1) == []

    def test_location_with_prefix(self, s3, embeddings):
        location = f"{LOCATION}/tenant-a/v1"
        db = VectorLake(location=location, dimension=8, approx_shards=4)
        db.add(embeddings[0], metadata={"i": 0}, document="")
        db.persist()
        keys = s3_keys(s3)
        assert keys and all(k.startswith("tenant-a/v1/segment-") for k in keys)

        drop_local_cache("_tenant-a_v1")
        db = VectorLake(location=location, dimension=8, approx_shards=4)
        assert db.query(embeddings[0], 1)[0]["metadata"] == {"i": 0}
        db.delete_remote()
        assert s3_keys(s3) == []

    def test_partition_roundtrip(self, s3, embeddings):
        p = Partition(location=LOCATION, partition_key="feat", dimension=8)
        for i, e in enumerate(embeddings[:20]):
            p.add(e, metadata={"i": i}, document="")
        p.persist()
        assert s3_keys(s3) == ["segment-feat.parquet"]

        drop_local_cache()
        p = Partition(location=LOCATION, partition_key="feat", dimension=8)
        assert p.query(embeddings[3], 1)[0]["metadata"] == {"i": 3}

    def test_delete_removes_remote_objects(self, s3, embeddings):
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=16)
        for e in embeddings[:30]:
            db.add(e, metadata={"a": 1}, document="")
        db.persist()
        assert s3_keys(s3)
        db.delete()
        assert s3_keys(s3) == []

    def test_persist_with_debug_logging(self, s3, embeddings, caplog):
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=4)
        db.add(embeddings[0], metadata={"i": 0}, document="")
        with caplog.at_level(logging.DEBUG, logger="vector_lake.core.index"):
            db.persist()
        assert "bytes have been transferred" in caplog.text

    def test_missing_bucket_raises(self, s3, embeddings):
        db = VectorLake(location="s3://no-such-bucket", dimension=8, approx_shards=4)
        db.add(embeddings[0], metadata={"i": 0}, document="")
        with pytest.raises(Exception, match="NoSuchBucket|does not exist"):
            db.persist()
        shutil.rmtree("/tmp/vector_lake_no-such-bucket", ignore_errors=True)

    def test_delete_where_rewrites_and_removes_remote(self, s3, embeddings):
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=4)
        for i, e in enumerate(embeddings[:40]):
            db.add(e, metadata={"i": i}, document="")
        db.persist()
        db.delete_where(lambda r: r["metadata"]["i"] >= 20)
        db.persist()
        drop_local_cache()
        db = VectorLake(location=LOCATION, dimension=8, approx_shards=4)
        assert sorted(r["metadata"]["i"] for r in db.rows()) == list(range(20))

        db.delete_where(lambda r: True)
        db.persist()
        assert s3_keys(s3) == []
