import os
import shutil
from functools import partial

import numpy as np
import pytest

from vector_lake import VectorLake


def factory_fn(
    dimension=5,
    approx_shards=243,
    size=100,
    location="/tmp/cosine_x",
    force_clean=False,
):
    db = VectorLake(location=location, dimension=dimension, approx_shards=approx_shards)
    if force_clean:
        db.delete_local()
    N = size
    D = dimension
    embeddings = np.random.rand(N, D)
    for i, em in enumerate(embeddings):
        db.add(em, metadata={"id": i}, document=f"unit test: {i}")
    return db


@pytest.fixture(scope="session")
def index_factory():
    return factory_fn


S3_TEST_BUCKET = "unittest-vector-lake"


@pytest.fixture
def s3(monkeypatch):
    """Boto3 S3 client backed by a local mock.

    By default an in-process moto mock is used. Set
    LOCALSTACK_ENDPOINT_URL to run against a real S3-compatible server
    (localstack, moto_server, minio).
    """
    boto3 = pytest.importorskip("boto3")
    # Never let the developer's real AWS profile/credentials leak into tests.
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    endpoint = os.environ.get("LOCALSTACK_ENDPOINT_URL")

    def _wipe_local_cache():
        for name in os.listdir("/tmp"):
            if name.startswith(f"vector_lake_{S3_TEST_BUCKET}"):
                shutil.rmtree(os.path.join("/tmp", name), ignore_errors=True)

    _wipe_local_cache()
    if endpoint:
        client = boto3.client("s3", endpoint_url=endpoint)
        try:
            client.create_bucket(Bucket=S3_TEST_BUCKET)
        except client.exceptions.BucketAlreadyOwnedByYou:
            pass
        yield client
        for obj in client.list_objects_v2(Bucket=S3_TEST_BUCKET).get("Contents", []):
            client.delete_object(Bucket=S3_TEST_BUCKET, Key=obj["Key"])
    else:
        moto = pytest.importorskip("moto")
        with moto.mock_aws():
            client = boto3.client("s3")
            client.create_bucket(Bucket=S3_TEST_BUCKET)
            yield client
    _wipe_local_cache()


@pytest.fixture
def s3_index_factory(s3):
    return partial(factory_fn, location=f"s3://{S3_TEST_BUCKET}")
