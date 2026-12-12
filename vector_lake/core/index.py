from __future__ import annotations

import datetime
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
import pytz
from pydantic import BaseModel, Field, PrivateAttr
from sklearn.metrics.pairwise import cosine_similarity

from vector_lake.core.hnsw import HNSW

# Optional dependencies
try:
    import boto3
except ImportError:
    boto3 = object()


logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# boto3.client() on the default session is not thread-safe; clients are.
_s3_client_lock = threading.Lock()
MAX_PARALLEL_LOADS = 16


class LSH:
    def __init__(self, dim, num_hashes, bucket_size=100_000, random_seed=42):
        """Initialize LSH object.

        dim: Dimension of vectors
        num_hashes: Number of hash functions (hyperplanes) to use
        bucket_size: Size of hash buckets
        """
        self.dim = dim
        self.num_hashes = num_hashes
        self.bucket_size = bucket_size
        np.random.seed(random_seed)
        self.hyperplanes = np.random.randn(self.num_hashes, self.dim)
        self.buckets = {}

    @property
    def max_partitions(self):
        return 2**self.num_hashes

    def _hash(self, vector):
        """Hashes a vector using all hyperplanes.

        Uses vectorized dot product and bitwise operations.
        """
        # Vectorized dot product: shape (num_hashes,)
        projections = self.hyperplanes @ vector
        # Convert to binary and pack into integer
        bits = (projections > 0).astype(np.uint64)
        # Build integer from binary array using powers of 2
        return int(bits @ (1 << np.arange(self.num_hashes, dtype=np.uint64)))

    route = _hash

    def neighbors(self, hash_val: int, max_distance: int = 1) -> list[int]:
        """Get neighboring hashes within Hamming distance."""
        neighbors = [hash_val]
        if max_distance >= 1:
            # Flip each bit to get Hamming distance 1 neighbors
            for i in range(self.num_hashes):
                neighbor = hash_val ^ (1 << i)
                neighbors.append(neighbor)
        return neighbors

    def probe_sequence(self, vector, n_probes: int) -> list[int]:
        """Return up to ``n_probes`` bucket ids, most promising first.

        Query-directed multi-probe LSH: a bucket's cost is the summed
        |projection| of the hyperplanes on which it differs from the query's
        own bucket, i.e. how far the query is from crossing into it.
        """
        projections = self.hyperplanes @ vector
        n_probes = max(1, min(n_probes, self.max_partitions))
        home = self._hash(vector)
        if n_probes == 1:
            return [home]
        bit_values = 1 << np.arange(self.num_hashes, dtype=np.int64)
        buckets = np.arange(self.max_partitions, dtype=np.int64)
        flipped = ((buckets[:, None] ^ home) & bit_values) != 0
        cost = flipped @ np.abs(projections)
        order = np.argsort(cost, kind="stable")[:n_probes]
        return [int(b) for b in order]

    def insert(self, vector, label):
        """Inserts a vector into the LSH structure.

        vector: The vector to insert
        label: An identifier for the vector
        """
        h = self._hash(vector)
        if h not in self.buckets:
            self.buckets[h] = []
        if len(self.buckets[h]) < self.bucket_size:
            self.buckets[h].append((vector, label))

    def query(self, vector):
        """Queries the LSH structure for similar vectors to the given vector.

        vector: The vector to query
        Returns a list of similar vectors and their labels.
        """
        h = self._hash(vector)
        return self.buckets.get(h, [])


def make_granularity(D: int, M: int) -> list:
    if D <= 0 or M <= 0:
        raise ValueError("D and M must be positive integers")

    base = M ** (1 / D)  # Base level for each dimension
    # Initialize levels with the floor of base
    levels = [int(base) for _ in range(D)]
    # Assign the remaining splits (if any) to the first dimensions
    i = 0
    k = i
    while np.prod(levels) < M:
        levels[i] += 1
        k = i
        i = (i + 1) % D
    if np.prod(levels) > M:
        levels[k] -= 1
    return levels


def make_nodes(levels, num_shards):
    nodes = np.array(list(product(*[np.arange(_l) for _l in levels])))

    zeros_nodes = np.zeros_like(nodes).astype(float)
    for k, row in enumerate(nodes):
        for i, val in enumerate(row):
            zeros_nodes[k][i] = float(val) / float(levels[i])
    return zeros_nodes


def timer_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed_time = end_time - start_time
        logger.debug(
            f"VPS for {func.__name__}: {1/max(elapsed_time, 1e-9):.1f} vectors per second"
        )
        return result

    return wrapper


executor = ThreadPoolExecutor(5)


def experimental_calculate_monthly_s3_costs(file_size_gb):
    """Calculates monthly S3 costs based on size of uploaded files.

    Args:
        file_size_gb (float): The size of the file in gigabytes.

    Returns:
        float: The monthly cost in USD.
    """
    cost_per_gb_per_month = 0.023  # as of cutoff in September 2021
    monthly_cost = file_size_gb * cost_per_gb_per_month

    return monthly_cost


# TODO: unused
def cosine_similarity_p(data_vectors, target, num_groups=5, split_if_more=50):
    if len(data_vectors) <= split_if_more:
        return cosine_similarity(data_vectors, target)

    data_groups = np.array_split(data_vectors, num_groups)

    most_similar_all = []

    for most_similar_indices in executor.map(
        lambda group: cosine_similarity(group, target), data_groups
    ):
        most_similar_all.append(most_similar_indices)

    return np.concatenate(most_similar_all)


class LazyBucket(BaseModel):
    """This class is a representation of a "lazy" data bucket for a distributed
    search system. The lazy loading technique is used to defer initialization
    of an object until the point at which it is needed.

    Attributes:
        db_location (str): The path to the location where the bucket data is stored.
        segment_index (int): The index of the current segment. This index is used to name the bucket file.
        bucket_name (str, optional): The name of the parquet file where the bucket data is stored.
                                     The segment index will be inserted in place of '{}'. Defaults to "segment-{}.parquet".
        metadata_name (str, optional): The name of the json file where the metadata associated with the bucket is stored.
                                        The segment index will be inserted in place of '{}'. Defaults to "segment-{}-metadata.json".
        loaded (bool, optional): A flag that indicates whether the bucket has been loaded. Defaults to False.
        dirty (bool, optional): A flag that indicates whether there are unsaved changes in the bucket. Defaults to False.
        frame (pandas.DataFrame | None, optional): The pandas DataFrame that contains the data of the bucket. Defaults to None.
        frame_schema (list[str], optional): The schema of the DataFrame. Defaults to ["id", "vector", "metadata", "document", "timestamp"].
        vectors (list): A list to store vectors from the DataFrame for easy access and manipulation. Defaults to an empty list.
        dirty_rows (list): A list to store new rows that haven't been added to the DataFrame yet. Defaults to an empty list.
    """

    db_location: str
    segment_index: str
    bucket_name: str = "segment-{}.parquet"
    metadata_name: str = "segment-{}-metadata.json"
    loaded: bool = False
    dirty: bool = False
    frame: Any | None = None
    frame_schema: list[str] = Field(
        default_factory=lambda: ["id", "vector", "metadata", "document", "timestamp"]
    )
    vectors: list = Field(default_factory=list)
    dirty_rows: list = Field(default_factory=list)
    hnsw: Any = None
    # Exact (brute-force, vectorised) search is the default: it is exact and,
    # for shards up to a few hundred thousand rows, faster than the pure
    # Python HNSW graph, which also has to be rebuilt on every load.
    # Set use_hnsw=True to search large shards approximately instead.
    use_hnsw: bool = False
    attrs: dict[str, Any] = Field(default_factory=dict)
    _synced_rows: int = PrivateAttr(0)
    _matrix: Any = PrivateAttr(None)
    # Set when rows were removed or changed: the next sync rewrites the shard
    # instead of appending to it.
    _rewrite: bool = PrivateAttr(False)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._synced_rows = 0
        self._matrix = None
        self._rewrite = False

    def __repr__(self):
        return f"<{self.__class__.__name__}({self.segment_index=} {len(self.vectors)=} {self.dirty=} {self.loaded=} )>"

    @property
    def key(self):
        return self.bucket_name.format(self.segment_index)

    @property
    def frame_location(self):
        bucket_name = self.bucket_name.format(self.segment_index)
        return f"{self.db_location}/{bucket_name}"

    @staticmethod
    def _json_safe_attr(value):
        if isinstance(value, (datetime.datetime, datetime.date)):
            return value.isoformat()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (list, tuple)):
            return [LazyBucket._json_safe_attr(v) for v in value]
        if isinstance(value, dict):
            return {k: LazyBucket._json_safe_attr(v) for k, v in value.items()}
        try:
            json.dumps(value)
            return value
        except TypeError:
            return str(value)

    @classmethod
    def _encode_metadata(cls, metadata):
        if isinstance(metadata, str):
            return metadata
        return json.dumps(cls._json_safe_attr(metadata))

    @staticmethod
    def _decode_metadata(metadata):
        if isinstance(metadata, str):
            try:
                return json.loads(metadata)
            except ValueError:
                return metadata
        return metadata  # legacy struct-encoded fragments

    def _lazy_load(self):
        if self.loaded:
            return

        if not os.path.exists(self.frame_location):
            # Empty shard: skip the DataFrame round-trip (queries on sparse
            # lakes may open many of these).
            self.frame = pd.DataFrame(columns=self.frame_schema)
            self.attrs = {}
            self.vectors = []
            self.dirty_rows = []
            self._synced_rows = 0
            self._matrix = None
            self.hnsw = None
            self._rewrite = False
            self.loaded = True
            return
        self.frame = pd.read_parquet(self.frame_location)
        self.attrs = dict(self.frame.attrs)
        if list(self.frame.columns) != self.frame_schema:
            raise ValueError(f"Invalid frame_schema {self.frame.columns=}")
        if len(self.frame):
            # Normalise legacy struct-encoded metadata so appends stay one type.
            self.frame["metadata"] = [
                self._encode_metadata(self._decode_metadata(m))
                for m in self.frame["metadata"]
            ]
        self.loaded = True
        self.vectors = self.frame["vector"].tolist()
        self.dirty_rows = self.frame.to_dict("records")
        for row in self.dirty_rows:
            row["metadata"] = self._decode_metadata(row["metadata"])
        self._synced_rows = len(self.dirty_rows)
        self._matrix = None
        self.hnsw = None
        self._rewrite = False

    def append(self, vector: np.ndarray, **attrs):
        if not self.loaded:
            self._lazy_load()
        uid = attrs.get("id") or uuid.uuid1().urn
        vector = np.asarray(vector)
        document = {
            "id": uid,
            "vector": vector,
            "metadata": attrs.get("metadata", {"name": "unknown"}),
            "document": attrs.get("document", ""),
            "timestamp": attrs.get("timestamp", datetime.datetime.now(pytz.UTC)),
        }

        self.dirty_rows.append(document)
        self.dirty = True
        self.vectors.append(vector)
        if self.hnsw is not None:
            self.hnsw.add(vector)
        return uid

    def _normalised_matrix(self):
        """Unit-normalised float32 matrix of all vectors, grown incrementally."""
        have = 0 if self._matrix is None else len(self._matrix)
        if have < len(self.vectors):
            new = np.asarray(np.stack(self.vectors[have:]), dtype=np.float32)
            norms = np.linalg.norm(new, axis=1, keepdims=True)
            new = new / np.where(norms == 0, 1, norms)
            self._matrix = (
                new if self._matrix is None else np.vstack([self._matrix, new])
            )
        return self._matrix

    def remove(self, predicate) -> int:
        """Remove rows for which ``predicate(row)`` is true; return how many."""
        self._lazy_load()
        keep = [i for i, row in enumerate(self.dirty_rows) if not predicate(row)]
        removed = len(self.dirty_rows) - len(keep)
        if removed:
            self.dirty_rows = [self.dirty_rows[i] for i in keep]
            self.vectors = [self.vectors[i] for i in keep]
            self._matrix = None
            self.hnsw = None
            self._rewrite = True
            self.dirty = True
        return removed

    def update(self, predicate, fn) -> int:
        """Apply ``fn(row)`` in place to rows matching ``predicate``; return how many.

        ``fn`` may change ``metadata`` and ``document``; ``vector`` and ``id``
        must stay as they are.
        """
        self._lazy_load()
        changed = 0
        for row in self.dirty_rows:
            if predicate(row):
                fn(row)
                changed += 1
        if changed:
            self._rewrite = True
            self.dirty = True
        return changed

    def search(
        self,
        vector: np.ndarray,
        k: int = 4,
        ef: int | None = None,
        where=None,
    ):
        """Return up to ``k`` ``(row_index, cosine_distance)`` pairs, nearest first.

        ``where`` is an optional ``predicate(row) -> bool``; only matching rows
        are returned. Filtered searches are always exact.
        """
        self._lazy_load()
        if not self.vectors:
            return []
        if where is not None:
            mask = np.fromiter(
                (bool(where(row)) for row in self.dirty_rows),
                dtype=bool,
                count=len(self.dirty_rows),
            )
            if not mask.any():
                return []
            matrix = self._normalised_matrix()
            q = np.asarray(vector, dtype=np.float32)
            q_norm = np.linalg.norm(q)
            sims = matrix @ (q / q_norm if q_norm else q)
            candidates = np.flatnonzero(mask)
            k = min(k, len(candidates))
            sub = sims[candidates]
            top = np.argpartition(-sub, k - 1)[:k]
            top = top[np.argsort(-sub[top], kind="stable")]
            return [(int(candidates[i]), float(1.0 - sub[i])) for i in top]
        if self.use_hnsw:
            if self.hnsw is None:
                self.hnsw = HNSW("cosine", m0=16, ef=50)
                for v in self.vectors:
                    self.hnsw.add(v)
            search_ef = ef if ef is not None else max(50, 2 * k)
            return self.hnsw.search(vector, k, ef=search_ef)
        matrix = self._normalised_matrix()
        q = np.asarray(vector, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        sims = matrix @ (q / q_norm if q_norm else q)
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top], kind="stable")]
        return [(int(i), float(1.0 - sims[i])) for i in top]

    def sync(self, **attrs):
        if not self.dirty:
            return

        if self._rewrite:
            if not self.dirty_rows:
                self.frame = pd.DataFrame(columns=self.frame_schema)
                self._remove_stored()
                self._synced_rows = 0
                self._rewrite = False
                self.dirty = False
                return
            self.frame = pd.DataFrame(columns=self.frame_schema)
            self._synced_rows = 0

        new_rows = self.dirty_rows[self._synced_rows :]
        if not new_rows:
            self.dirty = False
            return

        new_frame = pd.DataFrame(new_rows, columns=self.frame_schema)
        # Store metadata as JSON so rows with heterogeneous keys/value types
        # round-trip unchanged (a parquet struct column would coerce them).
        new_frame["metadata"] = [
            self._encode_metadata(m) for m in new_frame["metadata"]
        ]
        self.frame = pd.concat([self.frame, new_frame], ignore_index=True)
        # TODO: eval last sync time
        self.frame.attrs["last_update"] = self._json_safe_attr(
            datetime.datetime.now(pytz.UTC)
        )
        for k, v in attrs.items():
            self.frame.attrs[k] = self._json_safe_attr(v)
        # Ensure parquet metadata is JSON serializable
        self.frame.attrs = {
            key: self._json_safe_attr(val) for key, val in self.frame.attrs.items()
        }

        os.makedirs(self.db_location, exist_ok=True)
        self.frame.to_parquet(self.frame_location, compression="zstd")
        self._synced_rows = len(self.dirty_rows)
        self._rewrite = False
        self.dirty = False

    def _remove_stored(self):
        """Remove the stored shard after its last row was deleted."""
        self.delete()

    def delete(self):
        """This function deletes a file if it exists at a specified location.

        :return: If the file specified by `self.frame_location` does not exist, the function returns nothing
        (i.e., `None`). If the file exists and is successfully deleted, the function also returns nothing.
        If an exception occurs during the deletion process, the function catches the exception and does not
        re-raise it, so it also returns nothing.
        """
        if not os.path.exists(self.frame_location):
            return
        try:
            os.remove(self.frame_location)
        except Exception:
            ...

    def __len__(self):
        if not self.loaded:
            self._lazy_load()
        return len(self.vectors)

    def memory_footprint(self):
        if self.frame is None:
            return 0
        return self.frame.memory_usage(deep=True).sum()

    def delete_local(self):
        return self.delete()

    def delete_remote(self):
        return ...


class S3Bucket(LazyBucket):
    remote_location: str = ""
    s3_bucket: str = ""
    s3_prefix: str = ""
    bytes_transferred: int = 0
    _local_storage: str = PrivateAttr("")
    _client: Any = PrivateAttr(None)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.remote_location = self.db_location.replace("s3://", "", 1).strip("/")
        bucket, _, prefix = self.remote_location.partition("/")
        self.s3_bucket = bucket
        self.s3_prefix = f"{prefix}/" if prefix else ""
        self._local_storage = (
            f"/tmp/vector_lake_{self.remote_location.replace('/', '_')}"
        )
        self.db_location = self.local_storage

    @property
    def local_storage(self):
        return self._local_storage

    @property
    def key(self):
        return f"{self.s3_prefix}{self.bucket_name.format(self.segment_index)}"

    @property
    def s3_client(self):
        if boto3 is object:
            raise RuntimeError(
                "boto3 is not installed; install the s3 extra to enable remote storage."
            )
        if self._client is None:
            with _s3_client_lock:
                self._client = boto3.client(
                    "s3", endpoint_url=os.environ.get("LOCALSTACK_ENDPOINT_URL")
                )
        return self._client

    def _lazy_load(self):
        if self.loaded:
            return
        logger.info(f"Loading fragment {self.key} from S3")
        client = self.s3_client
        os.makedirs(os.path.dirname(self.frame_location), exist_ok=True)
        try:
            client.download_file(self.s3_bucket, self.key, Filename=self.frame_location)
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "response", {}).get("ResponseMetadata", {})
            if status.get("HTTPStatusCode") == 404:
                # S3 is the source of truth: a missing fragment means an empty
                # shard, so drop any stale local copy instead of serving it.
                if os.path.exists(self.frame_location):
                    os.remove(self.frame_location)
            else:
                logger.warning(
                    "S3 unavailable for %s, falling back to local fragment: %s",
                    self.key,
                    exc,
                )
        super()._lazy_load()

    def sync(self):
        if not self.dirty:
            return
        super().sync()
        if self.frame.empty:
            return
        logger.info(f"Uploading fragment {self.key} to S3")
        self.s3_client.upload_file(
            self.frame_location,
            self.s3_bucket,
            self.key,
            Callback=self.upload_progress_callback(self.key),
        )
        self.dirty = False

    def upload_progress_callback(self, key):
        def upload_progress_callback(bytes_transferred):
            self.bytes_transferred += bytes_transferred
            logger.debug(
                "%s: %s bytes have been transferred", key, self.bytes_transferred
            )

        return upload_progress_callback

    def delete_local(self):
        super().delete()

    def _remove_stored(self):
        super().delete()
        self.delete_remote()

    def delete_remote(self):
        try:
            logger.info(f"Deleting fragment {self.key} from S3")
            self.s3_client.delete_object(
                Bucket=self.s3_bucket,
                Key=self.key,
            )
        except Exception:
            logger.exception("Failed to delete object from S3")

    def delete(self):
        super().delete()
        self.delete_remote()


def _as_predicate(where):
    """Turn a ``where`` argument into ``predicate(row) -> bool`` (or ``None``).

    A dict matches rows whose metadata has every given key with an equal value.
    """
    if where is None or callable(where):
        return where
    if isinstance(where, dict):
        expected = dict(where)

        def matches(row) -> bool:
            metadata = row.get("metadata")
            if not isinstance(metadata, dict):
                return False
            return all(k in metadata and metadata[k] == v for k, v in expected.items())

        return matches
    raise TypeError("where must be a dict of metadata values or a callable")


def _model_fields(cls) -> set[str]:
    fields = getattr(cls, "model_fields", None)  # pydantic 2
    if fields is None:
        fields = cls.__fields__  # pydantic 1
    return set(fields)


def _reject_unknown_kwargs(cls, kwargs):
    """Fail loudly on typos (pydantic silently ignores unknown fields)."""
    unknown = set(kwargs) - _model_fields(cls)
    if unknown:
        raise TypeError(
            f"{cls.__name__}() got unexpected argument(s): {', '.join(sorted(unknown))}"
        )


class Index(BaseModel):
    location: str
    dimension: int
    approx_shards: int

    metric_function: str = "cosine"  # dotproduct | euqlidean | cosine
    max_cache_mb: int = 1024
    ttl: int = 3600
    buckets: list = Field(default_factory=list)

    # HNSW specific parameters
    granularity: list | None = None
    num_shards: int | None = None
    nodes: list | None = None
    max_node: list | None = None
    W: list | None = None
    nn_mapping: Any | None = None
    lsh: Any | None = None
    # Shards searched per query. None = adaptive: enough probes to cover
    # roughly a quarter of the shards (at least 8). Higher = better recall,
    # more shards loaded (and, on S3, downloaded) per query.
    n_probes: int | None = None
    use_hnsw: bool = False

    def __init__(self, *args, **kwargs):
        _reject_unknown_kwargs(type(self), kwargs)
        super().__init__(*args, **kwargs)
        if self.dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        if self.approx_shards < 1:
            raise ValueError("approx_shards must be >= 1")

        router = self
        router.lsh = LSH(self.dimension, int(math.log(self.approx_shards, 2) + 0.5))
        router.num_shards = router.lsh.max_partitions
        bucket_cls = S3Bucket if router.location.startswith("s3://") else LazyBucket
        self.buckets = [
            bucket_cls(
                segment_index=str(_), db_location=self.location, use_hnsw=self.use_hnsw
            )
            for _ in range(router.num_shards)
        ]

    def _as_vector(self, vector) -> np.ndarray:
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (self.dimension,):
            raise ValueError(
                f"expected a vector of shape ({self.dimension},), got {vector.shape}"
            )
        return vector

    @property
    def effective_probes(self) -> int:
        if self.n_probes is not None:
            return self.n_probes
        return max(8, self.num_shards // 4)

    def update_max_node(self, index, diff, vector):
        if self.max_node[index] is None:
            self.max_node[index] = (diff, vector)
        else:
            dx, _ = self.max_node[index]
            if diff < dx:
                self.max_node[index] = (diff, vector)

    def build_links(self):
        W = [-1] * len(self.nodes)
        for k, pair in enumerate(self.max_node):
            if not pair:
                continue
            _, v = pair
            idx = self.vector_router(v)
            W[k] = idx
        self.W = W
        return W

    def vector_router(self, vector: np.array) -> int:
        if isinstance(vector, list):
            vector = np.array(vector)
        closest_index = self.lsh.route(vector)
        return closest_index

    def adjacent_routing(self, vector, num_probes: int | None = None):
        """Yield the buckets to search, most promising first (multi-probe LSH)."""
        if num_probes is None:
            num_probes = self.effective_probes
        for idx in self.lsh.probe_sequence(vector, num_probes):
            yield self.buckets[idx]

    def __repr__(self):
        return f"<Index({self.location=}, {self.metric_function=}, {self.max_cache_mb}, {self.num_shards=})>"

    def add(self, embedding, **attrs):
        embedding = self._as_vector(embedding)
        shard_index = self.vector_router(embedding)
        self.buckets[shard_index].append(embedding, **attrs)
        return shard_index

    @staticmethod
    def _load_all(shards):
        unloaded = [s for s in shards if not s.loaded]
        if len(unloaded) == 1:
            unloaded[0]._lazy_load()
        elif unloaded:
            # Loading is I/O bound (S3 downloads, parquet reads): do it in parallel.
            with ThreadPoolExecutor(min(MAX_PARALLEL_LOADS, len(unloaded))) as pool:
                list(pool.map(lambda s: s._lazy_load(), unloaded))

    @timer_decorator
    def _search(self, vector, k: int = 4, num_probes: int | None = None, where=None):
        """Return ``(vectors, rows, distances)`` for the ``k`` nearest rows.

        With ``where``, only rows matching it are returned. If the probed
        shards hold fewer than ``k`` (matching) rows, further shards are
        searched, most promising first, so a sparse lake or a selective filter
        still returns ``k`` rows when it has them.
        """
        results = []
        computed_distances = []
        rows = []
        vector = self._as_vector(vector)
        where = _as_predicate(where)
        shards = list(self.adjacent_routing(vector, num_probes=num_probes))
        batches = [shards]
        if len(shards) < len(self.buckets):
            seen = {id(s) for s in shards}
            rest = [
                b
                for b in self.adjacent_routing(vector, num_probes=len(self.buckets))
                if id(b) not in seen
            ]
            # Grow geometrically so a nearly-full result costs few extra loads.
            step = max(1, len(shards))
            while rest:
                batches.append(rest[:step])
                rest = rest[step:]
                step *= 2
        for i, batch in enumerate(batches):
            if i and len(rows) >= k:
                break
            self._load_all(batch)
            for shard in batch:
                closest_indices_d = shard.search(vector, k=k, where=where)
                for idx, distance in closest_indices_d:
                    rows.append(shard.dirty_rows[idx])
                    results.append(shard.vectors[idx])
                    computed_distances.append(distance)

        if not results:
            return [], [], []

        distances_arr = np.array(computed_distances)
        sort_indices = np.argsort(distances_arr, kind="stable")[:k]

        sorted_vectors = [results[i] for i in sort_indices]
        sorted_rows = [rows[i] for i in sort_indices]
        return (
            sorted_vectors,
            sorted_rows,
            [float(distances_arr[i]) for i in sort_indices],
        )

    def _query(self, vector, k: int = 4, num_probes: int | None = None):
        vectors, rows, _ = self._search(vector, k, num_probes)
        return vectors, rows

    def query(self, vector, k: int = 4) -> list:
        vectors, rows = self._query(vector, k)
        return vectors

    def persist(self):
        dirty = [b for b in self.buckets if b.dirty]
        if len(dirty) <= 1:
            for bucket in dirty:
                bucket.sync()
            return
        with ThreadPoolExecutor(min(MAX_PARALLEL_LOADS, len(dirty))) as pool:
            list(pool.map(lambda b: b.sync(), dirty))

    def delete(self):
        """This function deletes all items in each bucket of a given object."""
        for bucket in self.buckets:
            bucket.delete()

    def delete_local(self):
        """This function delete_locals all items in each bucket of a given
        object."""
        for bucket in self.buckets:
            bucket.delete_local()

    def delete_remote(self):
        """This function delete_remotes all items in each bucket of a given
        object."""
        for bucket in self.buckets:
            bucket.delete_remote()

    def rows(self, where=None):
        """Yield every stored row (optionally only those matching ``where``).

        Loads all shards.
        """
        where = _as_predicate(where)
        self._load_all(self.buckets)
        for bucket in self.buckets:
            for row in bucket.dirty_rows:
                if where is None or where(row):
                    yield row

    def delete_where(self, where) -> int:
        """Delete rows matching ``where``; return how many. Call :meth:`persist` to save."""
        where = _as_predicate(where)
        self._load_all(self.buckets)
        return sum(bucket.remove(where) for bucket in self.buckets)

    def update_where(self, where, fn) -> int:
        """Apply ``fn(row)`` to rows matching ``where``; return how many.

        Call :meth:`persist` to save.
        """
        where = _as_predicate(where)
        self._load_all(self.buckets)
        return sum(bucket.update(where, fn) for bucket in self.buckets)

    @timer_decorator
    def load_local(self):
        for bucket in self.buckets:
            len(bucket)


class VectorLake(Index):
    def add(
        self,
        embedding: list,
        metadata: dict | None = None,
        document: str = "",
        id: str | None = None,
    ):
        embedding = self._as_vector(embedding)
        shard_index = self.vector_router(embedding)
        uid = self.buckets[shard_index].append(
            embedding, metadata=metadata or {}, document=document, id=id
        )
        return uid

    def query(
        self,
        query_embeddings: list,
        n_results: int = 4,
        n_probes: int | None = None,
        where=None,
    ):
        """Return the ``n_results`` nearest rows (dicts), nearest first.

        ``where`` filters rows: a dict of metadata values that must match
        exactly, or a ``predicate(row) -> bool``.
        """
        _, rows, _ = self._search(
            query_embeddings, k=n_results, num_probes=n_probes, where=where
        )
        return rows

    def query_with_scores(
        self,
        query_embeddings: list,
        n_results: int = 4,
        n_probes: int | None = None,
        where=None,
    ) -> list[tuple[dict, float]]:
        """Like :meth:`query` but returns ``(row, cosine_distance)`` pairs."""
        _, rows, distances = self._search(
            query_embeddings, k=n_results, num_probes=n_probes, where=where
        )
        return list(zip(rows, distances))


PARTITION_KEY_RE = re.compile(r"^[A-Za-z0-9_=-][A-Za-z0-9._=-]*$")


class Partition(VectorLake):
    approx_shards: int = 0
    partition_key: str = "partition"

    def __init__(self, *args, **kwargs):
        _reject_unknown_kwargs(type(self), kwargs)
        BaseModel.__init__(self, *args, **kwargs)
        if not PARTITION_KEY_RE.match(self.partition_key):
            raise ValueError(
                f"invalid partition_key {self.partition_key!r}: use letters, digits, "
                "'_', '-', '=' or '.' (no path separators, not starting with '.')"
            )

        router = self
        router.granularity = []
        router.num_shards = 1
        router.nodes = np.random.rand(1, self.dimension)
        router.max_node = [None]
        bucket_cls = S3Bucket if router.location.startswith("s3://") else LazyBucket
        self.buckets = [
            bucket_cls(
                segment_index=self.partition_key,
                db_location=self.location,
                use_hnsw=self.use_hnsw,
            )
        ]

    def vector_router(self, vector) -> int:
        return 0

    def adjacent_routing(self, vector, num_probes: int | None = None):
        yield self.buckets[0]
