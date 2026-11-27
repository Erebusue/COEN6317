"""An IVF flat index with shared exact pre-filter and ANN post-filter paths."""

from dataclasses import dataclass
from operator import index as integer_index
from time import perf_counter

import faiss
import numpy as np

from .attributes import Attributes, AttributeStatistics, Predicate


_BATCH_ROWS = 8192


@dataclass(frozen=True)
class SearchResult:
    """Ranked IDs, distances, and the number of database vectors scored."""

    ids: np.ndarray
    distances: np.ndarray
    distance_evaluations: int


def _top_k(distances: np.ndarray, rows: np.ndarray, k: int) -> np.ndarray:
    """Return positions ordered by distance and break ties by original row."""
    if k >= len(distances):
        selected = np.arange(len(distances))
    else:
        selected = np.argpartition(distances, k - 1)[:k]
        boundary = distances[selected[-1]]
        tied = np.flatnonzero(distances == boundary)
        if len(tied) > 1:
            lower = selected[distances[selected] < boundary]
            tied = tied[np.argsort(rows[tied], kind="stable")]
            selected = np.concatenate((lower, tied[: k - len(lower)]))
    return selected[np.lexsort((rows[selected], distances[selected]))]


class IVFIndex:
    """Build a read-only IVF index over row-aligned vectors and attributes.

    The returned distances are squared L2 or cosine distances. If supplied,
    external IDs must be unique. Filtering and tie breaking use input row order.
    """

    def __init__(
        self,
        vectors: np.ndarray,
        attributes: Attributes,
        *,
        nlist: int,
        bins: int = 32,
        metric: str = "l2",
        seed: int = 0,
        training_size: int | None = None,
        ids: np.ndarray | None = None,
    ):
        nlist = integer_index(nlist)
        seed = integer_index(seed)
        if training_size is not None:
            training_size = integer_index(training_size)
        matrix = np.asarray(vectors, dtype=np.float32, order="C")
        if matrix.ndim != 2 or min(matrix.shape) == 0:
            raise ValueError("vectors must be a nonempty two-dimensional array")
        self.size, self.dimension = matrix.shape
        if len(attributes) != self.size:
            raise ValueError("attributes must contain one row for each vector")
        if not 1 <= nlist <= self.size:
            raise ValueError("nlist must be between 1 and the number of vectors")
        if training_size is not None and not nlist <= training_size <= self.size:
            raise ValueError("training_size must be between nlist and the number of vectors")
        if metric not in {"l2", "cosine"}:
            raise ValueError("metric must be 'l2' or 'cosine'")

        self._ids = None
        if ids is not None:
            ids = np.asarray(ids)
            if ids.shape != (self.size,) or ids.dtype.kind not in "iuUS":
                raise ValueError("ids must contain one integer or string ID for each vector")
            if len(np.unique(ids)) != self.size:
                raise ValueError("ids must be unique")
            self._ids = ids.copy()

        self.attributes = attributes
        self.metric = metric
        self.nlist = nlist
        if metric == "cosine":
            matrix = matrix.copy()
        for start in range(0, self.size, _BATCH_ROWS):
            block = matrix[start : start + _BATCH_ROWS]
            if not np.isfinite(block).all():
                raise ValueError("vectors must be finite")
            if metric == "cosine":
                norms = np.sqrt(np.einsum("ij,ij->i", block, block, dtype=np.float64))
                if np.any(norms == 0):
                    raise ValueError("cosine distance requires nonzero vectors")
                np.divide(block, norms[:, None], out=block)

        count = min(self.size, 256 * nlist) if training_size is None else training_size
        training = matrix
        if count < self.size:
            training = matrix[np.random.default_rng(seed).choice(self.size, count, replace=False)]
        kmeans = faiss.Kmeans(
            self.dimension,
            nlist,
            niter=20,
            seed=seed,
            min_points_per_centroid=1,
            max_points_per_centroid=(count + nlist - 1) // nlist,
            spherical=metric == "cosine",
        )
        kmeans.train(training)
        self._centroids = kmeans.centroids

        assignments = np.empty(self.size, dtype=np.int32)
        for start in range(0, self.size, _BATCH_ROWS):
            end = min(start + _BATCH_ROWS, self.size)
            assignments[start:end] = kmeans.index.search(matrix[start:end], 1)[1][:, 0]

        # Pack lists contiguously so IVF scans can read vectors without gathering them.
        self.list_sizes = np.bincount(assignments, minlength=nlist)
        self._offsets = np.empty(nlist + 1, dtype=np.int64)
        self._offsets[0] = 0
        np.cumsum(self.list_sizes, out=self._offsets[1:])
        self._packed_to_row = np.argsort(assignments, kind="stable")
        self._row_to_packed = np.empty_like(self._packed_to_row)
        self._row_to_packed[self._packed_to_row] = np.arange(self.size)
        self._vectors = matrix[self._packed_to_row]
        self.list_sizes.flags.writeable = False

        stats_started = perf_counter()
        self.stats = AttributeStatistics(attributes, assignments, nlist, bins=bins)
        self.stats_build_seconds = perf_counter() - stats_started

    @property
    def vector_bytes(self) -> int:
        return self._vectors.nbytes

    @property
    def structure_bytes(self) -> int:
        arrays = (
            self._centroids,
            self.list_sizes,
            self._offsets,
            self._packed_to_row,
            self._row_to_packed,
        )
        id_bytes = 0 if self._ids is None else self._ids.nbytes
        return sum(array.nbytes for array in arrays) + id_bytes

    @property
    def memory_bytes(self) -> int:
        """Total bytes reported for vectors, IVF structures, attributes and statistics."""
        return (
            self.vector_bytes
            + self.structure_bytes
            + self.attributes.memory_bytes
            + self.stats.memory_bytes
        )

    def _prepare_query(self, query: np.ndarray) -> np.ndarray:
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.dimension,) or not np.isfinite(query).all():
            raise ValueError(f"query must contain {self.dimension} finite values")
        if self.metric == "cosine":
            norm = np.linalg.norm(query.astype(np.float64))
            if norm == 0:
                raise ValueError("cosine distance requires a nonzero query")
            normalized = np.empty_like(query)
            np.divide(query, norm, out=normalized)
            return normalized
        return query

    def _distances(self, vectors: np.ndarray, query: np.ndarray) -> np.ndarray:
        if self.metric == "cosine":
            scores = np.einsum("ij,j->i", vectors, query)
            return np.clip(1 - scores, 0, 2)
        difference = vectors - query
        return np.einsum("ij,ij->i", difference, difference)

    def _probe(self, query: np.ndarray, nprobe: int) -> np.ndarray:
        if not 1 <= nprobe <= self.nlist:
            raise ValueError("nprobe must be between 1 and nlist")
        distances = self._distances(self._centroids, query)
        return _top_k(distances, np.arange(self.nlist), nprobe)

    def probe(self, query: np.ndarray, nprobe: int) -> np.ndarray:
        """Return IDs of the nearest inverted lists in distance order."""
        return self._probe(self._prepare_query(query), integer_index(nprobe))

    def _validate_lists(self, lists: np.ndarray) -> np.ndarray:
        lists = np.asarray(lists)
        if lists.ndim != 1 or (
            lists.size
            and (
                lists.dtype.kind not in "iu"
                or np.any(lists >= self.nlist)
                or np.any(lists < 0)
                or len(np.unique(lists)) != len(lists)
            )
        ):
            raise ValueError("lists must contain distinct valid list IDs")
        return lists

    def rows_for_lists(self, lists: np.ndarray) -> np.ndarray:
        """Return original dataset rows held by the given inverted lists."""
        lists = self._validate_lists(lists)
        if not len(lists):
            return np.empty(0, dtype=np.int64)
        return np.concatenate(
            [self._packed_to_row[self._offsets[cell] : self._offsets[cell + 1]] for cell in lists]
        )

    def _result(
        self, rows: np.ndarray, distances: np.ndarray, distance_evaluations: int
    ) -> SearchResult:
        ids = rows if self._ids is None else self._ids[rows]
        return SearchResult(ids, distances, distance_evaluations)

    def pre_filter(self, query: np.ndarray, predicate: Predicate, k: int) -> SearchResult:
        """Filter across the dataset and score each matching row exactly."""
        k = integer_index(k)
        if k < 1:
            raise ValueError("k must be positive")
        query = self._prepare_query(query)
        rows = np.flatnonzero(self.attributes.match(predicate))
        distances = np.empty(len(rows), dtype=np.float32)
        for start in range(0, len(rows), _BATCH_ROWS):
            end = min(start + _BATCH_ROWS, len(rows))
            packed = self._row_to_packed[rows[start:end]]
            distances[start:end] = self._distances(self._vectors[packed], query)
        best = _top_k(distances, rows, k)
        return self._result(rows[best], distances[best], len(rows))

    def post_filter(
        self,
        query: np.ndarray,
        predicate: Predicate,
        k: int,
        nprobe: int,
        *,
        overfetch: int = 10,
        lists: np.ndarray | None = None,
    ) -> SearchResult:
        """Gather the nearest k * overfetch IVF candidates and apply the predicate."""
        k = integer_index(k)
        nprobe = integer_index(nprobe)
        overfetch = integer_index(overfetch)
        if k < 1 or overfetch < 1:
            raise ValueError("k and overfetch must be positive")
        query = self._prepare_query(query)
        if lists is None:
            lists = self._probe(query, nprobe)
        else:
            lists = self._validate_lists(lists)
            if len(lists) != nprobe or not 1 <= nprobe <= self.nlist:
                raise ValueError("lists must contain nprobe valid list IDs")

        total = int(self.list_sizes[lists].sum())
        rows = np.empty(total, dtype=np.int64)
        distances = np.empty(total, dtype=np.float32)
        position = 0
        for cell in lists:
            left = self._offsets[cell]
            right = self._offsets[cell + 1]
            for start in range(left, right, _BATCH_ROWS):
                end = min(start + _BATCH_ROWS, right)
                count = end - start
                rows[position : position + count] = self._packed_to_row[start:end]
                distances[position : position + count] = self._distances(self._vectors[start:end], query)
                position += count

        candidates = _top_k(distances, rows, k * overfetch)
        matches = self.attributes.match(predicate, rows[candidates])
        best = candidates[matches][:k]
        return self._result(rows[best], distances[best], total)
