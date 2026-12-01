"""Cosine IVF search backed by Faiss, with exact pre-filter and IVF post-filter paths."""

from dataclasses import dataclass
from operator import index as integer_index
from time import perf_counter

import faiss
import numpy as np

from . import value_errors
from .attributes import Attributes, AttributeStatistics, Predicate


_BATCH_ROWS = 8192


@dataclass(frozen=True)
class SearchResult:
    """Ranked row IDs, cosine distances, and the number of database vectors scored."""

    ids: np.ndarray
    distances: np.ndarray
    distance_evaluations: int


class IVFIndex:
    """Build a read-only cosine index over row-aligned vectors and attributes."""

    def __init__(
        self,
        vectors: np.ndarray,
        attributes: Attributes,
        *,
        nlist: int,
        bins: int = 32,
        seed: int = 0,
        training_size: int | None = None,
    ):
        nlist = integer_index(nlist)
        seed = integer_index(seed)
        if training_size is not None:
            training_size = integer_index(training_size)
        matrix = np.asarray(vectors, dtype=np.float32, order="C")
        value_errors.validate_build_inputs(matrix, attributes, nlist, training_size)
        self.size, self.dimension = matrix.shape
        self.attributes = attributes
        self.nlist = nlist
        matrix = value_errors.prepare_vectors(matrix, _BATCH_ROWS)

        count = min(self.size, 256 * nlist) if training_size is None else training_size
        training = matrix
        if count < self.size:
            training = matrix[np.random.default_rng(seed).choice(self.size, count, replace=False)]

        quantizer = faiss.IndexFlatIP(self.dimension)
        self._ivf = faiss.IndexIVFFlat(quantizer, self.dimension, nlist, faiss.METRIC_INNER_PRODUCT)
        training_options = self._ivf.cp
        training_options.niter = 20
        training_options.seed = seed
        training_options.spherical = True
        training_options.min_points_per_centroid = 1
        training_options.max_points_per_centroid = (count + nlist - 1) // nlist
        self._ivf.train(training)
        self._ivf.add(matrix)
        self._ivf.make_direct_map()

        self.list_sizes = np.array(
            [self._ivf.invlists.list_size(cell) for cell in range(nlist)], dtype=np.int64,
        )
        self.list_sizes.flags.writeable = False
        assignments = np.empty(self.size, dtype=np.intp)
        for cell in range(nlist):
            assignments[self._list_rows(cell)] = cell

        stats_started = perf_counter()
        self.stats = AttributeStatistics(attributes, assignments, nlist, bins=bins)
        self.stats_build_seconds = perf_counter() - stats_started

    @property
    def vector_bytes(self) -> int:
        return self.size * self._ivf.code_size

    @property
    def structure_bytes(self) -> int:
        """Bytes for centroids, stored row IDs, the direct map, and list sizes."""
        centroid_bytes = self.nlist * self._ivf.code_size
        row_bytes = (self.size + self._ivf.direct_map.array.size()) * np.dtype(np.int64).itemsize
        return centroid_bytes + row_bytes + self.list_sizes.nbytes

    @property
    def memory_bytes(self) -> int:
        return (
            self.vector_bytes + self.structure_bytes + self.attributes.memory_bytes + self.stats.memory_bytes
        )

    def _closest_lists(self, query: np.ndarray, nprobe: int) -> np.ndarray:
        value_errors.validate_probe_count(nprobe, self.nlist)
        # Faiss expects a batch, even for one query.
        query_batch = query.reshape(1, self.dimension)
        list_ids_by_query = self._ivf.quantizer.assign(query_batch, nprobe)
        return list_ids_by_query[0]

    def probe(self, query: np.ndarray, nprobe: int) -> np.ndarray:
        """Return IDs of the nearest inverted lists in distance order."""
        query = value_errors.prepare_query(query, self.dimension)
        return self._closest_lists(query, integer_index(nprobe))

    def _list_rows(self, cell: int) -> np.ndarray:
        size = int(self.list_sizes[cell])
        if not size:
            return np.empty(0, dtype=np.int64)
        inverted_lists = self._ivf.invlists
        ids = inverted_lists.get_ids(int(cell))
        try:
            return faiss.rev_swig_ptr(ids, size).copy()
        finally:
            inverted_lists.release_ids(int(cell), ids)

    def rows_for_lists(self, lists: np.ndarray) -> np.ndarray:
        """Return original dataset rows held by the given inverted lists."""
        lists = value_errors.validate_lists(lists, self.nlist)
        if not lists.size:
            return np.empty(0, dtype=np.int64)
        return np.concatenate([self._list_rows(cell) for cell in lists])

    def pre_filter(self, query: np.ndarray, predicate: Predicate, k: int) -> SearchResult:
        """Filter first, then use exact Faiss search on just the matching vectors."""
        k = integer_index(k)
        value_errors.validate_search_counts(k)
        query = value_errors.prepare_query(query, self.dimension)
        rows = np.flatnonzero(self.attributes.match(predicate))
        if not rows.size:
            return SearchResult(rows, np.empty(0, dtype=np.float32), 0)
        vectors = self._ivf.reconstruct_batch(rows)
        scores, matches = faiss.knn(
            query[None, :], vectors, min(k, rows.size), metric=faiss.METRIC_INNER_PRODUCT,
        )
        return SearchResult(rows[matches[0]], np.clip(1 - scores[0], 0, 2), rows.size)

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
        """Ask Faiss for up to k * overfetch neighbors in the probed lists, then filter."""
        k = integer_index(k)
        nprobe = integer_index(nprobe)
        overfetch = integer_index(overfetch)
        value_errors.validate_search_counts(k, overfetch)
        query = value_errors.prepare_query(query, self.dimension)
        if lists is None:
            lists = self._closest_lists(query, nprobe)
        else:
            lists = value_errors.validate_provided_probes(lists, nprobe, self.nlist)

        count = min(k * overfetch, int(self.list_sizes[lists].sum()))
        if not count:
            return SearchResult(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), 0)

        lists = np.ascontiguousarray(lists, dtype=np.int64)
        coarse_scores = np.zeros(lists.size, dtype=np.float32)  # IVFFlat scores the stored vectors directly.
        scores = np.empty(count, dtype=np.float32)
        rows = np.empty(count, dtype=np.int64)
        params = faiss.SearchParametersIVF(nprobe=lists.size)
        stats = faiss.IndexIVFStats()
        ptr = faiss.swig_ptr
        # Use the bindings directly to pass per-call parameters without changing the shared index.
        self._ivf.search_preassigned_c(
            1, ptr(query), count, ptr(lists), ptr(coarse_scores), ptr(scores), ptr(rows), False, params, stats,
        )

        matches = np.flatnonzero(self.attributes.match(predicate, rows))[:k]
        return SearchResult(rows[matches], np.clip(1 - scores[matches], 0, 2), stats.ndis)
