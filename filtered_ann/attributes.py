"""Exact metadata predicates and global/list-local selectivity summaries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Equality:
    """Match a scalar category or membership in a multilabel field."""

    field: str
    value: int | str | bytes

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field:
            raise ValueError("A predicate field must be a nonempty string")
        if not isinstance(self.value, (Integral, np.bool_, str, bytes)):
            raise TypeError("An equality value must be an integer, boolean, string or bytes")


@dataclass(frozen=True)
class Range:
    """Match finite values between optional inclusive bounds."""

    field: str
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field:
            raise ValueError("A predicate field must be a nonempty string")
        for bound in (self.low, self.high):
            if bound is not None and (not isinstance(bound, Real) or not isfinite(bound)):
                raise ValueError("Range bounds must be finite numbers or None")
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("A range's lower bound cannot exceed its upper bound")


Predicate = tuple[Equality | Range, ...]


def _find_value(values: np.ndarray, value: int | str | bytes) -> int | None:
    position = int(np.searchsorted(values, value))
    if position < values.size and values[position] == value:
        return position
    return None


class MultiLabels:
    """Sparse label-to-row postings for one field, with original integer label IDs."""

    def __init__(self, value: sparse.csr_matrix | tuple[np.ndarray, np.ndarray]) -> None:
        if sparse.issparse(value):
            matrix = value.tocsr(copy=True).astype(bool, copy=False)
            matrix.eliminate_zeros()
            indptr, row_labels = matrix.indptr, matrix.indices
        else:
            indptr, row_labels = (np.asarray(part) for part in value)

        if (
            indptr.ndim != 1
            or indptr.size == 0
            or indptr.dtype.kind not in "iu"
            or row_labels.ndim != 1
            or row_labels.dtype.kind not in "iu"
            or indptr[0] != 0
            or indptr[-1] != row_labels.size
            or np.any(indptr[1:] < indptr[:-1])
            or np.any(row_labels < 0)
        ):
            raise ValueError("Multilabel data requires valid CSR offsets and nonnegative integer labels")

        self.size = len(indptr) - 1
        self.labels, codes = np.unique(row_labels, return_inverse=True)
        row_matrix = sparse.csr_matrix(
            (np.ones(codes.size, dtype=bool), codes, indptr),
            shape=(self.size, self.labels.size),
        )
        label_matrix = row_matrix.tocsc()
        label_matrix.sum_duplicates()
        self.indptr = label_matrix.indptr
        self.indices = label_matrix.indices

    @property
    def counts(self) -> np.ndarray:
        """Number of distinct rows containing each label, in label order."""
        return np.diff(self.indptr)

    @property
    def memory_bytes(self) -> int:
        return self.labels.nbytes + self.indptr.nbytes + self.indices.nbytes

    def row_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return row-oriented CSR offsets and original label IDs for serialization."""
        matrix = sparse.csc_matrix(
            (np.ones(self.indices.size, dtype=bool), self.indices, self.indptr),
            shape=(self.size, self.labels.size),
        ).tocsr()
        return matrix.indptr, self.labels[matrix.indices]

    def _rows_for(self, value: int | str | bytes) -> np.ndarray:
        position = _find_value(self.labels, value)
        if position is None:
            return self.indices[:0]
        start, stop = self.indptr[position : position + 2]
        return self.indices[start:stop]

    def match(self, value: int | str | bytes, rows: np.ndarray | None) -> np.ndarray:
        postings = self._rows_for(value)
        if rows is None:
            mask = np.zeros(self.size, dtype=bool)
            mask[postings] = True
            return mask
        if postings.size == 0:
            return np.zeros(rows.size, dtype=bool)
        positions = np.searchsorted(postings, rows).clip(max=postings.size - 1)
        return postings[positions] == rows


class Attributes:
    """Row-aligned scalar, numeric and sparse multilabel metadata."""

    def __init__(
        self,
        categorical: Mapping[str, np.ndarray] | None = None,
        numerical: Mapping[str, np.ndarray] | None = None,
        multilabel: Mapping[str, sparse.csr_matrix | tuple[np.ndarray, np.ndarray]] | None = None,
        size: int | None = None,
    ) -> None:
        self.categorical = {field: np.asarray(values) for field, values in (categorical or {}).items()}
        self.numerical = {field: np.asarray(values) for field, values in (numerical or {}).items()}
        self.multilabel = {field: MultiLabels(values) for field, values in (multilabel or {}).items()}
        fields = [*self.categorical, *self.numerical, *self.multilabel]
        if len(fields) != len(set(fields)) or any(not isinstance(field, str) or not field for field in fields):
            raise ValueError("Metadata field names must be unique nonempty strings")

        for field, column in self.categorical.items():
            if column.ndim != 1 or column.dtype.kind not in "iubUS":
                raise ValueError(f"Categorical field {field!r} must be a 1D integer, bool or string array")
        for field, column in self.numerical.items():
            if column.ndim != 1 or column.dtype.kind not in "iuf":
                raise ValueError(f"Numerical field {field!r} must be a 1D real-valued array")
            if column.dtype.kind == "f" and column.dtype.itemsize < 8:
                # Keep range bounds on float64 precision during exact comparisons.
                self.numerical[field] = column.astype(np.float64)

        lengths = {len(column) for column in (*self.categorical.values(), *self.numerical.values())}
        lengths.update(postings.size for postings in self.multilabel.values())
        if size is not None:
            if not isinstance(size, Integral) or size < 0:
                raise ValueError("Metadata row count must be a nonnegative integer")
            lengths.add(int(size))
        if len(lengths) != 1:
            raise ValueError("Metadata columns must have the same length, or specify size for empty metadata")
        self.size = lengths.pop()

    def __len__(self) -> int:
        return self.size

    @property
    def memory_bytes(self) -> int:
        scalar_columns = (*self.categorical.values(), *self.numerical.values())
        return sum(column.nbytes for column in scalar_columns) + sum(
            postings.memory_bytes for postings in self.multilabel.values()
        )

    def match(self, predicate: Predicate, rows: np.ndarray | None = None) -> np.ndarray:
        """Return a mask in dataset row order, or in the order of the supplied row IDs."""
        size = self.size
        if rows is not None:
            rows = np.asarray(rows)
            if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
                raise ValueError("Rows must be a 1D array of integer IDs")
            if rows.size and (rows.min() < 0 or rows.max() >= size):
                raise IndexError("A row ID is outside the metadata table")
            rows = rows.astype(np.intp, copy=False)
            size = rows.size

        mask = None
        for clause in predicate:
            if isinstance(clause, Equality):
                if clause.field in self.multilabel:
                    matches = self.multilabel[clause.field].match(clause.value, rows)
                else:
                    column = self.categorical[clause.field]
                    values = column if rows is None else column[rows]
                    matches = values == clause.value
            elif isinstance(clause, Range):
                column = self.numerical[clause.field]
                values = column if rows is None else column[rows]
                matches = np.isfinite(values)
                if clause.low is not None:
                    matches &= values >= clause.low
                if clause.high is not None:
                    matches &= values <= clause.high
            else:
                raise TypeError("Predicates must contain Equality or Range clauses")

            if mask is None:
                mask = matches
            else:
                np.logical_and(mask, matches, out=mask)
        return np.ones(size, dtype=bool) if mask is None else mask


@dataclass(frozen=True)
class _CategoricalSummary:
    labels: np.ndarray
    global_counts: np.ndarray
    per_list: sparse.csc_matrix

    @classmethod
    def from_scalar(
        cls, values: np.ndarray, assignments: np.ndarray, nlist: int
    ) -> _CategoricalSummary:
        labels, codes, counts = np.unique(values, return_inverse=True, return_counts=True)
        per_list = sparse.coo_matrix(
            (np.ones(codes.size, dtype=np.int64), (assignments, codes)),
            shape=(nlist, labels.size),
        ).tocsc()
        return cls(labels, counts, per_list)

    @classmethod
    def from_multilabel(
        cls, postings: MultiLabels, assignments: np.ndarray, nlist: int
    ) -> _CategoricalSummary:
        per_list = sparse.csc_matrix(
            (
                np.ones(postings.indices.size, dtype=np.int64),
                assignments[postings.indices],
                postings.indptr.copy(),
            ),
            shape=(nlist, postings.labels.size),
        )
        per_list.sum_duplicates()
        return cls(postings.labels.copy(), postings.counts, per_list)

    @property
    def memory_bytes(self) -> int:
        matrix = self.per_list
        return (
            self.labels.nbytes + self.global_counts.nbytes
            + matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        )

    def count(self, value: int | str | bytes, lists: np.ndarray | None) -> int | np.ndarray:
        label = _find_value(self.labels, value)
        if lists is None:
            return 0 if label is None else int(self.global_counts[label])
        if label is None:
            return np.zeros(lists.size, dtype=np.int64)

        matrix = self.per_list
        start, stop = matrix.indptr[label : label + 2]
        occupied = matrix.indices[start:stop]
        positions = np.searchsorted(occupied, lists).clip(max=occupied.size - 1)
        return np.where(occupied[positions] == lists, matrix.data[start:stop][positions], 0)


@dataclass(frozen=True)
class _NumericHistogram:
    starts: np.ndarray
    stops: np.ndarray
    global_counts: np.ndarray
    per_list: np.ndarray

    @classmethod
    def build(
        cls, column: np.ndarray, assignments: np.ndarray, nlist: int, bins: int
    ) -> _NumericHistogram:
        finite = np.isfinite(column)
        values = column[finite].astype(np.float64, copy=False)
        if values.size == 0:
            empty = np.empty(0, dtype=np.float64)
            return cls(empty, empty, np.empty(0, dtype=np.int64), np.empty((nlist, 0), dtype=np.int64))

        low, high = values.min(), values.max()
        if low == high:
            bins = 1
        # Convex interpolation avoids subtracting widely separated finite endpoints.
        fractions = np.arange(1, bins, dtype=np.float64) / bins
        boundaries = (1 - fractions) * low + fractions * high
        codes = np.searchsorted(boundaries, values, side="right")
        starts = np.full(bins, np.inf)
        stops = np.full(bins, -np.inf)
        np.minimum.at(starts, codes, values)
        np.maximum.at(stops, codes, values)
        per_list = np.bincount(
            assignments[finite].astype(np.intp, copy=False) * bins + codes, minlength=nlist * bins
        ).reshape(nlist, bins)
        occupied = np.isfinite(starts)
        counts = per_list[:, occupied]
        return cls(starts[occupied], stops[occupied], counts.sum(axis=0), counts)

    @property
    def memory_bytes(self) -> int:
        return self.starts.nbytes + self.stops.nbytes + self.global_counts.nbytes + self.per_list.nbytes

    def count(self, clause: Range, lists: np.ndarray | None) -> float | np.ndarray:
        low = -np.inf if clause.low is None else clause.low
        high = np.inf if clause.high is None else clause.high
        point = self.starts == self.stops
        weights = (point & (self.starts >= low) & (self.stops <= high)).astype(np.float64)
        starts = self.starts[~point]
        stops = self.stops[~point]
        left = np.maximum(starts, low)
        right = np.maximum(left, np.minimum(stops, high))
        # Halving opposite-sign endpoints near the float64 limit prevents overflow.
        wide = (starts < 0) & (stops > 0) & (np.maximum(-starts, stops) > np.finfo(np.float64).max / 2)
        scale = np.where(wide, 0.5, 1.0)
        weights[~point] = (right * scale - left * scale) / (stops * scale - starts * scale)
        counts = self.global_counts if lists is None else self.per_list[lists]
        return counts @ weights


class AttributeStatistics:
    """Global and IVF-list summaries with independence within each summary.

    Categorical marginals are exact. Numeric marginals interpolate over the observed
    range in each histogram bin. Distinct predicates are combined by multiplying their
    marginals. Local estimates combine list probabilities weighted by list population.
    """

    def __init__(self, attributes: Attributes, assignments: np.ndarray, nlist: int, bins: int = 32) -> None:
        if not isinstance(nlist, Integral) or nlist < 1 or not isinstance(bins, Integral) or bins < 1:
            raise ValueError("nlist and bins must be positive integers")
        assignments = np.asarray(assignments)
        if assignments.shape != (len(attributes),) or assignments.dtype.kind not in "iu":
            raise ValueError("An integer list assignment is required for each metadata row")
        if assignments.size and (assignments.min() < 0 or assignments.max() >= nlist):
            raise ValueError("An assignment is outside the IVF lists")
        assignments = assignments.astype(np.intp, copy=False)
        self.list_sizes = np.bincount(assignments, minlength=nlist)
        self._size = len(attributes)
        self._multilabel = frozenset(attributes.multilabel)
        self._categorical = {
            field: _CategoricalSummary.from_scalar(values, assignments, nlist)
            for field, values in attributes.categorical.items()
        }
        self._categorical.update(
            (field, _CategoricalSummary.from_multilabel(postings, assignments, nlist))
            for field, postings in attributes.multilabel.items()
        )
        self._numerical = {
            field: _NumericHistogram.build(column, assignments, nlist, bins)
            for field, column in attributes.numerical.items()
        }

    @property
    def memory_bytes(self) -> int:
        """Bytes of array storage, including sparse matrix buffers."""
        summaries = (*self._categorical.values(), *self._numerical.values())
        return self.list_sizes.nbytes + sum(summary.memory_bytes for summary in summaries)

    def _terms(self, predicate: Predicate) -> Predicate | None:
        """Deduplicate clauses and combine repeated constraints on scalar fields."""
        ranges: dict[str, Range] = {}
        categories: dict[str, Equality] = {}
        labels: dict[Equality, None] = {}
        for clause in predicate:
            if isinstance(clause, Range):
                if clause.field not in self._numerical:
                    raise KeyError(clause.field)
                previous = ranges.get(clause.field)
                if previous is None:
                    ranges[clause.field] = clause
                    continue
                low = max((value for value in (previous.low, clause.low) if value is not None), default=None)
                high = min((value for value in (previous.high, clause.high) if value is not None), default=None)
                if low is not None and high is not None and low > high:
                    return None
                ranges[clause.field] = Range(clause.field, low, high)
            elif isinstance(clause, Equality):
                if clause.field not in self._categorical:
                    raise KeyError(clause.field)
                if clause.field in self._multilabel:
                    labels[clause] = None
                    continue
                previous = categories.get(clause.field)
                if previous is not None and previous.value != clause.value:
                    return None
                categories[clause.field] = clause
            else:
                raise TypeError("Predicates must contain Equality or Range clauses")
        return (*categories.values(), *labels, *ranges.values())

    def _count(self, clause: Equality | Range, lists: np.ndarray | None) -> int | float | np.ndarray:
        if isinstance(clause, Equality):
            return self._categorical[clause.field].count(clause.value, lists)
        return self._numerical[clause.field].count(clause, lists)

    def estimate_global(self, predicate: Predicate) -> float:
        """Estimate selectivity over all indexed vectors."""
        terms = self._terms(predicate)
        if terms is None or self._size == 0:
            return 0.0
        probability = 1.0
        for clause in terms:
            probability *= self._count(clause, None) / self._size
        return float(probability)

    def estimate_local(self, predicate: Predicate, lists: np.ndarray) -> float:
        """Estimate selectivity over the vectors in the supplied IVF lists."""
        lists = np.asarray(lists)
        if lists.ndim != 1 or (lists.size and lists.dtype.kind not in "iu"):
            raise ValueError("Lists must be a 1D array of integer IDs")
        if lists.size and (lists.min() < 0 or lists.max() >= self.list_sizes.size):
            raise IndexError("A list ID is outside the IVF lists")
        lists = np.unique(lists.astype(np.intp, copy=False))
        terms = self._terms(predicate)
        sizes = self.list_sizes[lists]
        total = sizes.sum()
        if terms is None or total == 0:
            return 0.0
        if len(terms) == 1:
            return float(np.sum(self._count(terms[0], lists)) / total)
        denominator = np.maximum(sizes, 1)
        probabilities = np.ones(lists.size, dtype=np.float64)
        for clause in terms:
            probabilities *= self._count(clause, lists) / denominator
        return float((probabilities @ sizes) / total)
