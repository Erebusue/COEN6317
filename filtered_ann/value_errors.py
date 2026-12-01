"""Validation and input preparation, grouped by the files that call it."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import io
from math import isfinite
from numbers import Integral, Real
import re
from typing import NoReturn, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from .attributes import Attributes, MultiLabels
    from .benchmark import BenchmarkConfig, CalibrationMeasurement, _TimedResult
    from .datasets import Dataset
    from .index import IVFIndex, SearchResult
    from .planner import Observation, RoutingPolicy
    from .workload import QueryCase, Workload


# filtered_ann/index.py

def validate_build_inputs(
    matrix: np.ndarray,
    attributes: Attributes,
    nlist: int,
    training_size: int | None,
) -> None:
    if matrix.ndim != 2 or min(matrix.shape) == 0:
        raise ValueError("vectors must be a nonempty two-dimensional array")
    size = matrix.shape[0]
    if len(attributes) != size:
        raise ValueError("attributes must contain one row for each vector")
    if not 1 <= nlist <= size:
        raise ValueError("nlist must be between 1 and the number of vectors")
    if training_size is not None and not nlist <= training_size <= size:
        raise ValueError("training_size must be between nlist and the number of vectors")


def prepare_vectors(matrix: np.ndarray, batch_rows: int) -> np.ndarray:
    matrix = matrix.copy()
    for start in range(0, len(matrix), batch_rows):
        block = matrix[start : start + batch_rows]
        if not np.isfinite(block).all():
            raise ValueError("vectors must be finite")
        norms = np.sqrt(np.einsum("ij,ij->i", block, block, dtype=np.float64))
        if np.any(norms == 0):
            raise ValueError("cosine distance requires nonzero vectors")
        np.divide(block, norms[:, None], out=block)
    return matrix


def validate_search_counts(k: int, overfetch: int | None = None) -> None:
    if overfetch is None:
        if k < 1:
            raise ValueError("k must be positive")
    elif k < 1 or overfetch < 1:
        raise ValueError("k and overfetch must be positive")


def validate_probe_count(nprobe: int, nlist: int) -> None:
    if not 1 <= nprobe <= nlist:
        raise ValueError("nprobe must be between 1 and nlist")


def validate_provided_probes(lists: np.ndarray, nprobe: int, nlist: int) -> np.ndarray:
    lists = validate_lists(lists, nlist)
    if len(lists) != nprobe or not 1 <= nprobe <= nlist:
        raise ValueError("lists must contain nprobe valid list IDs")
    return lists


def validate_lists(lists: np.ndarray, nlist: int) -> np.ndarray:
    lists = np.asarray(lists)
    if lists.ndim != 1 or (
        lists.size
        and (
            lists.dtype.kind not in "iu"
            or np.any(lists >= nlist)
            or np.any(lists < 0)
            or len(np.unique(lists)) != len(lists)
        )
    ):
        raise ValueError("lists must contain distinct valid list IDs")
    return lists


def prepare_query(query: np.ndarray, dimension: int) -> np.ndarray:
    query = np.asarray(query, dtype=np.float32)
    if query.shape != (dimension,) or not np.isfinite(query).all():
        raise ValueError(f"query must contain {dimension} finite values")
    norm = np.linalg.norm(query.astype(np.float64))
    if norm == 0:
        raise ValueError("cosine distance requires a nonzero query")
    normalized = np.empty_like(query)
    np.divide(query, norm, out=normalized)
    return normalized


# filtered_ann/attributes.py

def validate_equality(field, value) -> None:
    if not isinstance(field, str) or not field:
        raise ValueError("A predicate field must be a nonempty string")
    if not isinstance(value, (Integral, np.bool_, str, bytes)):
        raise TypeError("An equality value must be an integer, boolean, string or bytes")


def validate_range(field, low, high) -> None:
    if not isinstance(field, str) or not field:
        raise ValueError("A predicate field must be a nonempty string")
    for bound in (low, high):
        if bound is not None and (not isinstance(bound, Real) or not isfinite(bound)):
            raise ValueError("Range bounds must be finite numbers or None")
    if low is not None and high is not None and low > high:
        raise ValueError("A range's lower bound cannot exceed its upper bound")


def validate_multilabel(indptr: np.ndarray, row_labels: np.ndarray) -> None:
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


def validate_attribute_columns(
    categorical: Mapping[str, np.ndarray],
    numerical: Mapping[str, np.ndarray],
    multilabel: Mapping[str, MultiLabels],
) -> None:
    fields = [*categorical, *numerical, *multilabel]
    if len(fields) != len(set(fields)) or any(not isinstance(field, str) or not field for field in fields):
        raise ValueError("Metadata field names must be unique nonempty strings")

    for field, column in categorical.items():
        if column.ndim != 1 or column.dtype.kind not in "iubUS":
            raise ValueError(f"Categorical field {field!r} must be a 1D integer, bool or string array")


def validate_numeric_column(field: str, column: np.ndarray) -> None:
    if column.ndim != 1 or column.dtype.kind not in "iuf":
        raise ValueError(f"Numerical field {field!r} must be a 1D real-valued array")


def attribute_row_count(
    categorical: Mapping[str, np.ndarray],
    numerical: Mapping[str, np.ndarray],
    multilabel: Mapping[str, MultiLabels],
    size: int | None,
) -> int:
    lengths = {len(column) for column in (*categorical.values(), *numerical.values())}
    lengths.update(postings.size for postings in multilabel.values())
    if size is not None:
        if not isinstance(size, Integral) or size < 0:
            raise ValueError("Metadata row count must be a nonnegative integer")
        lengths.add(int(size))
    if len(lengths) != 1:
        raise ValueError("Metadata columns must have the same length, or specify size for empty metadata")
    return lengths.pop()


def validate_metadata_rows(rows: np.ndarray, size: int) -> None:
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
        raise ValueError("Rows must be a 1D array of integer IDs")
    if rows.size and (rows.min() < 0 or rows.max() >= size):
        raise IndexError("A row ID is outside the metadata table")


def invalid_predicate_clause() -> NoReturn:
    raise TypeError("Predicates must contain Equality or Range clauses")


def prepare_stat_assignments(
    assignments: np.ndarray, attributes: Attributes, nlist: int, bins: int,
) -> np.ndarray:
    if not isinstance(nlist, Integral) or nlist < 1 or not isinstance(bins, Integral) or bins < 1:
        raise ValueError("nlist and bins must be positive integers")
    assignments = np.asarray(assignments)
    if assignments.shape != (len(attributes),) or assignments.dtype.kind not in "iu":
        raise ValueError("An integer list assignment is required for each metadata row")
    if assignments.size and (assignments.min() < 0 or assignments.max() >= nlist):
        raise ValueError("An assignment is outside the IVF lists")
    return assignments.astype(np.intp, copy=False)


def validate_summary_field(field: str, summaries: Mapping[str, object]) -> None:
    if field not in summaries:
        raise KeyError(field)


def validate_stat_lists(lists: np.ndarray, nlist: int) -> None:
    if lists.ndim != 1 or (lists.size and lists.dtype.kind not in "iu"):
        raise ValueError("Lists must be a 1D array of integer IDs")
    if lists.size and (lists.min() < 0 or lists.max() >= nlist):
        raise IndexError("A list ID is outside the IVF lists")


# filtered_ann/datasets.py

def validate_dataset(
    vectors: np.ndarray, queries: np.ndarray, attributes: Attributes, name: str,
) -> None:
    if vectors.ndim != 2 or min(vectors.shape) == 0:
        raise ValueError("vectors must be a nonempty matrix")
    if queries.ndim != 2 or not len(queries) or queries.shape[1] != vectors.shape[1]:
        raise ValueError("queries must be a nonempty matrix with the same dimension as vectors")
    if attributes.size != len(vectors):
        raise ValueError("attributes must have one row for every vector")
    if not np.isfinite(vectors).all() or not np.isfinite(queries).all():
        raise ValueError("vectors and queries must contain finite values")
    if not name:
        raise ValueError("name must be nonempty")


def validate_tag_key(key: str, name: str, separator: str, component: str) -> None:
    if not name or not separator or component not in {"indptr", "indices"}:
        raise ValueError(f"invalid multilabel array name {key!r}")


def validate_tag_parts(name: str, parts: Mapping[str, np.ndarray]) -> None:
    if set(parts) != {"indptr", "indices"}:
        raise ValueError(f"multilabel field {name!r} needs both indptr and indices")


def validate_provenance(provenance: object) -> None:
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be a JSON object")


def validate_source_split(attributes: Attributes, n_rows: int, n_vectors: int, n_queries: int) -> None:
    if attributes.size != n_rows:
        raise ValueError("source vectors and attributes must have the same number of rows")
    if n_queries < 1 or n_vectors < 1 or n_queries + n_vectors > n_rows:
        raise ValueError(f"need {n_vectors} base rows and {n_queries} query rows, but have {n_rows}")


def validate_youtube8m_request(shards: Sequence[str | Path], n_vectors: int, n_queries: int) -> None:
    if not shards or min(n_vectors, n_queries) < 1:
        raise ValueError("provide labeled shards and positive base and query sizes")


def validate_youtube8m_record(shard: Path, video: Mapping[str, object]) -> None:
    if not {"id", "mean_rgb", "mean_audio", "labels"} <= video.keys():
        raise ValueError(f"{shard} must contain labeled video-level YouTube-8M records")


def validate_youtube8m_count(video_ids: set[bytes], total_rows: int) -> None:
    if len(video_ids) != total_rows:
        raise ValueError(f"need {total_rows} distinct videos, but found {len(video_ids)}")


# filtered_ann/workload.py

def validate_workload_inputs(
    dataset: Dataset,
    validation_fraction: float,
    targets: tuple[float, ...],
    queries_per_case: int | None,
) -> None:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    if queries_per_case is not None and queries_per_case < 1:
        raise ValueError("queries_per_case must be positive")
    if not targets or len(set(targets)) != len(targets) or any(not 0 < rate <= 1 for rate in targets):
        raise ValueError("targets must contain unique rates between zero and one")
    if len(dataset.queries) < 2:
        raise ValueError("the workload needs at least two held-out query vectors")


def validate_base_metadata(attributes: Attributes) -> None:
    if not attributes.size:
        raise ValueError("the workload needs database rows with metadata")


def validate_feasible_strata(validation: Sequence[QueryCase], test: Sequence[QueryCase]) -> None:
    if not validation or not test:
        raise ValueError("no metadata predicates meet the requested selectivity targets")


# filtered_ann/benchmark.py

def validate_benchmark_config(config: BenchmarkConfig) -> None:
    for name in ("nlists", "nprobes"):
        values = getattr(config, name)
        if not values or min(values) < 1 or len(set(values)) != len(values):
            raise ValueError(f"{name} must contain distinct positive integers")
    for name in ("k", "overfetch", "histogram_bins", "repetitions"):
        if getattr(config, name) < 1:
            raise ValueError(f"{name} must be positive")
    if not 0 <= config.target_recall <= 1:
        raise ValueError("target_recall must be in [0, 1]")
    if min(config.nprobes) > min(config.nlists):
        raise ValueError("each nlist must have at least one nprobe <= nlist")
    if config.train_size is not None and config.train_size < max(config.nlists):
        raise ValueError("train_size must be at least the largest nlist")


def validate_calibration_truth(post_recall: float | None) -> None:
    if post_recall is None:
        raise ValueError("planner calibration requires nonempty ground truth")


def unsupported_json_value(value: object) -> NoReturn:
    raise TypeError(f"Cannot write {type(value).__name__} as JSON")


def validate_search_result(index: IVFIndex, case: QueryCase, result: SearchResult, k: int) -> None:
    ids = result.ids
    if ids.size > k or np.unique(ids).size != ids.size:
        raise RuntimeError(f"query {case.query_index} returned too many or duplicate IDs")
    if ids.size and (ids.min() < 0 or ids.max() >= index.attributes.size):
        raise RuntimeError(f"query {case.query_index} returned an out-of-bounds ID")
    if not index.attributes.match(case.predicate, ids).all():
        raise RuntimeError(f"query {case.query_index} returned IDs that failed the predicate")


def validate_exact_count(index: IVFIndex, case: QueryCase, result: SearchResult, k: int) -> None:
    matches = round(case.actual_selectivity * index.size)
    if result.distance_evaluations != matches or result.ids.size != min(k, matches):
        raise RuntimeError(f"query {case.query_index} exact search disagrees with the workload count")


def validate_calibration_results(
    index: IVFIndex,
    case: QueryCase,
    pre: SearchResult,
    post: SearchResult,
    post_with_probes: SearchResult,
    k: int,
) -> None:
    validate_search_result(index, case, pre, k)
    validate_exact_count(index, case, pre, k)
    validate_search_result(index, case, post, k)
    if not np.array_equal(post.ids, post_with_probes.ids):
        raise RuntimeError(f"query {case.query_index} precomputed probes changed IVF results")


def validate_test_results(
    index: IVFIndex,
    case: QueryCase,
    results: Mapping[str, _TimedResult],
    methods: Sequence[str],
    k: int,
) -> SearchResult:
    """Check the results and return the exact result used as ground truth."""
    truth = results["pre_exact"].result
    validate_exact_count(index, case, truth, k)
    for method in methods:
        validate_search_result(index, case, results[method].result, k)
    return truth


def validate_benchmark_size(dataset: Dataset, config: BenchmarkConfig) -> None:
    if max(config.nlists) > len(dataset.vectors):
        raise ValueError("the largest nlist exceeds the number of base vectors")
    if config.train_size is not None and config.train_size > len(dataset.vectors):
        raise ValueError("train_size exceeds the number of base vectors")


def validate_benchmark_splits(workload: Workload) -> tuple[int, int]:
    """Check both splits and return their distinct query counts."""
    if not workload.validation or not workload.test:
        raise ValueError("need at least one feasible query in each of the validation and test splits")

    validation_ids = {case.query_index for case in workload.validation}
    test_ids = {case.query_index for case in workload.test}
    if not validation_ids.isdisjoint(test_ids):
        raise RuntimeError("validation and test queries overlap")
    return len(validation_ids), len(test_ids)


def eligible_calibration_rows(
    measurements: Sequence[CalibrationMeasurement],
) -> list[CalibrationMeasurement]:
    eligible = [row for row in measurements if row.post_recall is not None]
    if not eligible:
        raise ValueError("validation queries have no feasible neighbors for planner calibration")
    return eligible


# filtered_ann/planner.py

def prepare_fit_observations(
    observations: Sequence[Observation], target_recall: float,
) -> np.ndarray:
    """Check calibration inputs and return one array per observation field."""
    if not observations:
        raise ValueError("provide at least one validation observation")
    if not 0 <= target_recall <= 1:
        raise ValueError("target_recall must be between 0 and 1")

    columns = np.asarray([
        (
            row.global_selectivity,
            row.local_selectivity,
            row.expected_local_matches,
            row.pre_latency_ns,
            row.post_latency_ns,
            row.post_recall,
        )
        for row in observations
    ], dtype=np.float64).T
    global_sel, local_sel, expected, pre_ns, post_ns, post_recall = columns
    fractions = np.stack((global_sel, local_sel, post_recall))
    if (
        not np.isfinite(fractions).all()
        or np.any((fractions < 0) | (fractions > 1))
        or not np.isfinite([expected, pre_ns, post_ns]).all()
        or np.any(np.stack((expected, pre_ns, post_ns)) < 0)
    ):
        raise ValueError("validation requires finite selectivities, counts, latencies, and recalls")
    return columns


def require_fitted_policy(policy: RoutingPolicy | None) -> RoutingPolicy:
    assert policy is not None  # The exact-only policy always meets the target.
    return policy


def validate_local_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


# filtered_ann/__main__.py

def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


# scripts/prepare_public.py

def range_source_length(
    status: int,
    content_range: str,
    requested_range: tuple[int, int],
    previous_length: int | None,
    url: str,
) -> int:
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
    if status != 206 or match is None:
        raise OSError(f"The host did not honor a byte-range request for {url}")
    received_start, received_end, length = map(int, match.groups())
    if (received_start, received_end) != requested_range or (
        previous_length is not None and length != previous_length
    ):
        raise OSError(f"Unexpected Content-Range {content_range!r} for {url}")
    return length


def validate_range_length(data: bytes, size: int, url: str) -> None:
    if len(data) != size:
        raise OSError(f"Incomplete byte range for {url}")


def validate_seek(offset: int, whence: int) -> None:
    if whence not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END):
        raise ValueError(f"Invalid seek mode {whence}")
    if offset < 0:
        raise ValueError("Cannot seek to a negative byte offset")


def validate_array_read(raw: bytes, count: int, itemsize: int, offset: int) -> None:
    if len(raw) != count * itemsize:
        raise ValueError(f"Expected {count} values at byte offset {offset}")


def validate_source_rows(offset: int, count: int, total: int) -> None:
    if offset < 0 or count <= 0 or offset + count > total:
        raise ValueError(f"Row slice [{offset}, {offset + count}) exceeds {total} available rows")


def validate_yfcc_offsets(indptr: np.ndarray, first: int, last: int, nnz: int) -> None:
    if first < 0 or last > nnz or (np.diff(indptr) < 0).any():
        raise ValueError("Invalid row pointers in YFCC metadata")


def validate_yfcc_label_ids(indices: np.ndarray, columns: int) -> None:
    if ((indices < 0) | (indices >= columns)).any():
        raise ValueError("Invalid label IDs in YFCC metadata")


def validate_yfcc_alignment(
    metadata_rows: int, source_rows: int, vectors: np.ndarray, queries: np.ndarray,
) -> None:
    if metadata_rows != source_rows or vectors.shape[1] != queries.shape[1]:
        raise ValueError("YFCC vectors, CSR metadata, and public queries are incompatible")


def validate_npy_version(version: tuple[int, int]) -> None:
    if version != (1, 0):
        raise ValueError("Expected a NumPy version 1.0 embeddings file")


def validate_npy_embeddings(shape: tuple[int, ...], fortran_order: bool, dtype: np.dtype) -> None:
    if len(shape) != 2 or fortran_order or dtype.kind != "f":
        raise ValueError("Expected a row-major, two-dimensional float embedding matrix")


def validate_laion_alignment(metadata_rows: int, source_rows: int) -> None:
    if metadata_rows != source_rows:
        raise ValueError("The LAION metadata and embedding shards have different row counts")


def validate_public_cli(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.vectors < 1 or args.queries < 1 or args.start_row < 0:
        parser.error("Provide positive vector and query counts and a nonnegative start row")
    if args.dataset == "laion" and args.shard < 0:
        parser.error("Provide a nonnegative LAION shard")


# scripts/match_proposal_queries.py

def validate_subset_size(dataset: Dataset, path: Path, base_size: int, query_count: int) -> None:
    if len(dataset.vectors) != base_size or len(dataset.queries) != query_count:
        raise ValueError(f"{path} must contain {base_size:,} base vectors and {query_count} queries")


def validate_split_seed(dataset: Dataset, source_rows: int, seed: int) -> None:
    if dataset.provenance.get("source_rows") != source_rows or dataset.provenance.get("split_seed") != seed:
        raise ValueError(f"{dataset.name} requires a complete source split with seed {seed}")


def validate_candidate_length(name: str, extra_stop: int, base_size: int) -> None:
    if extra_stop > base_size:
        raise ValueError(f"{name} has too few candidate rows beyond the pilot prefix")


def verify_reconstructed_prefix(
    original_source: np.ndarray,
    small_base: np.ndarray,
    small_queries: np.ndarray,
    small: Dataset,
    small_path: Path,
) -> None:
    np.testing.assert_array_equal(original_source[small_base], small.vectors, err_msg=str(small_path))
    np.testing.assert_array_equal(original_source[small_queries], small.queries, err_msg=str(small_path))


def verify_study_prefix(small: Dataset, expanded: Dataset, output: Path) -> None:
    """Check the held-out queries, vectors, and metadata needed for a paired study."""
    if expanded.name != small.name:
        raise ValueError(f"{output} must match the pilot dataset name")
    prefix_size = len(small.vectors)
    np.testing.assert_array_equal(expanded.vectors[:prefix_size], small.vectors, err_msg=str(output))
    np.testing.assert_array_equal(expanded.queries, small.queries, err_msg=str(output))
    for kind in ("categorical", "numerical", "multilabel"):
        pilot_columns = getattr(small.attributes, kind)
        expanded_columns = getattr(expanded.attributes, kind)
        if pilot_columns.keys() != expanded_columns.keys():
            raise ValueError(f"{output} must match the pilot {kind} fields")
        for name, column in pilot_columns.items():
            expanded_column = expanded_columns[name]
            context = f"{output}: {kind} field {name!r}"
            if kind == "multilabel":
                offsets, indices = column.row_arrays()
                expanded_offsets, expanded_indices = expanded_column.row_arrays()
                np.testing.assert_array_equal(expanded_offsets[:prefix_size + 1], offsets, err_msg=context)
                np.testing.assert_array_equal(expanded_indices[:len(indices)], indices, err_msg=context)
            else:
                np.testing.assert_array_equal(expanded_column[:prefix_size], column, err_msg=context)
