"""Verify or create the expanded study datasets with the original held-out queries."""

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack

from filtered_ann.attributes import Attributes, MultiLabels
from filtered_ann.datasets import Dataset, load_dataset, save_dataset


PILOT_SIZES = {"yfcc": 30_000, "laion": 30_000, "youtube8m": 15_000}
EXPANDED_SIZE = 100_000
CANDIDATE_SIZE = 100_200
QUERY_COUNT = 200
SEED = 42


def load_subset(path: Path, base_size: int) -> Dataset:
    dataset = load_dataset(path)
    if len(dataset.vectors) != base_size or len(dataset.queries) != QUERY_COUNT:
        raise ValueError(f"{path} must contain {base_size:,} base vectors and {QUERY_COUNT} queries")
    return dataset


def reconstruct_split(dataset: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Recover the source-row positions assigned by dataset_from_rows."""
    source_rows = len(dataset.vectors) + len(dataset.queries)
    if dataset.provenance.get("source_rows") != source_rows or dataset.provenance.get("split_seed") != SEED:
        raise ValueError(f"{dataset.name} requires a complete source split with seed {SEED}")
    order = np.random.default_rng(SEED).choice(source_rows, size=source_rows, replace=False)
    return np.sort(order[QUERY_COUNT:]), order[:QUERY_COUNT]


def membership(labels: MultiLabels, width: int) -> csr_matrix:
    offsets, indices = labels.row_arrays()
    return csr_matrix((np.ones(len(indices), dtype=bool), indices, offsets), shape=(labels.size, width))


def extend(small: Dataset, small_path: Path, candidate: Dataset) -> Dataset:
    """Append candidate base rows after the original source prefix."""
    small_base, small_queries = reconstruct_split(small)
    candidate_base, candidate_queries = reconstruct_split(candidate)
    source_prefix_size = len(small_base) + len(small_queries)
    extra_start = int(np.searchsorted(candidate_base, source_prefix_size))
    extra_stop = extra_start + EXPANDED_SIZE - len(small_base)
    if extra_stop > len(candidate_base):
        raise ValueError(f"{candidate.name} has too few candidate rows beyond the pilot prefix")

    # Reassemble only the original source prefix to verify both sides of the pilot split.
    original_source = np.empty((source_prefix_size, candidate.vectors.shape[1]), dtype=np.float32)
    original_source[candidate_base[:extra_start]] = candidate.vectors[:extra_start]
    query_in_prefix = candidate_queries < source_prefix_size
    original_source[candidate_queries[query_in_prefix]] = candidate.queries[query_in_prefix]
    np.testing.assert_array_equal(original_source[small_base], small.vectors, err_msg=str(small_path))
    np.testing.assert_array_equal(original_source[small_queries], small.queries, err_msg=str(small_path))

    extra = slice(extra_start, extra_stop)
    tags = {}
    for name, small_labels in small.attributes.multilabel.items():
        candidate_labels = candidate.attributes.multilabel[name]
        width = max(
            int(labels.labels[-1]) + 1 if labels.labels.size else 0
            for labels in (small_labels, candidate_labels)
        )
        tags[name] = vstack(
            [membership(small_labels, width), membership(candidate_labels, width)[extra]], format="csr",
        )

    attributes = Attributes(
        categorical={
            name: np.concatenate((values, candidate.attributes.categorical[name][extra]))
            for name, values in small.attributes.categorical.items()
        },
        numerical={
            name: np.concatenate((values, candidate.attributes.numerical[name][extra]))
            for name, values in small.attributes.numerical.items()
        },
        multilabel=tags,
        size=EXPANDED_SIZE,
    )
    provenance = {
        key: value for key, value in candidate.provenance.items()
        if key not in {"source_rows", "split", "split_seed", "selection"}
    }
    provenance.update({
        "base_prefix": str(small_path),
        "base_prefix_vectors": len(small_base),
        "query_source": "Original pilot query vectors in their original order",
        "extension": "Earliest additional candidate base rows after the original source prefix",
        "candidate_source_rows": candidate.provenance["source_rows"],
        "candidate_split_seed": candidate.provenance["split_seed"],
        "added_source_rows": [int(candidate_base[extra_start]), int(candidate_base[extra_stop - 1]) + 1],
    })
    return Dataset(
        name=small.name,
        vectors=np.concatenate((small.vectors, candidate.vectors[extra])),
        queries=small.queries,
        attributes=attributes,
        metric=small.metric,
        provenance=provenance,
    )


def verify_prefix(small: Dataset, expanded: Dataset, output: Path) -> None:
    """Check the held-out queries, vectors, and metadata needed for a paired study."""
    if expanded.name != small.name or expanded.metric != small.metric:
        raise ValueError(f"{output} must match the pilot dataset name and metric")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("pilot_data_dir", type=Path)
    args = parser.parse_args()

    for family, pilot_size in PILOT_SIZES.items():
        small_path = args.pilot_data_dir / f"{family}.npz"
        output = args.data_dir / f"{family}.npz"
        small = load_subset(small_path, pilot_size)
        if family == "yfcc" or (output.is_file() and output.stat().st_size > 0):
            expanded = load_subset(output, EXPANDED_SIZE)
            verify_prefix(small, expanded, output)
        else:
            candidate = load_subset(args.data_dir / f"{family}-candidate.npz", CANDIDATE_SIZE)
            expanded = extend(small, small_path, candidate)
            verify_prefix(small, expanded, output)
            save_dataset(expanded, output)
        print(f"{family}: verified {pilot_size:,} original base vectors and {QUERY_COUNT} queries in {output}")


if __name__ == "__main__":
    main()
