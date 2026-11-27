"""Prepared datasets and reproducible source conversions."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Sequence

import numpy as np
from scipy.sparse import csr_matrix

from .attributes import Attributes


@dataclass(frozen=True)
class Dataset:
    name: str
    vectors: np.ndarray
    queries: np.ndarray
    attributes: Attributes
    metric: str = "l2"
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vectors = np.ascontiguousarray(self.vectors, dtype=np.float32)
        queries = np.ascontiguousarray(self.queries, dtype=np.float32)
        if vectors.ndim != 2 or min(vectors.shape) == 0:
            raise ValueError("vectors must be a nonempty matrix")
        if queries.ndim != 2 or not len(queries) or queries.shape[1] != vectors.shape[1]:
            raise ValueError("queries must be a nonempty matrix with the same dimension as vectors")
        if self.attributes.size != len(vectors):
            raise ValueError("attributes must have one row for every vector")
        if not np.isfinite(vectors).all() or not np.isfinite(queries).all():
            raise ValueError("vectors and queries must contain finite values")
        if self.metric not in {"l2", "cosine"}:
            raise ValueError("metric must be l2 or cosine")
        if not self.name:
            raise ValueError("name must be nonempty")
        object.__setattr__(self, "vectors", vectors)
        object.__setattr__(self, "queries", queries)


def save_dataset(dataset: Dataset, path: str | Path) -> None:
    """Write a prepared dataset as an NPZ that needs no pickled objects."""
    arrays = {
        "name": np.asarray(dataset.name),
        "metric": np.asarray(dataset.metric),
        "provenance": np.asarray(json.dumps(dataset.provenance, sort_keys=True)),
        "vectors": dataset.vectors,
        "queries": dataset.queries,
    }
    for name, values in dataset.attributes.categorical.items():
        arrays[f"cat__{name}"] = values
    for name, values in dataset.attributes.numerical.items():
        arrays[f"num__{name}"] = values
    for name, labels in dataset.attributes.multilabel.items():
        indptr, indices = labels.row_arrays()
        arrays[f"tags__{name}__indptr"] = indptr
        arrays[f"tags__{name}__indices"] = indices

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(handle, **arrays)
            handle.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def load_dataset(path: str | Path) -> Dataset:
    """Read a prepared dataset and check that all metadata aligns with vectors."""
    source = Path(path)
    with np.load(source, allow_pickle=False) as archive:
        vectors = archive["vectors"]
        categorical = {key[5:]: archive[key] for key in archive.files if key.startswith("cat__")}
        numerical = {key[5:]: archive[key] for key in archive.files if key.startswith("num__")}
        multilabel = {}
        for key in archive.files:
            if key.startswith("tags__"):
                name, separator, component = key[6:].rpartition("__")
                if not name or not separator or component not in {"indptr", "indices"}:
                    raise ValueError(f"invalid multilabel array name {key!r}")
                multilabel.setdefault(name, {})[component] = archive[key]
        tag_columns = {}
        for name, parts in multilabel.items():
            if set(parts) != {"indptr", "indices"}:
                raise ValueError(f"multilabel field {name!r} needs both indptr and indices")
            tag_columns[name] = parts["indptr"], parts["indices"]

        provenance = json.loads(archive["provenance"].item()) if "provenance" in archive else {}
        if not isinstance(provenance, dict):
            raise ValueError("provenance must be a JSON object")
        return Dataset(
            name=str(archive["name"].item()) if "name" in archive else source.stem,
            vectors=vectors,
            queries=archive["queries"],
            attributes=Attributes(categorical, numerical, tag_columns, size=len(vectors)),
            metric=str(archive["metric"].item()) if "metric" in archive else "l2",
            provenance=provenance,
        )


def dataset_from_rows(
    name: str,
    vectors: np.ndarray,
    attributes: Attributes,
    n_queries: int = 200,
    n_vectors: int | None = None,
    seed: int = 42,
    metric: str = "l2",
    provenance: dict[str, Any] | None = None,
) -> Dataset:
    """Sample disjoint query and database rows from aligned source data."""
    n_rows = len(vectors)
    if n_vectors is None:
        n_vectors = n_rows - n_queries
    if attributes.size != n_rows:
        raise ValueError("source vectors and attributes must have the same number of rows")
    if n_queries < 1 or n_vectors < 1 or n_queries + n_vectors > n_rows:
        raise ValueError(f"need {n_vectors} base rows and {n_queries} query rows, but have {n_rows}")

    rng = np.random.default_rng(seed)
    rows = rng.choice(n_rows, size=n_queries + n_vectors, replace=False)
    query_rows = rows[:n_queries]
    base_rows = np.sort(rows[n_queries:])
    multilabel = {}
    for key, labels in attributes.multilabel.items():
        indptr, indices = labels.row_arrays()
        width = int(indices.max()) + 1 if len(indices) else 0
        membership = csr_matrix(
            (np.ones(len(indices), dtype=bool), indices, indptr), shape=(n_rows, width)
        )[base_rows]
        multilabel[key] = membership.indptr, membership.indices
    base_attributes = Attributes(
        categorical={key: values[base_rows] for key, values in attributes.categorical.items()},
        numerical={key: values[base_rows] for key, values in attributes.numerical.items()},
        multilabel=multilabel,
        size=n_vectors,
    )
    return Dataset(
        name=name,
        vectors=vectors[base_rows],
        queries=vectors[query_rows],
        attributes=base_attributes,
        metric=metric,
        provenance={**(provenance or {}), "split_seed": seed, "source_rows": n_rows},
    )


def synthetic_dataset(
    n_vectors: int = 30000,
    n_queries: int = 100,
    dimension: int = 32,
    distribution: str = "correlated",
    seed: int = 42,
) -> Dataset:
    """Generate the same vectors and attribute marginals for both distributions."""
    if distribution not in {"correlated", "independent"}:
        raise ValueError("distribution must be correlated or independent")
    if min(n_vectors, n_queries, dimension) < 1:
        raise ValueError("n_vectors, n_queries and dimension must be positive")
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 4.0, size=(48, dimension))
    base_clusters = rng.integers(len(centers), size=n_vectors)
    query_clusters = rng.integers(len(centers), size=n_queries)
    vectors = centers[base_clusters] + rng.normal(size=(n_vectors, dimension))
    queries = centers[query_clusters] + rng.normal(size=(n_queries, dimension))

    # Contiguous regions of the cluster order receive each category. Shuffling
    # the entire metadata table preserves the joint attribute distribution.
    row_order = np.lexsort((rng.random(n_vectors), base_clusters))
    if distribution == "independent":
        row_order = row_order[rng.permutation(n_vectors)]
    category = np.full(n_vectors, 5, dtype=np.int32)
    start = 0
    for value, fraction in enumerate((0.5, 0.1, 0.01, 0.001, 0.0001)):
        stop = start + round(n_vectors * fraction)
        category[row_order[start:stop]] = value
        start = stop
    score = np.empty(n_vectors, dtype=np.float64)
    score[row_order] = (np.arange(n_vectors) + 0.5) / n_vectors
    return Dataset(
        name=f"synthetic-{distribution}",
        vectors=vectors,
        queries=queries,
        attributes=Attributes(categorical={"category": category}, numerical={"score": score}),
        provenance={"distribution": distribution, "seed": seed},
    )


def youtube8m_dataset(
    shards: Sequence[str | Path], n_vectors: int, n_queries: int = 200, seed: int = 42
) -> Dataset:
    """Read labeled video-level TFRecords using mean RGB and audio embeddings."""
    try:
        from tfrecord.reader import tfrecord_loader
    except ImportError as error:
        raise ImportError("YouTube-8M preparation requires tfrecord>=1.14.7") from error

    if not shards or min(n_vectors, n_queries) < 1:
        raise ValueError("provide labeled shards and positive base and query sizes")
    total_rows = n_vectors + n_queries
    vectors = np.empty((total_rows, 1152), dtype=np.float32)
    audio_norm = np.empty(total_rows, dtype=np.float32)
    label_counts = np.empty(total_rows, dtype=np.int32)
    indptr = [0]
    label_indices: list[int] = []
    video_ids: set[bytes] = set()
    used_shards = []

    for shard in sorted(Path(shard) for shard in shards):
        used_shards.append(shard.name)
        compression = "gzip" if shard.suffix == ".gz" else None
        for video in tfrecord_loader(str(shard), None, compression_type=compression):
            if not {"id", "mean_rgb", "mean_audio", "labels"} <= video.keys():
                raise ValueError(f"{shard} must contain labeled video-level YouTube-8M records")
            video_id = video["id"]
            if video_id in video_ids:
                continue
            row = len(video_ids)
            video_ids.add(video_id)
            vectors[row, :1024] = video["mean_rgb"]
            vectors[row, 1024:] = video["mean_audio"]
            audio_norm[row] = np.linalg.norm(video["mean_audio"])
            labels = np.unique(video["labels"])
            label_counts[row] = len(labels)
            label_indices.extend(labels.tolist())
            indptr.append(len(label_indices))
            if len(video_ids) == total_rows:
                break
        if len(video_ids) == total_rows:
            break

    if len(video_ids) != total_rows:
        raise ValueError(f"need {total_rows} distinct videos, but found {len(video_ids)}")
    attributes = Attributes(
        numerical={"audio_norm": audio_norm, "label_count": label_counts},
        multilabel={"label": (np.asarray(indptr), np.asarray(label_indices, dtype=np.int64))},
        size=total_rows,
    )
    return dataset_from_rows(
        "youtube-8m", vectors, attributes, n_queries, n_vectors, seed, "cosine",
        provenance={
            "source": "https://storage.googleapis.com/youtube8m-ml/2/video/",
            "shards": used_shards,
            "selection": "first unique videos in sorted shard order, then seeded holdout",
            "vector_features": ["mean_rgb", "mean_audio"],
        },
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(required=True, dest="source")
    youtube = subparsers.add_parser("youtube8m", help="prepare labeled video-level YouTube-8M TFRecords")
    youtube.add_argument("--input", type=Path, nargs="+", required=True, help="local TFRecord shards")
    youtube.add_argument("--output", type=Path, required=True)
    youtube.add_argument("--limit", type=int, default=15000, help="number of database vectors")
    youtube.add_argument("--queries", type=int, default=200, help="number of disjoint queries")
    youtube.add_argument("--seed", type=int, default=42)
    options = parser.parse_args(argv)

    dataset = youtube8m_dataset(options.input, options.limit, options.queries, options.seed)
    save_dataset(dataset, options.output)
    print(f"Wrote {len(dataset.vectors):,} vectors and {len(dataset.queries):,} queries to {options.output}")


if __name__ == "__main__":
    main()
