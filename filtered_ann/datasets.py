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

from . import value_errors
from .attributes import Attributes


@dataclass(frozen=True)
class Dataset:
    name: str
    vectors: np.ndarray
    queries: np.ndarray
    attributes: Attributes
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vectors = np.ascontiguousarray(self.vectors, dtype=np.float32)
        queries = np.ascontiguousarray(self.queries, dtype=np.float32)
        value_errors.validate_dataset(vectors, queries, self.attributes, self.name)
        object.__setattr__(self, "vectors", vectors)
        object.__setattr__(self, "queries", queries)


def save_dataset(dataset: Dataset, path: str | Path) -> None:
    """Write a prepared dataset as an NPZ that needs no pickled objects."""
    arrays = {
        "name": np.asarray(dataset.name),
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
                value_errors.validate_tag_key(key, name, separator, component)
                multilabel.setdefault(name, {})[component] = archive[key]
        tag_columns = {}
        for name, parts in multilabel.items():
            value_errors.validate_tag_parts(name, parts)
            tag_columns[name] = parts["indptr"], parts["indices"]

        provenance = json.loads(archive["provenance"].item()) if "provenance" in archive else {}
        value_errors.validate_provenance(provenance)
        return Dataset(
            name=str(archive["name"].item()) if "name" in archive else source.stem,
            vectors=vectors,
            queries=archive["queries"],
            attributes=Attributes(categorical, numerical, tag_columns, size=len(vectors)),
            provenance=provenance,
        )


def dataset_from_rows(
    name: str,
    vectors: np.ndarray,
    attributes: Attributes,
    n_queries: int = 200,
    n_vectors: int | None = None,
    seed: int = 42,
    provenance: dict[str, Any] | None = None,
) -> Dataset:
    """Sample disjoint query and database rows from aligned source data."""
    n_rows = len(vectors)
    if n_vectors is None:
        n_vectors = n_rows - n_queries
    value_errors.validate_source_split(attributes, n_rows, n_vectors, n_queries)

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
        provenance={**(provenance or {}), "split_seed": seed, "source_rows": n_rows},
    )


def youtube8m_dataset(
    shards: Sequence[str | Path], n_vectors: int, n_queries: int = 200, seed: int = 42
) -> Dataset:
    """Read labeled video-level TFRecords using mean RGB and audio embeddings."""
    try:
        from tfrecord.reader import tfrecord_loader
    except ImportError as error:
        raise ImportError("YouTube-8M preparation requires tfrecord>=1.14.7") from error

    value_errors.validate_youtube8m_request(shards, n_vectors, n_queries)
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
            value_errors.validate_youtube8m_record(shard, video)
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

    value_errors.validate_youtube8m_count(video_ids, total_rows)
    attributes = Attributes(
        numerical={"audio_norm": audio_norm, "label_count": label_counts},
        multilabel={"label": (np.asarray(indptr), np.asarray(label_indices, dtype=np.int64))},
        size=total_rows,
    )
    return dataset_from_rows(
        "youtube-8m", vectors, attributes, n_queries, n_vectors, seed,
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
