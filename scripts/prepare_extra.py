"""Prepare two additional approved families from public GloVe and Cohere artifacts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from itertools import islice
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from filtered_ann.attributes import Attributes
from filtered_ann.datasets import dataset_from_rows, save_dataset

GLOVE_URL = (
    "https://github.com/RaRe-Technologies/gensim-data/releases/download/"
    "glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz"
)
COHERE_REPO = "https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3"
COHERE_LANGUAGES = ("ab", "av", "om", "tn", "fj", "kl", "chr", "bm")


def get_glove(nrows):
    rows = []
    initials = []
    lengths = []
    # A prefix of the gzip stream is enough. Gensim adds a count/dimension header.
    with urlopen(GLOVE_URL, timeout=60) as file:
        with gzip.open(file, mode="rt", encoding="utf-8") as words:
            for line in islice(words, nrows + 1):
                token, values = line.split(maxsplit=1)
                vector = np.fromstring(values, sep=" ", dtype=np.float32)
                if vector.size == 1 and not rows:
                    continue
                if vector.size != 50:
                    raise ValueError("expected GloVe 50-dimensional vectors")
                rows.append(vector)
                initials.append(token[0])
                lengths.append(len(token))
                if len(rows) == nrows:
                    break
    return (
        np.stack(rows),
        {"word_initial": np.array(initials)},
        {"word_length": np.array(lengths), "vocabulary_rank": np.arange(1, len(rows) + 1)},
        {"sources": [GLOVE_URL], "sampling": "prefix in source vocabulary order"},
    )


def _cohere_shard(language, folder, maximum):
    import pyarrow.parquet as pq

    url = f"{COHERE_REPO}/resolve/main/{language}/0000.parquet"
    path = folder / f"{language}.parquet"
    with urlopen(url, timeout=60) as remote, path.open("wb") as local:
        shutil.copyfileobj(remote, local)
    rows = []
    lengths = []
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["emb", "text"]):
        if seen == maximum:
            break
        batch = batch.slice(0, min(len(batch), maximum - seen))
        vectors = batch.column(0).flatten().to_numpy(zero_copy_only=False)
        rows.append(np.asarray(vectors, dtype=np.float32).reshape(len(batch), -1))
        lengths.extend(len(value) for value in batch.column(1).to_pylist())
        seen += len(batch)
    return np.concatenate(rows), np.array(lengths), url


def get_cohere(nrows):
    with TemporaryDirectory(prefix="cohere-parquet-") as scratch:
        with ThreadPoolExecutor(max_workers=4) as pool:
            shards = list(pool.map(lambda lang: _cohere_shard(lang, Path(scratch), nrows), COHERE_LANGUAGES))
    rows, lengths, urls = zip(*shards)
    language = np.concatenate([np.full(len(values), lang) for lang, values in zip(COHERE_LANGUAGES, rows)])
    return (
        np.concatenate(rows),
        {"language": language},
        {"chunk_characters": np.concatenate(lengths)},
        {"sources": list(urls), "sampling": "pooled first-shard rows from eight languages"},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("glove", "cohere"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vectors", type=int, default=10_000)
    parser.add_argument("--queries", type=int, default=140)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.vectors, args.queries) <= 0:
        parser.error("vector and query counts must be positive")
    nrows = args.vectors + args.queries
    loader = get_glove if args.family == "glove" else get_cohere
    vectors, categorical, numerical, provenance = loader(nrows)
    if len(vectors) < nrows:
        parser.error(f"source has {len(vectors):,} rows, requested {nrows:,}")
    name = "GloVe-50" if args.family == "glove" else "Cohere Wikipedia multilingual"
    dataset = dataset_from_rows(
        name, vectors, Attributes(categorical=categorical, numerical=numerical),
        n_queries=args.queries, n_vectors=args.vectors, seed=args.seed, metric="cosine",
        provenance={**provenance, "split": "disjoint seeded holdout"},
    )
    save_dataset(dataset, args.output)
    print(f"Wrote {args.output} with {len(dataset.vectors):,} base vectors and {len(dataset.queries):,} queries")


if __name__ == "__main__":
    main()
