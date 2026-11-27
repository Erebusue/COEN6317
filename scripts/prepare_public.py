"""Prepare small, aligned YFCC10M and LAION-400M benchmark datasets."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import io
from pathlib import Path
import re
from urllib.request import Request, urlopen

import numpy as np
from scipy.sparse import csr_matrix

from filtered_ann.attributes import Attributes
from filtered_ann.datasets import Dataset, dataset_from_rows, save_dataset


YFCC_ROOT = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M"
LAION_ROOT = "https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings"


class RangeFile(io.RawIOBase):
    """Expose a remote file as a seekable stream using validated byte ranges."""

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.position = 0
        self.length = None
        self._fetch(0, 1)

    def _fetch(self, start: int, size: int) -> bytes:
        end = start + size - 1
        request = Request(
            self.url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        )
        with urlopen(request, timeout=45) as response:
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
            if response.status != 206 or match is None:
                raise OSError(f"The host did not honor a byte-range request for {self.url}")
            received_start, received_end, length = map(int, match.groups())
            if (received_start, received_end) != (start, end) or (
                self.length is not None and length != self.length
            ):
                raise OSError(f"Unexpected Content-Range {content_range!r} for {self.url}")
            self.length = length
            data = response.read(size + 1)
            if len(data) != size:
                raise OSError(f"Incomplete byte range for {self.url}")
            return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.length
        elif whence != io.SEEK_SET:
            raise ValueError(f"Invalid seek mode {whence}")
        if offset < 0:
            raise ValueError("Cannot seek to a negative byte offset")
        self.position = offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        available = max(0, self.length - self.position)
        size = available if size < 0 else min(size, available)
        if size == 0:
            return b""
        data = self._fetch(self.position, size)
        self.position += size
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def open_source(url: str, directory: Path | None):
    if directory is not None:
        return (directory / url.rsplit("/", 1)[-1]).open("rb")
    return RangeFile(url)


def read_array(stream, offset: int, count: int, dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    stream.seek(offset)
    raw = stream.read(count * dtype.itemsize)
    if len(raw) != count * dtype.itemsize:
        raise ValueError(f"Expected {count} values at byte offset {offset}")
    return np.frombuffer(raw, dtype=dtype)


def validate_rows(offset: int, count: int, total: int) -> None:
    if offset < 0 or count <= 0 or offset + count > total:
        raise ValueError(f"Row slice [{offset}, {offset + count}) exceeds {total} available rows")


def read_u8bin(stream, start: int, count: int) -> tuple[np.ndarray, int]:
    rows, dimension = (int(value) for value in read_array(stream, 0, 2, "<u4"))
    validate_rows(start, count, rows)
    values = read_array(stream, 8 + start * dimension, count * dimension, "u1")
    return values.reshape(count, dimension), rows


def read_spmat(stream, start: int, count: int) -> tuple[csr_matrix, int]:
    rows, columns, nnz = (int(value) for value in read_array(stream, 0, 3, "<i8"))
    validate_rows(start, count, rows)
    indptr = read_array(stream, 24 + 8 * start, count + 1, "<i8")
    first, last = int(indptr[0]), int(indptr[-1])
    if first < 0 or last > nnz or (np.diff(indptr) < 0).any():
        raise ValueError("Invalid row pointers in YFCC metadata")
    index_offset = 24 + 8 * (rows + 1) + 4 * first
    indices = read_array(stream, index_offset, last - first, "<i4")
    if ((indices < 0) | (indices >= columns)).any():
        raise ValueError("Invalid label IDs in YFCC metadata")
    presence = np.ones(indices.size, dtype=np.bool_)
    return csr_matrix((presence, indices, indptr - first), shape=(count, columns)), rows


def prepare_yfcc(args) -> Dataset:
    base_url = f"{YFCC_ROOT}/base.10M.u8bin"
    query_url = f"{YFCC_ROOT}/query.public.100K.u8bin"
    metadata_url = f"{YFCC_ROOT}/base.metadata.10M.spmat"
    with ExitStack() as stack:
        base = stack.enter_context(open_source(base_url, args.source_directory))
        metadata = stack.enter_context(open_source(metadata_url, args.source_directory))
        query = stack.enter_context(open_source(query_url, args.source_directory))
        vectors, source_rows = read_u8bin(base, args.start_row, args.vectors)
        tags, metadata_rows = read_spmat(metadata, args.start_row, args.vectors)
        queries, _ = read_u8bin(query, 0, args.queries)

    if metadata_rows != source_rows or vectors.shape[1] != queries.shape[1]:
        raise ValueError("YFCC vectors, CSR metadata, and public queries are incompatible")
    return Dataset(
        name="YFCC10M",
        vectors=vectors.astype(np.float32),
        queries=queries.astype(np.float32),
        attributes=Attributes(multilabel={"tag": tags}, size=args.vectors),
        metric="l2",
        provenance={
            "family": "YFCC",
            "publication": "https://github.com/harsha-simhadri/big-ann-benchmarks/blob/main/neurips23/README.md",
            "vectors_url": base_url,
            "metadata_url": metadata_url,
            "queries_url": query_url,
            "base_rows": [args.start_row, args.start_row + args.vectors],
            "query_rows": [0, args.queries],
            "predicate_source": "Base CSR tag membership. Workload predicates are generated from base tags.",
        },
    )


def read_npy_rows(stream, start: int, count: int) -> tuple[np.ndarray, int]:
    header = io.BufferedReader(stream) if isinstance(stream, RangeFile) else stream
    # The LAION shards use NumPy's v1.0 format and a C-order matrix of float16 vectors.
    if np.lib.format.read_magic(header) != (1, 0):
        raise ValueError("Expected a NumPy version 1.0 embeddings file")
    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(header)
    if len(shape) != 2 or fortran_order or dtype.kind != "f":
        raise ValueError("Expected a row-major, two-dimensional float embedding matrix")
    rows, dimension = shape
    validate_rows(start, count, rows)
    offset = header.tell() + start * dimension * dtype.itemsize
    if header is not stream:
        header.detach()
    values = read_array(stream, offset, count * dimension, dtype)
    return values.reshape(count, dimension).astype(np.float32), rows


def read_laion_metadata(stream, start: int, count: int) -> tuple[Attributes, int]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("LAION preparation requires pyarrow (`python -m pip install pyarrow`).") from exc

    categorical_columns = {"NSFW": "nsfw", "LICENSE": "license"}
    numerical_columns = {
        "similarity": "similarity",
        "original_width": "width",
        "original_height": "height",
    }
    columns = [*categorical_columns, *numerical_columns]
    parquet = pq.ParquetFile(stream, pre_buffer=False)
    total = parquet.metadata.num_rows
    validate_rows(start, count, total)
    stop = start + count
    tables = []
    position = 0
    for group in range(parquet.num_row_groups):
        group_end = position + parquet.metadata.row_group(group).num_rows
        if position < stop and group_end > start:
            table = parquet.read_row_group(group, columns=columns, use_threads=False)
            first = max(0, start - position)
            tables.append(table.slice(first, min(stop, group_end) - position - first))
        if group_end >= stop:
            break
        position = group_end
    metadata = pa.concat_tables(tables)
    categorical = {
        name: np.asarray(metadata[column].fill_null("(missing)").to_pylist(), dtype=str)
        for column, name in categorical_columns.items()
    }
    numerical = {
        name: metadata[column].cast(pa.float64()).to_numpy()
        for column, name in numerical_columns.items()
    }
    return Attributes(categorical=categorical, numerical=numerical, size=count), total


def prepare_laion(args) -> Dataset:
    base_url = f"{LAION_ROOT}/img_emb/img_emb_{args.shard}.npy"
    metadata_url = f"{LAION_ROOT}/metadata/metadata_{args.shard}.parquet"
    count = args.vectors + args.queries
    with open_source(base_url, args.source_directory) as base:
        vectors, source_rows = read_npy_rows(base, args.start_row, count)
    with open_source(metadata_url, args.source_directory) as metadata:
        attributes, metadata_rows = read_laion_metadata(metadata, args.start_row, count)
    if metadata_rows != source_rows:
        raise ValueError("The LAION metadata and embedding shards have different row counts")

    return dataset_from_rows(
        name="LAION-400M",
        vectors=vectors,
        attributes=attributes,
        n_queries=args.queries,
        n_vectors=args.vectors,
        seed=args.seed,
        metric="cosine",
        provenance={
            "family": "LAION",
            "publication": "https://laion.ai/blog/laion-400-open-dataset/",
            "vectors_url": base_url,
            "metadata_url": metadata_url,
            "shard": args.shard,
            "source_row_range": [args.start_row, args.start_row + count],
            "split": "Seeded base/query split within the selected source slice",
            "split_seed": args.seed,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="dataset", required=True)
    for command, prepare in (("yfcc", prepare_yfcc), ("laion", prepare_laion)):
        subparser = subcommands.add_parser(command)
        subparser.add_argument("--output", type=Path, required=True)
        subparser.add_argument("--vectors", type=int, default=50_000)
        subparser.add_argument("--queries", type=int, default=200)
        subparser.add_argument("--start-row", type=int, default=0)
        subparser.add_argument("--source-directory", type=Path, help="Read matching raw filenames from disk")
        subparser.set_defaults(prepare=prepare)
    subcommands.choices["laion"].add_argument("--seed", type=int, default=42)
    subcommands.choices["laion"].add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.vectors < 1 or args.queries < 1 or args.start_row < 0:
        parser.error("Provide positive vector and query counts and a nonnegative start row")
    if args.dataset == "laion" and args.shard < 0:
        parser.error("Provide a nonnegative LAION shard")

    dataset = args.prepare(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_dataset(dataset, args.output)
    print(f"Prepared {len(dataset.vectors):,} {dataset.name} vectors and {len(dataset.queries):,} queries")


if __name__ == "__main__":
    main()
