"""Run the filtered ANN benchmark or generate a controlled workload."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from . import __version__
from .datasets import load_dataset, save_dataset, synthetic_dataset


def _positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    synth = commands.add_parser("synthetic", help="create a synthetic NPZ dataset")
    synth.add_argument("--output", type=Path, required=True)
    synth.add_argument("--distribution", choices=("correlated", "independent"), default="correlated")
    synth.add_argument("--vectors", type=_positive_int, default=30_000)
    synth.add_argument("--queries", type=_positive_int, default=140)
    synth.add_argument("--dimension", type=_positive_int, default=32)
    synth.add_argument("--seed", type=int, default=42)

    bench = commands.add_parser("benchmark", help="calibrate and compare all four methods")
    bench.add_argument("--data", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--nlist", nargs="+", type=_positive_int, default=[32, 64])
    bench.add_argument("--nprobe", nargs="+", type=_positive_int, default=[4, 16])
    bench.add_argument("--k", type=_positive_int, default=10)
    bench.add_argument("--overfetch", type=_positive_int, default=10)
    bench.add_argument("--bins", type=_positive_int, default=32)
    bench.add_argument("--target-recall", type=float, default=0.90)
    bench.add_argument("--repetitions", type=_positive_int, default=3)
    bench.add_argument("--queries-per-case", type=_positive_int,
                       help="cap query vectors per selectivity and predicate kind in each split")
    bench.add_argument("--train-size", type=_positive_int)
    bench.add_argument("--threads", type=_positive_int, default=1)
    bench.add_argument("--seed", type=int, default=42)
    return parser


def main():
    parser = _parser()
    args = parser.parse_args()
    if args.command == "synthetic":
        dataset = synthetic_dataset(
            n_vectors=args.vectors, n_queries=args.queries, dimension=args.dimension,
            distribution=args.distribution, seed=args.seed,
        )
        save_dataset(dataset, args.output)
        print(f"Wrote {args.output} with {len(dataset.vectors):,} base vectors and {len(dataset.queries):,} queries")
        return

    import faiss

    from .benchmark import BenchmarkConfig, run_benchmark

    config = BenchmarkConfig(
        nlists=tuple(args.nlist), nprobes=tuple(args.nprobe), k=args.k,
        overfetch=args.overfetch, target_recall=args.target_recall,
        histogram_bins=args.bins, seed=args.seed, train_size=args.train_size,
        repetitions=args.repetitions, queries_per_case=args.queries_per_case,
    )
    dataset = load_dataset(args.data)
    faiss.omp_set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        result = run_benchmark(dataset, config)
    result.write(args.output)
    print(f"Wrote benchmark results for {dataset.name} to {args.output}")


if __name__ == "__main__":
    main()
