"""Run the filtered ANN benchmark."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from . import __version__
from .datasets import load_dataset
from .value_errors import _positive_int


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    bench = commands.add_parser("benchmark", help="compare the staged planner against three search baselines")
    bench.add_argument("--data", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--nlist", nargs="+", type=_positive_int, default=[32, 64])
    bench.add_argument("--nprobe", nargs="+", type=_positive_int, default=[4, 16])
    bench.add_argument("--k", type=_positive_int, default=10)
    bench.add_argument("--overfetch", type=_positive_int, default=10)
    bench.add_argument("--bins", type=_positive_int, default=32)
    bench.add_argument("--target-recall", type=float, default=0.90)
    bench.add_argument("--staged-recall-floor", type=float, default=0.92,
                       help="minimum validation recall for the global-first staged planner")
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
    import faiss

    from .benchmark import BenchmarkConfig, run_benchmark

    config = BenchmarkConfig(
        nlists=tuple(args.nlist), nprobes=tuple(args.nprobe), k=args.k,
        overfetch=args.overfetch, target_recall=args.target_recall,
        histogram_bins=args.bins, seed=args.seed, train_size=args.train_size,
        repetitions=args.repetitions, queries_per_case=args.queries_per_case,
        staged_recall_floor=args.staged_recall_floor,
    )
    dataset = load_dataset(args.data)
    faiss.omp_set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        result = run_benchmark(dataset, config)
    result.write(args.output)
    print(f"Wrote benchmark results for {dataset.name} to {args.output}")


if __name__ == "__main__":
    main()
