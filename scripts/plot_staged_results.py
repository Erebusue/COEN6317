"""Render the staged planner's presentation figures from the archived CSVs."""

import argparse
from pathlib import Path

import plot_proposal_results as plots


METHODS = {
    "pre_exact": plots.METHODS["pre_exact"],
    "ivf_post": plots.METHODS["ivf_post"],
    "global_adaptive": plots.METHODS["global_adaptive"],
    "fitted_staged": ("Global-first staged", "#117A62"),
}


def read_timed_figures(results):
    family_keys = {name.casefold(): family for family, name in plots.DATASETS.items()}
    runs = {cap: run for run, cap in plots.DEPTHS.items()}
    tables, shared = {}, []
    for row in plots.read_csv(results / "timed-results.csv"):
        method = row["method"]
        if row["predicate_kind"] != "all" or method not in METHODS:
            continue
        family = family_keys[row["dataset"].casefold()]
        run = runs[int(row["candidate_cap"])]
        nlist, nprobe = int(row["nlist"]), int(row["nprobe"])
        target = float(row["target_selectivity"]) if row["target_selectivity"] else None
        tables.setdefault((run, family), {})[method, nlist, nprobe, target] = row
        if run == plots.TAIL_RUN and (nlist, nprobe) == (plots.NLIST, plots.NPROBE):
            shared.append({
                "dataset": plots.DATASETS[family], "method": method, "target_selectivity": target,
                "p90_latency_ms": float(row["p90_latency_ms"]), "p95_latency_ms": float(row["p95_latency_ms"]),
                "mean_filtered_recall": float(row["mean_filtered_recall"]),
            })
    return tables, shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "reference/staged-planner")
    parser.add_argument("--output-dir", type=Path, help="figure directory, defaults to the study's figures folder")
    args = parser.parse_args()
    output = args.output_dir or args.study_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)

    tables, shared = read_timed_figures(args.study_dir)
    latency = [row for row in shared if row["target_selectivity"] is not None]
    overall = [row for row in shared if row["target_selectivity"] is None]
    dataset_titles = {
        "YFCC10M": "YFCC10M · 192D",
        "LAION-400M": "LAION-400M · 512D",
        "YouTube-8M": "YouTube-8M · 1,152D",
    }
    scaling = args.study_dir / "scaling-summary.csv"
    plots.plt.switch_backend("Agg")
    with plots.plt.rc_context(plots.STYLE):
        plots.plot_overall(output, tables, methods=METHODS)
        plots.plot_tradeoffs(output, tables, methods=METHODS)
        plots.plot_youtube_selectivity(output, tables, methods=METHODS)
        plots.plot_acm_youtube_selectivity(output / "acm", tables, methods=METHODS)
        plots.plot_selectivity_comparison(output, latency, methods=METHODS)
        plots.plot_selectivity_comparison(output, latency, include_recall=True, mark_style="points",
                                          methods=METHODS, dataset_titles=dataset_titles)
        plots.plot_shared_tradeoff(output, overall, methods=METHODS, dataset_titles=dataset_titles)
        plots.plot_selectivity_comparison(output, latency, include_recall=True, mark_style="bars", methods=METHODS)
        if scaling.is_file():
            plots.plot_scaling(output, plots.read_csv(scaling), methods=METHODS)
    print(f"Wrote staged-planner figures to {output}")


if __name__ == "__main__":
    main()
