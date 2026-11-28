"""Export the three-dataset study's overall metrics and report figures."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, PercentFormatter


DATASETS = {"yfcc": "YFCC10M", "youtube8m": "YouTube-8M", "laion": "LAION-400M"}
METHODS = {
    "pre_exact": ("Exact pre-filter", "#3A4B61"),
    "ivf_post": ("IVF post-filter", "#BC591E"),
    "global_adaptive": ("Global planner", "#1867A0"),
    "local_adaptive": ("Local planner", "#117A62"),
}
DEPTHS = {"100k": 100, "100k-overfetch50": 500}
RUNS = ("pilot-size", *DEPTHS)
SELECTIVITY_TARGETS = (0.5, 0.1, 0.01, 0.001, 0.0001)
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.alpha": 0.24,
    "axes.edgecolor": "#9DA9B5", "text.color": "#18283A", "axes.labelcolor": "#18283A",
    "xtick.color": "#33475B", "ytick.color": "#33475B",
    "savefig.facecolor": "white", "svg.fonttype": "path",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_summaries(results_dir):
    tables = {}
    overview = []
    for family in DATASETS:
        for run in RUNS:
            directory = results_dir / run / family
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            rows = [row for row in read_csv(directory / "summary.csv")
                    if row["predicate_kind"] == "all"]
            tables[run, family] = {
                (
                    row["method"], int(row["nlist"]), int(row["nprobe"]),
                    float(row["target_selectivity"]) if row["target_selectivity"] else None,
                ): row
                for row in rows
            }
            overview.extend({
                "run": run,
                "base_vectors": metadata["vectors"],
                "overfetch": metadata["configuration"]["overfetch"],
                **row,
            } for row in rows if not row["target_selectivity"])
    return tables, overview


def value(table, method, field, nlist=32, nprobe=4, target=None):
    key = (method, nlist, nprobe, target)
    if target is not None and key not in table:
        return np.nan  # Leave a gap when the study could not construct a target stratum.
    raw = table[key][field]
    return float(raw) if raw else np.nan


def save_figure(figure, output, name):
    for extension in ("svg", "png"):
        figure.savefig(output / f"{name}.{extension}", dpi=220, bbox_inches="tight", pad_inches=0.11)
    plt.close(figure)


def label_log_ticks(axis):
    axis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=8))
    axis.set_major_formatter(FuncFormatter(lambda tick, position: f"{tick:g}"))


def plot_overall(output, tables):
    positions = np.arange(len(DATASETS))
    offsets = np.linspace(-0.26, 0.26, len(METHODS))
    fig, (recall, p95) = plt.subplots(
        1, 2, figsize=(10.2, 3.4), gridspec_kw={"wspace": 0.33},
    )
    for (method, (label, color)), offset in zip(METHODS.items(), offsets):
        recall.bar(
            positions + offset,
            [value(tables["100k", family], method, "mean_filtered_recall") for family in DATASETS],
            width=0.16, color=color, label=label,
        )
        p95.scatter(
            positions + offset,
            [value(tables["100k", family], method, "p95_latency_ms") for family in DATASETS],
            color=color, s=53, zorder=3, edgecolor="white", linewidth=0.5,
        )
    recall.set(ylim=(0, 1.08), ylabel="Mean Recall@10", title="Retrieval quality")
    recall.axhline(0.90, color="#64748B", linestyle="--", linewidth=0.9)
    p95.set(yscale="log", ylabel="p95 latency (ms, log scale)", title="Tail latency")
    p95.margins(y=0.09)
    label_log_ticks(p95.yaxis)
    for ax in (recall, p95):
        ax.set_xticks(positions, DATASETS.values())
        ax.set_xlim(-0.45, len(DATASETS) - 0.55)
        ax.grid(axis="y")
    fig.legend(
        *recall.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.subplots_adjust(bottom=0.24)
    save_figure(fig, output, "01-overall-recall-tail")


def plot_selectivity(output, tables):
    targets = SELECTIVITY_TARGETS
    positions = list(range(len(targets)))
    fig, axes = plt.subplots(
        2, 3, figsize=(10.6, 5.4), sharex="col", sharey="row",
        gridspec_kw={"wspace": 0.19, "hspace": 0.19},
    )
    for column, (family, name) in enumerate(DATASETS.items()):
        latency, recall = axes[:, column]
        for method, label in (
            ("pre_exact", "Exact pre-filter"), ("ivf_post", "IVF post-filter, 100 candidates"),
        ):
            latency.plot(
                positions,
                [value(tables["100k", family], method, "p50_latency_ms", target=t) for t in targets],
                color=METHODS[method][1], marker="o", label=label, markersize=4,
            )
        for (run, depth), style, color in zip(DEPTHS.items(), ("-", "--"), ("#BC591E", "#7355A5")):
            recall.plot(
                positions,
                [value(tables[run, family], "ivf_post", "mean_filtered_recall", target=t) for t in targets],
                color=color, linestyle=style, marker="o",
                label=f"IVF post-filter, {depth} candidates", markersize=4,
            )
        latency.set(title=name, yscale="log")
        latency.margins(y=0.07)
        recall.set(ylim=(-0.03, 1.05))
        recall.set_xticks(positions, [f"{100 * target:g}%" for target in targets])
        recall.tick_params(axis="x", labelsize=8)
        for ax in (latency, recall):
            ax.grid(axis="y")
    label_log_ticks(axes[0, 0].yaxis)
    axes[0, 0].set_ylabel("Median latency (ms, log scale)")
    axes[1, 0].set_ylabel("Mean Recall@10")
    fig.supxlabel("Target global selectivity", y=0.12, fontsize=10)
    handles = [*axes[0, 0].get_legend_handles_labels()[0], axes[1, 0].get_legend_handles_labels()[0][1]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=False)
    fig.subplots_adjust(bottom=0.21, left=0.1, right=0.99, top=0.94)
    save_figure(fig, output, "02-selectivity")


def plot_shortfalls(output, results_dir):
    positions = np.arange(len(DATASETS))
    fig, (shortfall, estimation) = plt.subplots(
        1, 2, figsize=(10.6, 3.7), gridspec_kw={"wspace": 0.36},
    )
    error_labels = []
    for i, family in enumerate(DATASETS):
        for j, (run, depth) in enumerate(DEPTHS.items()):
            rows = read_csv(results_dir / run / family / "query_trials.csv")
            cases = [row for row in rows if (
                row["nlist"], row["nprobe"], row["method"], row["repetition"]
            ) == ("32", "4", "ivf_post", "0")]
            probed = mean(int(row["local_matches"]) < int(row["ground_truth_size"]) for row in cases)
            capped = mean(
                int(row["returned"]) < int(row["ground_truth_size"]) <= int(row["local_matches"])
                for row in cases
            )
            position = i + (j - 0.5) * 0.29
            shortfall.bar(
                position, probed, width=0.26, color="#435C77",
                label="Too few matches in probes" if i == j == 0 else None,
            )
            shortfall.bar(
                position, capped, width=0.26, bottom=probed, color="#D68A42",
                label="Enough in probes, too few returned" if i == j == 0 else None,
            )
            shortfall.text(position, probed + capped + 0.018, str(depth), ha="center", fontsize=8)
            if j == 0:
                for shift, kind, color in ((-0.13, "global", "#1867A0"), (0.13, "local", "#117A62")):
                    error = 100 * mean(
                        abs(float(row[f"estimated_{kind}_selectivity"]) - float(row["actual_local_selectivity"]))
                        for row in cases
                    )
                    estimation.bar(
                        i + shift, error, width=0.22, color=color,
                        label=f"{kind.title()} estimate" if i == 0 else None,
                    )
                    error_labels.append((i + shift, error))
    ceiling = max(0.2, max(error for _, error in error_labels))
    for position, error in error_labels:
        estimation.text(position, error + 0.02 * ceiling, f"{error:.2f}", ha="center", fontsize=8)
    shortfall.set(title="Why IVF returned too few results", ylim=(0, 1.075), ylabel="Share of held-out cases")
    shortfall.yaxis.set_major_formatter(PercentFormatter(1))
    estimation.set(
        title="Error predicting within-probe selectivity", ylim=(0, 1.15 * ceiling),
        ylabel="Mean absolute error (percentage points)",
    )
    for ax in (shortfall, estimation):
        ax.set_xticks(positions, DATASETS.values())
        ax.set_xlim(-0.45, len(DATASETS) - 0.55)
        ax.grid(axis="y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=0.29)
    save_figure(fig, output, "03-shortfalls-and-estimation")


def plot_tradeoffs(output, tables):
    planners = ("global_adaptive", "local_adaptive")
    marks = {(32, 4): "o", (32, 16): "s", (64, 4): "^", (64, 16): "D"}
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.8), sharex=True, sharey=True, gridspec_kw={"wspace": 0.18})
    minimum_recall = 0.88
    for ax, (family, name) in zip(axes, DATASETS.items()):
        ax.set(title=name, xscale="log")
        ax.margins(x=0.07)
        ax.axhline(0.90, color="#64748B", linestyle="--", linewidth=0.9)
        ax.grid(axis="both")
        for run in DEPTHS:
            table = tables[run, family]
            for (nlist, nprobe), marker in marks.items():
                coordinates = [
                    (
                        value(table, method, "p95_latency_ms", nlist, nprobe),
                        value(table, method, "mean_filtered_recall", nlist, nprobe),
                    )
                    for method in planners
                ]
                ax.plot(*zip(*coordinates), color="#B2BFCC", linewidth=0.8, zorder=2)
                for method, (latency, recall) in zip(planners, coordinates):
                    minimum_recall = min(minimum_recall, recall)
                    color = METHODS[method][1]
                    ax.scatter(
                        latency, recall, marker=marker, facecolors=color if run == "100k" else "none",
                        edgecolors=color, s=43, linewidths=1.25, zorder=3,
                    )
    axes[0].set(ylim=(max(-0.015, minimum_recall - 0.015), 1.015), ylabel="Mean Recall@10")
    label_log_ticks(axes[0].xaxis)
    fig.supxlabel("p95 latency (ms, log scale)", y=0.19, fontsize=10)
    handles = [
        Line2D([0], [0], marker="o", color="none", markeredgecolor=METHODS[mode][1],
               markerfacecolor=METHODS[mode][1], label=METHODS[mode][0])
        for mode in planners
    ]
    handles += [
        Line2D([0], [0], marker="o", color="none", markeredgecolor="#435C77",
               markerfacecolor="#435C77" if depth == 100 else "none", label=f"{depth} candidates")
        for depth in DEPTHS.values()
    ]
    handles += [
        Line2D([0], [0], marker=marker, color="none", markeredgecolor="#435C77",
               markerfacecolor="none", label=f"{nlist}/{nprobe}")
        for (nlist, nprobe), marker in marks.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(bottom=0.29)
    save_figure(fig, output, "04-planner-tradeoffs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_dir", type=Path, nargs="?", default=Path("pilot/reproduced-study"),
                        help="study directory containing results/ (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path,
                        help="destination for overview.csv and figures/ (default: study directory)")
    args = parser.parse_args()
    output = args.output_dir if args.output_dir is not None else args.study_dir
    figures = output / "figures"
    results = args.study_dir / "results"
    tables, overview = read_summaries(results)
    figures.mkdir(parents=True, exist_ok=True)

    with (output / "overview.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(overview[0]))
        writer.writeheader()
        writer.writerows(overview)

    plt.switch_backend("Agg")
    with plt.rc_context(STYLE):
        plot_overall(figures, tables)
        plot_selectivity(figures, tables)
        plot_shortfalls(figures, results)
        plot_tradeoffs(figures, tables)
    print(f"Wrote {len(overview)} overall metric rows and four figures to {output}")


if __name__ == "__main__":
    main()
