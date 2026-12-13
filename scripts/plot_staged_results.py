"""Rebuild ACM Figures 08 and 09 from the recorded or reproduced benchmark."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
SAVED_RESULTS = ROOT / "results"
DATASETS = {
    "yfcc": ("YFCC10M", "YFCC10M · 192D"),
    "laion": ("LAION-400M", "LAION-400M · 512D"),
    "youtube8m": ("YouTube-8M", "YouTube-8M · 1,152D"),
}
# Each method's marker shape also distinguishes it when printed in grayscale.
METHODS = {
    "pre_exact": ("Exact pre-filter", "#3A4B61", "o", 7.2, 30),
    "ivf_post": ("IVF post-filter", "#BC591E", "s", 7, 30),
    "global_adaptive": ("Global-only", "#1867A0", "^", 5.6, 60),
    "staged": ("Staged (proposed)", "#117A62", "D", 3.8, 23),
}
TARGETS = (0.0001, 0.001, 0.01, 0.1, 0.5)
RECALL_TARGET = 0.90
STYLE = {
    "font.family": "STIXGeneral", "font.size": 10, "pdf.fonttype": 42,
    "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.edgecolor": "#595959", "grid.alpha": 0.24,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.facecolor": "white",
}


def load_metrics(results_dir):
    if results_dir is None:
        paths = [SAVED_RESULTS / "timed-results.csv"]
    else:
        paths = [results_dir / "100k-overfetch50" / family / "summary.csv" for family in DATASETS]

    metrics = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if (row["predicate_kind"] != "all" or row["method"] not in METHODS
                        or row["nlist"] != "64" or row["nprobe"] != "4"
                        or row.get("candidate_cap", "500") != "500"):
                    continue
                target = float(row["target_selectivity"]) if row["target_selectivity"] else None
                metrics[row["dataset"].casefold(), row["method"], target] = row

    for dataset, _ in DATASETS.values():
        for method in METHODS:
            if (dataset.casefold(), method, None) not in metrics:
                raise ValueError(f"Missing overall metrics for {dataset}, {method} (64 lists, 4 probes, 500 candidates)")
    return metrics


def metric(metrics, dataset, method, target, field):
    row = metrics.get((dataset.casefold(), method, target), {})
    return float(row.get(field) or "nan")


def save_figure(fig, legend_axis, xlabel, output, name, *, target_width=0.9):
    # Keep space for the axis labels and legend consistent across figure heights.
    scale = 4 / fig.get_figheight()
    fig.supxlabel(xlabel, y=0.101 * scale, fontsize=9)
    handles, labels = legend_axis.get_legend_handles_labels()
    handles.append(Line2D([], [], color="#666666", linestyle="--", linewidth=target_width))
    labels.append(f"{RECALL_TARGET:.0%} recall target")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01 * scale), ncol=5,
               frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.090, right=0.99, bottom=0.21 * scale, top=1 - 0.06 * scale)
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_by_match_rate(metrics, output):
    fields = ("p50_latency_ms", "p90_latency_ms", "p95_latency_ms", "mean_filtered_recall")
    labels = ("p50 (ms)", "p90 (ms)", "p95 (ms)", "Mean Recall@10")
    fig, axes = plt.subplots(len(fields), len(DATASETS), figsize=(7, 5), sharex=True,
                             gridspec_kw={"wspace": 0.15, "hspace": 0.22})
    positions = range(len(TARGETS))
    latency_axis, recall_axis = axes[0, 0], axes[-1, 0]

    for row, (field, label) in enumerate(zip(fields, labels)):
        axes[row, 0].set_ylabel(label)
        is_recall = field == "mean_filtered_recall"
        shared_axis = recall_axis if is_recall else latency_axis
        for column, (dataset, title) in enumerate(DATASETS.values()):
            ax = axes[row, column]
            if row == 0:
                ax.set_title(title)
            if ax is not shared_axis:
                ax.sharey(shared_axis)
            ax.tick_params(labelleft=column == 0)
            ax.grid(axis="y")
            for method, (name, color, marker, size, _) in METHODS.items():
                values = [metric(metrics, dataset, method, target, field) for target in TARGETS]
                ax.plot(positions, values, color=color, linestyle="none", marker=marker, markersize=size,
                        markerfacecolor=color if method == "staged" else "none", label=name)
            if is_recall:
                ax.axhline(RECALL_TARGET, color="#666666", linestyle="--", linewidth=0.9, zorder=1)

    latency_axis.set(xlim=(-0.22, len(TARGETS) - 0.78), yscale="log")
    latency_axis.set_xticks(positions, [f"{100 * target:g}%" for target in TARGETS])
    latency_axis.minorticks_off()
    latency_axis.margins(y=0.10)
    latency_axis.set_yticks((0.1, 0.5, 2, 10, 50), ["0.1", "0.5", "2", "10", "50"])
    recall_axis.set(ylim=(-0.08, 1.08), yticks=(0, 0.25, 0.5, 0.75, 1))
    recall_axis.yaxis.set_major_formatter(PercentFormatter(1))
    save_figure(fig, latency_axis, "Target match rate", output, "08-tail-latency-and-recall-by-selectivity")


def plot_overall(metrics, output):
    percentiles = (50, 90, 95)
    fig, axes = plt.subplots(3, 3, figsize=(7, 4), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.15, "hspace": 0.20})
    for column, (dataset, title) in enumerate(DATASETS.values()):
        axes[0, column].set_title(title)
        for ax, percentile in zip(axes[:, column], percentiles):
            field = f"p{percentile}_latency_ms"
            ax.axvspan(RECALL_TARGET, 1.04, color="#EEEEEE", alpha=0.55, zorder=0)
            ax.axvline(RECALL_TARGET, color="#666666", linestyle="--", linewidth=0.85, zorder=1)
            ax.grid(axis="y")
            for method, (name, color, marker, _, size) in METHODS.items():
                recall = metric(metrics, dataset, method, None, "mean_filtered_recall")
                latency = metric(metrics, dataset, method, None, field)
                ax.scatter(recall, latency, color=color, marker=marker, s=size,
                           facecolor="none" if method == "global_adaptive" else color,
                           linewidth=1.2, label=name, zorder=3)

    youtube_p90 = axes[1, 2]
    for method, offset in (("global_adaptive", (-10, 4)), ("staged", (-10, -3))):
        recall = metric(metrics, "YouTube-8M", method, None, "mean_filtered_recall")
        latency = metric(metrics, "YouTube-8M", method, None, "p90_latency_ms")
        youtube_p90.annotate(f"{latency:.2f} ms", (recall, latency), xytext=offset,
                             textcoords="offset points", ha="right", va="center",
                             color=METHODS[method][1], fontsize=8, fontweight="bold")

    first = axes[0, 0]
    first.set(yscale="log", xlim=(0, 1.04), xticks=(0, 0.25, 0.5, 0.75, 1))
    first.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    first.margins(y=0.10)
    first.set_yticks((0.2, 1, 5, 20, 50), ["0.2", "1", "5", "20", "50"])
    first.minorticks_off()
    for ax, percentile in zip(axes[:, 0], percentiles):
        ax.set_ylabel(f"p{percentile} (ms)")
    save_figure(fig, first, "Overall mean Recall@10", output, "09-shared-recall-latency-tradeoff", target_width=0.85)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, help="directory produced by scripts/reproduce_staged.sh")
    parser.add_argument("--output-dir", type=Path, help="figure directory (defaults to results/regenerated for saved data)")
    args = parser.parse_args()
    default_output = args.results_dir / "figures" if args.results_dir else SAVED_RESULTS / "regenerated"
    output = args.output_dir or default_output

    try:
        metrics = load_metrics(args.results_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output.mkdir(parents=True, exist_ok=True)
    plt.switch_backend("Agg")
    with plt.rc_context(STYLE):
        plot_by_match_rate(metrics, output)
        plot_overall(metrics, output)
    print(f"Wrote ACM figures to {output}")


if __name__ == "__main__":
    main()
