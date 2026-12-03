"""Export the three-dataset study's overall metrics and report figures."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, PercentFormatter


DATASETS = {"yfcc": "YFCC10M", "youtube8m": "YouTube-8M", "laion": "LAION-400M"}
METHODS = {
    "pre_exact": ("Exact pre-filter", "#3A4B61"),
    "ivf_post": ("IVF post-filter", "#BC591E"),
    "global_adaptive": ("Global planner", "#1867A0"),
    "two_cutoff": ("Two-cutoff planner", "#117A62"),
}
COMPARISON_LABELS = {
    "global_adaptive": "Global-only", "two_cutoff": "Two-cutoff (proposed)", "fitted_staged": "Staged (proposed)",
}
DEPTHS = {"100k": 100, "100k-overfetch50": 500}
TAIL_RUN = "100k-overfetch50"
TAIL_CSV = "latency-by-selectivity.csv"
NLIST = 64
NPROBE = 4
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
        for run in DEPTHS:
            directory = results_dir / run / family
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            rows = [row for row in read_csv(directory / "summary.csv")
                    if row["predicate_kind"] == "all" and row["method"] in METHODS]
            if {row["method"] for row in rows} != set(METHODS):
                raise ValueError(f"{directory} needs all four presentation methods, including two_cutoff")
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


def value(table, method, field, nlist=NLIST, nprobe=NPROBE, target=None):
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


def plot_overall(output, tables, *, methods=METHODS):
    positions = np.arange(len(DATASETS))
    offsets = np.linspace(-0.26, 0.26, len(methods))
    fig, (recall, p95) = plt.subplots(
        1, 2, figsize=(10.2, 3.4), gridspec_kw={"wspace": 0.33},
    )
    for (method, (label, color)), offset in zip(methods.items(), offsets):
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
    fig.suptitle(f"100,000 vectors · {NLIST} lists · {NPROBE} probes · 100 IVF candidates", fontsize=10)
    fig.subplots_adjust(bottom=0.24, top=0.82)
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
    fig.suptitle(f"100,000 vectors · {NLIST} lists · {NPROBE} probes", fontsize=10)
    fig.subplots_adjust(bottom=0.21, left=0.1, right=0.99, top=0.88)
    save_figure(fig, output, "02-selectivity")


def selectivity_latency_rows(trials_root, tables, saved_rows=(), *, targets=None):
    targets = sorted(SELECTIVITY_TARGETS) if targets is None else targets
    settings = NLIST, NPROBE, DEPTHS[TAIL_RUN]
    saved = {
        (row["dataset"].casefold(), row["method"],
         float(row["target_selectivity"]) if row.get("target_selectivity") else None): row
        for row in saved_rows
        if tuple(int(row[field]) for field in ("nlist", "nprobe", "candidate_cap")) == settings
    }
    rows = []
    for family, name in DATASETS.items():
        timings = defaultdict(list)
        for trial in read_csv(trials_root / TAIL_RUN / family / "query_trials.csv"):
            if (int(trial["nlist"]), int(trial["nprobe"])) == (NLIST, NPROBE):
                # The original paired study called the proposed method fitted_bands.
                method = "two_cutoff" if trial["method"] == "fitted_bands" else trial["method"]
                elapsed = float(trial["latency_ms"])
                timings[method, float(trial["target_selectivity"])].append(elapsed)
                timings[method, None].append(elapsed)

        for method in METHODS:
            for target in targets:
                summary = tables[TAIL_RUN, family].get((method, NLIST, NPROBE, target))
                if summary is None:
                    continue
                key = name, method, target
                count = int(summary["trials"])
                samples = timings[method, target]
                if len(samples) == count:
                    p90, p95 = map(float, np.percentile(samples, [90, 95]))
                else:
                    # The repository snapshot keeps compact percentile rows beside its trial excerpts.
                    cached = saved.get((name.casefold(), method, target))
                    if cached is None or int(cached["trials"]) != count:
                        raise ValueError(f"Need {count} timed trials or saved percentiles for {key}")
                    p90, p95 = float(cached["p90_latency_ms"]), float(cached["p95_latency_ms"])
                if not 0 < p90 <= p95 or not np.isclose(p95, float(summary["p95_latency_ms"]), rtol=0, atol=1e-9):
                    raise ValueError(f"Latency percentiles disagree with the summary for {key}")
                rows.append({
                    "dataset": name, "nlist": NLIST, "nprobe": NPROBE, "candidate_cap": DEPTHS[TAIL_RUN],
                    "method": method, "target_selectivity": target, "trials": count,
                    "p90_latency_ms": p90, "p95_latency_ms": p95,
                    "mean_filtered_recall": float(summary["mean_filtered_recall"] or "nan"),
                })
    return rows


def plot_selectivity_comparison(output, rows, *, include_recall=False, selected_settings=None,
                                mark_style="lines", methods=METHODS, dataset_titles=None):
    targets = sorted(SELECTIVITY_TARGETS)
    positions = np.arange(len(targets))
    by_group = {(row["dataset"], row["method"], row["target_selectivity"]): row for row in rows}
    dataset_titles = dataset_titles or {name: name for name in DATASETS.values()}
    bars = mark_style == "bars"
    units = "ms" if bars else "ms, log scale"
    recall_lower = {"bars": 0, "points": -0.055}.get(mark_style, -0.035)
    metrics = [("p90_latency_ms", f"p90 ({units})"), ("p95_latency_ms", f"p95 ({units})")]
    if include_recall:
        metrics.append(("mean_filtered_recall", "Mean Recall@10"))
    fig, axes = plt.subplots(
        len(metrics), len(dataset_titles), figsize=(10.6, 6.7 if include_recall else 5), sharex=True,
        gridspec_kw={"wspace": 0.15, "hspace": 0.22},
    )
    line_styles = (("-", "o", 7.2), ("--", "s", 7), ("-.", "^", 5.6), ("-", "D", 3.8))
    proposed = next(reversed(methods))
    bar_width = 0.15
    bar_offsets = 0.17 * (np.arange(len(methods)) - (len(methods) - 1) / 2)
    first = axes[0, 0]
    for ax, (name, title) in zip(axes[0], dataset_titles.items()):
        if selected_settings is None:
            ax.set_title(title)
        else:
            settings = selected_settings[name]
            ax.set_title(title, pad=17)
            ax.text(
                0.5, 1.035, f"{settings['vectors'] // 1000:,}k vectors · {settings['nlist']} lists · "
                f"{settings['nprobe']} probes · {settings['candidate_cap']:,} candidates",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8,
            )
    for (field, ylabel), row in zip(metrics, axes):
        is_recall = field == "mean_filtered_recall"
        shared_y = row[0] if is_recall else first
        row[0].set_ylabel(ylabel)
        for column, (ax, name) in enumerate(zip(row, dataset_titles)):
            if ax is not shared_y:
                ax.sharey(shared_y)
            ax.tick_params(labelleft=column == 0)
            for (method, (label, color)), (line, marker, size), offset in zip(methods.items(), line_styles, bar_offsets):
                values = [by_group.get((name, method, target), {}).get(field, np.nan) for target in targets]
                label = COMPARISON_LABELS.get(method, label)
                if bars:
                    ax.bar(positions + offset, values, color=color, width=bar_width, label=label)
                elif mark_style == "points":
                    ax.plot(positions, values, color=color, linestyle="none", marker=marker, markersize=size,
                            markerfacecolor=color if method == proposed else "none", label=label)
                else:
                    ax.plot(positions, values, color=color, linestyle=line, marker=marker,
                            markersize=3.8, linewidth=1.5, label=label)
            ax.grid(axis="y")
            if is_recall:
                ax.axhline(0.9, color="#64748B", linestyle=":", linewidth=0.9, zorder=1)
        if is_recall:
            shared_y.set(ylim=(recall_lower, 1.05), yticks=(0, 0.25, 0.5, 0.75, 0.9, 1))
            shared_y.yaxis.set_major_formatter(PercentFormatter(1))

    margin = 0.45 if bars else 0.22
    first.set_xlim(positions[0] - margin, positions[-1] + margin)
    first.set_xticks(positions, [f"{100 * target:g}%" for target in targets])
    if bars:
        first.set_ylim(bottom=0)
        first.yaxis.set_major_locator(MaxNLocator(nbins=5))
    else:
        first.set_yscale("log")
        label_log_ticks(first.yaxis)
    first.minorticks_off()
    fig.supxlabel("Target match rate", y=0.09 if include_recall else 0.115, fontsize=10)
    fig.legend(*first.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=4, frameon=False)
    title = (f"100,000 vectors per dataset · {NLIST} lists · {NPROBE} probes · "
             f"{DEPTHS[TAIL_RUN]} IVF candidates")
    if selected_settings is not None:
        title = "Validation-selected settings · Held-out measurements"
    fig.suptitle(title, fontsize=10)
    if selected_settings is not None:
        fig.subplots_adjust(left=0.095, right=0.985, bottom=0.17, top=0.865)
        save_figure(fig, output, "validation-selected-tradeoffs")
    elif include_recall:
        fig.subplots_adjust(left=0.095, right=0.985, bottom=0.17, top=0.9)
        filename = "10-latency-recall-by-selectivity-bars" if bars else "08-tail-latency-and-recall-by-selectivity"
        save_figure(fig, output, filename)
    else:
        fig.subplots_adjust(left=0.095, right=0.985, bottom=0.22, top=0.86)
        save_figure(fig, output, "07-tail-latency-by-selectivity")


def plot_shared_tradeoff(output, rows, *, methods=METHODS, dataset_titles=None):
    overall = {(row["dataset"], row["method"]): row for row in rows}
    dataset_titles = dataset_titles or {name: name for name in DATASETS.values()}
    markers = (("o", 30), ("s", 30), ("^", 60), ("D", 23))
    target_color = "#65758B"
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.15, "hspace": 0.20})
    for column, (dataset, title) in enumerate(dataset_titles.items()):
        axes[0, column].set_title(title)
        for ax, percentile in zip(axes[:, column], (90, 95)):
            field = f"p{percentile}_latency_ms"
            ax.axvspan(0.9, 1.04, color="#DDEDE6", alpha=0.55, zorder=0)
            ax.axvline(0.9, color=target_color, linestyle="--", linewidth=0.85, zorder=1)
            ax.grid(axis="y")
            for (method, (label, color)), (marker, size) in zip(methods.items(), markers, strict=True):
                row = overall[dataset, method]
                ax.scatter(row["mean_filtered_recall"], row[field], color=color, marker=marker,
                           s=size, facecolor="none" if method == "global_adaptive" else color,
                           linewidth=1.2, label=COMPARISON_LABELS.get(method, label), zorder=3)

    # Label the main paired p90 comparison directly for a presentation audience.
    youtube_panel = axes[0, list(dataset_titles).index("YouTube-8M")]
    for method, offset in (("global_adaptive", (-10, 4)), (next(reversed(methods)), (-10, -3))):
        row = overall["YouTube-8M", method]
        youtube_panel.annotate(f"{row['p90_latency_ms']:.2f} ms",
                               (row["mean_filtered_recall"], row["p90_latency_ms"]),
                               xytext=offset, textcoords="offset points", ha="right", va="center",
                               color=methods[method][1], fontsize=8, fontweight="bold")

    first = axes[0, 0]
    first.set(yscale="log", xlim=(0.0, 1.04))
    first.set_xticks((0, 0.25, 0.5, 0.75, 1))
    first.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    label_log_ticks(first.yaxis)
    first.minorticks_off()
    axes[0, 0].set_ylabel("p90 (ms, log scale)")
    axes[1, 0].set_ylabel("p95 (ms, log scale)")
    fig.supxlabel("Overall mean Recall@10", y=0.115, fontsize=10)
    handles, names = first.get_legend_handles_labels()
    handles.append(Line2D([], [], color=target_color, linestyle="--", linewidth=0.85))
    names.append("90% recall target")
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"100,000 vectors per dataset · {NLIST} lists · {NPROBE} probes · "
                 f"{DEPTHS[TAIL_RUN]} IVF candidates", fontsize=10)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.22, top=0.86)
    save_figure(fig, output, "09-shared-recall-latency-tradeoff")


def youtube_selectivity_panels(table, field, height, *, monochrome=False, methods=METHODS):
    targets = sorted(SELECTIVITY_TARGETS)
    fig, axes = plt.subplots(2, 2, figsize=(7, height), sharex=True, sharey=True)
    is_recall = field == "mean_filtered_recall"
    line_color, reference_color = ("black", "#525252") if monochrome else ("#243447", "#64748B")
    for panel, ax, (method, (label, _)) in zip("abcd", axes.flat, methods.items()):
        ax.plot(
            targets, [value(table, method, field, target=target) for target in targets],
            color=line_color, marker="o", markersize=3.8, linewidth=1.35,
        )
        ax.set_title(f"({panel}) {label}", loc="left", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", linewidth=0.55)
        if is_recall:
            ax.axhline(0.90, color=reference_color, linestyle="--", linewidth=0.8, zorder=1)

    first = axes[0, 0]
    if is_recall:
        first.set(ylim=(-0.04, 1.055), yticks=np.linspace(0, 1, 5))
        first.yaxis.set_major_formatter(PercentFormatter(1))
    return fig, first


def plot_youtube_selectivity(output, tables, *, methods=METHODS):
    run = "100k-overfetch50"
    table = tables[run, "youtube8m"]
    targets = sorted(SELECTIVITY_TARGETS)
    for field, ylabel, filename in (
        ("mean_filtered_recall", "Mean Recall@10", "05-youtube-recall-by-match-rate"),
        ("p95_latency_ms", "p95 latency (ms, log scale)", "06-youtube-p95-by-match-rate"),
    ):
        fig, first = youtube_selectivity_panels(table, field, height=4.7, methods=methods)
        is_recall = field == "mean_filtered_recall"
        first.set(xscale="log", xlim=(0.000075, 0.67))
        first.set_xticks(targets, [f"{100 * target:g}%" for target in targets])
        if not is_recall:
            first.set_yscale("log")
            label_log_ticks(first.yaxis)
        first.minorticks_off()

        fig.suptitle(f"{DATASETS['youtube8m']} · 100,000 vectors · {NLIST} lists · "
                     f"{NPROBE} probes · {DEPTHS[run]} IVF candidates", fontsize=9)
        fig.supxlabel("Target match rate", x=0.55, y=0.077, fontsize=9)
        fig.supylabel(ylabel, x=0.02, y=0.54, fontsize=9)
        note = "The 50% target group contains range predicates only."
        if is_recall:
            note = "Dashed line marks 90% recall. " + note
        fig.text(0.55, 0.027, note, ha="center", fontsize=8)
        fig.subplots_adjust(left=0.135, right=0.98, top=0.89, bottom=0.17, wspace=0.13, hspace=0.28)
        save_figure(fig, output, filename)


def plot_acm_youtube_selectivity(output, tables, *, methods=METHODS):
    output.mkdir(parents=True, exist_ok=True)
    table = tables["100k-overfetch50", "youtube8m"]
    with plt.rc_context({
        "font.family": "STIXGeneral", "pdf.fonttype": 42,
        "axes.edgecolor": "#595959", "xtick.color": "black", "ytick.color": "black",
        "text.color": "black", "axes.labelcolor": "black",
    }):
        for field, ylabel, filename in (
            ("mean_filtered_recall", "Mean Recall@10", "youtube-recall"),
            ("p95_latency_ms", "p95 latency (ms)", "youtube-p95-latency"),
        ):
            fig, first = youtube_selectivity_panels(table, field, height=3.4, monochrome=True, methods=methods)
            first.set(xlim=(-0.013, 0.526), xticks=np.linspace(0, 0.5, 6))
            first.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if field == "p95_latency_ms":
                first.set_ylim(bottom=-0.03 * first.get_ylim()[1])
                first.yaxis.set_major_locator(MaxNLocator(nbins=5))

            fig.supxlabel("Target match rate", x=0.54, y=0.035, fontsize=9)
            fig.supylabel(ylabel, x=0.022, y=0.55, fontsize=9)
            fig.subplots_adjust(left=0.106, right=0.993, top=0.92, bottom=0.15, wspace=0.12, hspace=0.31)
            fig.savefig(output / f"{filename}.pdf")
            fig.savefig(output / f"{filename}.png", dpi=220)
            plt.close(fig)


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
            ) == (str(NLIST), str(NPROBE), "ivf_post", "0")]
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
    fig.suptitle(f"100,000 vectors · {NLIST} lists · {NPROBE} probes", fontsize=10)
    fig.subplots_adjust(bottom=0.29, top=0.81)
    save_figure(fig, output, "03-shortfalls-and-estimation")


def plot_tradeoffs(output, tables, *, methods=METHODS):
    planners = ("global_adaptive", next(reversed(methods)))
    marks = {(NLIST, 4): "o", (NLIST, 16): "s"}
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
                    color = methods[method][1]
                    ax.scatter(
                        latency, recall, marker=marker, facecolors=color if run == "100k" else "none",
                        edgecolors=color, s=43, linewidths=1.25, zorder=3,
                    )
    axes[0].set(ylim=(max(-0.015, minimum_recall - 0.015), 1.015), ylabel="Mean Recall@10")
    label_log_ticks(axes[0].xaxis)
    fig.supxlabel("p95 latency (ms, log scale)", y=0.19, fontsize=10)
    handles = [
        Line2D([0], [0], marker="o", color="none", markeredgecolor=methods[mode][1],
               markerfacecolor=methods[mode][1], label=methods[mode][0])
        for mode in planners
    ]
    handles += [
        Line2D([0], [0], marker="o", color="none", markeredgecolor="#435C77",
               markerfacecolor="#435C77" if depth == 100 else "none", label=f"{depth} candidates")
        for depth in DEPTHS.values()
    ]
    handles += [
        Line2D([0], [0], marker=marker, color="none", markeredgecolor="#435C77",
               markerfacecolor="none", label=f"{nlist} lists, {nprobe} probes")
        for (nlist, nprobe), marker in marks.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(bottom=0.29)
    save_figure(fig, output, "04-planner-tradeoffs")


def plot_scaling(output, rows, *, methods=METHODS):
    data = {(row["dataset"], int(row["vectors"]), row["method"]): row
            for row in rows if not row["target_selectivity"]}
    sizes = (100_000, 500_000, 1_000_000)
    fig, axes = plt.subplots(3, 3, figsize=(10.6, 6.7), sharex=True,
                            gridspec_kw={"wspace": 0.15, "hspace": 0.22})
    styles = (("-", "o"), ("--", "s"), ("-.", "^"), ("-", "D"))
    metrics = (("p90_ms", "p90 (ms, log scale)"), ("p95_ms", "p95 (ms, log scale)"),
               ("recall_at_10", "Mean Recall@10"))
    first = axes[0, 0]
    for column, dataset in enumerate(DATASETS.values()):
        axes[0, column].set_title(dataset)
        for row, (field, ylabel) in enumerate(metrics):
            ax = axes[row, column]
            shared = axes[2, 0] if row == 2 else first
            if ax is not shared:
                ax.sharey(shared)
            if column == 0:
                ax.set_ylabel(ylabel)
            ax.tick_params(labelleft=column == 0)
            for (method, (name, color)), (line, marker) in zip(methods.items(), styles, strict=True):
                available = [size for size in sizes if (dataset, size, method) in data]
                ax.plot(available, [float(data[dataset, size, method][field]) for size in available], color=color,
                        linestyle=line, marker=marker, markersize=4.2, label=COMPARISON_LABELS.get(method, name))
            ax.grid(axis="y")
            if row == 2:
                ax.axhline(0.9, color="#64748B", linestyle=":", linewidth=0.9, zorder=1)
    first.set(yscale="log", xlim=(50_000, 1_050_000))
    first.set_xticks(sizes, ("100k", "500k", "1M"))
    label_log_ticks(first.yaxis)
    first.minorticks_off()
    axes[2, 0].set(ylim=(-0.03, 1.05), yticks=(0, 0.25, 0.5, 0.75, 0.9, 1))
    axes[2, 0].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("64 IVF lists · 4 probes · 500 candidates · Matched query and filter cases", fontsize=10)
    fig.supxlabel("Database vectors", y=0.09, fontsize=10)
    fig.legend(*first.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.17, top=0.90)
    save_figure(fig, output, "scaling-shared-settings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_dir", type=Path, nargs="?", default=Path("pilot/reproduced-two-cutoff"),
                        help="study directory containing results/ (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path,
                        help="destination for overview.csv and figures/ (default: study directory)")
    args = parser.parse_args()
    output = args.output_dir if args.output_dir is not None else args.study_dir
    figures = output / "figures"
    results = args.study_dir / "results"
    tables, overview = read_summaries(results)
    saved_latency = args.study_dir / TAIL_CSV
    saved_overall = args.study_dir / "latency-percentiles.csv"
    recorded = read_csv(saved_latency) if saved_latency.is_file() else []
    if saved_overall.is_file():
        recorded.extend({**row, "p90_latency_ms": row["p90_ms"], "p95_latency_ms": row["p95_ms"]}
                        for row in read_csv(saved_overall))
    percentiles = selectivity_latency_rows(results, tables, recorded, targets=(None, *sorted(SELECTIVITY_TARGETS)))
    latency = [row for row in percentiles if row["target_selectivity"] is not None]
    overall_latency = [row for row in percentiles if row["target_selectivity"] is None]
    figures.mkdir(parents=True, exist_ok=True)

    for name, rows in (("overview.csv", overview), (TAIL_CSV, latency)):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    plt.switch_backend("Agg")
    with plt.rc_context(STYLE):
        plot_overall(figures, tables)
        plot_selectivity(figures, tables)
        plot_shortfalls(figures, results)
        plot_tradeoffs(figures, tables)
        plot_youtube_selectivity(figures, tables)
        plot_acm_youtube_selectivity(figures / "acm", tables)
        plot_selectivity_comparison(figures, latency)
        plot_selectivity_comparison(figures, latency, include_recall=True, mark_style="points")
        plot_shared_tradeoff(figures, overall_latency)
        plot_selectivity_comparison(figures, latency, include_recall=True, mark_style="bars")
    print(f"Wrote {len(overview)} overall metric rows, {len(latency)} selectivity metric rows, and twelve figures to {output}")


if __name__ == "__main__":
    main()
