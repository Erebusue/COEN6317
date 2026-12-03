"""Build an offline browser view of saved benchmark experiments."""

from __future__ import annotations

import argparse
from base64 import b64encode
import csv
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).with_name("experiment_explorer.html")
PILOT = ROOT / "pilot"
RESULTS = ROOT / "results"
REFERENCE = ROOT / "reference" / "two-cutoff"
OLD_REFERENCE = ROOT / "reference" / "proposal-study"
DEFAULT_ROOTS = (PILOT, REFERENCE, OLD_REFERENCE, ROOT / "pilot_results", RESULTS)
STUDY_NAMES = {
    REFERENCE: "Two-cutoff presentation results",
    PILOT / "reproduced-two-cutoff": "Reproduced two-cutoff study",
    PILOT / "faiss-study": "Faiss presentation study",
    OLD_REFERENCE: "Original AND presentation snapshot",
    PILOT / "larger-study": "Scaling to 500,000 vectors",
    PILOT / "million-study": "Scaling to 1 million vectors",
    PILOT / "cosine-study": "Cosine study before the Faiss refactor",
    PILOT / "proposal-scale": "Original proposal study",
    PILOT / "yfcc-metric-comparison": "YFCC distance comparison",
    ROOT / "pilot_results": "Original three-dataset pilot",
    RESULTS / "demo": "Demo",
}
ARTIFACTS = ("metadata.json", "summary.csv", "policies.json", "builds.csv", "calibration.csv", "query_trials.csv")
PRESENTATION_METHODS = {"pre_exact", "ivf_post", "global_adaptive", "two_cutoff"}
SUMMARY_FIELDS = {"method", "nlist", "nprobe", "predicate_kind", "target_selectivity",
                  "mean_filtered_recall", "p95_latency_ms"}
FIGURE_NAMES = {
    "01-overall-recall-tail": "Overall recall and p95 latency",
    "02-selectivity": "Performance by filter selectivity",
    "03-shortfalls-and-estimation": "Result shortfalls and selectivity estimates",
    "04-planner-tradeoffs": "Global and local planner trade-offs",
    "07-tail-latency-by-selectivity": "p90 and p95 latency by filter selectivity",
    "08-tail-latency-and-recall-by-selectivity": "p90, p95, and Recall@10 by filter selectivity",
    "09-shared-recall-latency-tradeoff": "Overall recall and latency at shared settings",
    "10-latency-recall-by-selectivity-bars": "Latency and recall by filter selectivity, grouped bars",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "benchmark-explorer.html")
    parser.add_argument("--include", type=Path, action="append", default=[],
                        help="also scan this run or study directory, repeat for multiple paths")
    parser.add_argument("--include-archive", action="store_true", help="include earlier planner experiments")
    args = parser.parse_args()
    roots = (*DEFAULT_ROOTS, *(path.resolve() for path in args.include))
    for path in args.include:
        if not path.is_dir():
            parser.error(f"experiment directory does not exist: {path}")

    output = args.output.resolve()
    studies = collect_studies(roots, output.parent, include_archive=args.include_archive)
    if not studies:
        parser.exit(1, "No matching saved runs. Use --include-archive to browse earlier experiments.\n")

    data = json.dumps(studies, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("<", "\\u003c")  # Keep embedded JSON inside its script element.
    output.parent.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_text(encoding="utf-8")
    page = template.replace('<body data-archive="template">', '<body data-archive="saved">', 1)
    output.write_text(page.replace("<!-- BENCHMARK_DATA -->", data, 1), encoding="utf-8")
    run_count = sum(len(study["runs"]) for study in studies)
    study_count = len(studies)
    study_label = "study" if study_count == 1 else "studies"
    print(f"Saved {run_count} runs across {study_count} {study_label} to {output}")


def collect_studies(roots: tuple[Path, ...], output_dir: Path, *, include_archive: bool) -> list[dict]:
    groups = {}
    seen = set()
    for root in roots:
        for folder, children, filenames in os.walk(root):
            children[:] = sorted(name for name in children if name not in {".git", ".venv", "data", "__pycache__"})
            if not {"metadata.json", "summary.csv"}.issubset(filenames):
                continue
            run_path = Path(folder).resolve()
            if run_path in seen:
                continue
            try:
                run = read_run(run_path, output_dir)
            except (OSError, ValueError, csv.Error) as error:
                print(f"Skipping {run_path}: {error}", file=sys.stderr)
                continue

            seen.add(run_path)
            methods = {row["method"] for row in run["summary"]}
            archived = run["metadata"].get("local_planner") != "two_cutoff" or methods != PRESENTATION_METHODS
            if archived and not include_archive:
                continue
            relative = Path(folder).relative_to(root)
            study = root
            if root in (PILOT, RESULTS) and relative.parts and relative.parts[0] != "results":
                study = root / relative.parts[0]
            groups.setdefault((archived, study), []).append(run)

    order = {path: position for position, path in enumerate(STUDY_NAMES)}
    studies = []
    for archived, path in sorted(groups, key=lambda item: (item[0], order.get(item[1], len(order)), item[1])):
        name = STUDY_NAMES.get(path, path.name.replace("-", " ").replace("_", " ").capitalize())
        studies.append({
            "name": f"Archive · {name}" if archived else name,
            "runs": groups[archived, path],
            "figures": read_figures(path / "figures"),
        })
    return studies


def read_run(path: Path, output_dir: Path) -> dict:
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    summary = read_csv(path / "summary.csv")
    if not isinstance(metadata, dict) or not summary or not SUMMARY_FIELDS <= summary[0].keys():
        raise ValueError("expected benchmark metadata and summary rows")
    policy_path = path / "policies.json"
    policies = json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.is_file() else []
    if not isinstance(policies, list):
        raise ValueError("expected a list of fitted policies")
    return {
        "path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
        "metadata": metadata,
        "summary": summary,
        "builds": read_csv(path / "builds.csv"),
        "policies": policies,
        "files": {
            name: quote(os.path.relpath(path / name, output_dir), safe="/")
            for name in ARTIFACTS if (path / name).is_file()
        },
    }


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_figures(folder: Path) -> list[dict]:
    return [
        {
            "name": FIGURE_NAMES.get(path.stem, path.stem.replace("-", " ").capitalize()),
            "filename": path.name,
            "image": "data:image/png;base64," + b64encode(path.read_bytes()).decode("ascii"),
        }
        for path in sorted(folder.glob("*.png"))
    ]


if __name__ == "__main__":
    main()
