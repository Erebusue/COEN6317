# Agent change log

## December 12, 2026

Added median (p50) latency as the top row of ACM Figure 08 using the existing per-match-rate measurements. Updated the PDF, PNG, and LaTeX caption. [Figure 08](../results/figures/08-tail-latency-and-recall-by-selectivity.pdf)

## December 11, 2026

Reduced the submission tree to the staged benchmark, its three baselines, the dataset preparation and reproduction scripts, and ACM Figures 08 and 09. Kept the recorded measurements, run provenance, index build costs, and per-query evidence for the figures. The root README describes installation, a small real-data run, full reproduction, and offline figure generation. [Reproduction instructions](../README.md) · [Recorded results](../results/README.md)

Verified a clean dependency install, a fresh public YFCC10M smoke run, and all 12 benchmark settings on the prepared datasets. The rerun matched all 7,920 recorded staged decisions and recall values. Both ACM figures also regenerated from the bundled measurements.

Moved the obsolete pilot studies and generated previews out of the local checkout. The prepared 100k-vector benchmark inputs are now in the runner's default cache at `data/staged/`.

Moved the saved measurements and figures into `results/`. The runner writes new measurements to `results/reproduced/`, and rebuilding the paper plots from saved data writes to `results/regenerated/`.

Added readable versions of the earlier routing rules and recorded which experiments evaluated them. The final benchmark and paper figures still use staged routing for the proposed method. [Alternative tested planners](../filtered_ann/alternative_tested_planners/README.md)

Ran the final four methods on 32, 64, and 128 IVF lists with 4 and 16 probes across all three datasets. Held-out trials, index builds, fitted policies, and the commands to reproduce the sweep are bundled with the results. Verified the summary against all 47,520 saved trials. [IVF list and probe sweep](../results/ivf-sweep/README.md)

## December 8, 2026

Made the global-first staged planner the default benchmark method alongside exact pre-filtering, fixed IVF post-filtering, and global-only routing. The implementation computes local selectivity only inside the fitted global band and reuses the resulting probes. The full run on the prepared datasets matched the recorded staged routes and recall values across 7,920 trials. [Code walkthrough](README.md)

Prepared the two-column ACM figures with LaTeX captions and accessible descriptions. Figure 08 covers p90, p95, and recall by target match rate. Figure 09 shows overall recall against p50, p90, and p95 latency. Added optional ACM pseudocode for query execution, estimation, threshold fitting, and index statistics. [ACM files](../results/figures/)

Earlier agent changes are recorded in the Git history of this file.
