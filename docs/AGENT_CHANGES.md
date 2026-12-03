# Agent change log

This log records agent-assisted work on the TechTurtles project. Commit links identify where changes landed, including when a team member committed work prepared by an agent. Local experiments and generated materials are labeled separately. Each future agent change should get a dated entry with the purpose, affected files, and verification.

## December 3, 2026

### Presentation handoff for another computer

**Use the global-first staged results for the two results slides.** Commit `2575455` contains the PNGs, SVGs, archived CSVs, figure-generation script, and editable Draw.io diagrams. Start from the results gallery and use the files under `reference/staged-planner/`. Figures 08 and 09 summarize the same held-out workload. [Results gallery](../reference/staged-planner/FIGURES.md) · [System architecture](Staged_Architecture.drawio) · [Staged decision flow](Staged_Planner.drawio)

#### Slide 1 — Tail latency by filter match rate

Use **staged Figure 08**. The columns show YFCC10M (192D), LAION-400M (512D), and YouTube-8M (1,152D). The rows show p90 latency, p95 latency, and mean Recall@10 for exact pre-filtering, fixed IVF post-filtering, global-only, and staged. The x-axis groups filters by target match rates of 0.01%, 0.1%, 1%, 10%, and 50%. The latency axes are logarithmic. p90 is the time within which 90% of the measured runs finished, and p95 is the corresponding cutoff for 95%.

At low match rates, exact pre-filtering can score a small set of matches and preserve recall. At higher match rates, it can be expensive to load and score all matches. In the YouTube-8M 10% group, global-only p95 was 9.19 ms at 80.83% recall and staged p95 was 8.47 ms at 70.67% recall. At 50%, both planners reached 84% recall on YouTube-8M. The 90% line marks the overall recall target, and individual groups can fall below it. [Figure 08 PNG](../reference/staged-planner/figures/08-tail-latency-and-recall-by-selectivity.png) · [Slide-ready SVG](../reference/staged-planner/figures/08-tail-latency-and-recall-by-selectivity.svg)

#### Slide 2 — Recall and tail latency under shared settings

Use **staged Figure 09**. Each point pools the same query and filter cases across all five target match rates for that dataset. The x-axis is mean Recall@10. The y-axes are p90 and p95 over the pooled timings. The shaded area marks overall recall of at least 90%.

| Dataset | Global-only Recall@10, p90, p95 | Staged Recall@10, p90, p95 |
| --- | --- | --- |
| YFCC10M | 94.90%, 0.55 ms, 0.60 ms | 94.90%, 0.56 ms, 0.62 ms |
| LAION-400M | 91.67%, 1.38 ms, 1.63 ms | 90.77%, 1.35 ms, 1.68 ms |
| YouTube-8M | 94.35%, 7.95 ms, 8.55 ms | 91.42%, 2.25 ms, 8.05 ms |

The headline is that staged cut YouTube-8M p90 by about 72% and stayed above the overall recall target. Global-only had 90 of 780 timings above 5 ms. Staged had 42 of 780, all from exact searches in the 10% target group. That dropped the slow share from 11.5% to 5.4%, so the p90 moved into the faster queries while p95 still included slow queries. Exact pre-filtering scored roughly 10,000 of the 1,152-dimensional vectors for those filters. Vector dimensionality is a plausible contributor to the cost, and the datasets also differ in their predicates and distribution across lists. [Figure 09 PNG](../reference/staged-planner/figures/09-shared-recall-latency-tradeoff.png) · [Slide-ready SVG](../reference/staged-planner/figures/09-shared-recall-latency-tradeoff.svg) · [Recorded numbers](../reference/staged-planner/timed-results.csv)

#### Settings and discussion notes

- Both figures use 100,000 **indexed vectors per dataset**, cosine similarity, Faiss `IndexIVFFlat`, 64 lists, four probes, `k=10`, `overfetch=50`, 32 histogram bins, seed 42, one CPU thread, and three timing repetitions. IVF retains one shortlist of up to 500 nearest candidates across the four lists before applying the filter. Exact pre-filtering first selects every matching row and then runs Faiss exact search.
- Each dataset starts with 200 query vectors split into pools of 100 for validation and 100 for testing. The workload uses up to 20 query and filter pairs per predicate type and target rate in each pool. YFCC10M used 63 distinct validation vectors across 100 cases, LAION-400M used 97 across 300, and YouTube-8M used 96 across 260. The held-out cases were 100, 300, and 260 respectively, with disjoint validation and test query IDs. Filters come from the actual dataset attributes and are chosen by match count near the target. The measured match rate can vary within a target group. [Candidate cap and workload details](../reference/staged-planner/FIGURES.md#candidate-cap-and-validation-workload)
- Staged fits the cutoffs by mean validation latency with a 92% validation recall floor. Global-only fits at 90%. Both are evaluated against a 90% held-out mean Recall@10 target. The staged rule estimates global selectivity first. It chooses exact search below the lower cutoff and IVF at or above the upper cutoff. Inside the band it estimates local selectivity and expected matches across the nearest IVF lists. The IVF path can reuse those lists. [Routing and fitted policies](../reference/staged-planner/README.md#query-routing)
- The 12 timed configurations vary probe count and candidate cap on the 100k subsets. Staged reached 90% in 12/12, global-only in 11/12, and two-cutoff in 12/12. Staged checked local selectivity in 13.8% of query and filter cases across those settings. The geometric-mean p95 speedup over exact search was 7.47× for staged and 7.54× for global-only. On the 20-configuration recall replay, two-cutoff reached 90% in 20/20 and staged in 19/20. [Timed and replay comparisons](../reference/staged-planner/README.md#overall-comparison)
- The separate scaling run also showed a YouTube-8M p90 improvement at 500k vectors, from 39.52 ms to 9.25 ms at 91.42% staged recall. At 1M LAION vectors, staged reached 89.03% recall and global-only reached 90.63%. This supports presenting selective local checks as useful for some workloads, with global-only a competitive baseline overall. [Scaling figure and table](../reference/staged-planner/FIGURES.md#fresh-scaling-measurements)

#### What travels with the repository

The staged figures regenerate on another machine using the checked-in CSVs and `scripts/plot_staged_results.py`. Verified that regenerating Figures 08 and 09 from an archive of the commit produced byte-identical PNGs. Use the committed PNG or SVG files for the presentation. The gallery includes the regeneration command and the pinned Python dependencies. The standard benchmark runner reproduces the two-cutoff study. The staged experiment was run as a follow-up, with its raw timing logs and experimental runners kept under the Git-ignored `pilot/planner-rule-confirmation/`, `pilot/planner-rule-study/`, and `pilot/staged-scaling/` directories. The archived summaries, fitted cutoffs, validation screen, and scaling settings are available in the committed staged results. [Regenerate staged figures](../reference/staged-planner/FIGURES.md#regenerate-from-the-saved-csvs) · [Archived staged artifacts](../reference/staged-planner/README.md)

### Presentation figures in the repository README

Added a Figure 09 preview and a gallery link near the top of the README. The gallery displays Figures 08 and 09 and lists the full figure exports, IVF candidate cap, and recorded validation workload counts. [Presentation gallery](../reference/staged-planner/FIGURES.md)

### Staged planner system architecture

Added an editable Draw.io architecture for the presentation. It shows index creation, the global-first planner with its conditional local check, and the two search paths. Verified the four routes from query to results. [System architecture](Staged_Architecture.drawio)

### Match the dataset order in staged Figure 08

Applied the same ascending vector dimension order and labels as Figure 09 to the three rows of the per-selectivity point plot. [Updated Figure 08](../reference/staged-planner/figures/08-tail-latency-and-recall-by-selectivity.png)

### Order staged Figure 09 by vector dimension

Reordered the staged recall and latency panels from YFCC10M (192 dimensions) to LAION-400M (512) to YouTube-8M (1,152). Labeled the dimensions and moved the YouTube-8M latency annotations with their panel. [Updated Figure 09](../reference/staged-planner/figures/09-shared-recall-latency-tradeoff.png)

### Staged planner presentation figures and scaling

Rendered the staged versions of the shared recall and tail-latency figures, including aligned points, linear grouped bars, and ACM PDFs. Reran five methods on the same held-out query and filter cases across eight shared-setting runs from 100k to 1M vectors. Verified 25,800 trial records and every staged route in those runs. At 500k YouTube-8M, staged reached 91.42% recall and 9.25 ms p90, compared with 94.85% and 39.52 ms for global-only. At 1M LAION-400M, staged reached 89.03% and global-only reached 90.63%. Saved summaries and fitted policies and added a script to regenerate the figures from the archived CSVs. [Staged presentation figures](../reference/staged-planner/FIGURES.md)

### Global-first staged planner diagram and results

Added a native Draw.io flowchart for the staged rule and verified its branches against all 7,920 timed staged trials. Archived 1,428 timed summary rows with p90 and p99, 200 held-out recall replay rows, 800 validation estimates, and the 20 fitted staged policies. The report includes each timed and replay setting and the comparison with global-only and two-cutoff. [Staged planner results](../reference/staged-planner/README.md)

### End-to-end cumulative estimator timing

Timed the current and cumulative local estimators on the same 100k indexes and frozen two-cutoff policies. Verified identical routes, IDs, and distances for 3,960 paired query timings. The median paired query savings were 14.2 µs on YouTube-8M and 16.6 µs on LAION-400M. [End-to-end timing data](../reference/two-cutoff/scale-planning/end-to-end-estimator.csv)

### Scaling and local selectivity costs

Reran the shared configuration at 100k and 500k vectors on all three datasets and at 1M on YFCC10M and LAION-400M. Verified 20,640 matched test trials. At 500k YouTube-8M, two-cutoff lowered p90 from 40.22 to 9.74 ms with 92.58% recall. At 1M, both adaptive planners cleared 90% on YFCC10M, and only global-only cleared it on LAION-400M. At the larger sizes, full two-cutoff planning took 2.4% to 14.0% of mean query latency.

Tested binary search with cumulative per-list histograms for numeric ranges and a bounded cache of expected matches by predicate. The prototypes matched all 660 held-out route decisions at 100k. Cumulative counts reduced local range-estimation time by roughly 40% on YouTube-8M and LAION-400M. Cache hits were faster across all datasets, with misses close to the original estimator. Saved component timings, scaling results, and the figure. [Scale and estimator study](../reference/two-cutoff/scale-planning/README.md)

### Aligned markers and grouped bars by selectivity

Centered the four method markers on each match-rate tick in Figure 08 and used outlines so overlapping points are visible. Added Figure 10 with the same p90, p95, and recall values as grouped bars on zero-based linear axes. [Presentation figures](../reference/two-cutoff/README.md)

### Point markers in Figure 08

Removed the connecting lines between match-rate groups in Figure 08 and staggered the markers within each group so tied values are visible. Retained the 90% recall reference line. [Figure 08](../reference/two-cutoff/figures/08-tail-latency-and-recall-by-selectivity.png)

### Shared-settings results overview

Added a scatterplot of overall Recall@10 against p90 and p95 for the four methods on the three datasets at 100k vectors, 64 lists, four probes, and 500 candidates. Shaded the 90% recall region and labeled the YouTube-8M p90 difference. Verified all 12 overall method and dataset points against the recorded trials and kept the per-selectivity figures available for detail. [Presentation figures](../reference/two-cutoff/README.md)

### Validation-selected IVF settings

Screened 162 settings across the three datasets, with 100k and 500k vectors, 64 to 256 lists, four to 16 probes, and 100 to 1,000 candidates. Used five query-grouped validation folds to select a setting favorable to two-cutoff and an independently tuned global-only setting at the same database size. Verified 15,840 held-out trial rows. YouTube-8M had the clearest benefit. At the matched setting, two-cutoff lowered p90 from 7.14 to 2.03 ms with 96.35% recall. YFCC10M fell below the 90% target at its matched setting, and independently tuned global-only was faster on LAION-400M. Saved the figure, validation grid, frozen policies, and held-out summaries. [Validation-selected IVF settings](../reference/two-cutoff/validation-selected/README.md)

### Recall and tail latency by target match rate

Added a companion figure with p90, p95, and mean Recall@10 for the four methods on all three datasets. The recall row marks the 90% target and uses the same match-rate groups as the latency rows. Added the recall values to the selectivity table and verified all 180 plotted values against the 7,920 saved trials. [Figure and data](../reference/two-cutoff/README.md)

### Tail latency by target match rate

Added a six-panel figure with p90 and p95 rows and one column per dataset. Each panel shows exact pre-filter, fixed IVF post-filter, global-only, and two-cutoff. Used the 100k-vector, 64-list, four-probe, 500-candidate runs. Computed each percentile within its target match-rate group from 7,920 held-out trials and checked all 60 p95 values against the saved benchmark summaries. Added a compact table for reproducing the figure from the repository snapshot. [Figure and data](../reference/two-cutoff/README.md)

## December 2, 2026

### Experiment handoff

The current benchmark compares exact pre-filter, fixed IVF post-filter, global-only, and two-cutoff on 100,000 vectors each from YFCC10M, YouTube-8M, and LAION-400M. It uses cosine distance, 64 IVF lists, four or 16 search probes, `k=10`, and caps of 100 or 500 IVF candidates (`overfetch=10` or `50`). The runs use 32 histogram bins, 16,384 IVF training vectors, seed 42, one CPU thread, and three timed repetitions of each query and filter. The workload splits query IDs 50/50 for validation and testing, with up to 20 cases per predicate type and target match rate in each split. Target rates are 0.01%, 0.1%, 1%, 10%, and 50%. Global-only fits at 90% mean validation recall and two-cutoff at 92%. The held-out target is 90% Recall@10. [Recorded runs and figures](../reference/two-cutoff/README.md)

The two-cutoff planner reached the held-out target in 12 of 12 timed settings, versus 11 of 12 for global-only. The current figure discussion uses YouTube-8M with 64 lists and a 500-candidate cap. At four probes, two-cutoff moved p90 from 7.95 to 2.44 ms and p95 from 8.55 to 8.29 ms. Mean recall moved from 94.35% to 91.88%, with recall below 90% in the 10% and 50% match-rate groups. At 16 probes, two-cutoff reached 95.42% recall at 8.34 ms p95, and global-only reached 89.08% at 6.85 ms p95. [Percentile table](../reference/two-cutoff/latency-percentiles.csv) · [YouTube-8M per-group summary](../reference/two-cutoff/results/100k-overfetch50/youtube8m/summary.csv) · [ACM figures](../reference/two-cutoff/figures/acm/)

The local side studies separate list granularity, search coverage, and the neighborhood used to estimate selectivity. They used the same three 100k subsets, 32,768 training rows, seed 42, one thread, and up to 10 cases per predicate type and target rate per split.

| Study | Settings and result | Local files |
| --- | --- | --- |
| List granularity | 32, 64, and 128 lists, four probes or one eighth of the lists, 100 candidates, one timing repetition. Finer lists increased the local–global selectivity gap at four probes. | `pilot/nlist-study/selectivity-comparison.csv` |
| Separate planning and search widths | 128 lists, 16, 32, and 64 search probes, 100 or 500 candidates, one timing repetition. Planning with the nearest four lists reached 90% recall in 18 of 18 settings. Planning with the full search neighborhood reached it in 14. | `pilot/coverage-study/coverage-comparison.csv` |
| Width tuning | 128 lists, planning widths of 2, 4, 8, and 16, search widths of 4, 8, 16, 32, and 64, and both candidate caps. Five validation folds selected settings for three held-out timing repetitions. Independent and tied widths each reached 90% recall on two of the three datasets. | `pilot/tuned-neighborhood-study/held-out-comparison.csv` and `study-metadata.json` |

The current question is whether a narrower planning neighborhood can improve p95 at the same recall and search budget. Resume with the matched workloads and inspect recall by target match rate alongside the aggregate tails. The full confirmation trials are in `pilot/planner-rule-confirmation/results/`, and the side-study runners live beside their CSVs. Git ignores `pilot/`. The presentation snapshot includes the compact percentile table, policy files, and figures for sharing with the team. [Reproduction instructions](../README.md#reproduce-the-presentation-results)

### ACM conference figure exports

Added linear-axis, monochrome versions of the YouTube-8M recall and p95 panels as seven-inch-wide vector PDFs. Used a shared figure builder with the presentation plots and added a two-column `acmart` LaTeX snippet with captions and figure descriptions. [ACM figure exports](../reference/two-cutoff/README.md)

### Paper-style YouTube-8M figure panels

Reworked the recall and p95 figures as two 2×2 grids with one panel per search method and shared axes within each figure. Exported both in PNG and SVG and checked the 40 plotted values and the shared axis limits. [Two-cutoff presentation figures](../reference/two-cutoff/README.md)

### YouTube-8M selectivity figures

Added Recall@10 and p95 latency figures for the five target match rates in the 100,000-vector YouTube-8M run at four probes and 500 candidates. Both plots show exact pre-filter, IVF post-filter, global-only, and two-cutoff. Added them to the reproducible plot script and verified all 40 plotted values against the saved summary. [Two-cutoff presentation figures](../reference/two-cutoff/README.md)

### Latency percentile comparison

Calculated p50, p90, p95, p99, and the range across three repetitions of each query and predicate from 31,680 saved trials covering the four current methods. Verified every configuration against the presentation snapshot's trial counts, p50, p95, and Recall@10. The two-cutoff planner had a lower p95 than global-only in two of 12 settings and a lower p99 in four. Increasing two-cutoff from four to 16 probes raised recall in all six comparisons and p95 in five. [48-row percentile table](../reference/two-cutoff/latency-percentiles.csv)

### Independent planning and search width tuning

Compared 144 candidate configurations at 128 IVF lists on the three 100k datasets. Selected probe counts and candidate caps by estimated p95 on five validation folds grouped by query ID, subject to a 92% recall floor. Timed the frozen settings and exact search for 3,960 held-out trials. Independent tuning selected planning/search widths of 2/4 for YFCC10M, 4/8 for YouTube-8M, and 2/8 for LAION-400M, all with 500 candidates. It reached 90% in two of three datasets, as did tied tuning and the tuned global-only baseline. Independent tuning improved recall over tied tuning on YouTube-8M and LAION-400M and fell below 90% on YFCC10M. Saved the validation grid, settings, trial timings, and study metadata under `pilot/tuned-neighborhood-study/`.

### Separate planning and search neighborhoods

Tested 16, 32, and 64 search probes at 128 lists, with 100 and 500 candidates and matched held-out cases across the three 100k-vector subsets. Verified 9,900 trials. Compared the two-cutoff planner using the full search neighborhood with a side variant estimating local selectivity on the nearest four list IDs and reusing the complete probe set for IVF. Both variants used a 92% validation floor. The four-list variant reached 90% held-out recall in 18 of 18 settings, versus 14 of 18 for full-neighborhood planning and 15 of 18 for global-only. All four additional passes occurred on YouTube-8M. Results and runner are under `pilot/coverage-study/`.

### IVF list granularity side study

Compared 32, 64, and 128 lists on the three 100k-vector subsets using the same 32,768 training rows, held-out cases, and 100-candidate cap. Verified 6,600 held-out trials across 15 settings. At four probes, increasing from 32 to 128 lists increased the mean absolute gap between true local and global selectivity from 0.70 to 0.79 percentage points on YFCC10M, 2.12 to 2.66 on YouTube-8M, and 1.21 to 1.74 on LAION-400M. At one eighth of the lists probed, the gaps were similar or slightly smaller. Saved full CSVs and the runner under `pilot/nlist-study/`.

### Two-cutoff presentation cleanup

Replaced the local AND planner in the benchmark with the two-cutoff rule. The rule estimates global selectivity only in the middle interval and fits at a 92% validation floor by default. Exact search, fixed IVF, and global-only routing are the three comparison baselines. Confirmed that the new fitting code reproduces the two-cutoff and global policies for all 20 recorded configurations. Exercised the CLI on all three datasets and both candidate caps.

Created a presentation snapshot and plots from the six timed two-cutoff dataset runs and the 20-setting recall comparison. The explorer shows current runs by default and labels older studies when enabled with `--include-archive`. Updated the reproduction runner and walkthrough to use the current figures and code. [Two-cutoff presentation snapshot](../reference/two-cutoff/README.md)

### Routing rule comparison and editable flowchart

Compared eight rule families and five fitting recall floors with five-fold cross-validation grouped by query vector on 20 saved calibration configurations. Ranked by the number of configurations reaching 90% recall, then geometric mean p95 latency relative to exact search. The local override with a 92% fitting floor led the validation screen. Froze the rules before replaying held-out recall and timed two paired benchmark passes on the same 12 configurations with 100k vectors.

The two-cutoff flowchart with a 92% fitting floor was the only adaptive rule to reach 90% in all 20 held-out replay settings. The lowest recall was 90.83%. It reached the target in all 12 freshly timed settings and had a geometric mean p95 speedup of 6.90× over exact search. The staged rule was faster at 7.47× and reached 90% in 19 of 20 replay settings. It missed on LAION-400M at 500k vectors with four probes and 100 candidates. The flowchart computes the global estimate only when the local estimate is between the fitted cutoffs.

Saved the validation screen, full trial exports, and comparison tables in `pilot/planner-rule-study/` and `pilot/planner-rule-confirmation/`. Added the editable diagram for the highest-recall-coverage rule. [Best planner flowchart](Best_Planner.drawio)

### Local selectivity flowchart experiment

Tested the two-cutoff flowchart as a fifth benchmark method. High local selectivity selects IVF post-filtering, low local selectivity selects exact pre-filtering, and the middle compares global and local selectivity. Fit the cutoffs on validation data under the existing 90% recall target, with the same feature costs as the original local planner. Checked the literal 20% and 80% values by replaying recorded search results.

Verified 39,600 held-out trials across all three 100k-vector datasets, 64 lists, four or 16 probes, and 100 or 500 candidates. With 100 candidates, the fitted flowchart, global-only, and original local planners reached 90% held-out recall in three, six, and four of six settings. With 500 candidates, they reached it in five, five, and four settings. At 500 candidates and 16 probes on YouTube-8M, the flowchart reached 95.42% recall at 8.46 ms p95. Global-only reached 89.08% at 6.79 ms. The middle comparison ran for 89 of 2,640 held-out case and setting combinations across both candidate caps.

Saved the timed and replay comparisons under `pilot/local-band-study/`. The replay covers 32 earlier configurations. The generated explorer includes the six new dataset and candidate-cap runs.

### Local selectivity override experiment

Tested a rule that lets high local selectivity bypass the global cutoff. The experiment fit the override and original planners on the same validation cases, allowed the override to retain the original local rule, and interleaved five methods on held-out cases. Verified 39,600 trials across the three 100k-vector datasets at 32 or 64 lists and four or 16 probes with 100 candidates and a 90% validation recall target. The override was selected in one of 12 settings. Global-only, original local, and override reached 90% held-out recall in 12, nine, and ten settings, respectively.

The selected YouTube-8M setting used 64 lists and 16 probes. The first run gave the override 90.35% recall and 8.86 ms p95, versus 88.85% and 9.12 ms for the original local rule and 92.54% and 9.30 ms for global-only. A fresh calibration and timing repeat covered 3,900 trials on the same workload. It fit different thresholds and produced 88.85% recall and 8.52 ms p95 for the override, 88.85% and 8.50 ms for the original local rule, and 92.54% and 8.92 ms for global-only. An additional replay of 20 archived settings selected the override three times. Two of the three fell below 90% held-out recall. The replay used recorded results for recall.

Saved the experimental runner, full exports, and comparison CSVs locally in `pilot/local-override-study/` and `pilot/local-override-repeat/`. Regenerated the explorer to include both studies.

## December 1, 2026

### Benchmark explorer

Added an offline browser GUI for choosing a study, run, and IVF configuration. It reads saved benchmark exports to show recall, latency, workload slices, run conditions, fitted policies, build measurements, and archived figures. Verified 56 saved run folders and their artifact links, generated a version from the nine tracked presentation runs alone, and tested the selectors and tabs in Chromium. [Run the explorer](../README.md#explore-saved-experiments)

Added startup guidance for opening the source template directly or previewing the generated page with JavaScript blocked. Regenerated the local explorer and verified all three startup cases in Chromium.

### Benchmark and planner checks

Grouped calibration and held-out search result checks, calibration row eligibility, and planner input and output checks in `value_errors.py`. Updated the walkthrough. Verified 2,640 matching held-out trials, policies, and run metadata across the three datasets with fixed timing inputs. Verified the rejection paths and ran the YFCC10M CLI smoke benchmark. [Validation code](../filtered_ann/value_errors.py)

### Workload split checks

Combined the split checks and distinct query counts in `value_errors.validate_benchmark_splits` so the benchmark calls one helper. Updated the walkthrough and verified both error paths, the reported counts, and 132 matching held-out trials across the three datasets with fixed timing inputs. [Split validation](../filtered_ann/value_errors.py)

### Benchmark timing simplification

Combined the two IVF calls used during calibration and grouped timings and results by search path. Used the existing `RoutingPolicy` type for both planners. Verified matching exports across 2,376 before-and-after trials with deterministic timing inputs and updated the walkthrough. [Benchmark code](../filtered_ann/benchmark.py)

### Benchmark reading order

Moved the benchmark entry point, calibration, and held-out evaluation ahead of the measurement records and reporting helpers. Updated the walkthrough to match. Verified identical definition bodies and ran 264 smoke-test trials across the three datasets. [Benchmark code](../filtered_ann/benchmark.py)

### Attributes reading order

Moved exact metadata matching and the global and local estimates ahead of the sparse tag, category count, and histogram helpers. Updated the walkthrough to match the new order. Verified identical definition bodies and ran 264 smoke-test trials across the three datasets. [Attribute code](../filtered_ann/attributes.py)

### Local scaling experiments

The earlier 100,000-to-500,000-vector experiment covered YFCC10M, YouTube-8M, and LAION-400M with 64 lists and four or 16 probes. It verified 31,680 timed trials. At 500,000 vectors, global routing met 0.90 held-out Recall@10 in all six dataset and probe settings. Local routing met it in three.

The follow-up compared 500,000 and one million vectors on YFCC10M and LAION-400M. It preserved the 500,000-vector prefix and used the same query–filter pairs, 64 lists, 16 probes, and 100 IVF candidates at both sizes. Each case was timed three times on one CPU thread. Verified 9,600 paired trials. LAION used shared, lossless integer category IDs at both sizes to control for the wide string buffers in the earlier experiment. At 500,000 vectors the encoding matched all 600 held-out planner decisions and their recall values.

| Dataset | Base vectors | Exact p95 | Global p95 / Recall@10 | Local p95 / Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| YFCC10M | 500,000 | 30.53 ms | 6.21 ms / 0.954 | 6.31 ms / 0.954 |
| YFCC10M | 1,000,000 | 61.42 ms | 11.44 ms / 0.949 | 11.61 ms / 0.949 |
| LAION-400M | 500,000 | 179.52 ms | 20.55 ms / 0.933 | 18.27 ms / 0.910 |
| LAION-400M | 1,000,000 | 353.21 ms | 38.29 ms / 0.935 | 35.74 ms / 0.919 |

Global selectivity captured most of the adaptive routing benefit at these settings. Both planners chose identical routes on YFCC10M. On LAION-400M, local routing met the 0.90 recall target and lowered p95 by about 11% at 500,000 vectors and 7% at one million, with a lower mean recall than global routing.

Local CSVs are `pilot/larger-study/overview.csv`, `pilot/larger-study/planner-comparison.csv`, and `pilot/million-study/overview.csv`. Git ignores the `pilot/` directory.

### Possible planner follow-up

Test a local routing rule that uses a threshold on `local_selectivity - global_selectivity` in place of the raw local selectivity threshold. Keep the global threshold and expected local match count. Start with the matched LAION-400M workloads at 16 probes, fit the rules on the same validation cases, and compare the gap rule with the current local and global planners on the same held-out cases. Check whether the gap rule lowers p95 latency while reaching 0.90 Recall@10.

## November 30, 2026

### Probe helper readability

Renamed the private probe helper to `_closest_lists` and used Faiss's ID-only `assign` method. Named the query batch and the returned list IDs. Verified identical IDs and ordering for 2,400 probe calls across the three datasets and updated the walkthrough. [Index implementation](../filtered_ann/index.py)

### Faiss IVF storage and search

Delegated IVF training, storage, centroid lookup, and top-k candidate scanning to Faiss. Exact pre-filtering now calls Faiss on vectors selected by the metadata predicate. The planner uses row memberships from Faiss to construct the same per-list metadata summaries and can supply its already selected lists to IVF search. Benchmark counters use the number of exact matches scored or Faiss's per-search distance count. Removed the custom heap, packing maps, and external-ID option. Updated the README and walkthrough. [Index implementation](../filtered_ann/index.py)

Verified exact and IVF scores against independent cosine calculations, including reused probes and concurrent searches. Reran all nine study configurations across 95,040 held-out trials. Distance counts matched in all 23,760 fixed-IVF trials. Mean fixed-IVF Recall@10 changed by at most 0.001 due to differences at the ranking cutoff in YFCC10M and LAION-400M. Updated the recorded measurements, policies, and figures. [Presentation reference](../reference/proposal-study/README.md)

### Cosine-only implementation

Removed squared L2 and the distance selector from the index, Python benchmark configuration, and CLI. Index builds always normalize vectors and train spherical centroids. Prepared datasets store vectors, metadata, and provenance, and the loader accepts earlier archives as inputs to cosine search. Updated the runner and walkthrough. Verified matching cosine rankings and 264 benchmark trials under fixed timing inputs across the three datasets. The preparation runner verified that the cached expanded subsets still match their pilot prefixes.

### Cosine distance across all three datasets

Reran YFCC10M with both distances at the pilot and 100,000-vector sizes, including the 500-candidate configuration. Across 28,800 timed trials, the fixed IVF Recall@10 difference between the two metrics stayed within one percentage point for each configuration. Every YFCC planner configuration met the 0.90 held-out target with both metrics. At 100,000 vectors with 32 lists, four probes, and 100 candidates, the cosine planners routed 40% of cases to IVF and reached 0.926 recall.

Set cosine as the default for index builds and benchmarks, and selected it explicitly in the presentation runner. Recorded the search metric in benchmark metadata. Updated the README and walkthrough. [Reproduction instructions](../README.md#reproduce-the-presentation-results)

Regenerated all nine study runs and four figures with cosine. Verified 95,040 held-out trials and refreshed the compact presentation reference. [Recorded cosine measurements](../reference/proposal-study/README.md)

### Shared Python validation

Collected the Python value checks and related consistency checks in [value_errors.py](../filtered_ann/value_errors.py). Each section is named after the file that calls those helpers. Updated the affected source chapters and added a validation chapter organized by calling file. Compared 40 error cases and verified matching result tables and fitted policies across 264 trials on YFCC10M, YouTube-8M, and LAION-400M with fixed timing inputs. Also verified that the cached study subsets still match their pilot prefixes and query vectors. [Validation chapter](Code_Walkthrough.html#filtered-ann-value-errors-py)

### IVF input validation

Moved the input checks and vector preparation into named helpers at the end of [index.py](../filtered_ann/index.py) to make the constructor and search paths easier to read. Updated the walkthrough to match. Compared 60 search results and 35 invalid-input cases with the previous implementation, including squared L2, cosine, external IDs, and precomputed probes.

Moved those helpers into the private `_index_inputs.py` module so the search flow could be read separately. Verified that 60 search results and 24 validation errors matched the prior version. The shared validation refactor above moved these helpers to `value_errors.py`.

### Heap-based candidate selection

Changed the original index's top-k helper to use a bounded heap and updated its chapter in the [code walkthrough](Code_Walkthrough.html). The heap kept the worst retained candidate at its root and broke equal distances by original row ID. The same helper selected centroids, exact results, and the IVF candidate pool before filtering. Verified 2,000 ranking comparisons against the previous implementation and a full sort, then ran a smoke benchmark on each of the three datasets. The original November 28 measurements used the earlier NumPy selection.

### Change log

Added this log and linked it from the documentation index. The synced checkout includes the team’s [three-dataset cleanup](https://github.com/Erebusue/COEN6317/commit/8748b00) and [CLI walkthrough corrections](https://github.com/Erebusue/COEN6317/commit/e6f9bb7). Those are team changes. The cleanup replaced the synthetic GitHub demo with a small YFCC10M run and removed the old GloVe and Cohere runs and converters.

## November 28, 2026

### Presentation study reproduction

Added scripts to prepare matched pilot-size and 100,000-vector subsets of YFCC10M, YouTube-8M, and LAION-400M, run the nine benchmarks, and generate the comparison table and four figures. Documented setup and included pinned dependencies and a compact snapshot of the recorded presentation measurements. Verified the full workflow across 95,040 trials. The rebuilt vectors, queries, and metadata matched the original inputs, and the fixed search baselines reproduced the recorded recall and distance counts. [Reproduction instructions](../README.md#reproduce-the-presentation-results) · [Recorded measurements](../reference/proposal-study/README.md) · [Commit](https://github.com/Erebusue/COEN6317/commit/0978325)

### GitHub walkthrough and local merge

Published the line-by-line HTML walkthrough, a documentation index, and a README link. Checked the numbered excerpts against the code at the time of publication. Later prepared a local merge with the reproduction commit and resolved the README conflict by keeping both the walkthrough link and the reproduction instructions. The team completed the merge. [Walkthrough commit](https://github.com/Erebusue/COEN6317/commit/5b0ef72) · [Merge commit](https://github.com/Erebusue/COEN6317/commit/e025f38)

## November 27, 2026

### Environment and dataset preparation

Set up the local Python environment, ran the original synthetic demo, and prepared public dataset subsets. Focused the expanded study on YFCC10M, YouTube-8M, and LAION-400M after the team narrowed the scope. Built 100,000-vector subsets that preserved each dataset’s original base rows, metadata, and 200 query vectors. Ran the pilot-size and expanded comparisons, including the 100- and 500-candidate IVF runs.

### Analysis and local guides

Audited the implementation and experimental results against the proposal and course description. Created a results report with four figures, a shorter guide for modifying the code, and the original line-by-line HTML walkthrough. The local study outputs are in `pilot/proposal-scale/`. Generated reports and guides are under `results/`. The tracked walkthrough and compact recorded measurements are linked from the [documentation index](README.md).

### Readability refactor and real-data pilot

Changed benchmark record construction to use named fields and separated compound predicate endpoint adjustment from numeric range selection. Verified identical exports over 2,304 before-and-after trials with controlled timing inputs and identical results for 7,000 randomized range comparisons. Updated the pilot runner and summary to cover the three proposal datasets and removed the old synthetic pilot outputs. Verified the real-data runner across 31,680 trials. The later team cleanup replaced the remaining synthetic development demo with YFCC10M. [Pilot summary](../PILOT.md) · [Commit](https://github.com/Erebusue/COEN6317/commit/272b7fa)
