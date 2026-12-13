# Recorded staged planner results

Figures 08 and 09 use the same held-out queries, filters, and ground truth for all four methods. Each index contains 100,000 vectors in 64 IVF lists. The figures use four probes and a shortlist of up to 500 IVF candidates before post-filtering.

| Figure | What it shows | Files |
| --- | --- | --- |
| **08** | p50, p90, p95, and mean Recall@10 for each target filter match rate | [PDF](figures/08-tail-latency-and-recall-by-selectivity.pdf) · [PNG](figures/08-tail-latency-and-recall-by-selectivity.png) · [LaTeX](figures/08-tail-latency-and-recall-by-selectivity.tex) |
| **09** | Overall mean Recall@10 against p50, p90, and p95 latency | [PDF](figures/09-shared-recall-latency-tradeoff.pdf) · [PNG](figures/09-shared-recall-latency-tradeoff.png) · [LaTeX](figures/09-shared-recall-latency-tradeoff.tex) |

![Figure 09 comparing recall with median and tail latency on all three datasets](figures/09-shared-recall-latency-tradeoff.png)

## Reading the figures

At the settings shown, staged and global-only had similar p50 latency across the three datasets. Staged lowered YouTube-8M p90 from 7.95 to 2.25 ms, while mean recall fell from 94.35% to 91.42%. Its YouTube-8M p95 was 8.05 ms versus 8.55 ms for global-only. Figure 08 shows the recall cost in the 10% target match-rate group, where staged reached 70.67% versus 80.83% for global-only. The 90% target applies to mean recall across the held-out workload.

Across the broader recorded grid of three datasets, two probe counts, and two candidate caps, staged met the recall target in 12 of 12 settings and global-only met it in 11 of 12. The geometric-mean p95 speedups over exact pre-filtering were 7.47× for staged and 7.54× for global-only. These results show why the choice depends on the workload and which latency percentile matters.

## Supporting measurements

- [`timed-results.csv`](timed-results.csv) contains the overall and stratified summaries for all 12 settings and four methods. The figure script reads the pooled predicate rows (`predicate_kind=all`) at four probes and 500 candidates. Figure 09 uses the rows with a blank `target_selectivity`.
- [`query-trials.csv.gz`](query-trials.csv.gz) contains the held-out trial measurements behind the summary.
- [`builds.csv`](builds.csv) records index and statistics build time and logical retained memory.
- [`runs.json`](runs.json) records the dataset sources, runtime versions, configuration, workload strata, and the fitted global-only and staged policies.

The [ACM pseudocode](figures/staged-planner-algorithms.tex) covers the staged query, selectivity estimation, validation fit, and index attribute summaries. For instructions on regenerating the figures or rerunning the benchmark, see the [root README](../README.md).

## IVF list and probe sweep

The [supplemental sweep](ivf-sweep/README.md) uses the final staged planner and its three baselines to compare 32, 64, and 128 IVF lists with 4 and 16 probes. It includes the held-out results, index build measurements, and commands to reproduce all 18 settings.
