# Validation-selected IVF settings

YouTube-8M showed a lower p90 with both adaptive planners above the 90% recall target. The fastest relative two-cutoff result on YFCC10M fell below the target. On LAION-400M, the matched planners had similar latency, and tuning the global baseline independently improved its p95. [Tradeoff figure](validation-selected-tradeoffs.png) · [Vector SVG](validation-selected-tradeoffs.svg)

## Held-out comparisons

Each metric cell gives Recall@10 and p90 / p95 in milliseconds. The last column gives the separately tuned global-only baseline at the same database size.

| Dataset | Matched vectors, lists, probes, cap | Two-cutoff | Global-only | Separately tuned global-only |
| --- | --- | --- | --- | --- |
| YFCC10M | 500k, 128, 4, 100 | 89.70% · 1.29 / 2.39 | 97.50% · 11.21 / 11.32 | 94.40% · 1.20 / 1.28 |
| YouTube-8M | 100k, 256, 16, 1,000 | 96.35% · 2.03 / 7.35 | 97.15% · 7.14 / 7.59 | 97.27% · 7.15 / 7.46 |
| LAION-400M | 100k, 256, 8, 100 | 93.50% · 0.75 / 1.68 | 94.63% · 0.71 / 1.67 | 93.70% · 0.67 / 0.73 |

On YouTube-8M, 87 of 780 global-only timings exceeded 5 ms. With two-cutoff, 45 exceeded 5 ms. All of those slow timings were exact searches in the 10% match-rate group. Moving some of them to IVF moved p90 into the faster group. The slower exact searches that remained kept p95 near 7 ms. Mean two-cutoff recall in that group was 87.50% and mean recall across the workload was 96.35%. [Held-out summaries](held-out.csv)

At the YouTube-8M setting selected independently for global-only, the index used 128 lists, 16 probes, and 1,000 candidates. Two-cutoff reached 97.92% recall with 3.54 ms p90 and 7.33 ms p95, versus global-only's 97.27% recall, 7.15 ms p90, and 7.46 ms p95. The paired intervals support a p90 improvement in this run. The observed differences in p95 and recall are small enough that their intervals include zero. [Paired differences](paired-differences.csv)

## Selection and evaluation

Both planners use cosine IVF-Flat and fit their routing rules at a 92% validation floor for the 90% held-out target.

The sweep covers 100,000 and 500,000 nested database vectors, 64, 128, and 256 lists, 4, 8, and 16 probes, and 100, 500, and 1,000 post-filter candidates. Each of YFCC10M, YouTube-8M, and LAION-400M has 54 settings. The index uses 16,384 training vectors, 32 histogram bins, seed 42, and one CPU thread. The workload uses the same query–filter pairs at both database sizes and records their actual match rates. Its split uses seed 20261203 on the same 200-query pools as the earlier studies.

Five validation folds grouped by query ID estimate p95 and recall for every setting. Among settings where both planners reached 92% in validation and two-cutoff used IVF on some queries, the screen chose the lowest ratio of two-cutoff p95 to global-only p95. The screen also selected global-only's fastest qualifying p95 at the same database size. Each chosen setting was frozen before three interleaved timing repetitions on disjoint held-out query IDs. The figure compares all four methods at the shared setting for each dataset. Altogether, six settings produced 15,840 held-out timing rows. [Validation grid](validation-grid.csv) · [Frozen settings and policies](settings.json)

The paired differences table reports two-cutoff minus global-only for p90, p95, and recall. Intervals use 2,000 paired bootstrap samples grouped by held-out query ID. The raw trials, sweep runner, and export script are under the local Git-ignored `pilot/favorable-settings-study/` directory.
