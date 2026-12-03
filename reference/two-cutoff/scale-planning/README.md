# Scaling and local selectivity costs

Search took most of the query time in the larger runs. At 500k and 1M vectors, total two-cutoff planning accounted for **2.4% to 14.0% of mean query time**. YouTube-8M still showed a large overall p90 improvement at 500k. Global-only was slightly faster on YFCC10M at 1M and was the only adaptive planner to clear 90% recall on LAION-400M at 1M. [Scaling figure](scaling-shared-settings.png) · [Vector SVG](scaling-shared-settings.svg)

## Shared-settings scaling benchmark

All runs use 64 IVF lists, four probes, 500 post-filter candidates, cosine similarity, `k=10`, 32 histogram bins, 16,384 training vectors, seed 42, and one CPU thread. Within each dataset, the base vectors form nested subsets and the original 100k validation and test query–filter pairs are reused with their actual selectivity recomputed at every size. The planners refit thresholds on the fixed validation cases at each size. Global-only uses a 90% validation target and two-cutoff uses a 92% fitting floor for the 90% held-out target. Calibration measures one repetition and held-out timing interleaves each method across three repetitions. LAION categories use the same lossless integer encoding at all sizes. The prepared YouTube-8M subset reaches 500,000 vectors. [Run settings](settings.json)

The eight runs produced 20,640 held-out timing rows. The CSV covers all four methods, including exact pre-filter and fixed IVF post-filter, overall and by target match rate. The table below gives the larger runs for the two adaptive planners. Each result is Recall@10 followed by p90 and p95 in milliseconds. [Scaling summary](scaling-summary.csv)

| Dataset | Vectors | Global-only | Two-cutoff |
| --- | ---: | --- | --- |
| YFCC10M | 500k | 94.10% · 2.05 / 2.16 | 92.60% · 2.19 / 2.30 |
| YFCC10M | 1M | 94.30% · 3.37 / 3.52 | 92.30% · 3.44 / 3.59 |
| YouTube-8M | 500k | 94.85% · 40.22 / 41.30 | 92.58% · 9.74 / 40.66 |
| LAION-400M | 500k | 89.40% · 5.31 / 5.67 | 88.90% · 5.49 / 5.82 |
| LAION-400M | 1M | 90.63% · 9.81 / 11.54 | 88.70% · 10.18 / 11.49 |

On YouTube-8M at 500k, global-only had 96 of 780 timings above 20 ms, versus 63 for two-cutoff. All were exact searches in the 10% target match-rate group. That drop from 12.3% to 8.1% moved the overall p90 into the faster group. The slower exact searches that remained kept p95 near 41 ms.

## Local selectivity cost and alternatives

With 500k YouTube-8M vectors, calibration medians were 61 µs for finding the four nearest lists, 67 µs for estimating local selectivity once they were known, and 7,870 µs for scanning them with IVF. The first two timings describe components of planning. The planning share above is measured from two-cutoff's complete held-out trials. [Component timings](planning-breakdown.csv)

The current numeric estimator computes an overlap fraction for every histogram bin. The cumulative version finds the two boundary bins by binary search, gets the interior count from stored prefix sums, and interpolates the boundaries as before. This adapts the boundary-bin search used by PostgreSQL and the prefix-sum histogram technique evaluated by Siddique and colleagues to the project's per-list counts. Equality and label predicates already use count lookups. [PostgreSQL source](https://doxygen.postgresql.org/selfuncs_8c_source.html) · [Siddique et al., PVLDB](https://www.vldb.org/pvldb/vol12/p1583-siddique.pdf#page=5)

The second prototype caches an expected match count for every list for up to 128 previously seen predicates. For a hit, the planner only needs the entries for the probed lists. This applies the same memoization idea PostgreSQL uses for repeated parameterized scans. [PostgreSQL planner documentation](https://www.postgresql.org/docs/current/runtime-config-query.html#GUC-ENABLE-MEMOIZE)

The microbenchmark used the 100k held-out predicates and the same four list IDs for each estimator. It measured 12 interleaved calls per estimator and case. The cache-hit column primes the exact predicate before timing. The miss column starts with an empty cache. All estimates agreed within `1.2e-16` in the measured cases and all four variants produced the same routes on 660 cases. The cumulative arrays added approximately 27 kB each on YouTube-8M and LAION-400M. [Estimator timings](estimator-summary.csv) · [Estimate and routing audit](estimator-audit.json)

| Dataset | Current median | Cumulative median | Cache hit | Cache miss |
| --- | ---: | ---: | ---: | ---: |
| YFCC10M | 54.6 µs | 54.8 µs | 10.5 µs | 54.3 µs |
| YouTube-8M | 43.7 µs | 32.2 µs | 11.5 µs | 44.8 µs |
| LAION-400M | 41.7 µs | 29.1 µs | 11.2 µs | 42.1 µs |

For range predicates alone, the cumulative estimator lowered the median from 43.7 to 26.7 µs on YouTube-8M and from 41.7 to 24.3 µs on LAION-400M. YFCC10M's workload consists of tag predicates. In a replay with one cache access per test case, the cache hit rates were 69% on YFCC10M, 37% on YouTube-8M, and 45% on LAION-400M. The larger scaling runs use the production estimator. Raw timings and the experimental runners are under the local Git-ignored `pilot/scale-planning-study/` directory.

### End-to-end check at 100k vectors

I timed the current and cumulative estimators inside the normal two-cutoff query path on the same index and with the same frozen policy. Across six randomized-order repetitions of each case, all 3,960 pairs returned identical IDs and distances and selected the same search path. [End-to-end timing data](end-to-end-estimator.csv)

| Dataset | Median paired whole-query saving | Current p95 | Cumulative p95 |
| --- | ---: | ---: | ---: |
| YFCC10M | 1.2 µs | 0.697 ms | 0.677 ms |
| YouTube-8M | 14.2 µs | 8.702 ms | 8.771 ms |
| LAION-400M | 16.6 µs | 1.261 ms | 1.241 ms |

For range predicates, the median paired whole-query savings were 26.2 µs on YouTube-8M and 28.2 µs on LAION-400M. The p95 difference was small. Paired intervals grouped by query ID included zero on YFCC10M and YouTube-8M.
