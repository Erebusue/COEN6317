# Two-cutoff presentation results

Use this snapshot for the presentation. The four methods shown are exact pre-filter, fixed IVF post-filter, global-only routing, and the [two-cutoff planner](../../docs/Best_Planner.drawio). Results were recorded together on 100,000 vectors per dataset with cosine similarity, 64 IVF lists, four or 16 probes, 100 or 500 IVF candidates, one CPU thread, and three timing repetitions. The two-cutoff rule was fitted on validation queries at a 92% recall floor for the 90% held-out Recall@10 target.

| Figure | What it shows |
| --- | --- |
| [Recall and p95 latency](figures/01-overall-recall-tail.png) | Four methods at four probes and 100 candidates |
| [Performance by selectivity](figures/02-selectivity.png) | Exact and fixed IVF performance at four probes |
| [IVF shortfalls and estimation error](figures/03-shortfalls-and-estimation.png) | Reasons for shortfalls with 100 and 500 candidates at four probes |
| [Planner trade-offs](figures/04-planner-tradeoffs.png) | Global-only and two-cutoff routing across both probe counts and candidate caps |
| [YouTube-8M recall by target match rate](figures/05-youtube-recall-by-match-rate.png) ([SVG](figures/05-youtube-recall-by-match-rate.svg)) | Four method panels with a shared Recall@10 scale at four probes and 500 candidates |
| [YouTube-8M p95 by target match rate](figures/06-youtube-p95-by-match-rate.png) ([SVG](figures/06-youtube-p95-by-match-rate.svg)) | Four method panels with a shared log latency scale for the same run |

The ACM conference paper versions use linear axes and monochrome panels. The [recall PDF](figures/acm/youtube-recall.pdf) and [p95 latency PDF](figures/acm/youtube-p95-latency.pdf) span both columns in `acmart` with the `sigconf` option. The [LaTeX snippet](figures/acm/youtube-selectivity-figures.tex) includes captions and accessible figure descriptions. [ACM LaTeX guide](https://portalparts.acm.org/hippo/latex_templates/acmart.pdf#page=21)

The [recall coverage table](recall-coverage.csv) includes the 12 timed configurations at 100k vectors and eight larger configurations evaluated for recall by replaying saved search results. The two-cutoff planner reached 90% in 20 of 20 configurations. Global-only reached it in 19 of 20. The larger settings have recall results in this snapshot.

The [latency percentile table](latency-percentiles.csv) contains p50, p90, p95, p99, and within-query timing ranges for the four methods across the 12 timed configurations. It summarizes 31,680 trials with three timing repetitions per query and filter. p99 is based on the upper few timed trials per configuration.

The six dataset runs include summaries, metadata, index build measurements, fitted policies, and the fixed-IVF trial rows used in the shortfall figure. The timed CSVs retain the four methods shown in the presentation from the side-by-side shortlist experiment. Use the [reproduction instructions](../../README.md#reproduce-the-presentation-results) to fit and time these four methods on a fresh run.
