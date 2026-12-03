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
| [p90 and p95 by target match rate](figures/07-tail-latency-by-selectivity.png) ([SVG](figures/07-tail-latency-by-selectivity.svg)) | Four methods on all three datasets at four probes and 500 candidates |
| [p90, p95, and Recall@10 by target match rate](figures/08-tail-latency-and-recall-by-selectivity.png) ([SVG](figures/08-tail-latency-and-recall-by-selectivity.svg)) | Aligned markers with a dotted line at the 90% recall target |
| [Overall recall and tail latency at shared settings](figures/09-shared-recall-latency-tradeoff.png) ([SVG](figures/09-shared-recall-latency-tradeoff.svg)) | p90 and p95 against overall Recall@10 for all four methods at 100k vectors, 64 lists, four probes, and 500 candidates |
| [Latency and recall by target match rate, grouped bars](figures/10-latency-recall-by-selectivity-bars.png) ([SVG](figures/10-latency-recall-by-selectivity-bars.svg)) | The Figure 08 data as grouped bars on zero-based linear axes |

For a results overview, start with the shared-settings scatterplot. The shaded region contains methods meeting the 90% recall target. Lower points within that region have lower latency. Use the per-selectivity figure to explain which parts of the workload contribute to the overall result.

The ACM conference paper versions use linear axes and monochrome panels. The [recall PDF](figures/acm/youtube-recall.pdf) and [p95 latency PDF](figures/acm/youtube-p95-latency.pdf) span both columns in `acmart` with the `sigconf` option. The [LaTeX snippet](figures/acm/youtube-selectivity-figures.tex) includes captions and accessible figure descriptions. [ACM LaTeX guide](https://portalparts.acm.org/hippo/latex_templates/acmart.pdf#page=21)

The [recall coverage table](recall-coverage.csv) includes the 12 timed configurations at 100k vectors and eight larger configurations evaluated for recall by replaying saved search results. The two-cutoff planner reached 90% in 20 of 20 configurations. Global-only reached it in 19 of 20. The larger settings have recall results in this snapshot.

The [latency percentile table](latency-percentiles.csv) contains p50, p90, p95, p99, and within-query timing ranges for the four methods across the 12 timed configurations. It summarizes 31,680 trials with three timing repetitions per query and filter. p99 is based on the upper few timed trials per configuration.

The [selectivity metrics table](latency-by-selectivity.csv) gives p90, p95, and mean Recall@10 within each target match-rate group from 7,920 timed trials at 64 lists, four probes, and 500 candidates. The point and line figures use evenly spaced match-rate groups and a shared log latency scale. The grouped-bar figure uses the same groups on a shared linear latency scale.

The separate validation-selected study varies database size, IVF list and probe counts, and candidate cap. It includes the tuned four-method figure and a comparison with an independently tuned global-only baseline. [Validation-selected IVF settings](validation-selected/README.md)

The scaling study keeps the shared IVF settings and matches queries and filters from 100k to 500k or 1M vectors. It includes a timing breakdown and experiments with cumulative histograms and cached predicate counts. [Scaling and local selectivity costs](scale-planning/README.md)

The global-first staged experiment includes an editable flowchart, fitted cutoffs, and its timed and replay results alongside global-only and two-cutoff. [Staged planner results](../staged-planner/README.md)

The six dataset runs include summaries, metadata, index build measurements, fitted policies, and the fixed-IVF trial rows used in the shortfall figure. The timed CSVs retain the four methods shown in the presentation from the side-by-side shortlist experiment. Use the [reproduction instructions](../../README.md#reproduce-the-presentation-results) to fit and time these four methods on a fresh run.
