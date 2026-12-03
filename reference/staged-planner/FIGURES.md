# Global-first staged planner figures

The staged planner uses global selectivity for its initial decision and checks the query's IVF neighborhood only inside a fitted middle band. In the 12 timed 100k-vector settings it checked the neighborhood on 13.8% of held-out cases and reached 90% mean Recall@10 in all 12 settings. Global-only reached the target in 11. The geometric-mean p95 speedups over exact pre-filtering were 7.47× for staged, 7.54× for global-only, and 6.89× for two-cutoff. [Full timed comparison](README.md#overall-comparison) · [Editable routing diagram](../../docs/Staged_Planner.drawio)

## Presentation figures

Start with Figure 09. On the shared 100k-vector configuration with 64 lists, four probes, and 500 candidates, YouTube-8M p90 fell from 7.95 to 2.25 ms and p95 went from 8.55 to 8.05 ms. Mean Recall@10 moved from 94.35% to 91.42%. Figure 08 shows where recall changed. In the 10% target match-rate group, staged reached 70.67% recall and global-only reached 80.83%. The 90% target applies to the overall mean across held-out cases. [Figure 09](figures/09-shared-recall-latency-tradeoff.png) · [Figure 08](figures/08-tail-latency-and-recall-by-selectivity.png) · [Timed figure data](timed-results.csv)

![Figure 09. Overall recall against p90 and p95 latency, with YouTube-8M p90 highlighted.](figures/09-shared-recall-latency-tradeoff.png)

Figure 09 pools the held-out workload across all five target match rates. The 500-candidate cap is the maximum IVF shortlist size before metadata filtering.

![Figure 08. p90, p95, and mean recall by target match rate for each dataset and method.](figures/08-tail-latency-and-recall-by-selectivity.png)

Figure 08 breaks down the same workload by target match rate at the same candidate cap.

| Figure | What it shows | Files |
| --- | --- | --- |
| 01 | Overall recall and p95 with a 100-candidate cap | [PNG](figures/01-overall-recall-tail.png) · [SVG](figures/01-overall-recall-tail.svg) |
| 02 | Exact and fixed-IVF behavior by target match rate | [Shared baseline figure](../two-cutoff/figures/02-selectivity.png) |
| 03 | Fixed-IVF result shortfall and selectivity estimation error | [Shared diagnostic figure](../two-cutoff/figures/03-shortfalls-and-estimation.png) |
| 04 | Global-only and staged p95 and recall across probe counts and candidate caps | [PNG](figures/04-planner-tradeoffs.png) · [SVG](figures/04-planner-tradeoffs.svg) |
| 05 | YouTube-8M recall by target match rate, one panel per method | [PNG](figures/05-youtube-recall-by-match-rate.png) · [SVG](figures/05-youtube-recall-by-match-rate.svg) · [ACM PDF](figures/acm/youtube-recall.pdf) |
| 06 | YouTube-8M p95 by target match rate, one panel per method | [PNG](figures/06-youtube-p95-by-match-rate.png) · [SVG](figures/06-youtube-p95-by-match-rate.svg) · [ACM PDF](figures/acm/youtube-p95-latency.pdf) |
| 07 | p90 and p95 by target match rate for all three datasets | [PNG](figures/07-tail-latency-by-selectivity.png) · [SVG](figures/07-tail-latency-by-selectivity.svg) |
| 08 | Aligned points for p90, p95, and recall by target match rate, with datasets ordered by vector dimension | [PNG](figures/08-tail-latency-and-recall-by-selectivity.png) · [SVG](figures/08-tail-latency-and-recall-by-selectivity.svg) |
| 09 | Overall recall against p90 and p95 at the shared settings, with datasets ordered by vector dimension | [PNG](figures/09-shared-recall-latency-tradeoff.png) · [SVG](figures/09-shared-recall-latency-tradeoff.svg) |
| 10 | Figure 08's results as grouped bars on zero-based linear axes | [PNG](figures/10-latency-recall-by-selectivity-bars.png) · [SVG](figures/10-latency-recall-by-selectivity-bars.svg) |
| Scaling | p90, p95, and recall by database size | [PNG](figures/scaling-shared-settings.png) · [SVG](figures/scaling-shared-settings.svg) |

The ACM figures use linear axes and embed vector artwork. [LaTeX captions](figures/acm/youtube-selectivity-figures.tex)

## Candidate cap and validation workload

Figures 08–10 use `k=10`, `nprobe=4`, and `overfetch=50`. When a method takes the IVF post-filter path, Faiss scans the four chosen lists and produces a single shortlist of up to `k × overfetch = 500` candidates across those lists. The metadata filter runs on that shortlist and returns up to ten matches. Exact pre-filtering ranks the rows that satisfy the predicate. [IVF post-filter code](../../filtered_ann/index.py#L140)

Each dataset starts with 200 query vectors split into pools of 100 for validation and 100 for testing. The workload draws up to 20 queries per predicate type and target match rate in each pool. A query vector can appear with multiple filters. The table gives the counts actually used to fit and evaluate the planners in the 100k timed runs. [Workload construction](../../filtered_ann/workload.py#L229)

| Dataset | Distinct validation vectors | Validation query–filter cases | Held-out test cases |
| --- | ---: | ---: | ---: |
| YFCC10M | 63 | 100 | 100 |
| LAION-400M | 97 | 300 | 300 |
| YouTube-8M | 96 | 260 | 260 |

## Fresh scaling measurements

The eight scaling runs use cosine similarity, 64 IVF lists, four probes, 500 candidates, `k=10`, 32 histogram bins, 16,384 IVF training vectors, seed 42, and one CPU thread. Each dataset reuses the same query and filter cases across nested database subsets, with actual selectivity recalculated for each subset. The adaptive policies were refitted on validation at each size. Global-only used a 90% fitting floor. Staged and two-cutoff used 92%, with 90% as the held-out target. Five methods were timed on the same held-out cases over three interleaved repetitions, for 25,800 trial records. The prepared YouTube-8M subset reaches 500k vectors. [Scaling data by method and match-rate group](scaling-summary.csv) · [Run settings and fitted policies](scaling-settings.json)

Each cell gives overall mean Recall@10 followed by p90 and p95 in milliseconds. The 100k rows are fresh measurements in the scaling run. Figures 01 and 04–10 use the earlier matched 100k confirmation trials.

| Dataset | Vectors | Global-only | Two-cutoff | Staged |
| --- | ---: | --- | --- | --- |
| YFCC10M | 100k | 94.90% · 0.65 / 0.72 | 92.40% · 0.80 / 0.86 | 94.90% · 0.67 / 0.72 |
| YFCC10M | 500k | 94.10% · 2.00 / 2.12 | 92.60% · 2.15 / 2.23 | 92.90% · 2.11 / 2.25 |
| YFCC10M | 1M | 94.30% · 3.32 / 3.48 | 92.30% · 3.42 / 3.51 | 93.50% · 3.37 / 3.53 |
| YouTube-8M | 100k | 94.35% · 7.44 / 7.80 | 91.88% · 2.52 / 7.73 | 91.42% · 2.28 / 7.51 |
| YouTube-8M | 500k | 94.85% · 39.52 / 40.80 | 92.58% · 9.51 / 39.77 | 91.42% · 9.25 / 39.35 |
| LAION-400M | 100k | 91.67% · 1.12 / 1.21 | 92.80% · 1.22 / 1.36 | 93.93% · 1.15 / 1.26 |
| LAION-400M | 500k | 89.40% · 5.21 / 5.58 | 88.90% · 5.39 / 5.67 | 91.03% · 5.30 / 5.69 |
| LAION-400M | 1M | 90.63% · 10.02 / 11.38 | 88.70% · 10.23 / 11.42 | 89.03% · 9.96 / 11.33 |

At 500k YouTube-8M, 96 of 780 global-only trials and 48 of 780 staged trials took over 20 ms. Every one of those trials used exact pre-filtering in the 10% target match-rate group. The fraction above 20 ms fell from 12.3% to 6.2%, moving p90 into the faster group. Enough slow trials remained for p95 to stay near 40 ms.

## Regenerate from the saved CSVs

Run these commands from the repository root in the project Python environment.

```bash
python -m pip install -c scripts/proposal-study-constraints.txt -e '.[figures]'
python scripts/plot_staged_results.py --output-dir results/staged-presentation
```
