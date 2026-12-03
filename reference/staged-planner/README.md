# Global-first staged planner results

The staged planner reached 90% Recall@10 in all 12 timed settings while checking local selectivity for 13.8% of held-out query and filter cases across those settings. Its geometric-mean p95 speedup over exact search was 7.47×, compared with 7.54× for global-only and about 6.9× for two-cutoff. The staged rule was evaluated as a follow-up to the two-cutoff planner used in the main benchmark. [Editable staged flowchart](../../docs/Staged_Planner.drawio) · [Two-cutoff flowchart](../../docs/Best_Planner.drawio)

The presentation figures compare exact pre-filtering, fixed IVF post-filtering, global-only, and staged. They also include fresh scaling measurements at 100k, 500k, and 1M vectors where available. [Presentation figures and scaling results](FIGURES.md) · [Editable system architecture](../../docs/Staged_Architecture.drawio)

## Query routing

1. Estimate global selectivity `G`. If `G` is below the lower cutoff, filter first and run exact search.
2. If `G` is at or above the upper cutoff, run IVF and post-filter the candidates.
3. Otherwise, probe the nearest IVF lists and estimate their local selectivity `L` and expected match count `E`. Compute `E` as `L` times the number of vectors in those lists. Use IVF only if `L` and `E` both meet their fitted cutoffs. Reuse the probed lists when routing to IVF.

The staged cutoffs were fitted on validation at a 92% recall floor for a 90% held-out Recall@10 target. For YouTube-8M at four probes and 500 candidates, the fitted global band ran from about 1.15% to 9.84%. Inside that band, the rule required 80 expected matches and used a local cutoff of 0%. [All 20 fitted staged policies](staged-cutoffs.csv)

## Overall comparison

The timed comparison uses 100,000 vectors per dataset, 64 IVF lists, four or 16 probes, and 100 or 500 IVF candidates. All seven methods used matched held-out cases and three timing repetitions. Global-only fit at a 90% validation floor, and staged and two-cutoff fit at 92%. The p95 speedup is the geometric mean of exact p95 divided by each method's p95 across the 12 timed settings. [Complete timed results, including per-selectivity groups](timed-results.csv)

| Method | Timed settings at 90% | Lowest timed recall | p95 speedup vs. exact | Replay settings at 90% |
| --- | ---: | ---: | ---: | ---: |
| Exact pre-filter | 12/12 | 100.00% | 1× | — |
| Fixed IVF post-filter | 0/12 | 15.19% | 10.2× | — |
| Global-only | 11/12 | 89.08% | 7.54× | 19/20 |
| Two-cutoff | 12/12 | 91.10% | 6.89× | 20/20 |
| Global-first staged | 12/12 | 90.23% | 7.47× | 19/20 |
| Local override | 12/12 | 90.69% | 6.94× | 19/20 |
| Original AND planner | 8/12 | 88.85% | 7.98× | 13/20 |

## All 12 timed settings

Each metric cell gives mean Recall@10 followed by p90 and p95 in milliseconds. At four probes and 500 candidates on YouTube-8M, staged p90 was 2.25 ms, compared with 7.95 ms for global-only and 2.44 ms for two-cutoff. All three exceeded 90% recall in that setting.

| Dataset | Probes | Candidate cap | Global-only | Two-cutoff | Staged |
| --- | ---: | ---: | --- | --- | --- |
| YFCC10M | 4 | 100 | 91.60% · 0.44 / 0.49 | 92.70% · 0.56 / 0.63 | 91.60% · 0.44 / 0.48 |
| YFCC10M | 4 | 500 | 94.90% · 0.55 / 0.60 | 92.40% · 0.69 / 0.75 | 94.90% · 0.56 / 0.62 |
| YFCC10M | 16 | 100 | 95.40% · 1.30 / 1.41 | 92.90% · 1.40 / 1.51 | 95.40% · 1.30 / 1.40 |
| YFCC10M | 16 | 500 | 99.70% · 1.50 / 1.66 | 99.70% · 1.62 / 2.07 | 99.70% · 1.55 / 1.71 |
| YouTube-8M | 4 | 100 | 91.73% · 8.49 / 8.90 | 91.38% · 8.62 / 9.13 | 90.23% · 2.30 / 8.81 |
| YouTube-8M | 4 | 500 | 94.35% · 7.95 / 8.55 | 91.88% · 2.44 / 8.29 | 91.42% · 2.25 / 8.05 |
| YouTube-8M | 16 | 100 | 92.54% · 8.35 / 8.80 | 93.81% · 8.48 / 8.99 | 90.69% · 6.92 / 8.61 |
| YouTube-8M | 16 | 500 | 89.08% · 6.44 / 6.85 | 95.42% · 7.29 / 8.34 | 93.77% · 6.69 / 8.07 |
| LAION-400M | 4 | 100 | 93.53% · 2.29 / 2.76 | 91.37% · 1.78 / 2.73 | 92.63% · 1.66 / 2.68 |
| LAION-400M | 4 | 500 | 91.67% · 1.38 / 1.63 | 91.10% · 1.45 / 1.75 | 90.77% · 1.35 / 1.68 |
| LAION-400M | 16 | 100 | 95.30% · 3.39 / 3.54 | 94.70% · 3.43 / 3.64 | 94.40% · 3.34 / 3.57 |
| LAION-400M | 16 | 500 | 99.03% · 3.55 / 3.71 | 98.97% · 3.58 / 3.77 | 98.87% · 3.49 / 3.71 |

## All 20 held-out recall replay settings

Replay applies the fitted decisions to recorded exact and IVF search outcomes. The eight 500k and 1M settings provide recall results. At 500k LAION-400M with four probes and 100 candidates, staged recall was 89.73%, its one replay miss. The final column gives the fraction of cases where staged evaluated local selectivity. [Complete replay table, including all ten methods](held-out-replay.csv)

| Dataset | Vectors | Lists | Probes | Candidate cap | Global-only recall | Two-cutoff recall | Staged recall | Staged local checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YFCC10M | 100k | 64 | 4 | 100 | 91.60% | 92.70% | 91.60% | 0.00% |
| YFCC10M | 100k | 64 | 4 | 500 | 94.90% | 92.40% | 94.90% | 0.00% |
| YFCC10M | 100k | 64 | 16 | 100 | 95.40% | 92.90% | 95.40% | 0.00% |
| YFCC10M | 100k | 64 | 16 | 500 | 99.70% | 99.70% | 99.70% | 0.00% |
| YouTube-8M | 100k | 64 | 4 | 100 | 91.73% | 91.38% | 90.23% | 13.46% |
| YouTube-8M | 100k | 64 | 4 | 500 | 94.35% | 91.88% | 91.42% | 13.46% |
| YouTube-8M | 100k | 64 | 16 | 100 | 92.54% | 93.81% | 90.69% | 13.46% |
| YouTube-8M | 100k | 64 | 16 | 500 | 89.08% | 95.42% | 93.77% | 13.46% |
| LAION-400M | 100k | 64 | 4 | 100 | 93.53% | 91.37% | 92.63% | 18.67% |
| LAION-400M | 100k | 64 | 4 | 500 | 91.67% | 91.10% | 90.77% | 18.67% |
| LAION-400M | 100k | 64 | 16 | 100 | 95.30% | 94.70% | 94.40% | 18.67% |
| LAION-400M | 100k | 64 | 16 | 500 | 99.03% | 98.97% | 98.87% | 18.67% |
| YFCC10M | 500k | 64 | 4 | 100 | 91.40% | 91.30% | 92.20% | 42.00% |
| YFCC10M | 500k | 64 | 16 | 100 | 95.40% | 94.40% | 96.10% | 42.00% |
| YouTube-8M | 500k | 64 | 4 | 100 | 92.08% | 93.46% | 91.96% | 21.15% |
| YouTube-8M | 500k | 64 | 16 | 100 | 92.58% | 91.15% | 90.42% | 21.15% |
| LAION-400M | 500k | 64 | 4 | 100 | 91.23% | 90.83% | 89.73% | 19.00% |
| LAION-400M | 500k | 64 | 16 | 100 | 93.33% | 91.63% | 91.00% | 24.67% |
| YFCC10M | 1M | 64 | 16 | 100 | 94.90% | 92.80% | 95.60% | 42.00% |
| LAION-400M | 1M | 64 | 16 | 100 | 93.53% | 92.57% | 93.53% | 0.00% |

## Validation and raw outputs

The validation screen used five folds grouped by query ID. It compared eight rule families and five recall floors across the same 20 configurations. The CSV files give all 40 family and floor rankings and all 800 configuration-level validation estimates. The 55,440 full timed query records and per-run JSON files are in the local Git-ignored `pilot/planner-rule-confirmation/results/` directory. [Validation rankings](validation-ranking.csv) · [Validation settings](validation-settings.csv)
