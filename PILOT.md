# Pilot benchmark results

The pilot evaluated five public dataset families and two matched synthetic controls. Each dataset used four IVF settings from `nlist ∈ {32, 64}` and `nprobe ∈ {4, 16}`, with `k=10`, an overfetch multiplier of 10, 32 histogram bins, and three timed repetitions per held-out query and method. One CPU thread was used for Faiss and numerical libraries. The raw results contain 84,480 timed trials. Exact pre-filtering achieved Recall@10 of 1.0 in every trial.

The following snapshot uses `nlist=32` and `nprobe=4`. Each cell shows mean filtered Recall@10 followed by median query latency in milliseconds.

| Dataset | Exact pre-filter | IVF post-filter | Global planner | Local planner |
| --- | ---: | ---: | ---: | ---: |
| YFCC10M | 1.000 / 0.095 | 0.362 / 0.489 | 0.929 / 0.108 | 0.950 / 0.182 |
| YouTube-8M | 1.000 / 0.102 | 0.173 / 0.576 | 0.917 / 0.120 | 0.894 / 0.198 |
| LAION-400M | 1.000 / 0.234 | 0.323 / 0.543 | 0.896 / 0.278 | 0.916 / 0.387 |
| GloVe-50 | 1.000 / 0.055 | 0.261 / 0.107 | 0.969 / 0.085 | 0.961 / 0.157 |
| Cohere Wikipedia | 1.000 / 0.289 | 0.254 / 0.427 | 0.987 / 0.293 | 0.854 / 0.415 |
| Synthetic correlated | 1.000 / 0.071 | 0.155 / 0.300 | 0.937 / 0.095 | 0.923 / 0.165 |
| Synthetic independent | 1.000 / 0.071 | 0.399 / 0.308 | 0.987 / 0.100 | 0.997 / 0.173 |

## Findings

- At `nlist=32`, `nprobe=4`, the average absolute gap between actual global and actual local selectivity was 5.47 percentage points for the correlated synthetic data and 0.18 points for the independent control. Both have identical vectors and joint metadata distributions. The gap measures the effect of how metadata is distributed across the vector space.
- Local planning improved recall on six configurations and had higher median latency on all 28. It lowered p95 latency on six configurations. On correlated synthetic data at `32/4`, p95 fell from 1.087 ms to 0.490 ms while recall moved from 0.937 to 0.923. The local planner routed more of those queries to IVF, reducing some expensive exact searches while incurring more planning overhead per query.
- A mean validation Recall@10 target of 0.90 was met by both planners for all 28 configurations. On the held-out workloads, 26 global configurations and 24 local configurations reached 0.90. The thresholds were selected separately per configuration from validation timings, so timing variation can also affect the fitted policies.
- Index construction ranged from 21 to 744 ms across the 14 builds. Retained statistics ranged from 9.8 KB to 2.11 MB. The highest statistics memory came from the YFCC sparse per-list label counts.

Each family's `metadata.json` records achieved selectivity and skipped strata. YFCC has tag predicates only. Some natural categorical predicates on Cohere, GloVe, and YouTube-8M missed the target tolerance. See `pilot_results` for the per-query data, configuration, and calibration. The subsets contain 10,000–30,000 base vectors each, and these results characterize the sampled workloads on this CPU.
