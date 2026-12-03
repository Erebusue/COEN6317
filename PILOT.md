# Original pilot benchmark archive

This is the original pilot with the three-condition AND planner, squared L2 for YFCC10M, and cosine distance for YouTube-8M and LAION-400M. [Current two-cutoff presentation measurements](reference/two-cutoff/README.md)

The pilot below covers the three real datasets from the proposal. Each dataset used four IVF settings from `nlist ∈ {32, 64}` and `nprobe ∈ {4, 16}`, with `k=10`, an overfetch multiplier of 10, 32 histogram bins, and three timed repetitions per held-out query and method. One CPU thread was used for Faiss and numerical libraries. These three runs contain 31,680 timed trials. Exact pre-filtering achieved Recall@10 of 1.0 in every trial.

The following snapshot uses `nlist=32` and `nprobe=4`. Each cell shows mean filtered Recall@10 followed by median query latency in milliseconds.

| Dataset | Exact pre-filter | IVF post-filter | Global planner | Local planner |
| --- | ---: | ---: | ---: | ---: |
| YFCC10M | 1.000 / 0.095 | 0.362 / 0.489 | 0.929 / 0.108 | 0.950 / 0.182 |
| YouTube-8M | 1.000 / 0.102 | 0.173 / 0.576 | 0.917 / 0.120 | 0.894 / 0.198 |
| LAION-400M | 1.000 / 0.234 | 0.323 / 0.543 | 0.896 / 0.278 | 0.916 / 0.387 |

## Findings

- Local planning improved recall in four of the 12 dataset and IVF configurations. The local planner incurred higher median and p95 latency in all 12.
- Both planners met the 0.90 mean validation Recall@10 target in all 12 configurations. Each met it in 10 of 12 configurations on held-out cases. The thresholds were selected separately per configuration from validation timings, so timing variation can affect the fitted policies.
- Index construction ranged from 68 to 744 ms across the six builds. Retained statistics ranged from 31.4 KB to 2.11 MB. YFCC had the largest statistics footprint due to its sparse per-list label counts.

Each family's `metadata.json` records achieved selectivity and skipped strata. YFCC has tag predicates only. Some natural categorical predicates on YouTube-8M missed the target tolerance. See `pilot_results/yfcc/`, `pilot_results/youtube8m/`, and `pilot_results/laion/` for the per-query data, configuration, and calibration. The subsets contain 15,000–30,000 base vectors each, and these results characterize the sampled workloads on this CPU.
