# IVF list and probe sweep

The final staged planner, the global-only planner, fixed IVF post-filtering, and exact pre-filtering ran on all 18 combinations of three datasets, three list counts (32, 64, and 128), and two probe counts (4 and 16). The earlier list-count study used the local-first two-cutoff planner and a 100-candidate cap.

Each dataset has 100,000 indexed vectors. All settings reuse the same training sample of 16,384 vectors, validation cases, test cases, and exact filtered ground truth within each dataset. IVF uses cosine similarity and retains up to 500 candidates before filtering. Runs use seed 42, one CPU thread, and three interleaved timing repetitions. Global-only was fitted at a 90% mean validation recall floor and staged at 92%. The held-out target is 90% mean Recall@10.

## Staged planner results

Each cell gives **mean Recall@10 / p95 latency in milliseconds**. Bold marks held-out recall below 90%.

| Lists | Probes | YFCC10M | LAION-400M | YouTube-8M |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 4 | 96.10% / 0.96 | 95.23% / 2.15 | 92.38% / 7.87 |
| 32 | 16 | 100.00% / 2.85 | 99.70% / 6.13 | 99.38% / 11.53 |
| 64 | 4 | 94.90% / 0.62 | 90.77% / 1.70 | 91.42% / 8.50 |
| 64 | 16 | 99.70% / 1.51 | 98.87% / 3.62 | 93.77% / 8.06 |
| 128 | 4 | 92.00% / 0.53 | **88.67%** / 1.82 | 92.77% / 7.54 |
| 128 | 16 | 98.90% / 0.86 | 95.73% / 2.22 | 93.23% / 4.10 |

## What changed

- **List count changed the neighborhood.** At four probes, going from 32 to 128 lists cut the average number of vectors scanned by fixed IVF by about 73–76%. The mean absolute difference between actual local and global selectivity rose from 0.72 to 0.91 percentage points on YFCC10M, 1.26 to 1.70 on LAION-400M, and 2.38 to 2.76 on YouTube-8M.
- **Probe count improved recall at a search cost.** Raising probes from 4 to 16 increased fixed-IVF recall and p95 in all nine comparisons. Staged recall also rose in all nine. At 128 lists on LAION-400M, staged went from 88.67% to 95.73% recall and from 1.82 to 2.22 ms p95.
- **Adaptive routing could move the tail in the opposite direction.** At 128 lists on YouTube-8M, staged p95 went from 7.54 to 4.10 ms when probes increased from 4 to 16. The number of exact-search trials above 5 ms in the 10% match-rate group dropped from 45 to 33 out of 780 trials, moving those slow cases past the 95th percentile.

Staged met the held-out recall target in **17 of 18** settings, compared with **15 of 18** for global-only. At 128 lists and 16 probes on YouTube-8M, staged reached 93.23% at 4.10 ms p95 and global-only reached 89.23% at 3.55 ms. At 128 lists and four probes, both cleared the target and staged p90 was 1.42 ms versus 7.46 ms for global-only, at 92.77% versus 94.81% recall. The lowest measured p95 above the target was at 128 lists and four probes on YFCC10M, 64 and four on LAION-400M, and 128 and 16 on YouTube-8M.

## Files and reproduction

- [`summary.csv`](summary.csv) contains overall and selectivity-stratified recall and latency for all four methods. Overall rows have `predicate_kind=all` and an empty `target_selectivity`.
- [`query-trials.csv.gz`](query-trials.csv.gz) contains the individual held-out trials. [`builds.csv`](builds.csv) contains the nine index builds and their memory measurements.
- [`runs.json`](runs.json) records the source data, runtime, workload, and fitted policies.

From the repository root, activate the environment described in the [main README](../../README.md) and run:

```bash
bash scripts/reproduce_staged.sh --prepare-only
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for dataset in yfcc laion youtube8m; do
  python -m filtered_ann benchmark \
    --data "data/staged/$dataset.npz" --output "results/reproduced/ivf-sweep/$dataset" \
    --nlist 32 64 128 --nprobe 4 16 --train-size 16384 \
    --k 10 --overfetch 50 --bins 32 --repetitions 3 --queries-per-case 20 \
    --target-recall 0.90 --staged-recall-floor 0.92 --threads 1 --seed 42
done
```
