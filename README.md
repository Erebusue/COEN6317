# TechTurtles filtered ANN search

Filtered Approximate Nearest Neighbor (ANN) search combines vector similarity search with metadata filtering. The performance of a search query depends not only on the selectivity of its metadata filter but also on how matching records are distributed across the vector space.

This project implements an adaptive execution framework that selects between two search strategies:

Pre-filtering (pre_exact): Applies metadata filters first and performs exact similarity search on the qualifying records.

IVF post-filtering (ivf_post): Performs approximate nearest-neighbor search using an Inverted File (IVF) index and applies metadata filters to the retrieved candidates.

To make this decision, the system maintains global and per-IVF-list attribute statistics to estimate filter selectivity. An adaptive planner uses these estimates to choose an execution strategy through global and staged routing policies.

The objective is to reduce query latency while maintaining a target search recall.

System Architecture

The following figure illustrates the overall system architecture.

![System Architecture](docs/figures/system_architecture.png)

The project uses attribute distributions to choose a filtered vector search strategy. The **global-first staged planner** estimates how many vectors match a filter across the database. It checks the nearest IVF lists only when that estimate falls inside a band learned on validation queries.

[Results and ACM figures](results/README.md) · [Code walkthrough and system diagrams](docs/README.md)

## Setup

From the repository root, on a machine with Bash and a Faiss CPU wheel for Python 3.10 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[public-data,figures]'
```

On Debian or Ubuntu, `python3 -m venv` may require the OS package `python3-venv`. The `public-data` extra adds the LAION and YouTube-8M readers. To render only the saved figures, install `'.[figures]'`. On Python 3.14, add `-c scripts/staged-constraints.txt` to the install command to use the versions from the recorded environment.

## Rebuild the paper figures

```bash
python scripts/plot_staged_results.py
```

This reads the saved measurements and writes the two ACM PDFs and PNGs to `results/regenerated/`. No dataset download is needed. The paper PDFs and their LaTeX captions are in [results/figures/](results/figures/).

## Rerun the benchmark

Try the full staged search pipeline on a small real YFCC10M subset first.

```bash
python scripts/prepare_public.py yfcc --vectors 10000 --queries 20 --output data/yfcc-smoke.npz
python -m filtered_ann benchmark --data data/yfcc-smoke.npz --output results/smoke \
  --nlist 16 --nprobe 4 --repetitions 1 --queries-per-case 2
```

Run the paper benchmark on 100,000 vectors from each of the three datasets.

```bash
bash scripts/reproduce_staged.sh
```

The first full run downloads dataset slices. Allow about 5 GB of free disk, an internet connection, and `curl` or `wget`. Inputs are cached in `data/staged/`. Subsequent runs reuse its prepared NPZ files.

- Add `--dataset yfcc`, `--dataset laion`, or `--dataset youtube8m` to run just one family.
- Add `--prepare-only` to build the input files ahead of time.
- Add `--data-dir PATH` to reuse a directory of prepared `yfcc.npz`, `laion.npz`, and `youtube8m.npz` files. Use `--output-dir PATH` to change the results location.

Fresh results go under `results/reproduced/100k/` (100 candidates) and `results/reproduced/100k-overfetch50/` (500 candidates), with one subdirectory per dataset. After all three datasets finish, the fresh figures are under `results/reproduced/figures/`. To plot those measurements again, run `python scripts/plot_staged_results.py --results-dir results/reproduced`.

The paper figures use the recorded run. A fresh run fits the thresholds again using validation timings. Hardware and system load can affect both those fits and the measured latency.

## Experimental setup

| Dataset | Dimensions | Filter attributes | Validation / test query–filter cases |
| --- | ---: | --- | ---: |
| YFCC10M | 192 | Sparse image tags | 100 / 100 |
| LAION-400M | 512 | Image metadata including license and CLIP similarity | 300 / 300 |
| YouTube-8M | 1,152 | Video labels, audio embedding norm, label count | 260 / 260 |

Each dataset starts with 200 query vectors split into validation and test pools of 100. A query vector can appear with multiple filters within its pool. The workload caps each feasible predicate type and match-rate combination at 20 cases per split and targets 50%, 10%, 1%, 0.1%, and 0.01% matches. All four methods receive the same held-out cases and exact filtered ground truth.

The runner uses cosine distance, 64 lists, 4 and 16 probes, `k=10`, `overfetch=10` and `50`, 32 histogram bins, seed 42, one CPU thread, and three interleaved timing repetitions. Faiss trains on 16,384 vectors per index. The global-only planner fits at a 90% mean validation recall floor, and staged fits at 92%. Both are evaluated against a 90% mean held-out Recall@10 target.

| Result file | Contents |
| --- | --- |
| `summary.csv` | Overall and per-selectivity recall, p50/p90/p95 latency, result shortfalls, and planner overhead |
| `query_trials.csv` | Per-query timings, chosen route, local-check flag, recall, and distance evaluations |
| `policies.json`, `calibration.csv` | Fitted thresholds and the validation measurements used to choose them |
| `builds.csv`, `metadata.json` | Index build time and memory, dataset sources, settings, and runtime versions |

See [the recorded run](results/README.md) for the exact figure inputs, fitted policies, and per-run settings. Use `python -m filtered_ann benchmark --help` to run one prepared dataset with custom settings.
