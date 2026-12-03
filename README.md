# TechTurtles filtered ANN search

This project implements the COEN6317 proposal, *Attribute Distribution-Aware Adaptive Execution for Filtered ANN Search*. It tests whether selectivity in the lists nearest to a query can improve the choice between exact pre-filtering and approximate IVF post-filtering.

The [code walkthrough](docs/README.md) traces one query end to end and explains the source alongside its original line numbers.

## Presentation results

The staged planner figures show the overall recall and latency trade-off, the breakdown by target match rate, and scaling to larger datasets. [Results gallery and settings](reference/staged-planner/FIGURES.md) · [Staged planner results](reference/staged-planner/README.md) · [Two-cutoff results](reference/two-cutoff/README.md)

[![Overall recall against p90 and p95 latency for the four methods on all three datasets](reference/staged-planner/figures/09-shared-recall-latency-tradeoff.png)](reference/staged-planner/FIGURES.md#presentation-figures)

Figure 09 uses an IVF shortlist capped at 500 candidates per query before applying the metadata filter.

## Reproduce the presentation results

Run from the repository root on a machine with Bash, Python 3.14, and a Faiss CPU wheel. The first run downloads public dataset slices, so it needs internet access, either `curl` or `wget`, and roughly 3 GB of free disk space.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -c scripts/proposal-study-constraints.txt -e '.[public-data,figures]'
bash scripts/reproduce_proposal_study.sh
```

The runner prepares 100,000 base vectors each for YFCC10M, YouTube-8M, and LAION-400M. The subsets retain the pilot base rows and 200 query vectors. Each dataset uses 64 lists, four or 16 probes, and 100 or 500 IVF candidates. Timing uses cosine distance, seed 42, one CPU thread, and three repetitions per query and method. The global baseline fits against 90% mean validation recall. The two-cutoff planner uses a 92% validation floor for the 90% held-out target.

| Path | Contents |
| --- | --- |
| `pilot/data/` | Prepared pilot subsets and cached source shards |
| `pilot/reproduced-two-cutoff/data/` | Prepared expanded subsets and intermediate inputs |
| `pilot/reproduced-two-cutoff/results/` | Trial logs, summaries, calibration, fitted policies, and build measurements for the six runs |
| `pilot/reproduced-two-cutoff/overview.csv` | Overall recall, latency, and diagnostic metrics |
| `pilot/reproduced-two-cutoff/figures/` | Presentation graphs in PNG and SVG formats |

Rerunning the command reuses prepared datasets and refreshes the measurements. To use different locations, pass the study directory and pilot-data directory as arguments. Pass `--prepare-only` before the paths to download and prepare inputs by themselves.

### Regenerate the graphs from the recorded run

The repository includes a [two-cutoff presentation snapshot](reference/two-cutoff/README.md) with the figures and recorded measurements. To regenerate the figures and comparison table from the saved data, use the environment above or install `'.[figures]'` with the same constraints file.

```bash
python scripts/plot_proposal_results.py reference/two-cutoff \
  --output-dir results/two-cutoff-presentation
```

Use the reference snapshot for the exact numbers reported in the presentation. Live measurements depend on hardware and system load. The planners fit their thresholds from validation latency, so a fresh run can also choose different routes and produce different adaptive recall.

The staged gallery includes a separate command to regenerate its figures from the recorded CSVs. [Staged figure regeneration](reference/staged-planner/FIGURES.md#regenerate-from-the-saved-csvs)

## Explore saved experiments

Run the explorer generator from the project root with Python 3.10 or newer.

```bash
python scripts/explore_results.py
```

Open `results/benchmark-explorer.html` in a browser. Pick a study, run, and IVF configuration to compare recall and latency. Filter by predicate kind and target selectivity, inspect settings and fitted thresholds in **Run details**, and view archived plots in **Saved figures** when they are available.

If you opened `scripts/experiment_explorer.html`, follow its link to the generated explorer. If your editor's preview blocks JavaScript, open `results/benchmark-explorer.html` in Chrome or Firefox.

The explorer opens the recorded two-cutoff runs by default. It works offline and uses only Python's standard library. Rerun the command to pick up new results. Add `--include /path/to/experiment` for runs saved elsewhere, or pass `--include-archive` to browse earlier planners in studies labeled **Archive**.

## Run the smaller three-dataset pilot

Use Python 3.10 or newer on a platform with a Faiss CPU wheel.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[public-data]'
bash scripts/reproduce_pilot.sh
```

The pilot uses cosine distance on YFCC10M, YouTube-8M, and LAION-400M. The script reuses prepared NPZ files in `pilot/data/` and writes measurements to `pilot/results/`. Pass a different directory to prepare a fresh set of inputs and results. Preparing YouTube-8M shards requires `curl`.

## Implementation

`index.py` uses Faiss `IndexIVFFlat` to train centroids, assign rows to lists, and store full-precision vectors under their original row IDs. Exact pre-filtering selects matching rows and runs Faiss exact search on those vectors. IVF post-filtering uses Faiss to probe and scan the selected lists, then applies the predicate to the highest-ranked candidates. Both paths use cosine distance and Faiss’s ranking for tied scores. By default centroid training samples up to 256 rows per list. Filters support categorical equality, integer tag membership, inclusive numeric ranges with optional bounds, and conjunctions.

`attributes.py` keeps sparse categorical counts and configurable numeric histograms globally and per list. The range estimator interpolates within populated bins. For conjunctions it multiplies marginal probabilities within each scope. The local estimate is a size-weighted average of the probed lists. Local estimates can be inaccurate when attributes remain correlated inside a list or when a narrow range cuts through a coarse bin.

`planner.py` fits a global-only baseline and the proposed two-cutoff rule on validation queries for each IVF configuration. The proposed planner probes the nearest lists and estimates local selectivity. At or above the upper cutoff it uses IVF post-filtering. At or below the lower cutoff it uses exact pre-filtering. Between the cutoffs it estimates global selectivity and chooses IVF when the local estimate is at least as high as the global estimate. Both planners minimize mean validation latency subject to their recall floors. The benchmark charges for the work each planner performs, and the two-cutoff planner reuses the probed lists when it chooses IVF. [Editable two-cutoff flowchart](docs/Best_Planner.drawio)

| Method | Execution |
| --- | --- |
| `pre_exact` | Apply the predicate to the database metadata, score all matching rows, return the closest `k` |
| `ivf_post` | Probe `nprobe` lists, score all rows in those lists, keep the nearest `k × overfetch`, then apply the predicate |
| `global_adaptive` | Route between the two paths using the global estimate |
| `two_cutoff` | Route using two local cutoffs and a global comparison between them |

For an individual query, load the prepared YFCC dataset and choose its most frequent image tag as a predicate.

```python
from filtered_ann.attributes import Equality
from filtered_ann.datasets import load_dataset
from filtered_ann.index import IVFIndex

sample = load_dataset("pilot/data/yfcc.npz")
index = IVFIndex(sample.vectors, sample.attributes, nlist=32)
tags = sample.attributes.multilabel["tag"]
tag = tags.labels[tags.counts.argmax()].item()
predicate = (Equality("tag", tag),)
answer = index.post_filter(sample.queries[0], predicate, k=10, nprobe=4)
print(answer.ids, answer.distances)
```

`policies.json` contains the fitted thresholds and validation metrics. Load the proposed rule with `TwoCutoffPolicy(**record["two_cutoff"])`. Pass the local estimate to `policy.choose()`. A return value of `None` requests the global estimate for the middle interval. Supply both estimates on the second call. A policy with null cutoffs selects exact search immediately. The CLI sets the two-cutoff validation floor with `--two-cutoff-recall-floor` and uses the higher of that floor and `--target-recall` when fitting.

## Pilot datasets

| Family | Base rows | Query vectors | Dimensions | Filter attributes |
| --- | ---: | ---: | ---: | --- |
| YFCC10M | 30,000 | 200 | 192 | BigANN sparse tag memberships |
| YouTube-8M | 15,000 | 200 | 1,152 | Video labels, audio embedding norm, label count |
| LAION-400M | 30,000 | 200 | 512 | Native image metadata including license and CLIP similarity |

YFCC uses official BigANN query vectors and generates predicates from its base tags. YouTube-8M and LAION use seeded disjoint base and query samples from aligned source rows. Each export's `metadata.json` records the sampled prefix or shards and the preparation procedure. Workload prevalence and performance can change with sample composition, dataset size, and hardware.

Each prepared dataset is an `.npz` with dense `vectors` and `queries` matrices of the same dimensionality. Use `cat__FIELD` for scalar categories, `num__FIELD` for numeric metadata, and `tags__FIELD__indptr` and `tags__FIELD__indices` for sparse nonnegative integer labels. All metadata aligns with the base rows. Optional scalar keys are `name` and `provenance` (a JSON object encoded as a string). The loader accepts older archives with a `metric` key, and the benchmark records cosine in `metadata.json`. See `Dataset` and `save_dataset` in `filtered_ann/datasets.py` for the Python API.

## Evaluation outputs

The benchmark targets 50%, 10%, 1%, 0.1%, and 0.01% global selectivity using feasible metadata predicates, then reports actual global and realized local selectivity. Candidate strata whose nearest feasible predicate is outside a factor of two of the target are skipped and recorded in `metadata.json`. Each method receives the same held-out query vectors and predicates. Exact pre-filter results define the ground truth. Filtered Recall@K divides overlap by the number of available exact matches up to `k`. Empty ground truth is tracked separately.

| File | Contents |
| --- | --- |
| `query_trials.csv` | Recall, latency, chosen path, estimates, actual selectivities, result counts, and distance evaluations |
| `summary.csv` | Overall and selectivity-stratified recall, median and p95 latency, average planning time, and shortfall rates |
| `builds.csv` | Index and statistics build times, vector and IVF bytes, attribute bytes, and statistics bytes |
| `calibration.csv` | Validation measurements used for fitting |
| `policies.json` | Learned thresholds and validation results |
| `metadata.json` | Dataset provenance, split counts, configuration, software versions, and workload coverage |

Index memory reports the logical bytes for vectors, centroids, IDs, the Faiss direct map, list sizes, and metadata and statistics buffers. Allocation overhead, transient buffers, and process RSS are outside that measure. Exact pre-filtering temporarily retrieves the matching vectors. Latency includes planning and retrieval, while evaluation and CSV generation take place outside the timed query. See the [current presentation results](reference/two-cutoff/README.md) and the [original pilot archive](PILOT.md).

## Quick YFCC demo

On GitHub, open **Actions → Filtered ANN demo → Run workflow**. The workflow downloads 10,000 YFCC10M vectors and 20 official queries, runs all four methods with cosine distance, and publishes the summary and the `filtered-ann-demo-results` artifact.

To run the same benchmark locally after installing the project in your Python environment, use these commands from the repository root.

```bash
python scripts/prepare_public.py yfcc --vectors 10000 --queries 20 --output data/yfcc-demo.npz
python -m filtered_ann benchmark --data data/yfcc-demo.npz --output results/demo \
  --nlist 16 --nprobe 4 --repetitions 1 --queries-per-case 2
```
