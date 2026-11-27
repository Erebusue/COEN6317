# TechTurtles filtered ANN search

This project implements the COEN6317 proposal, *Attribute Distribution-Aware Adaptive Execution for Filtered ANN Search*. It tests whether selectivity in the lists nearest to a query can improve the choice between exact pre-filtering and approximate IVF post-filtering.

## Get started

Once this workflow is on your GitHub repository’s default branch, open **Actions → Filtered ANN demo → Run workflow**. When the run finishes, open its summary to see recall and latency for all four methods. Download `filtered-ann-demo-results` for the CSV and JSON files. The demo uses synthetic data.

### Run locally

Use Python 3.10 or newer on a platform with a Faiss CPU wheel.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

filtered-ann synthetic --output data/correlated.npz --vectors 30000 --queries 200
filtered-ann benchmark --data data/correlated.npz --output results/correlated \
  --nlist 32 64 --nprobe 4 16 --queries-per-case 20
```

For the complete public-data pilot, install the data preparation dependencies and run the script from the project directory. Use a fresh directory to prepare the datasets again. The script reuses prepared NPZ files in an existing directory and reruns the measurements. It uses `curl` to fetch the YouTube-8M shards.

```bash
python -m pip install -e '.[public-data]'
bash scripts/reproduce_pilot.sh
```

## Implementation

`index.py` uses Faiss to train centroids and assign vectors to lists. The Python implementation stores full-precision vectors contiguously by list and implements exact pre-filtering, IVF candidate scoring, top-k, and result filtering. The supported metrics are squared Euclidean and cosine distance. By default centroid training samples up to 256 rows per list. Filters support categorical equality, integer tag membership, inclusive numeric ranges with optional bounds, and conjunctions.

`attributes.py` keeps sparse categorical counts and configurable numeric histograms globally and per list. The range estimator interpolates within populated bins. For conjunctions it multiplies marginal probabilities within each scope. The local estimate is a size-weighted average of the probed lists. Local estimates can be inaccurate when attributes remain correlated inside a list or when a narrow range cuts through a coarse bin.

`planner.py` fits two rules independently on validation queries for each index configuration. The global rule uses a threshold on estimated global selectivity. The local rule also considers estimated local selectivity and the expected number of matches across the probed lists. Each fits the fastest rule by mean validation latency subject to a mean validation Recall@K target. The exact path is always available. The benchmark times centroid probing and selectivity estimation when the selected method performs them. The local method reuses the chosen list IDs when it routes to post-filtering.

| Method | Execution |
| --- | --- |
| `pre_exact` | Apply the predicate to the database metadata, score all matching rows, return the closest `k` |
| `ivf_post` | Probe `nprobe` lists, score all rows in those lists, keep the nearest `k × overfetch`, then apply the predicate |
| `global_adaptive` | Route between the two paths using the global estimate |
| `local_adaptive` | Route using the global and query-local estimates |

For an individual query, load a prepared dataset and construct a predicate for its metadata. This example uses the synthetic dataset from the quick start.

```python
from filtered_ann.attributes import Equality, Range
from filtered_ann.datasets import load_dataset
from filtered_ann.index import IVFIndex

sample = load_dataset("data/correlated.npz")
index = IVFIndex(sample.vectors, sample.attributes, nlist=32, metric=sample.metric)
predicate = (Equality("category", 0), Range("score", low=0.1, high=0.3))
answer = index.post_filter(sample.queries[0], predicate, k=10, nprobe=4)
print(answer.ids, answer.distances)
```

`policies.json` contains the fitted thresholds and their validation metrics. A saved local policy can be instantiated with `RoutingPolicy(**record["local_adaptive"])`. Supply `estimate_global(predicate)`, `estimate_local(predicate, lists)`, and local selectivity times `index.list_sizes[lists].sum()` to `policy.choose()`. Then call `pre_filter` or `post_filter`, passing `lists=lists` to reuse the probe in the latter.

## Pilot datasets

| Family | Base rows | Query vectors | Dimensions | Filter attributes |
| --- | ---: | ---: | ---: | --- |
| YFCC10M | 30,000 | 200 | 192 | BigANN sparse tag memberships |
| YouTube-8M | 15,000 | 200 | 1,152 | Video labels, audio embedding norm, label count |
| LAION-400M | 30,000 | 200 | 512 | Native image metadata including license and CLIP similarity |
| GloVe-50 | 10,000 | 140 | 50 | Word length, word initial, source vocabulary rank |
| Cohere Wikipedia multilingual | 10,000 | 140 | 1,024 | Language and chunk length |

YFCC uses official BigANN query vectors, with predicates generated from the subset's base metadata. The other public datasets use seeded disjoint base and query samples from aligned source rows. GloVe and Cohere were added because the course brief lists five required families in its dataset section and three in its final-report section. The synthetic controls preserve the vectors and joint metadata distribution and shuffle metadata rows to break the link with vector clusters. They do not count toward the five public families.

The pilot uses small source prefixes or selected shards. Each export's `metadata.json` records its source and sampling procedure. GloVe's attributes are derived from vocabulary entries, and Cohere pools selected languages. Workload prevalence and performance can change with the sample composition, dataset size, and hardware.

For custom data, create an `.npz` with dense `vectors` and `queries` matrices of the same dimensionality. Use `cat__FIELD` for scalar categories, `num__FIELD` for numeric metadata, and `tags__FIELD__indptr` and `tags__FIELD__indices` for sparse nonnegative integer labels. All metadata aligns with the base rows. Optional scalar keys are `name`, `metric` (`l2` or `cosine`), and `provenance` (a JSON object encoded as a string). See `Dataset` and `save_dataset` in `filtered_ann/datasets.py` for the Python API.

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

Index memory reports retained array storage and sparse buffers. Python object overhead, transient memory, and process RSS are outside that measure. Latency includes planning and retrieval, while evaluation and CSV generation take place outside the timed query. See `PILOT.md` for the measured results from the included run.
