# Code walkthrough

[Editable system architecture](Staged_Architecture.drawio) · [Editable staged planner flowchart](Staged_Planner.drawio)

## Follow one query

1. [`datasets.py`](../filtered_ann/datasets.py) loads aligned vectors and metadata from an NPZ file. [`workload.py`](../filtered_ann/workload.py) pairs query vectors and feasible filters, keeping validation and test query IDs disjoint.
2. [`IVFIndex.__init__`](../filtered_ann/index.py) normalizes the base vectors for cosine similarity and asks Faiss `IndexIVFFlat` to train centroids and assign vectors. It reads which list owns each row. [`AttributeStatistics`](../filtered_ann/attributes.py) then builds database-wide and per-list categorical counts and numeric histograms.
3. [`run_benchmark`](../filtered_ann/benchmark.py) measures both search paths, estimator overhead, and fixed IVF recall on validation queries. [`fit_global` and `fit_staged`](../filtered_ann/planner.py) pick the thresholds that minimize mean validation latency subject to their respective recall floors.
4. [`_measure_trial`](../filtered_ann/benchmark.py) runs the selected method. Staged computes global selectivity. Below the lower cutoff it takes exact pre-filtering. At or above the upper cutoff it takes IVF post-filtering. Inside the band it probes the nearest lists and uses IVF only if local selectivity and the expected number of matches both clear their cutoffs. Expected matches equal local selectivity times the number of vectors in the probed lists. The IVF path reuses any probe IDs already obtained.
5. [`pre_filter` and `post_filter`](../filtered_ann/index.py) run the searches. Exact pre-filtering identifies every matching metadata row and asks Faiss to rank those vectors. IVF post-filtering asks Faiss for one shortlist across all probed lists, then filters the shortlist and keeps up to `k` matches. The shortlist is capped at `k × overfetch`.
6. [`_evaluate_query` and `_summarize`](../filtered_ann/benchmark.py) time all four methods on matched held-out cases, compare answers with exact pre-filtering, and summarize the recorded trials. [`plot_staged_results.py`](../scripts/plot_staged_results.py) uses those summaries to draw Figures 08 and 09.

## Where to make changes

| To change | Start here |
| --- | --- |
| Staged routing rule or how thresholds are selected | [`planner.py`](../filtered_ann/planner.py) and the execution branch in [`benchmark.py`](../filtered_ann/benchmark.py) |
| Selectivity estimation or summary storage | [`attributes.py`](../filtered_ann/attributes.py) |
| IVF setup, exact search, or shortlist handling | [`index.py`](../filtered_ann/index.py) |
| Predicates or validation and test sampling | [`workload.py`](../filtered_ann/workload.py) |
| Experiment defaults or command-line options | [`BenchmarkConfig`](../filtered_ann/benchmark.py) and [`__main__.py`](../filtered_ann/__main__.py) |
| Input and result checks | [`value_errors.py`](../filtered_ann/value_errors.py) |

The [alternative tested planners](../filtered_ann/alternative_tested_planners/README.md) show the earlier routing rules and how each one was evaluated.

The global-only threshold planner is a baseline. It shares the same estimators and search paths so the comparison isolates the value and cost of checking local selectivity. The three baselines are `pre_exact`, `ivf_post`, and `global_adaptive`.

For conjunctions, the selectivity estimator multiplies marginal probabilities within each scope, which can miss correlations. The local estimate is weighted by the sizes of the probed lists. Narrow numeric ranges can also be sensitive to histogram bin width.
