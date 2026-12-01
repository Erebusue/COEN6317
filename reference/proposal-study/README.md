# Recorded presentation measurements

These measurements use Faiss `IndexIVFFlat` with cosine distance for YFCC10M, YouTube-8M, and LAION-400M. The runs used an Intel Core i7-10700 CPU with one benchmark thread, Python 3.14.4, and the package versions in [the study constraints](../../scripts/proposal-study-constraints.txt).

- `results/pilot-size/` holds the original 15,000- or 30,000-vector subsets with a 100-candidate pool.
- `results/100k/` holds the matched 100,000-vector runs with a 100-candidate pool.
- `results/100k-overfetch50/` holds the same 100,000-vector inputs with a 500-candidate pool.

Each run includes the original summary, build measurements, policies, and run metadata. The two expanded runs also include the held-out fixed-IVF rows used by the shortfall and estimation figure. Those trial exports contain one row per case at 32 lists and four probes. The [full runner](../../scripts/reproduce_proposal_study.sh) regenerates complete trial and calibration logs from the public data.

After installing the study environment described in the [project README](../../README.md#reproduce-the-presentation-results), run the following from the repository root.

```bash
python scripts/plot_proposal_results.py reference/proposal-study \
  --output-dir results/presentation-reference
```
