# Archived presentation measurements for the original AND planner

The [two-cutoff presentation snapshot](../two-cutoff/README.md) contains the current planner and figures. This archive records the earlier three-condition AND planner.

These measurements use Faiss `IndexIVFFlat` with cosine distance for YFCC10M, YouTube-8M, and LAION-400M. The runs used an Intel Core i7-10700 CPU with one benchmark thread, Python 3.14.4, and the package versions in [the study constraints](../../scripts/proposal-study-constraints.txt).

- `results/pilot-size/` holds the original 15,000- or 30,000-vector subsets with a 100-candidate pool.
- `results/100k/` holds the matched 100,000-vector runs with a 100-candidate pool.
- `results/100k-overfetch50/` holds the same 100,000-vector inputs with a 500-candidate pool.

Each run includes the original summary, build measurements, policies, and run metadata. The two expanded runs also include the held-out fixed-IVF rows used by the shortfall and estimation figure. Those trial exports contain one row per case at 32 lists and four probes. The [full runner](../../scripts/reproduce_proposal_study.sh) regenerates complete trial and calibration logs from the public data.

Commit `f02ef2d` contains the original benchmark and plotting code for this archive.
