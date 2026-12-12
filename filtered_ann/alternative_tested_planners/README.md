# Alternative tested planners

[`routing_rules.py`](routing_rules.py) shows the decision step of each earlier planner. Each function takes selectivity estimates and cutoffs and returns `pre_exact` or `ivf_post`. The local-first two-cutoff rule returns `None` inside its band to request the global estimate. The [final planner](../planner.py) and the [paper benchmark](../benchmark.py) use global-first staged routing for the proposed method.

`G` is global selectivity, `L` is selectivity over the probed lists, and `E` is the expected number of matches in those lists.

| Planner | When it uses IVF post-filtering | Evaluation |
| --- | --- | --- |
| Original AND | `G`, `L`, and `E` all meet their cutoffs | Final timing comparison |
| Local-first two-cutoff | `L` meets the upper cutoff, or `L` is strictly inside the band and `L >= G` | Final timing comparison |
| Local override | `E` meets its cutoff and either `L` meets the higher override cutoff or both `G` and `L` meet their ordinary cutoffs | Final timing comparison |
| Local-only | `L` and `E` meet their cutoffs | Earlier timing comparison |
| Selectivity gap | `L` and `E` meet their cutoffs and `L - G` meets a minimum gap | Cross-validation and held-out replay |
| Selectivity ratio | `L` and `E` meet their cutoffs and `L` is at least a fitted multiple of `max(G, 0.000001)` | Cross-validation and held-out replay |

The proposed 20%/80% flowchart was one replayed configuration of the local-first two-cutoff rule. The timed version fitted its cutoffs on validation queries. In the 12-setting timing comparison, the original AND rule met the 90% mean Recall@10 target in 8 settings. Two-cutoff and local override each met it in all 12, as did staged routing.

The original fitters for the AND and two-cutoff rules are available in Git history with `git show 56fb17e:filtered_ann/planner.py` and `git show 5444257:filtered_ann/planner.py`, respectively. The older timing comparison is summarized in `2575455:reference/staged-planner/README.md`. [Final paper results](../../results/README.md)
