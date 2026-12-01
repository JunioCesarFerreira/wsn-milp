# 2026-11-30: Mobile v3 (entry-aggregated) formulation

## Question

The [previous experiment](../2026-11-30-mobile-formulations/README.md) showed that
the full horizon (T60) stays open for every solver with v1 and v2, and that model size
is the bottleneck. v3 ([mobile.md](../../docs/models/mobile.md#v3-entry-aggregated-formulation))
represents the time-invariant fixed network only once, with flow aggregated by entry
node. It is exact when capacity cannot bind, which is the case for `problem2`. Does
v3 make the full horizon solvable, and with which commodity structure?

## Protocol

Same as the previous experiment: same instance, horizons, solver versions, settings
(300 s, gap $10^{-4}$) and host. Runs were sequential.

| Case | Commodity structure |
|---|---|
| `v3` | one flow per entry node, `entry_commodities=true` |
| `v3single` | a single aggregated flow, `entry_commodities=false` (now the v3 default) |

The full configuration is in [`config.json`](config.json) and the raw data in
[`results.csv`](results.csv). Reproduce with:

```bash
python -m wsnmilp.experiment experiments/2026-11-30-mobile-v3-entry-aggregation/config.json
```

## Results

Objective and bound are in units of $10^6$. Rows marked † come from the
[previous experiment](../2026-11-30-mobile-formulations/README.md) and are repeated
here for comparison. Gap is (best − bound) / best for every solver; SCIP values were
recomputed on 2026-12-01 (SCIP's own gap divides by the bound).

### Model size (T60)

| | v1 | v2 | v3 | v3single |
|---|---:|---:|---:|---:|
| variables | 37,364 | 116,272 | 18,772 | **2,723** |
| binaries | 18,712 | 60 | 60 | 60 |
| constraints | 57,319 | 254,342 | 55,322 | **3,779** |

### T6 (6 slots), optimum 16.232 (16 motes)

| Case | Gurobi | HiGHS | SCIP |
|---|---|---|---|
| v1 † | optimal, 22.9 s | gap 17.5% | gap 15.4% |
| v2 † | optimal, 48.0 s | optimal, 170.1 s | gap 7.2% |
| v3 | gap 7.5% | gap 22.2% | gap 24.0% |
| **v3single** | **optimal, 8.2 s** | **optimal, 147.2 s** | **optimal, 88.5 s** |

### T60 (full horizon)

| Case | Solver | Status | Best | Bound | Gap | Time (s) | Motes |
|---|---|---|---:|---:|---:|---:|---:|
| v1 † | Gurobi | time limit | 23.088 | 20.252 | 12.3% | 300 | 21 |
| v2 † | Gurobi | time limit | 23.118 | 20.601 | 10.9% | 300 | 21 |
| v3 | Gurobi | time limit | 23.088 | 19.965 | 13.5% | 300 | 21 |
| **v3single** | **Gurobi** | **optimal** | **23.088** | **23.088** | **0** | **84.5** | **21** |
| v1 † | HiGHS | time limit | 25.939 | 17.028 | 34.4% | 300 | 24 |
| v3 | HiGHS | time limit | 26.114 | 18.268 | 30.0% | 300 | 24 |
| v3single | HiGHS | time limit | **23.088** | 18.239 | 21.0% | 300 | 21 |
| v1 † | SCIP | time limit | 28.109 | 17.606 | 37.4% | 300 | 26 |
| v3 | SCIP | time limit | 24.624 | 18.170 | 26.2% | 300 | 22 |
| v3single | SCIP | time limit | 23.187 | 19.572 | 15.6% | 300 | 21 |

## Conclusions

1. **The full horizon of `problem2` is solved for the first time.** The certified
   optimum, under the weighted objective with $w=10^6$, is **23,088,319.27**: 21 motes
   and energy 2,088,319.27. Gurobi with v3single proves it in 84.5 s. This also shows
   that the v1 incumbent from the previous experiment was already optimal; v1 could
   not prove it.
2. **The smallest model wins, despite having the weakest relaxation.** v3single
   has 14× fewer variables than v1 and 43× fewer than v2. Its LP is weak (big-M =
   total demand), but the solvers process many more nodes and their cuts close the
   gap. Splitting the flow per entry node (v3) strengthens the LP but brings the size
   back to v1 levels. It never solves anything in 300 s, and on Gurobi it is behind
   v1/v2 at both horizons.
3. **The open-source solvers become usable.** With v3single, SCIP solves T6 for
   the first time (88.5 s), and HiGHS solves it slightly faster than with v2. On T60,
   HiGHS already finds the optimal solution within 300 s and SCIP comes within 0.5% of
   it, although neither proves optimality.
4. **Recommendation.** Use `variant=v3` (single commodity) whenever capacity cannot
   bind; the builder checks this and refuses otherwise. Use v2 when capacity can bind.
   Whether v3 should become the default is left to [D-011](../../docs/decisions.md#d-011).

## Next steps

- **Stronger but still small relaxations for v3single.** Candidates:
  - per-entry flows restricted to arcs that can lie on a shortest path;
  - cut-set / connectivity inequalities on $y$;
  - Benders on the single-commodity flow.
- **Scalability.** Larger instances (more candidates, mobiles, longer horizons)
  generated synthetically.
- **Objective.** Solve with `objective=lexicographic` now that T60 is tractable, to
  separate the mote/energy trade-off ([D-012](../../docs/decisions.md#d-012)).
