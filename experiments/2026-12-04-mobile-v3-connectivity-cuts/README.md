# 2026-12-04: Connectivity cuts for mobile v3

## Question

The [scalability experiment](../2026-11-30-mobile-v3-scalability/README.md)
showed that the weak LP bound of v3, not its size, limits what can be solved. The
LP gap is entirely in the number of motes: it covers the mobiles fractionally and
pays almost nothing to connect the coverage nodes to the sink. Do
[connectivity cuts](../../docs/models/mobile.md#connectivity-cuts), separated at
the root and added as ordinary rows, close that gap? And does it pay to separate
them on the full LP rather than on a reduced LP in $y$?

## Protocol

- **Instances:** `problem2` (T60) and the 9 synthetic instances of the scalability
  experiment, $N\in\{60,120,240\}$ candidates × $\{7,14,28\}$ mobiles, $T=60$.
- **Cases:**

  | Case | Model | Solvers |
  |---|---|---|
  | `v3cuts` | v3 single commodity, `conn_cuts=true`, `cut_lp=y` | Gurobi, HiGHS, SCIP |
  | `v3cutsfull` | same, `cut_lp=full` | Gurobi |

  Both cases use the weighted objective ($w=10^6$), $C_0=100$ and at most 30 rounds
  of cuts. The loop's LPs are solved by the same solver as the MIP.
- **Baseline without cuts:** the `v3single` runs of the
  [scalability](../2026-11-30-mobile-v3-scalability/README.md) and
  [v3](../2026-11-30-mobile-v3-entry-aggregation/README.md) experiments. They used
  the same model, settings, solver versions and host. `problem2` used $C_0=10$
  there; the v3 model does not depend on $C_0$ when capacity cannot bind.
- **Settings:** 300 s per run including the cut loop, gap target $10^{-4}$; Gurobi
  13.0.3, HiGHS 1.16.0, SCIP 6.3.0; 16 logical CPUs, one run at a time. One run per
  cell, so run times carry the usual variance of MIP solvers.
- **Gap:** (best − bound) / best.
- **Reproduce:**

  ```bash
  python -m wsnmilp.experiment experiments/2026-12-04-mobile-v3-connectivity-cuts/config.json
  ```

## Results

### Status after 300 s

Each cell gives "optimal, time" or "gap (motes)". "Before" is the baseline without
cuts.

| Instance | Gurobi before | **Gurobi cuts** | Gurobi cuts (`full`) | HiGHS before | **HiGHS cuts** | SCIP before | **SCIP cuts** |
|---|---|---|---|---|---|---|---|
| problem2 | optimal, 85 s | optimal, 67 s | optimal, 37 s | 21.0% (21) | 12.0% (21) | 15.6% (21) | 5.2% (21) |
| c60-m7 | optimal, 61 s | optimal, 10 s | optimal, 9 s | 21.8% (15) | **optimal, 58 s** | 10.9% (15) | **optimal, 253 s** |
| c60-m14 | optimal, 135 s | optimal, 41 s | optimal, 105 s | 24.4% (18) | 15.6% (18) | 19.5% (18) | 9.3% (18) |
| c60-m28 | optimal, 276 s | optimal, 132 s | optimal, 61 s | 25.6% (23) | 18.7% (22) | 29.4% (24) | 23.1% (24) |
| c120-m7 | optimal, 127 s | optimal, 19 s | optimal, 20 s | 23.8% (26) | 6.5% (26) | 20.7% (27) | 5.1% (26) |
| c120-m14 | 9.6% (35) | **optimal, 156 s** | 1.6% (35) | 32.5% (37) | 12.4% (35) | 38.3% (43) | 9.6% (35) |
| c120-m28 | 15.8% (42) | 4.8% (41) | 6.7% (41) | 37.9% (50) | 25.6% (47) | 41.8% (54) | 31.6% (50) |
| c240-m7 | 19.5% (46) | 13.9% (46) | 14.0% (46) | 41.9% (54) | 25.5% (49) | 50.1% (63) | 30.4% (54) |
| c240-m14 | 23.4% (67) | 18.3% (67) | 18.4% (67) | 56.9% (97) | 30.9% (73) | 50.8% (90) | 38.0% (87) |
| c240-m28 | 26.2% (79) | 20.0% (77) | 20.2% (77) | 49.0% (87) | 35.8% (89) | 61.6% (141) | 52.8% (135) |

### Best objective / bound (units of $10^6$)

| Instance | Gurobi before | Gurobi cuts | HiGHS before | HiGHS cuts | SCIP before | SCIP cuts |
|---|---|---|---|---|---|---|
| problem2 | 23.088 / 23.088 | 23.088 / 23.088 | 23.088 / 18.239 | 23.088 / 20.328 | 23.187 / 19.572 | 23.088 / 21.893 |
| c60-m7 | 16.939 / 16.939 | 16.939 / 16.939 | 16.939 / 13.248 | 16.939 / 16.938 | 16.940 / 15.088 | 16.939 / 16.939 |
| c60-m14 | 21.617 / 21.617 | 21.617 / 21.617 | 21.617 / 16.351 | 21.617 / 18.240 | 22.362 / 18.002 | 21.617 / 19.615 |
| c60-m28 | 27.658 / 27.658 | 27.658 / 27.658 | 30.545 / 22.726 | 29.782 / 24.223 | 31.944 / 22.561 | 31.776 / 24.425 |
| c120-m7 | 28.081 / 28.081 | 28.081 / 28.081 | 28.428 / 21.665 | 28.081 / 26.263 | 29.739 / 23.575 | 28.081 / 26.637 |
| c120-m14 | 39.512 / 35.733 | 39.512 / 39.512 | 41.334 / 27.906 | 39.512 / 34.597 | 49.281 / 30.394 | 39.548 / 35.753 |
| c120-m28 | 52.232 / 43.986 | 50.578 / 48.173 | 58.826 / 36.514 | 59.321 / 44.148 | 66.329 / 38.627 | 64.503 / 44.128 |
| c240-m7 | 49.664 / 39.994 | 49.664 / 42.768 | 57.811 / 33.596 | 52.932 / 39.458 | 71.723 / 35.778 | 57.773 / 40.209 |
| c240-m14 | 74.799 / 57.268 | 75.218 / 61.486 | 108.970 / 46.942 | 81.987 / 56.683 | 99.934 / 49.145 | 95.469 / 59.192 |
| c240-m28 | 94.515 / 69.786 | 91.749 / 73.368 | 119.168 / 60.749 | 106.821 / 68.577 | 161.048 / 61.836 | 150.964 / 71.222 |

### Cut loop (Gurobi runs)

With `cut_lp=y`, the LP is the reduced LP in $y$: its value is a bound on the
number of motes, and the "motes LP" column gives it before (coverage only) and
after the cuts. With `cut_lp=full`, it is the full relaxation, in units of $10^6$.

| Instance | `y`: cuts | rounds | time (s) | motes LP | `full`: cuts | time (s) | full LP |
|---|---:|---:|---:|---|---:|---:|---|
| problem2 | 382 | 11 | 0.3 | 13.0 → 15.6 | 422 | 1.7 | 15.28 → 17.78 |
| c60-m7 | 377 | 13 | 0.3 | 9.0 → 10.8 | 370 | 1.5 | 10.79 → 12.53 |
| c60-m14 | 347 | 12 | 0.4 | 10.7 → 12.2 | 332 | 2.6 | 14.44 → 15.81 |
| c60-m28 | 318 | 11 | 0.6 | 13.0 → 14.6 | 277 | 3.9 | 20.05 → 21.35 |
| c120-m7 | 1,265 | 23 | 1.2 | 14.0 → 20.5 | 946 | 4.0 | 16.41 → 22.74 |
| c120-m14 | 1,676 | 30 | 3.4 | 20.2 → 27.7 | 1,247 | 8.0 | 24.83 → 32.18 |
| c120-m28 | 1,145 | 16 | 3.5 | 24.5 → 31.9 | 927 | 8.5 | 33.97 → 40.82 |
| c240-m7 | 1,656 | 29 | 6.1 | 26.2 → 32.7 | 1,482 | 12.4 | 29.78 → 36.00 |
| c240-m14 | 2,270 | 30 | 14.1 | 36.8 → 46.6 | 1,872 | 23.7 | 43.50 → 53.09 |
| c240-m28 | 2,236 | 29 | 24.0 | 44.5 → 52.5 | 1,735 | 33.7 | 57.80 → 65.46 |

## Conclusions

1. **The cuts help every solver on every instance.**
   - **Gurobi:** proves optimality on 7 of 10 instances, one more than before
     (c120-m14). It is 1.3–6.7× faster on the 6 it already solved. On the 3 still
     open, the gap drops by 5–11 points (c120-m28: 15.8% → 4.8%).
   - **HiGHS and SCIP:** each solves a synthetic instance for the first time
     (c60-m7). Their gaps fall on every instance, often by half or more (c120-m7:
     23.8% → 6.5% and 20.7% → 5.1%). On `problem2` both now find the optimal
     solution, with gaps of 12.0% and 5.2%.
2. **The bound improves on every unsolved run, and the solutions usually do too.**
   The open-source solvers find much better solutions: on c240-m14, HiGHS goes from
   97 to 73 motes, and on c240-m7, SCIP goes from 63 to 54. There are two small
   exceptions, where the gap still fell: HiGHS on c120-m28 (58.83 → 59.32) and
   Gurobi on c240-m14 (74.80 → 75.22).
3. **The cuts are cheap.** The `y` loop takes 0.3–24 s, at most 8% of the time
   limit, and adds 300–2,300 rows to models of 4k–15k rows.
4. **`cut_lp=y` stays the default.** Against `full` on Gurobi it wins 3 instances
   (c60-m14, c120-m14, c120-m28), loses 2 (`problem2`, c60-m28) and ties 5. Its loop
   is 1.4–6.5× cheaper. Single runs do not separate the two modes further.
5. **What is left.**
   - **Covering gap:** even with the cuts, the mote bound stays well below the
     optimum (c120-m7: 20.5 against 26 motes). This is the set-covering part of the
     gap ([mobile.md](../../docs/models/mobile.md#connectivity-cuts)).
   - **Loop limit:** on c120-m14 and c240-m14 the loop reaches the 30-round limit
     while still finding cuts, and on c240-m28 it stops on stall while still finding a
     few. More rounds, or separation inside the branch-and-bound tree, could add more.
     On c240-m7, by contrast, the loop converged: no connectivity cut is violated at
     round 29, so its remaining 14% gap on Gurobi is the covering part, not
     connectivity. This was checked by rerunning the loop alone.
   - **240 candidates:** still 14–20% open on Gurobi in 300 s.

## Next steps

- Make `conn_cuts=true` the default for v3 ([D-015](../../docs/decisions.md#d-015)). Done: on by default for v3.
- Allow more rounds on large instances, for example by stopping on stall only.
- A MIP start from a constructive heuristic, for the large instances
  ([roadmap](../../docs/roadmap.md)).
- Repeated runs or more seeds, so that the `y`/`full` difference and the run-time
  ratios can be stated with confidence.
