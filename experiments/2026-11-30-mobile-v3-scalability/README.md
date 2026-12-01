# 2026-11-30: Scalability of mobile v3

## Question

v3 (single commodity) solves `problem2` with T60 in 85 s on Gurobi
([experiment](../2026-11-30-mobile-v3-entry-aggregation/README.md)). How far does
it scale with the number of candidates and of mobiles, and with which solver?

## Protocol

- **Instances:** 9 synthetic instances in
  [`instances/mobile/synthetic/`](../../instances/mobile/synthetic/), produced by
  `python -m wsnmilp generate mobile` with seed 1
  ([generator](../../docs/input-format.md#synthetic-instances)):
  - candidates $N\in\{60,120,240\}$, at the density of `problem2`, so the region
    grows with $N$ (side 290, 411 and 581);
  - mobiles $|\mathcal M|\in\{7,14,28\}$;
  - horizon $T=60$ (all slots), $R_{\text{com}}=50$.
- **Model:** v3 single commodity, weighted objective ($w=10^6$), $C_0=100$.
  Capacity is not part of this study. With the default $C_0=10$, an arc carries at
  most $8.1$, which is less than 14 or 28 mobiles; v3 would refuse the instance, and
  v2 would be needed. $C_0=100$ makes capacity non-binding, so every instance is
  the uncapacitated problem that v3 solves exactly.
- **Solvers, settings, host:** Gurobi 13.0.3, HiGHS 1.16.0, SCIP 6.3.0; 300 s,
  gap target $10^{-4}$; 16 logical CPUs, one run at a time.
- **Gap:** (best − bound) / best for every solver.
- **Reproduce:**

  ```bash
  python -m wsnmilp.experiment experiments/2026-11-30-mobile-v3-scalability/config.json
  ```

## Results

### Model size

| Instance | variables | binaries | constraints | build (s) |
|---|---:|---:|---:|---:|
| `problem2` (reference) | 2,723 | 60 | 3,779 | 0.4 |
| c60-m7 | 2,774 | 60 | 3,687 | 0.5–1.0 |
| c60-m14 | 5,102 | 60 | 6,650 | 0.5 |
| c60-m28 | 9,957 | 60 | 12,767 | 0.7–2.4 |
| c120-m7 | 3,087 | 120 | 4,377 | 1.5–5.3 |
| c120-m14 | 5,523 | 120 | 7,525 | 1.5–1.9 |
| c120-m28 | 10,221 | 120 | 13,681 | 1.8–2.2 |
| c240-m7 | 3,745 | 240 | 5,556 | 5.1–5.3 |
| c240-m14 | 6,183 | 240 | 8,784 | 5.3–13.8 |
| c240-m28 | 11,131 | 240 | 15,328 | 5.8–7.3 |

Size grows with the number of mobiles, through the entry variables, and only
slightly with $N$. Build time is Python preprocessing; the ranges are over the
three runs.

### Status after 300 s

Cells show either "optimal, time" or "gap (motes in the best solution)".

| Instance | Gurobi | HiGHS | SCIP |
|---|---|---|---|
| c60-m7 | **optimal, 61 s** (15) | 21.8% (15) | 10.9% (15) |
| c60-m14 | **optimal, 135 s** (18) | 24.4% (18) | 19.5% (18) |
| c60-m28 | **optimal, 276 s** (21) | 25.6% (23) | 29.4% (24) |
| c120-m7 | **optimal, 127 s** (26) | 23.8% (26) | 20.7% (27) |
| c120-m14 | 9.6% (35) | 32.5% (37) | 38.3% (43) |
| c120-m28 | 15.8% (42) | 37.9% (50) | 41.8% (54) |
| c240-m7 | 19.5% (46) | 41.9% (54) | 50.1% (63) |
| c240-m14 | 23.4% (67) | 56.9% (97) | 50.8% (90) |
| c240-m28 | 26.2% (79) | 49.0% (87) | 61.6% (141) |

### Best objective and bound (units of $10^6$)

| Instance | Gurobi best / bound | HiGHS best / bound | SCIP best / bound |
|---|---|---|---|
| c60-m7 | 16.939 / 16.939 | 16.939 / 13.248 | 16.940 / 15.088 |
| c60-m14 | 21.617 / 21.617 | 21.617 / 16.351 | 22.362 / 18.002 |
| c60-m28 | 27.658 / 27.658 | 30.545 / 22.726 | 31.944 / 22.561 |
| c120-m7 | 28.081 / 28.081 | 28.428 / 21.665 | 29.739 / 23.575 |
| c120-m14 | 39.512 / 35.733 | 41.334 / 27.906 | 49.281 / 30.394 |
| c120-m28 | 52.232 / 43.986 | 58.826 / 36.514 | 66.329 / 38.627 |
| c240-m7 | 49.664 / 39.994 | 57.811 / 33.596 | 71.723 / 35.778 |
| c240-m14 | 74.799 / 57.268 | 108.970 / 46.942 | 99.934 / 49.145 |
| c240-m28 | 94.515 / 69.786 | 119.168 / 60.749 | 161.048 / 61.836 |

## Conclusions

1. **The generator is calibrated.** c60-m7 has the size of `problem2` and Gurobi
   solves it in 61 s (`problem2`: 85 s).
2. **Gurobi's practical limit in 300 s is about 60 candidates × 28 mobiles, or
   120 candidates × 7 mobiles.** On 60 candidates, solve time roughly doubles each
   time the number of mobiles doubles (61 → 135 → 276 s). Going from 60 to 120
   candidates with 7 mobiles also doubles it (61 → 127 s). Every instance with
   240 candidates stays open, with gaps of 19–26%.
3. **The limit is combinatorial, not size.** The largest model has 11k variables
   and 15k rows. What grows is the gap between
   LP bound and optimum. c240-m7 (3.7k variables, 240 binaries) ends with a 19.5% gap
   while c60-m28 (10k variables, 60 binaries) is solved. The weak bound of the
   single-commodity flow (big-M = total demand) is the bottleneck, as anticipated in
   the [roadmap](../../docs/roadmap.md).
4. **HiGHS and SCIP solve none of the 9 instances in 300 s.** On the two smallest
   ones, HiGHS finds Gurobi's optimal solution, and SCIP comes within 0.004% on
   c60-m7. Beyond that, their best solutions are much worse: 97 and 90 motes against
   67 on c240-m14. Their bounds are 11–24% below Gurobi's.
5. **With more mobiles, energy weighs more.** Energy reaches $15.5\times10^6$ in the
   best c240-m28 solution, 15 motes' worth at $w=10^6$. On large instances the
   weighted objective is a real trade-off, not a lexicographic priority
   ([D-012](../../docs/decisions.md#d-012)).

## Limitations

- One seed per size. Times on other instances of the same size can differ
  substantially.
- One time limit (300 s). Gaps at 300 s do not predict time to optimality.
- Uncapacitated problem only ($C_0=100$).
- The workstation was not otherwise idle.

## Next steps

- **A stronger relaxation that stays small** (roadmap): cut-set inequalities on $y$,
  or Benders on the flow. The c120/c240 instances are the test set.
- **Better incumbents for the open-source solvers**: a constructive heuristic
  (shortest-path tree from the sink over the mobile entry points) given as a MIP
  start.
- More seeds per size before drawing a curve.
