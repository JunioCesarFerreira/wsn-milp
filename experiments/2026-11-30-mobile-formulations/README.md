# 2026-11-30: Mobile model, v1 vs v2 formulations across solvers

## Question

Does the strengthened mobile formulation v2 (no arc binaries, flow split per mobile,
coverage cuts; see [mobile.md](../../docs/models/mobile.md#v2-strengthened-formulation))
make the problem easier to solve than the reference v1? Does it make the open-source
solvers usable?

## Protocol

- **Instance:** [`instances/mobile/problem2.json`](../../instances/mobile/problem2.json)
  (60 candidates, 7 mobiles, horizon $T=60$).
- **Horizons:**
  - **T6:** temporal sampling `slot_stride=10`, i.e. 6 of the 60 slots.
  - **T60:** the full horizon.
- **Cases:**

  | Case | Variant | Coverage cuts |
  |---|---|---|
  | `v1` | v1 | n/a |
  | `v2nocuts` | v2 | off |
  | `v2` | v2 | on |

- **Model parameters:** default for both variants (`objective=weighted`,
  $w=10^6$, $C_0=10$, $k_{\text{decay}}=0.1$, $B=1$).
- **Solvers:** Gurobi 13.0.3, HiGHS 1.16.0 (`highspy`), SCIP via `pyscipopt` 6.3.0.
- **Solver settings:** time limit 300 s, relative gap target $10^{-4}$, default
  threads and all other settings at their defaults.
- **Host:** Intel Core i7-13620H (16 logical CPUs), 32 GB RAM, Linux 6.13, Python
  3.13.5. One run at a time, on a workstation that was not otherwise idle.
- **Reproduce:**

  ```bash
  python -m wsnmilp.experiment experiments/2026-11-30-mobile-formulations/config.json
  ```

  The full configuration is in [`config.json`](config.json) and the raw data in
  [`results.csv`](results.csv).

## Results

Objective and bound are in units of $10^6$ (weighted objective
$10^6\cdot\#\text{motes}+\text{energy}$). "Motes" is the number of installed
motes in the best solution found. Gap is (best − bound) / best for every solver.
SCIP's own gap divides by the bound instead; its values were recomputed on
2026-12-01 in this README and in `results.csv`.

### Model size

| | v1 T6 | v2 T6 | v1 T60 | v2 T60 |
|---|---:|---:|---:|---:|
| variables | 3,790 | 11,681 | 37,364 | 116,272 |
| binaries | 1,925 | 60 | 18,712 | 60 |
| constraints | 5,732 | 25,435 | 57,319 | 254,342 |

### T6 (6 slots), optimum 16.232 (16 motes)

| Case | Solver | Status | Best | Bound | Gap | Time (s) |
|---|---|---|---:|---:|---:|---:|
| v1 | Gurobi | optimal | 16.232 | 16.232 | 0 | **22.9** |
| v1 | HiGHS | time limit | 16.232 | 13.392 | 17.5% | 300 |
| v1 | SCIP | time limit | 16.234 | 13.726 | 15.4% | 300 |
| v2nocuts | Gurobi | optimal | 16.232 | 16.232 | 0 | 26.8 |
| v2nocuts | HiGHS | **optimal** | 16.232 | 16.232 | <0.01% | 163.1 |
| v2nocuts | SCIP | time limit | 16.232 | 14.966 | 7.8% | 300 |
| v2 | Gurobi | optimal | 16.232 | 16.232 | 0 | 48.0 |
| v2 | HiGHS | **optimal** | 16.232 | 16.231 | <0.01% | 170.1 |
| v2 | SCIP | time limit | 16.232 | 15.071 | 7.2% | 300 |

### T60 (full horizon), no run proved optimality

| Case | Solver | Status | Best | Bound | Gap | Motes |
|---|---|---|---:|---:|---:|---:|
| v1 | Gurobi | time limit | **23.088** | 20.252 | 12.3% | 21 |
| v2 | Gurobi | time limit | 23.118 | **20.601** | **10.9%** | 21 |
| v1 | HiGHS | time limit | 25.939 | 17.028 | 34.4% | 24 |
| v2 | HiGHS | time limit | 53.772 | 18.434 | 65.7% | 52 |
| v1 | SCIP | time limit | 28.109 | 17.606 | 37.4% | 26 |
| v2 | SCIP | time limit | 51.717 | 1.003 | 98.1% | 50 |

The SCIP bound for v2 T60 is essentially the trivial one. SCIP did not finish
processing the root node within 300 s on the 254k-row model.

## Conclusions

1. **Correctness.** Every run that proved optimality agrees on 16.232 (16 motes) for
   T6. This matches the equivalence tests in `tests/test_models.py`.
2. **v2 gives a stronger dual bound with every solver.** T6 at the time limit:
   HiGHS 13.39 → 16.23 (closed), SCIP 13.73 → 15.07. T60: Gurobi 20.25 → 20.60,
   HiGHS 17.03 → 18.43.
3. **v2 makes HiGHS usable on small horizons.** It solves T6 in about 165 s, while
   v1 leaves a 17.5% gap. SCIP improves (gap 15% → 7%) but does not close T6 in
   300 s.
4. **On Gurobi, v1 is faster for T6** (23 s vs 48 s), even with 30× more binaries.
   Gurobi's presolve and cuts recover much of what v2 adds explicitly, and v2 is
   about 4× larger in rows.
5. **The full horizon is out of reach for every solver/formulation pair in 300 s.**
   In v2 the model size becomes the bottleneck: the open-source solvers spend the
   time on the root LP and their primal heuristics produce poor solutions (50+
   motes). The coverage cuts help the bound little once the flow is split per
   mobile (`v2nocuts` vs `v2`).
6. **The 2026-01 report is not reproduced.** It reported about 172 s on Gurobi for the
   mobile model, but that was an earlier model (capacity outside the square, mobiles
   allowed to relay; see [D-004](../../docs/decisions.md#d-004),
   [D-005](../../docs/decisions.md#d-005)). The current v1 leaves a 12% gap after
   300 s.
7. **The T60 optimum installs more motes than T6** (≥ 21 vs 16, by the incumbents).
   This is consistent with [D-012](../../docs/decisions.md#d-012): with $w=10^6$, the
   energy term (≈ 2×10⁶) is large enough to trade motes for energy. It is also
   consistent with more slots requiring more coverage. A lexicographic run would
   separate the two effects.

## Next steps

- **Shrink the model, not just tighten it.**
  - Aggregate slots with identical neighbourhood structure.
  - Try Benders: given $y$, the subproblem separates into shortest paths per
    (mobile, slot).
  - Both are in the [roadmap](../../docs/roadmap.md).
- **Formulation-solver pairing.** Use v1 on Gurobi and v2 on HiGHS until a
  formulation wins on both.
- **Longer runs.** Rerun T60 with 3600 s on Gurobi (v1 and v2) to get the actual
  optimum as a reference value.
- **Objective.** Settle D-012, then repeat with `objective=lexicographic`.

## Follow-up

The full horizon was solved afterwards with the v3 formulation: see
[2026-11-30-mobile-v3-entry-aggregation](../2026-11-30-mobile-v3-entry-aggregation/README.md).
Its optimum, 23.088 with 21 motes, equals the v1 Gurobi incumbent above.
