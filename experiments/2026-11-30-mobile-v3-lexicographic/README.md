# 2026-11-30: Lexicographic objective on mobile v3

## Question

All earlier mobile experiments minimise $10^6\cdot\#\text{motes}+\text{energy}$.
[D-012](../../docs/decisions.md#d-012) asks whether the intended problem is instead
lexicographic: minimise the number of motes first, then energy among the solutions
with that many motes. With $w=10^6$ the weighted objective is not lexicographic by
construction, because energy on `problem2` is about $2\times10^6$. Now that v3
solves the full horizon, does the lexicographic optimum differ from the weighted one,
and what does it cost to compute?

## Protocol

- **Instance:** [`problem2`](../../instances/mobile/problem2.json), T6
  (`slot_stride=10`) and T60.
- **Model:** v3, single commodity, `objective=lexicographic`. The solve has two
  phases: phase 1 minimises the number of motes; phase 2 adds
  $\#\text{motes}\le$ phase-1 value and minimises energy.
- **Time limit:** 300 s for the two phases together. Phase 2 gets whatever phase 1
  leaves, with a minimum of 1 s. Gap target $10^{-4}$ in each phase.
- **Solvers, host, settings:** as in the
  [v3 experiment](../2026-11-30-mobile-v3-entry-aggregation/README.md) (Gurobi 13.0.3,
  HiGHS 1.16.0, SCIP 6.3.0; 16 logical CPUs; one run at a time).
- **Weighted reference:** the `v3single` rows of the v3 experiment, same model and
  settings with `objective=weighted`.
- **Reproduce:**

  ```bash
  python -m wsnmilp.experiment experiments/2026-11-30-mobile-v3-lexicographic/config.json
  ```

  The `phases` column of [`results.csv`](results.csv) has status, objective, bound
  and time per phase.

## Results

### T6

| Solver | Phase 1 (motes) | Phase 2 (energy) | Total | Weighted v3, same solver |
|---|---|---|---:|---:|
| Gurobi | 16, optimal, 2.1 s | 231,972.10, optimal, 2.5 s | **4.6 s** | 8.2 s |
| HiGHS | 16, optimal, 25.0 s | 231,972.10, optimal, 14.5 s | **39.4 s** | 147.2 s |
| SCIP | 16, optimal, 26.1 s | 231,972.10, optimal, 31.5 s | **57.6 s** | 88.5 s |

### T60

| Solver | Phase 1 (motes) | Phase 2 (energy) | Result |
|---|---|---|---|
| Gurobi | 21, optimal, 36.7 s | 2,088,319.27, optimal, 14.2 s | **optimal in 50.9 s** (weighted: 84.5 s) |
| HiGHS | 21, bound 17 (gap 19.0%), 300 s | no solution in the 1 s left | 21 motes, energy 28,602,902 |
| SCIP | 23, bound 17 (gap 26.1%), 300 s | no solution in the 1 s left | 23 motes, energy 39,920,437 |

For HiGHS and SCIP the result is the phase-1 solution re-evaluated on energy. The
first run of this grid returned no solution at all in that case. Commit `aca0f65`
fixed the solver layer to fall back to the previous phase, and the two T60 rows were
rerun. Phase 1 ignores energy, so that solution routes traffic arbitrarily: its
energy is 14–19× the optimum. The energy bound reported (about $1.8\times10^6$) is
valid but says nothing about the mote count.

## Conclusions

1. **On `problem2`, the weighted and lexicographic optima are the same solution**:
   16 motes and energy 231,972.10 at T6, 21 motes and energy 2,088,319.27 at T60.
   So for this instance, $w=10^6$ already gives priority to the mote count, and the
   earlier results stand under either definition.
2. **This does not hold in general.** Weighted and lexicographic coincide only when
   saving one mote cannot cost more than $w$ in energy. On the synthetic instances
   of the [scalability experiment](../2026-11-30-mobile-v3-scalability/README.md),
   the energy of the best solutions reaches $15\times10^6$, 15 motes' worth, so the
   two objectives can disagree there.
3. **With a solver that closes phase 1, lexicographic is faster.** Gurobi is
   1.7–1.8× faster than weighted on both horizons, and HiGHS (3.7×) and SCIP (1.5×)
   are faster on T6. Phase 1 is a pure covering/connectivity problem with a
   small integer objective. Phase 2 starts with the mote count fixed.
4. **Under a time limit, lexicographic is fragile.** If phase 1 does not finish,
   phase 2 gets no time and the energy of the returned solution is meaningless. The
   weighted objective degrades gracefully: on T60 the same HiGHS run with `weighted`
   finds the optimal solution. For hard instances on open-source solvers, either
   split the time budget between phases or use the weighted objective.

The choice of definition stays open in [D-012](../../docs/decisions.md#d-012), which
now records these results.
