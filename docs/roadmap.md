# Roadmap

Open questions and planned model work, roughly in priority order. When an item is
done, record the decision in [decisions.md](decisions.md) and move it to the model's
changelog.

## Decisions needed

1. **Objective definition** ([D-012](decisions.md#d-012)). Should the number of
   motes be minimised first (lexicographic), or is a trade-off intended? If it is a
   trade-off, what should $w$ be, in which units, and normalised how?
2. **Trajectory semantics** ([D-008](decisions.md#d-008)). Should `speed` and
   `time_step` determine how far a mobile travels in the horizon, as in Simlab?
   Where should `duration` come from?
3. **Capacity calibration**. In `problem2`, $C_{ij}(t)\ge 8.1>|\mathcal M|B=7$, so
   capacity never binds. Either calibrate $C_0$ / $k_{\text{decay}}$ / $B$ so that
   capacity matters, or document it as a pure big-M.

## Model work

- **Interference** ([D-009](decisions.md#d-009)). Penalise or forbid installed pairs
  with $R_{\text{com}}<d\le R_{\text{inter}}$ (a quadratic term $y_iy_j$, linearised),
  or remove the unused branch of $e_{ij}$.
- **Target v2**:
  - drop arcs leaving the sink structurally, as in the mobile model;
  - use undirected link variables ($z_{ij}=z_{ji}$) to halve the binaries;
  - if robustness is the goal, replace the minimum-degree constraint by true
    $g$-connectivity ($g$ node-disjoint paths: per-sensor flow with unit node
    capacities).
- **Mobile: stronger relaxations that stay small.** Connectivity cuts are done
  ([D-015](decisions.md#d-015)). The 240-candidate instances are still 14–20% open
  on Gurobi in 300 s. Options:
  - more cut rounds on large instances, or separation inside the tree (needs
    solver callbacks, outside the solver-agnostic layer);
  - the remaining gap is mostly set covering, where LP $y\approx0.5$. Possible
    remedies are odd-cycle / {0,½}-cuts on the coverage rows, or branching
    priorities on $y$;
  - Benders or branch-and-Benders-cut on the flow, branching only on $y$.
- **Mobile with binding capacity.** v3 does not apply there, and v2 is the best
  available. If calibrated instances make capacity bind
  (see "Capacity calibration" above), this becomes the bottleneck.
- **Scalability study, continued.** A first grid
  ([experiment](../experiments/2026-11-30-mobile-v3-scalability/README.md)) put
  Gurobi's 300 s limit for v3 at about 60 candidates × 28 mobiles or 120 × 7. Still
  to do: more seeds per size, varying $T$, and a capacitated grid with v2.
- **MIP start for the mobile model.** A constructive heuristic (shortest-path tree
  from the sink over the mobile entry points) would give HiGHS and SCIP a reasonable
  incumbent on large instances. With 240 candidates, their best solutions are up to
  46% (HiGHS) and 70% (SCIP) worse than Gurobi's.
- **Lexicographic time budget.** Split the time limit between phases so that phase 2
  always gets a share ([D-012](decisions.md#d-012)).

## Engineering

- Continuous integration (GitHub Actions): `pytest` with HiGHS.
- Port the notebooks to the package API and the `problem` format.
