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
- **Mobile time aggregation** (high priority: the 2026-11-30 experiment shows that
  model size, not only LP strength, blocks the full horizon). Merge slots whose neighbourhood structure
  $\lbrace(m,\mathcal N_m(t))\rbrace$ is identical, and weight them by multiplicity.
  This is exact for the weighted objective and shrinks $T$.
- **Mobile v3: Benders decomposition**. Given $y$, the subproblem separates into
  independent shortest-path problems per (mobile, slot) when capacity does not bind.
  That makes it a natural fit for Benders or branch-and-Benders-cut, where only $y$
  is branched on.
- **Scalability study**. Generate instances by number of candidates, mobiles and $T$
  to find where each solver/formulation pair stops being practical.

## Engineering

- Continuous integration (GitHub Actions): `pytest` with HiGHS.
- An instance generator (random candidate grids and trajectories) under
  `src/wsnmilp/generators.py`.
- Port the notebooks to the package API and the `problem` format.
