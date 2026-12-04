# Decision log

One entry per modelling or engineering decision, newest at the bottom. Each entry
says what was decided, why, and where it shows up. Status values: **accepted**,
**open** (a known issue or a choice still pending), **superseded**.

To add an entry, append `D-NNN`, link it from the affected model document, and
mention it in the commit message.

---

<a id="d-001"></a>
### D-001: Gurobi is the reference solver (accepted, 2026-01-06)

On the mobile model of that time, Gurobi reached optimality in about 172 s. HiGHS
and SCIP were stopped after more than 300 s without finishing
([report](../experiments/2026-01-06-solver-comparison/report.md)). Open-source
solvers are still supported through the solver-agnostic layer
([D-010](#d-010)), and v2 changes the picture for them
([experiment](../experiments/2026-11-30-mobile-formulations/README.md)).

<a id="d-002"></a>
### D-002: Connectivity level $g$ is a parameter, not a variable (accepted, 2026-01-11)

An auxiliary variable $g$ (with a reward $-\lambda\sum g$ in the objective) was
tried and rolled back in commit `d03cc30`: it was not needed. $g_j$ is now a fixed
parameter (`g_conn`).

<a id="d-003"></a>
### D-003: Simlab `problem` object is the canonical input format (accepted, 2026-04-01)

Commit `ce47909` moved the mobile model to the same `problem` model used by Simlab.
The target instance was converted during the reorganization. The legacy
`simulationModel` format is still read and converted on load
([input-format.md](input-format.md)). Outputs are written as a `problem` object
whose `candidates` are the installed positions.

<a id="d-004"></a>
### D-004: Capacity clipped inside the square and normalised by $R_{\text{com}}$ (accepted)

$C_{ij}=C_0(\max\lbrace0,1-k\bar d\rbrace)^2$ with $\bar d=d/R_{\text{com}}$. The old
form, $\max\lbrace0,C_0(1-kd)^2\rbrace$, has two problems:

- It never reaches zero, and it grows again past $d=1/k$, so long links would get
  more capacity than short ones.
- Without normalisation, the unit of the coordinates silently changes the meaning
  of $k$.

$C_{ij}$ is a planning quantity, not a throughput estimate.

<a id="d-005"></a>
### D-005: Sink does not forward, mobiles are pure sources (accepted)

The mobile arc set excludes $i=s$ and $j\in\mathcal M$. Mobiles never relay, and the
balance at a mobile reduces to $\sum_{\text{out}}x=b_{mt}$.

<a id="d-006"></a>
### D-006: Coverage is imposed for every target (accepted)

An uncoverable target makes the target model infeasible, which is the correct
answer. It is reported, not skipped silently. The old code dropped the constraint
when no candidate covered the target.

<a id="d-007"></a>
### D-007: Sink counts as a constant neighbour in the degree constraint (accepted)

$A_{sj}+\sum_{i\ne j}A_{ij}y_i\ge g_jy_j$. Without the $A_{sj}$ term, a sensor whose
only neighbour is the sink would be forbidden.

<a id="d-008"></a>
### D-008: Mobile `speed` is ignored by the trajectory discretisation (open)

Time steps are spread over the segments in proportion to length/speed. Since a mote
has a single speed, it cancels out: every mobile completes exactly one lap, or one
round trip, in $T$ slots, whatever its speed. The horizon is also fixed at 60 when
the instance has no `duration`. v1 and v2 keep this behaviour so that results stay
comparable. Fixing it changes the instances' meaning, so it needs agreement with
Simlab's semantics. See the [roadmap](roadmap.md).

<a id="d-009"></a>
### D-009: The interference branch of $e_{ij}$ is unused (open)

$e_{ij}$ is defined for $R_{\text{com}}<d\le R_{\text{inter}}$, but arcs only exist
for $d\le R_{\text{com}}$, so that branch never enters a model. The options are to
model interference explicitly (penalise installed pairs at interference distance;
see `notebooks/penalty-for-distance.ipynb`) or to drop the branch. See the
[roadmap](roadmap.md).

<a id="d-010"></a>
### D-010: Repository reorganised as a package with a solver-agnostic layer (accepted, 2026-11-30)

- The two scripts and their diverging `utils/` copies became `src/wsnmilp`.
- Models are built once as data (`milp.LinearModel`) and solved with Gurobi, HiGHS
  or SCIP, so solver comparisons always use the same formulation.
- Instances live in `instances/` and experiments in dated folders under
  `experiments/`.
- Outputs are no longer versioned, except curated reference results in
  `docs/reference/`.
- Tests cover the formulas, instance I/O, backend agreement and the equivalence
  between model versions.

<a id="d-011"></a>
### D-011: Mobile v2 formulation (accepted, 2026-11-30)

- Remove the arc binaries $z$.
- Split the flow per mobile (multi-commodity) with $x^m\le b\,y$.
- Add coverage cuts.
- Keep the aggregate capacity only where it can bind.

The optimum is the same as v1 (argued in [mobile.md](models/mobile.md#v2-strengthened-formulation)
and tested), and the LP bound is stronger. v2 is the default and v1 stays available
(`variant=v1`). Measured trade-off ([experiment](../experiments/2026-11-30-mobile-formulations/README.md)):

- v2 gives better bounds with every solver and makes HiGHS solve small horizons;
- Gurobi is faster with v1 on small horizons;
- nothing closes the full horizon in 300 s.

**Pending:** whether the default should depend on the solver. See also
[D-014](#d-014): v3 now dominates when capacity cannot bind.

<a id="d-012"></a>
### D-012: Weighted vs lexicographic objective (open)

With $w=10^6$, the mobile objective is a real trade-off, not a lexicographic
priority: on `problem2`, a lower bound on energy alone is about $1.7\times10^6$. In
the target model, $w$ dominates only while $w>|\mathcal E|\max e_{ij}$, which holds
for the current instance but not in general. Both models now accept
`objective=lexicographic`. The default stays `weighted` to keep the results
comparable with earlier work. **Decision pending:** which one is the intended
problem definition.

Measured on 2026-11-30
([experiment](../experiments/2026-11-30-mobile-v3-lexicographic/README.md)):

- On `problem2`, both objectives give the same solution at T6 and T60, so earlier
  results hold under either definition.
- This is specific to the instance. On larger synthetic instances, the energy of the
  best solution is worth up to 15 motes
  ([scalability](../experiments/2026-11-30-mobile-v3-scalability/README.md)), and the
  two objectives can disagree.
- Lexicographic is faster when phase 1 is solved (Gurobi T60: 51 s vs 85 s). Under a
  time limit it is fragile: if phase 1 does not finish, the returned solution has
  arbitrary energy. Weighted degrades gracefully.

<a id="d-013"></a>
### D-013: Target big-M is $B|\mathcal J|$ (accepted, 2026-11-30)

The old code used $|\mathcal J|$, which is only valid for $B=1$.

<a id="d-014"></a>
### D-014: Mobile v3, entry-aggregated formulation (accepted, 2026-11-30)

Fixed-to-fixed arcs do not depend on time. Without binding capacity, given $y$, each
(mobile, slot) enters the network at some node $k$ and then follows a shortest path
that does not depend on the slot. v3 therefore represents the fixed network once,
with a single aggregated flow by default.

- **Results:** it solves `problem2` T60 to optimality (Gurobi, 85 s), which no other
  version does, and it is the fastest version on T6 for all three solvers
  ([experiment](../experiments/2026-11-30-mobile-v3-entry-aggregation/README.md)).
- **Restriction:** it is only valid when capacity cannot bind. The builder verifies
  this and refuses otherwise.
- **Commodity structure:** splitting the flow per entry node strengthens the LP but
  was slower everywhere, so the single commodity is the default.
- **Default variant:** still v2, pending [D-011](#d-011).

The earlier roadmap idea of aggregating identical time slots was dropped: 58 of the
60 slots of `problem2` have distinct neighbourhoods, and link costs differ in every
slot.

<a id="d-015"></a>
### D-015: Connectivity cuts for the mobile model (accepted, 2026-12-04; on by default for v3)

Every set of candidates that separates a mobile's neighbourhood $S_{mt}$ from the
sink must contain an installed node. These cuts are separated by max-flow in a root
loop and added as ordinary rows, so all three backends use them
([mobile.md](models/mobile.md#connectivity-cuts)). The loop separates on a reduced
LP in $y$ (`cut_lp=y`) by default. That LP is cheap, and the LP gap of v3 is
entirely in the mote count.

[Experiment](../experiments/2026-12-04-mobile-v3-connectivity-cuts/README.md) on
`problem2` and 9 synthetic instances, 300 s:

- **Gurobi:** 7 of 10 instances solved instead of 6, and 1.3–6.7× faster on the
  instances it already solved.
- **HiGHS and SCIP:** each solves its first synthetic instance, and the gap falls on
  every instance, often by half.
- **Cost:** the loop takes at most 24 s.

**Default (decided 2026-12-04):** `conn_cuts` defaults to `None`, which means on
for v3 and off for v1/v2. The cuts are valid for v1/v2 too but were only evaluated
on v3. The experiment configs written before this decision set `conn_cuts=false`
explicitly, so they still reproduce their published results.


<a id="d-016"></a>
### D-016: Constructive heuristic as MIP start for the mobile model (accepted, 2026-12-04; default open)

`mip_start=true` builds a solution with a greedy node-weighted Steiner tree,
local search and iterated local search, completes it with an LP in which $y$ is
fixed, and passes it to the solver
([mobile.md](models/mobile.md#initial-solution-mip-start)). The heuristic evaluates
candidate solutions exactly by shortest paths, which is valid when capacity cannot
bind. It is off by default until the
[experiment](../experiments/2026-12-04-mobile-v3-mip-start/README.md) is evaluated.
