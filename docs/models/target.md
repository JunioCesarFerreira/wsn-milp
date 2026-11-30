# Target Coverage

Choose which candidate positions $\mathcal{J}$ receive fixed sensors so that:

- every target $h\in\mathcal H$ is covered by at least $k_h$ installed sensors;
- every installed sensor has at least $g_j$ installed neighbours (the sink counts);
- the installed sensors form a network connected to the sink.

The objective minimises the number of sensors and the cost of the active links.

- Code: [`src/wsnmilp/models/target.py`](../../src/wsnmilp/models/target.py)
- Notation: [notation.md](../notation.md)
- Reference instance: [`instances/target/simlab-targets.json`](../../instances/target/simlab-targets.json)
  (36 candidates, 112 targets, $R_{\text{com}}=100$, $R_{\text{cov}}=R_{\text{com}}$)

| Version | Status | Summary |
|---|---|---|
| [v1](#v1-reference-formulation) | reference, **default** | artificial single-commodity flow for connectivity |

## Preprocessing

Static geometry (no time index). Coverage uses $a_{hj}$ with radius
$R_{\text{cov}}$. The instance field `radius_of_cov` is optional and defaults to
$R_{\text{com}}$. The arc set is

$$
\mathcal{E}=\big\lbrace(i,j)\in(\lbrace s\rbrace\cup\mathcal J)^2\ |\ i\neq j,\ 0<d_{ij}\le R_{\text{com}}\big\rbrace .
$$

Unlike the mobile model, arcs leaving the sink exist in $\mathcal E$ but carry no
flow (last constraint below). Removing them structurally would not change the
optimum; see [roadmap](../roadmap.md).

## v1: reference formulation

$$
\begin{aligned}
\min_{y,z,x}\quad
  & w \sum_{j\in\mathcal{J}} y_j + \sum_{(i,j)\in\mathcal{E}} e_{ij}\,z_{ij}
\\
\text{s.t.}\quad
  & \sum_{j\in\mathcal{J}} a_{hj}\,y_j \ \ge\ k_h,
  && \forall h\in\mathcal{H},
\\
  & A_{sj} + \sum_{i\in\mathcal{J},\, i\neq j} A_{ij}\,y_i \ \ge\ g_j\,y_j,
  && \forall j\in\mathcal{J},
\\
  & z_{ij} \le y_i\ \ (i\in\mathcal J),\qquad z_{ij} \le y_j\ \ (j\in\mathcal J),
  && \forall (i,j)\in\mathcal{E},
\\
  & 0 \le x_{ij} \le M\, z_{ij},\quad M=B\,|\mathcal{J}|,
  && \forall (i,j)\in\mathcal{E},
\\
  & \sum_{i:(j,i)\in\mathcal{E}} x_{ji} - \sum_{i:(i,j)\in\mathcal{E}} x_{ij} = B\, y_j,
  && \forall j\in\mathcal{J},
\\
  & \sum_{i:(i,s)\in\mathcal{E}} x_{is} = B\sum_{j\in\mathcal{J}} y_j,
  \qquad \sum_{j:(s,j)\in\mathcal{E}} x_{sj} = 0,
\\
  & y_j \in \lbrace0,1\rbrace,\quad z_{ij} \in \lbrace0,1\rbrace .
\end{aligned}
$$

Notes:

- **Connectivity** is enforced by the artificial flow. Each installed sensor injects
  $B$ units that must reach the sink through active links between installed
  sensors. The big-M is $M=B|\mathcal J|$, an upper bound on the total flow
  ([D-013](../decisions.md#d-013)).
- **Coverage is imposed for every target.** A target with fewer than $k_h$ candidates
  within $R_{\text{cov}}$ makes the model infeasible. The builder warns and lists
  such targets, and the solver reports infeasibility. The constraint is never dropped
  silently ([D-006](../decisions.md#d-006)).
- **The "g-connectivity" constraint is a minimum-degree condition, not $g$-connectivity.**
  With $g_j=1$ it is implied by the flow constraints. With $g_j\ge 2$ it does not
  guarantee $g$ node-disjoint paths to the sink. The sink enters as the constant
  $A_{sj}$ because it has no installation variable ([D-007](../decisions.md#d-007)).
- The objective charges $e_{ij}$ once per **active link**, independently of the flow
  on it. In the mobile model the cost is per unit of flow. The two objectives are
  intentionally different and should not be compared directly.

**Reference result** (`simlab-targets`, $k=2$, $g=1$): 16 sensors installed, link cost
96,696. Gurobi, HiGHS and SCIP all solve it in under 1 s, and the installed set is
identical to the one previously produced by `wsn-target/target.py`
([docs/reference/](../reference/)).

## Changelog

- **v1** (frozen 2026-11-30): the last version of `wsn-target/target.py`, including
  the then-uncommitted changes: per-target $k_h$, a sink term in the degree
  constraint, and an explicit infeasibility warning. The only code difference is
  $M=B|\mathcal J|$ instead of $|\mathcal J|$, which is identical for $B=1$.
- **pre-v1**: earlier versions in git history. $g$ was a variable until
  [D-002](../decisions.md#d-002).
