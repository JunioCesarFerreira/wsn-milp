# Notation

Notation shared by all models. Model-specific symbols are defined in each model
document ([mobile](models/mobile.md), [target](models/target.md)).

## Sets

| Symbol | Meaning | Code |
|---|---|---|
| $s$ | sink (root); always present, fixed position, no installation variable | `SINK = ("sink", "root")` |
| $\mathcal{J}$ | candidate positions for fixed motes | `inst.J`, ids `("j", "nodeK")` |
| $\mathcal{M}$ | mobile motes | ids `("m", name)` |
| $\mathcal{H}$ | targets to be covered | `inst.targets` |
| $\mathcal{T}=\lbrace 1,\dots,T\rbrace$ | discrete time slots | `MobileModel.slots` |
| $\mathcal{V}=\lbrace s\rbrace\cup\mathcal{J}\cup\mathcal{M}$ | all nodes | |

## Geometry

Positions: $p_s$ (sink), $q_j$ (candidate $j$), $r_m(t)$ (mobile $m$ at slot $t$),
$\xi_h$ (target $h$). For a node $i$, $p_i(t)$ denotes whichever applies.

$$
d_{ij}(t)=\Vert p_i(t)-p_j(t)\Vert_2,
\qquad
\bar d_{ij}(t)=\frac{d_{ij}(t)}{R_{\text{com}}}
$$

$$
A_{ij}(t)=\begin{cases}
1, & 0<d_{ij}(t)\le R_{\text{com}},\\
0, & \text{otherwise.}
\end{cases}
\qquad
a_{hj}=\begin{cases}
1, & \Vert \xi_h-q_j\Vert_2\le R_{\text{cov}},\\
0, & \text{otherwise.}
\end{cases}
$$

Link capacity (an analytical planning quantity, **not** a physical throughput
estimate; see [D-004](decisions.md#d-004)):

$$
C_{ij}(t)=C_0\Big(\max\big\lbrace 0,\ 1-k_{\text{decay}}\,\bar d_{ij}(t)\big\rbrace\Big)^2
$$

Link cost:

$$
e_{ij}(t)=\begin{cases}
d_{ij}^2(t), & 0<d_{ij}(t)\le R_{\text{com}},\\
\big(R_{\text{inter}}-d_{ij}(t)\big)^2, & R_{\text{com}}<d_{ij}(t)\le R_{\text{inter}},\\
0, & \text{otherwise.}
\end{cases}
$$

Arcs only exist for $d\le R_{\text{com}}$, so the current models only use the first
branch (see [D-009](decisions.md#d-009)).

## Parameters

| Symbol | Meaning | Code (default) | Instance field |
|---|---|---|---|
| $R_{\text{com}}$ | communication radius | `inst.R_comm` | `radius_of_reach` |
| $R_{\text{inter}}$ | interference radius | `inst.R_inter` | `radius_of_inter` |
| $R_{\text{cov}}$ | sensing (coverage) radius | `inst.R_cov` (falls back to $R_{\text{com}}$) | `radius_of_cov` |
| $C_0$ | nominal capacity | `C0` (10) | |
| $k_{\text{decay}}$ | capacity decay | `kdecay` (0.1) | |
| $b_{mt}$ | demand of mobile $m$ at slot $t$ | `B` (1), constant | |
| $B$ | artificial flow per active sensor (target) | `B` (1) | |
| $w$ | installation weight in the weighted objective | `w_install` ($10^6$) | |
| $k_h$ | coverage level of target $h$ | `k_cov` (2), uniform | |
| $g_j$ | minimum installed-neighbour degree of $j$ | `g_conn` (1), uniform | |

## Variables

| Symbol | Domain | Meaning |
|---|---|---|
| $y_j$ | $\lbrace 0,1\rbrace$ | candidate $j$ is installed |
| $z_{ij}(t)$ | $\lbrace 0,1\rbrace$ | arc $(i,j)$ is active at slot $t$ (mobile v1, target) |
| $x_{ij}(t)$ | $\ge 0$ | flow on arc $(i,j)$ at slot $t$ |
| $x^m_{ij}(t)$ | $\ge 0$ | flow of mobile $m$'s data on arc $(i,j)$ at slot $t$ (mobile v2) |

## Conventions

- Arcs are **directed**. The sink is a pure destination and mobile motes are pure
  sources ([D-005](decisions.md#d-005)).
- "Weighted" objective means $w\cdot(\text{installed}) + (\text{link/energy cost})$;
  "lexicographic" means minimise the number of installed motes first, then the
  cost ([D-012](decisions.md#d-012)).
