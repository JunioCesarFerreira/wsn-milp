"""
Modelo MILP de cobertura de motes móveis (Mobile WSN Coverage).

Formulações (ver docs/models/mobile.md):

- v1: formulação de referência (port fiel de wsn-mobile/mobile.py). Fluxo de
  commodity única por instante, binárias de ativação de arco z_ij(t) e
  capacidade x_ij(t) <= C_ij(t) z_ij(t).

- v2: mesma região viável projetada em y e mesmo ótimo, com relaxação linear
  mais forte:
    * elimina z_ij(t) (substituídas por x <= U * y nas pontas candidatas);
    * desagrega o fluxo por mote móvel (multi-commodity), com
      x^m_ij(t) <= b_mt * y_j;
    * mantém a capacidade agregada sum_m x^m_ij(t) <= C_ij(t) y apenas
      onde ela pode efetivamente limitar o fluxo;
    * adiciona cortes de cobertura: sum_{j in N_m(t)} y_j >= 1 quando o
      móvel m não alcança o sink diretamente no instante t.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..geometry import capacity, dist, energy_cost, in_comm_range
from ..instance import SINK, Instance, mob_id
from ..milp import BINARY, LinearModel, Result, lin_sum
from ..trajectories import make_mobile_trajectory_fn

VARIANTS = ("v1", "v2")
OBJECTIVES = ("weighted", "lexicographic")


@dataclass
class MobileParams:
    variant: str = "v2"
    C0: float = 10.0              # capacidade nominal máxima
    kdecay: float = 0.1           # fator de atenuação da capacidade
    B: float = 1.0                # demanda por móvel e por instante (b_mt = B)
    w_install: float = 1e6        # peso da instalação (objetivo 'weighted')
    objective: str = "weighted"   # 'weighted' | 'lexicographic' (min #nós, depois energia)
    duration: int | None = None   # horizonte; padrão: instance.duration ou 60
    slot_stride: int = 1          # usa apenas t = 1, 1+k, 1+2k, ... (amostragem temporal)
    cover_cuts: bool = True       # (v2) cortes de cobertura

    def validate(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"variant deve ser um de {VARIANTS}")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective deve ser um de {OBJECTIVES}")
        if self.slot_stride < 1:
            raise ValueError("slot_stride >= 1")


@dataclass
class MobileModel:
    inst: Instance
    params: MobileParams
    T: int
    slots: list[int]
    model: LinearModel
    arcs: dict                      # t -> list[(i, j)]
    C: dict                         # (i, j, t) -> capacidade nominal
    e: dict                         # (i, j, t) -> custo e_ij(t)
    y: dict                         # j -> Var
    x: dict                         # v1: (i,j,t) -> Var ; v2: (m,i,j,t) -> Var
    z: dict = field(default_factory=dict)
    obj_install: object = None
    obj_energy: object = None
    r_mobile: object = None         # (name, t) -> np.ndarray
    demand: dict = field(default_factory=dict)  # (name, t) -> b_mt

    # ---------------------------------------------------------------
    def objective(self):
        if self.params.objective == "weighted":
            return self.params.w_install * self.obj_install + self.obj_energy
        return [self.obj_install, self.obj_energy]

    def solve(self, solver: str = "highs", **kw) -> Result:
        obj = self.objective()
        if isinstance(obj, list):
            return self.model.solve_lexicographic(obj, solver, **kw)
        return self.model.solve(obj, solver, **kw)

    def flows(self, res: Result, eps: float = 1e-6) -> dict:
        """Fluxo agregado por arco: (i, j, t) -> valor (somente > eps)."""
        out: dict = {}
        for key, v in self.x.items():
            i, j, t = key[-3:]
            val = res.value(v)
            if val > eps:
                out[(i, j, t)] = out.get((i, j, t), 0.0) + val
        return out

    def extract(self, res: Result) -> dict:
        installed = [j for j, v in self.y.items() if res.value(v) > 0.5]
        return {
            "installed": installed,
            "n_installed": len(installed),
            "energy": res.value(self.obj_energy),
            "objective_weighted": self.params.w_install * len(installed)
            + res.value(self.obj_energy),
        }

    def pos(self, n, t: int) -> np.ndarray:
        if n[0] == "sink":
            return self.inst.sink
        if n[0] == "j":
            return self.inst.cand_pos[n]
        if n[0] == "m":
            return self.r_mobile(n[1], t)
        raise ValueError(f"Nó desconhecido: {n}")


# ======================================================================
def horizon(inst: Instance, p: MobileParams) -> int:
    duration = p.duration or inst.duration or 60
    dts = [m.time_step for m in inst.mobiles]
    dt = max(1, min(dts) if dts else 1)
    return max(1, duration // dt)


def build_mobile(inst: Instance, p: MobileParams | None = None) -> MobileModel:
    p = p or MobileParams()
    p.validate()
    if not inst.mobiles:
        raise ValueError("Instância sem motes móveis: o modelo mobile não se aplica.")

    T = horizon(inst, p)
    slots = list(range(1, T + 1, p.slot_stride))

    traj = {m.name: make_mobile_trajectory_fn(m.path_segments, m.is_closed,
                                              m.is_round_trip, T, m.speed)
            for m in inst.mobiles}

    def r_mobile(name, t):
        return traj[name](t)

    J = inst.J
    cpos = inst.cand_pos
    mob_names = [m.name for m in inst.mobiles]
    M_nodes = [mob_id(n) for n in mob_names]
    demand = {(n, t): p.B for n in mob_names for t in slots}

    # ------------------------------------------------------------------
    # Pré-processamento: A_t = {(i,j): i != j, i != s, j not in M, 0 < d <= R}
    # ------------------------------------------------------------------
    arcs, C, e = {}, {}, {}
    for t in slots:
        pos_t = {SINK: inst.sink, **cpos, **{mn: r_mobile(mn[1], t) for mn in M_nodes}}
        nodes_t = [SINK] + J + M_nodes
        arcs[t] = []
        for i in nodes_t:
            if i == SINK:
                continue
            for j in nodes_t:
                if i == j or j[0] == "m":
                    continue
                d = dist(pos_t[i], pos_t[j])
                if in_comm_range(d, inst.R_comm):
                    arcs[t].append((i, j))
                    C[(i, j, t)] = capacity(d, inst.R_comm, p.C0, p.kdecay)
                    e[(i, j, t)] = energy_cost(d, inst.R_comm, inst.R_inter)

    isolated = [(mn[1], t) for t in slots for mn in M_nodes
                if demand[(mn[1], t)] > 0 and not any(i == mn for (i, _) in arcs[t])]
    if isolated:
        raise ValueError(
            f"{len(isolated)} par(es) (móvel, instante) sem nenhum vizinho em R_comm; "
            f"o modelo é inviável. Exemplos: {isolated[:10]}")

    mdl = LinearModel(f"mobile_{p.variant}_{inst.name}")
    y = {j: mdl.add_var(vtype=BINARY, name=f"y_{j[1]}") for j in J}

    out_arcs = {t: {} for t in slots}
    in_arcs = {t: {} for t in slots}
    for t in slots:
        for (i, j) in arcs[t]:
            out_arcs[t].setdefault(i, []).append(j)
            in_arcs[t].setdefault(j, []).append(i)

    mm = MobileModel(inst=inst, params=p, T=T, slots=slots, model=mdl, arcs=arcs, C=C, e=e,
                     y=y, x={}, r_mobile=r_mobile, demand=demand)

    if p.variant == "v1":
        _build_v1(mm, out_arcs, in_arcs, M_nodes)
    else:
        _build_v2(mm, out_arcs, in_arcs, M_nodes)

    mm.obj_install = lin_sum(y.values())
    return mm


# ----------------------------------------------------------------------
def _build_v1(mm: MobileModel, out_arcs, in_arcs, M_nodes):
    mdl, y, x, z = mm.model, mm.y, mm.x, mm.z
    for t in mm.slots:
        for (i, j) in mm.arcs[t]:
            z[(i, j, t)] = mdl.add_var(vtype=BINARY)
            x[(i, j, t)] = mdl.add_var()

    mm.obj_energy = lin_sum(mm.e[k] * v for k, v in x.items())

    for t in mm.slots:
        for (i, j) in mm.arcs[t]:
            # (1) capacidade: x_ij(t) <= C_ij(t) z_ij(t)
            mdl.add_constr(x[(i, j, t)] - mm.C[(i, j, t)] * z[(i, j, t)], "<=", 0)
            # (2) ativação só entre pontas instaladas
            if i[0] == "j":
                mdl.add_constr(z[(i, j, t)] - y[i], "<=", 0)
            if j[0] == "j":
                mdl.add_constr(z[(i, j, t)] - y[j], "<=", 0)
        # (3) injeção nos móveis: sum_out = b_mt
        for mn in M_nodes:
            mdl.add_constr(lin_sum(x[(mn, j, t)] for j in out_arcs[t].get(mn, [])),
                           "==", mm.demand[(mn[1], t)])
        # (4) conservação nos candidatos
        for jn in mm.inst.J:
            mdl.add_constr(lin_sum(x[(jn, v, t)] for v in out_arcs[t].get(jn, []))
                           - lin_sum(x[(u, jn, t)] for u in in_arcs[t].get(jn, [])), "==", 0)
        # (5) sink recebe toda a demanda do instante
        mdl.add_constr(lin_sum(x[(u, SINK, t)] for u in in_arcs[t].get(SINK, [])),
                       "==", sum(mm.demand[(mn[1], t)] for mn in M_nodes))


def _build_v2(mm: MobileModel, out_arcs, in_arcs, M_nodes):
    mdl, y, x = mm.model, mm.y, mm.x
    J = mm.inst.J
    for t in mm.slots:
        for mn in M_nodes:
            b = mm.demand[(mn[1], t)]
            if b <= 0:
                continue
            # arcos utilizáveis pela commodity m: os que não saem de outro móvel
            for (i, j) in mm.arcs[t]:
                if i[0] == "m" and i != mn:
                    continue
                v = mdl.add_var(ub=b)
                x[(mn, i, j, t)] = v
                # x^m_ij(t) <= b_mt * y nas pontas candidatas
                if i[0] == "j":
                    mdl.add_constr(v - b * y[i], "<=", 0)
                if j[0] == "j":
                    mdl.add_constr(v - b * y[j], "<=", 0)
            # conservação por commodity
            mdl.add_constr(lin_sum(x[(mn, mn, j, t)] for j in out_arcs[t].get(mn, [])), "==", b)
            for jn in J:
                mdl.add_constr(
                    lin_sum(x[(mn, jn, v, t)] for v in out_arcs[t].get(jn, []))
                    - lin_sum(x[(mn, u, jn, t)] for u in in_arcs[t].get(jn, [])
                              if (mn, u, jn, t) in x), "==", 0)
            mdl.add_constr(lin_sum(x[(mn, u, SINK, t)] for u in in_arcs[t].get(SINK, [])
                                   if (mn, u, SINK, t) in x), "==", b)
            # corte de cobertura
            if mm.params.cover_cuts and SINK not in out_arcs[t].get(mn, []):
                mdl.add_constr(lin_sum(y[j] for j in out_arcs[t].get(mn, [])), ">=", 1)

        # capacidade agregada, somente onde pode limitar o fluxo
        for (i, j) in mm.arcs[t]:
            cap = mm.C[(i, j, t)]
            users = [i] if i[0] == "m" else M_nodes
            if sum(mm.demand[(u[1], t)] for u in users) <= cap:
                continue  # redundante: o fluxo no arco nunca excede cap
            flow = lin_sum(x[(u, i, j, t)] for u in users if (u, i, j, t) in x)
            ends = [n for n in (i, j) if n[0] == "j"]
            if not ends:
                mdl.add_constr(flow, "<=", cap)
            for n in ends:
                mdl.add_constr(flow - cap * y[n], "<=", 0)

    mm.obj_energy = lin_sum(mm.e[k[1:]] * v for k, v in x.items())


def params_dict(p: MobileParams) -> dict:
    return asdict(p)
