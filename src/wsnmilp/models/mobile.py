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

- v3: agregação por nó de entrada. Válida somente quando a capacidade não
  limita o fluxo (verificado na construção). Os arcos entre nós fixos são
  invariantes no tempo; dado y, cada (m, t) escolhe um nó de entrada k e o
  dado segue por um caminho mínimo de k ao sink, que não depende de t. Assim
  a rede fixa é representada uma única vez (fluxo por nó de entrada k), em
  vez de uma vez por instante (v1) ou por (móvel, instante) (v2).
  Padrão: fluxo agregado único (entry_commodities=False), o mais rápido nos
  experimentos; entry_commodities=True desagrega por nó de entrada.
"""
from __future__ import annotations

import heapq
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from ..geometry import capacity, dist, energy_cost, in_comm_range
from ..instance import SINK, Instance, mob_id
from ..milp import BINARY, LinearModel, Result, lin_sum
from ..trajectories import make_mobile_trajectory_fn
from .connectivity import add_connectivity_cuts
from .heuristic import mobile_start

VARIANTS = ("v1", "v2", "v3")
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
    cover_cuts: bool = True       # (v2, v3) cortes de cobertura
    entry_commodities: bool = False  # (v3) True: um fluxo por nó de entrada (maior, LP mais forte)
    conn_cuts: bool | None = None  # cortes de conectividade no nó raiz (connectivity.py);
                                   # None = automático: ligados na v3, desligados na v1/v2 (D-015)
    cut_rounds: int = 30          # máximo de rodadas do laço de cortes
    cut_lp: str = "y"             # LP da separação: 'y' (reduzido, rápido) ou 'full'
    mip_start: bool = False       # solução inicial da heurística construtiva (heuristic.py)
    start_restarts: int = 20      # reinícios do guloso (o primeiro é determinístico)
    start_ils: int = 1000         # iterações da busca local iterada
    start_time: float = 30.0      # teto de tempo da heurística (s); também <= 10% do limite

    def validate(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"variant deve ser um de {VARIANTS}")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective deve ser um de {OBJECTIVES}")
        if self.slot_stride < 1:
            raise ValueError("slot_stride >= 1")
        if self.cut_lp not in ("y", "full"):
            raise ValueError("cut_lp deve ser 'y' ou 'full'")

    def resolved(self) -> "MobileParams":
        """Cópia com os valores automáticos (None) resolvidos para a variante."""
        q = replace(self)
        if q.conn_cuts is None:
            q.conn_cuts = q.variant == "v3"
        return q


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
    x: dict                         # v1: (i,j,t) -> Var ; v2: (m,i,j,t) -> Var ; v3: (m,m,k,t) -> Var
    z: dict = field(default_factory=dict)
    g: dict = field(default_factory=dict)   # v3: (k, a, b) -> Var (fluxo agregado na rede fixa)
    obj_install: object = None
    obj_energy: object = None
    r_mobile: object = None         # (name, t) -> np.ndarray
    demand: dict = field(default_factory=dict)  # (name, t) -> b_mt
    cut_stats: dict = field(default_factory=dict)  # estatísticas do laço de cortes (se usado)
    start_stats: dict = field(default_factory=dict)  # estatísticas da heurística (se usada)

    # ---------------------------------------------------------------
    def objective(self):
        if self.params.objective == "weighted":
            return self.params.w_install * self.obj_install + self.obj_energy
        return [self.obj_install, self.obj_energy]

    def solve(self, solver: str = "highs", **kw) -> Result:
        """
        Resolve o modelo. Com ``conn_cuts``, roda antes o laço de cortes de
        conectividade (uma única vez por modelo); com ``mip_start``, roda a
        heurística construtiva e entrega a solução ao solver. O tempo dessas
        etapas sai do limite de tempo do MIP e é somado ao runtime do resultado.
        """
        obj = self.objective()
        pre_s = 0.0
        if self.params.conn_cuts and not self.cut_stats:
            lp_obj = obj[0] if isinstance(obj, list) else obj
            self.cut_stats = add_connectivity_cuts(self, solver, lp_obj,
                                                   lp=self.params.cut_lp,
                                                   max_rounds=self.params.cut_rounds,
                                                   time_limit=kw.get("time_limit"))
            pre_s += self.cut_stats["cut_s"]
            if kw.get("time_limit") is not None:
                kw["time_limit"] = max(1.0, kw["time_limit"] - self.cut_stats["cut_s"])
        start = None
        if self.params.mip_start:
            tl = kw.get("time_limit")
            budget = self.params.start_time if tl is None else min(self.params.start_time,
                                                                     0.1 * tl)
            start, self.start_stats = mobile_start(
                self, restarts=self.params.start_restarts, ils_iters=self.params.start_ils,
                time_limit=budget)
            pre_s += self.start_stats["start_s"]
            if tl is not None:
                kw["time_limit"] = max(1.0, tl - self.start_stats["start_s"])
        if isinstance(obj, list):
            res = self.model.solve_lexicographic(obj, solver, start=start,
                                                 chain_starts=self.params.mip_start, **kw)
        else:
            res = self.model.solve(obj, solver, start=start, **kw)
        res.runtime += pre_s
        return res

    def flows(self, res: Result, eps: float = 1e-6) -> dict:
        """Fluxo agregado por arco: (i, j, t) -> valor (somente > eps)."""
        if self.params.variant == "v3":
            return self._flows_v3(res, eps)
        out: dict = {}
        for key, v in self.x.items():
            i, j, t = key[-3:]
            val = res.value(v)
            if val > eps:
                out[(i, j, t)] = out.get((i, j, t), 0.0) + val
        return out

    def _flows_v3(self, res: Result, eps: float) -> dict:
        """
        Reconstrói as rotas por instante: o trecho móvel -> entrada vem da
        solução; o trecho entrada -> sink segue o caminho mínimo (custo e_ab)
        na rede de nós instalados. No ótimo, isso tem o mesmo custo do fluxo
        agregado g do modelo.
        """
        inst_set = {j for j, v in self.y.items() if res.value(v) > 0.5}
        t0 = self.slots[0]
        radj: dict = {}
        for (a, b) in self.arcs[t0]:
            if a in inst_set and (b == SINK or b in inst_set):
                radj.setdefault(b, []).append((a, self.e[(a, b, t0)]))
        dist_s, nxt = {SINK: 0.0}, {}
        heap = [(0.0, 0, SINK)]
        cnt = 1
        while heap:
            d, _, b = heapq.heappop(heap)
            if d > dist_s.get(b, float("inf")):
                continue
            for a, w in radj.get(b, []):
                if d + w < dist_s.get(a, float("inf")):
                    dist_s[a], nxt[a] = d + w, b
                    heapq.heappush(heap, (d + w, cnt, a))
                    cnt += 1
        out: dict = {}
        for (mn, _, k, t), v in self.x.items():
            val = res.value(v)
            if val <= eps:
                continue
            out[(mn, k, t)] = out.get((mn, k, t), 0.0) + val
            node = k
            while node != SINK and node in nxt:
                out[(node, nxt[node], t)] = out.get((node, nxt[node], t), 0.0) + val
                node = nxt[node]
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
    p = (p or MobileParams()).resolved()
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
    elif p.variant == "v2":
        _build_v2(mm, out_arcs, in_arcs, M_nodes)
    else:
        _build_v3(mm, out_arcs, in_arcs, M_nodes)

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


def _build_v3(mm: MobileModel, out_arcs, in_arcs, M_nodes):
    mdl, y, x, g = mm.model, mm.y, mm.x, mm.g
    J = mm.inst.J
    p = mm.params

    # Pré-condição: capacidade nunca limita (v3 descarta a capacidade por instante)
    for t in mm.slots:
        total_t = sum(mm.demand[(mn[1], t)] for mn in M_nodes)
        for (i, j) in mm.arcs[t]:
            load = mm.demand[(i[1], t)] if i[0] == "m" else total_t
            if load > mm.C[(i, j, t)] + 1e-12:
                raise ValueError(
                    "v3 requer capacidade não limitante (demanda que pode passar no arco "
                    f"<= C_ij(t)); violado em {(i, j, t)}: {load} > {mm.C[(i, j, t)]:.3f}. "
                    "Use variant=v2.")

    # Arcos da rede fixa (origem candidata): invariantes no tempo
    t0 = mm.slots[0]
    fixed_arcs = [(a, b) for (a, b) in mm.arcs[t0] if a[0] == "j"]
    e_fixed = {a: mm.e[(*a, t0)] for a in fixed_arcs}

    # (1) Escolha do nó de entrada: u_{m,t,k} = x_{mk}(t)
    supply = {k: [] for k in J}     # termos u que entram na rede por k
    U = {k: 0.0 for k in J}         # limite superior da oferta em k
    for t in mm.slots:
        for mn in M_nodes:
            b = mm.demand[(mn[1], t)]
            if b <= 0:
                continue
            outs = out_arcs[t].get(mn, [])
            for k in outs:
                v = mdl.add_var(ub=b)
                x[(mn, mn, k, t)] = v
                if k != SINK:  # entrada direta no sink não usa a rede fixa
                    mdl.add_constr(v - b * y[k], "<=", 0)
                    supply[k].append(v)
                    U[k] += b
            mdl.add_constr(lin_sum(x[(mn, mn, k, t)] for k in outs), "==", b)
            if p.cover_cuts and SINK not in outs:
                mdl.add_constr(lin_sum(y[k] for k in outs), ">=", 1)

    f_out, f_in = {}, {}
    for (a, b) in fixed_arcs:
        f_out.setdefault(a, []).append(b)
        f_in.setdefault(b, []).append(a)

    entries = [k for k in J if U[k] > 0]
    if p.entry_commodities:
        # (2a) Um commodity por nó de entrada k, com oferta D_k = sum u
        for k in entries:
            D = mdl.add_var(ub=U[k])
            mdl.add_constr(D - lin_sum(supply[k]), "==", 0)
            for (a, b) in fixed_arcs:
                v = mdl.add_var(ub=U[k])
                g[(k, a, b)] = v
                mdl.add_constr(v - D, "<=", 0)                  # nunca excede a oferta
                mdl.add_constr(v - U[k] * y[a], "<=", 0)
                if b != SINK:
                    mdl.add_constr(v - U[k] * y[b], "<=", 0)
            for n in J:
                rhs = D if n == k else 0.0
                mdl.add_constr(lin_sum(g[(k, n, b)] for b in f_out.get(n, []))
                               - lin_sum(g[(k, a, n)] for a in f_in.get(n, [])) - rhs, "==", 0)
    else:
        # (2b) Fluxo agregado único (menor, relaxação mais fraca)
        Utot = sum(U.values())
        for (a, b) in fixed_arcs:
            v = mdl.add_var(ub=Utot)
            g[("all", a, b)] = v
            mdl.add_constr(v - Utot * y[a], "<=", 0)
            if b != SINK:
                mdl.add_constr(v - Utot * y[b], "<=", 0)
        for n in J:
            mdl.add_constr(lin_sum(g[("all", n, b)] for b in f_out.get(n, []))
                           - lin_sum(g[("all", a, n)] for a in f_in.get(n, []))
                           - lin_sum(supply[n]), "==", 0)

    mm.obj_energy = (lin_sum(mm.e[(mn, k, t)] * v for (mn, _, k, t), v in x.items())
                     + lin_sum(e_fixed[(a, b)] * v for (_, a, b), v in g.items()))


def params_dict(p: MobileParams) -> dict:
    return asdict(p)
