"""
Modelo MILP de cobertura de alvos (Target Coverage).

- v1: port fiel de wsn-target/target.py (ver docs/models/target.md).
  Única diferença: o big-M do fluxo artificial é M = B·|J| (antes |J|),
  idêntico para B = 1 e correto para B qualquer.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from ..geometry import dist, energy_cost, in_comm_range
from ..instance import SINK, Instance
from ..milp import BINARY, LinearModel, Result, lin_sum

log = logging.getLogger("wsnmilp")

VARIANTS = ("v1",)
OBJECTIVES = ("weighted", "lexicographic")


@dataclass
class TargetParams:
    variant: str = "v1"
    w_install: float = 1e6        # peso da instalação (objetivo 'weighted')
    k_cov: int = 2                # k_h = k_cov para todo alvo h
    g_conn: int = 1               # g_j = g_conn para todo candidato j
    B: float = 1.0                # fluxo artificial gerado por sensor ativo
    objective: str = "weighted"   # 'weighted' | 'lexicographic'

    def validate(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"variant deve ser um de {VARIANTS}")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective deve ser um de {OBJECTIVES}")


@dataclass
class TargetModel:
    inst: Instance
    params: TargetParams
    model: LinearModel
    arcs: list
    A: dict
    e: dict
    y: dict
    z: dict
    x: dict
    obj_install: object
    obj_links: object
    uncoverable: list

    def objective(self):
        if self.params.objective == "weighted":
            return self.params.w_install * self.obj_install + self.obj_links
        return [self.obj_install, self.obj_links]

    def solve(self, solver: str = "highs", **kw) -> Result:
        obj = self.objective()
        if isinstance(obj, list):
            return self.model.solve_lexicographic(obj, solver, **kw)
        return self.model.solve(obj, solver, **kw)

    def extract(self, res: Result) -> dict:
        installed = [j for j, v in self.y.items() if res.value(v) > 0.5]
        links = [k for k, v in self.z.items() if res.value(v) > 0.5]
        return {
            "installed": installed,
            "n_installed": len(installed),
            "active_links": links,
            "link_cost": res.value(self.obj_links),
            "objective_weighted": self.params.w_install * len(installed)
            + res.value(self.obj_links),
        }


def build_target(inst: Instance, p: TargetParams | None = None) -> TargetModel:
    p = p or TargetParams()
    p.validate()
    if not inst.targets:
        log.warning("Instância sem alvos: a solução ótima trivial é não instalar nada.")

    J = inst.J
    cpos = inst.cand_pos
    pos = {SINK: inst.sink, **cpos}
    nodes = [SINK] + J
    R_cov = inst.R_cov_effective

    # Pré-processamento: A_ij, E e e_ij (arcos dirigidos, inclusive saindo do sink)
    A, e, arcs = {}, {}, []
    for i in nodes:
        for j in nodes:
            if i == j:
                continue
            d = dist(pos[i], pos[j])
            if in_comm_range(d, inst.R_comm):
                A[(i, j)] = 1
                arcs.append((i, j))
                e[(i, j)] = energy_cost(d, inst.R_comm, inst.R_inter)
            else:
                A[(i, j)] = 0

    M_max = p.B * len(J)

    mdl = LinearModel(f"target_{p.variant}_{inst.name}")
    y = {j: mdl.add_var(vtype=BINARY, name=f"y_{j[1]}") for j in J}
    z = {a: mdl.add_var(vtype=BINARY) for a in arcs}
    x = {a: mdl.add_var() for a in arcs}

    obj_install = lin_sum(y.values())
    obj_links = lin_sum(e[a] * z[a] for a in arcs)

    # (k-cobertura) sum_j a_hj y_j >= k_h  para TODO alvo h
    uncoverable = []
    for h, tg in enumerate(inst.targets):
        cover = [j for j in J if dist(tg.position, cpos[j]) <= R_cov]
        if len(cover) < p.k_cov:
            uncoverable.append((tg.id, len(cover)))
        if cover:
            mdl.add_constr(lin_sum(y[j] for j in cover), ">=", p.k_cov, name=f"cov_{tg.id}")
        else:
            # Nenhuma candidata cobre o alvo: 0 >= k_h. Mantém a linha (com uma
            # variável fixa em zero) para que o solver reporte inviabilidade,
            # em vez de omitir a restrição silenciosamente.
            zero = mdl.add_var(lb=0.0, ub=0.0, name=f"nocover_{tg.id}")
            mdl.add_constr(zero, ">=", p.k_cov, name=f"cov_{tg.id}")
    if uncoverable:
        log.warning("%d alvo(s) não admitem cobertura k=%d com as candidatas disponíveis; "
                    "o modelo será inviável. (alvo, nº de candidatas): %s",
                    len(uncoverable), p.k_cov, uncoverable)

    # (grau mínimo) A_sj + sum_{i in J, i != j} A_ij y_i >= g y_j
    for j in J:
        mdl.add_constr(A.get((SINK, j), 0)
                       + lin_sum(y[i] for i in J if i != j and A.get((i, j), 0) == 1)
                       - p.g_conn * y[j], ">=", 0, name=f"gconn_{j[1]}")

    out_a, in_a = {}, {}
    for (u, v) in arcs:
        out_a.setdefault(u, []).append(v)
        in_a.setdefault(v, []).append(u)

    for (u, v) in arcs:
        # enlace só ativa entre pontas instaladas
        if u[0] == "j":
            mdl.add_constr(z[(u, v)] - y[u], "<=", 0)
        if v[0] == "j":
            mdl.add_constr(z[(u, v)] - y[v], "<=", 0)
        # capacidade do fluxo artificial
        mdl.add_constr(x[(u, v)] - M_max * z[(u, v)], "<=", 0)

    # conservação: sum_out - sum_in = B y_j
    for j in J:
        mdl.add_constr(lin_sum(x[(j, v)] for v in out_a.get(j, []))
                       - lin_sum(x[(u, j)] for u in in_a.get(j, []))
                       - p.B * y[j], "==", 0, name=f"flow_{j[1]}")
    # sink recebe todo o fluxo e não envia
    mdl.add_constr(lin_sum(x[(u, SINK)] for u in in_a.get(SINK, []))
                   - p.B * lin_sum(y.values()), "==", 0, name="sink_in")
    sink_out = [x[(SINK, v)] for v in out_a.get(SINK, [])]
    if sink_out:
        mdl.add_constr(lin_sum(sink_out), "==", 0, name="sink_out")

    return TargetModel(inst=inst, params=p, model=mdl, arcs=arcs, A=A, e=e, y=y, z=z, x=x,
                       obj_install=obj_install, obj_links=obj_links, uncoverable=uncoverable)
