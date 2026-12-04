"""
Cortes de conectividade para o modelo mobile (separação no nó raiz).

Desigualdade (válida para v1, v2 e v3): para cada par (móvel m, instante t) que
não alcança o sorvedouro diretamente, seja S = N(m,t) o conjunto de candidatos ao
alcance do móvel. Todo conjunto C de candidatos que separa S do sorvedouro na
rede fixa precisa conter um nó instalado:

    sum_{j in C} y_j >= 1.

O corte de cobertura (C = S) é o caso particular já presente em v2/v3. Os demais
cortes exigem, além de cobertura, um caminho de nós instalados até o sorvedouro,
que é exatamente o que a relaxação de v3 (big-M = demanda total) não enxerga.

Separação: dado y* da relaxação linear, calcula o fluxo máximo de S ao
sorvedouro numa rede com divisão de nós (capacidade y*_j no arco j_in -> j_out,
infinita nos demais). Se o fluxo for < 1, o corte mínimo dá um C violado.
Adicionamos os dois cortes mínimos extremos (o mais próximo de S e o mais
próximo do sorvedouro).

Laço no nó raiz: resolve o LP, separa para todos os conjuntos S distintos,
adiciona os cortes violados e repete até não haver violação, até ``max_rounds``
rodadas ou até a melhora do limitante estagnar. Os cortes ficam no modelo como
restrições comuns, de modo que qualquer backend (Gurobi, HiGHS, SCIP) os usa.
"""
from __future__ import annotations

import logging
import time
from collections import deque

from ..instance import SINK
from ..milp import LinearModel, lin_sum

log = logging.getLogger("wsnmilp")

INF = float("inf")


class ConnectivitySeparator:
    """Rede com divisão de nós sobre os candidatos; reutilizada a cada separação."""

    def __init__(self, J: list, fixed_arcs: list):
        self.J = list(J)
        self.idx = {j: i for i, j in enumerate(self.J)}
        n = len(self.J)
        self.n_nodes = 2 * n + 1          # in(i) = 2i, out(i) = 2i+1, sorvedouro = 2n
        self.T = 2 * n
        self.head: list[int] = []
        self.base_cap: list[float] = []
        self.adj: list[list[int]] = [[] for _ in range(self.n_nodes)]
        self.node_arc = [0] * n           # índice do arco in(i) -> out(i)
        for i in range(n):
            self.node_arc[i] = self._add(2 * i, 2 * i + 1, 0.0)
        for (a, b) in fixed_arcs:
            ia = self.idx[a]
            if b == SINK:
                self._add(2 * ia + 1, self.T, INF)
            else:
                self._add(2 * ia + 1, 2 * self.idx[b], INF)

    def _add(self, u: int, v: int, cap: float) -> int:
        k = len(self.head)
        self.head += [v, u]
        self.base_cap += [cap, 0.0]
        self.adj[u].append(k)
        self.adj[v].append(k + 1)
        return k

    def separate(self, ystar: dict, S, tol: float = 1e-4) -> list[frozenset]:
        """Cortes C com sum y*(C) < 1 que separam S do sorvedouro (lista vazia se nenhum)."""
        cap = list(self.base_cap)
        for i, j in enumerate(self.J):
            cap[self.node_arc[i]] = max(0.0, ystar[j])
        sources = [2 * self.idx[j] for j in S]
        head, adj, T = self.head, self.adj, self.T
        flow, target = 0.0, 1.0 - tol
        while flow < target:
            # BFS a partir de todas as fontes (arcos fonte -> in(j) têm capacidade infinita)
            parent = [-1] * self.n_nodes
            seen = [False] * self.n_nodes
            for s in sources:
                seen[s] = True
            q = deque(sources)
            while q and not seen[T]:
                u = q.popleft()
                for k in adj[u]:
                    v = head[k]
                    if not seen[v] and cap[k] > 1e-12:
                        seen[v] = True
                        parent[v] = k
                        q.append(v)
            if not seen[T]:
                break
            # gargalo e aumento
            bott, v = 1.0 - flow, T
            while parent[v] != -1:
                k = parent[v]
                bott = min(bott, cap[k])
                v = head[k ^ 1]
            v = T
            while parent[v] != -1:
                k = parent[v]
                cap[k] -= bott
                cap[k ^ 1] += bott
                v = head[k ^ 1]
            flow += bott
        if flow >= target:
            return []
        # corte do lado das fontes: nós alcançáveis no residual
        reach = self._reach(sources, cap, forward=True)
        c1 = frozenset(self.J[i] for i in range(len(self.J))
                       if reach[2 * i] and not reach[2 * i + 1])
        # corte do lado do sorvedouro: nós que alcançam T no residual
        back = self._reach([T], cap, forward=False)
        c2 = frozenset(self.J[i] for i in range(len(self.J))
                       if back[2 * i + 1] and not back[2 * i])
        return [c1] if c1 == c2 else [c1, c2]

    def _reach(self, starts, cap, forward: bool) -> list[bool]:
        seen = [False] * self.n_nodes
        for s in starts:
            seen[s] = True
        q = deque(starts)
        head, adj = self.head, self.adj
        while q:
            u = q.popleft()
            for k in adj[u]:
                v = head[k]
                # para frente: arco k (u -> v) com folga; para trás: arco reverso (v -> u) com folga
                ok = cap[k] > 1e-12 if forward else cap[k ^ 1] > 1e-12
                if ok and not seen[v]:
                    seen[v] = True
                    q.append(v)
        return seen


def terminal_sets(mm) -> list[frozenset]:
    """Conjuntos S = N(m,t) ∩ J distintos, para os pares que não alcançam o sorvedouro."""
    sets = set()
    for t in mm.slots:
        nbrs: dict = {}
        for (i, j) in mm.arcs[t]:
            if i[0] == "m":
                nbrs.setdefault(i, set()).add(j)
        for mn, S in nbrs.items():
            if mm.demand.get((mn[1], t), 0) > 0 and SINK not in S:
                sets.add(frozenset(S))
    return sorted(sets, key=lambda s: (len(s), sorted(x[1] for x in s)))


def fixed_arcs(mm) -> list:
    """Arcos com origem candidata (invariantes no tempo)."""
    t0 = mm.slots[0]
    return [(a, b) for (a, b) in mm.arcs[t0] if a[0] == "j"]


def _y_master(mm, terms) -> tuple[LinearModel, dict]:
    """LP reduzido em y: min sum y  s.a.  y(S) >= 1 para cada conjunto S (cobertura)."""
    lp = LinearModel("conn_master")
    yv = {j: lp.add_var(ub=1.0) for j in mm.inst.J}
    for S in terms:
        lp.add_constr(lin_sum(yv[j] for j in S), ">=", 1)
    return lp, yv


def add_connectivity_cuts(mm, solver: str, objective=None, *, lp: str = "y",
                          max_rounds: int = 30, time_limit: float | None = None,
                          tol: float = 1e-4, stall_rounds: int = 3,
                          stall_rel: float = 1e-4) -> dict:
    """
    Laço de cortes no nó raiz; adiciona os cortes encontrados a ``mm.model``.

    lp="y" (padrão): separa sobre o LP reduzido em y (min sum y com cobertura e
    cortes), que tem |J| variáveis e resolve em milissegundos. É onde está o gap:
    a parte de energia da relaxação já é justa (docs/models/mobile.md).
    lp="full": separa sobre a relaxação do modelo completo com ``objective``
    (mais cara: o LP é refeito do zero a cada rodada).

    Estatísticas: cut_rounds, cuts, lp_root e lp_cuts (valor do LP usado na
    separação, antes e depois dos cortes; com lp="y" é o limitante do número de
    nós), cut_s, cut_lp_s, cut_sep_s.
    """
    if lp not in ("y", "full"):
        raise ValueError("lp deve ser 'y' ou 'full'")
    t_start = time.perf_counter()
    sep = ConnectivitySeparator(mm.inst.J, fixed_arcs(mm))
    terms = terminal_sets(mm)
    if lp == "y":
        lp_model, yvars = _y_master(mm, terms)
        lp_obj = lin_sum(yvars.values())
    else:
        if objective is None:
            raise ValueError("lp='full' requer objective")
        lp_model, yvars, lp_obj = mm.model, mm.y, objective
    added: list = []
    seen: set = set()
    lp_root = lp_last = None
    history: list[float] = []
    rounds, lp_s, sep_s = 0, 0.0, 0.0
    for rounds in range(1, max_rounds + 1):
        tl = None
        if time_limit is not None:
            tl = time_limit - (time.perf_counter() - t_start)
            if tl <= 1.0:
                rounds -= 1
                break
        t_lp = time.perf_counter()
        res = lp_model.solve(lp_obj, solver, relax=True, time_limit=tl)
        lp_s += time.perf_counter() - t_lp
        if not res.has_solution or res.status != "optimal":
            log.warning("cortes: LP da rodada %d terminou com status %s; parando.",
                        rounds, res.status)
            rounds -= 1
            break
        lp_last = res.objective
        if lp_root is None:
            lp_root = lp_last
        history.append(lp_last)
        ystar = {j: res.value(v) for j, v in yvars.items()}
        new = []
        t_sep = time.perf_counter()
        for S in terms:
            for C in sep.separate(ystar, S, tol):
                if C and C not in seen:
                    seen.add(C)
                    new.append(C)
        sep_s += time.perf_counter() - t_sep
        log.info("cortes: rodada %d, LP = %.6g, %d novos cortes", rounds, lp_last, len(new))
        if not new:
            break
        for C in new:
            lp_model.add_constr(lin_sum(yvars[j] for j in C), ">=", 1, name="conn")
        added += new
        if len(history) > stall_rounds:
            old = history[-1 - stall_rounds]
            if abs(lp_last - old) <= stall_rel * max(1.0, abs(old)):
                log.info("cortes: limitante estagnado; parando.")
                break
    if lp == "y":
        for C in added:
            mm.model.add_constr(lin_sum(mm.y[j] for j in C), ">=", 1, name="conn")
    return {"cut_rounds": rounds, "cuts": len(added), "lp_root": lp_root,
            "lp_cuts": lp_last, "cut_s": time.perf_counter() - t_start,
            "cut_lp_s": lp_s, "cut_sep_s": sep_s}
