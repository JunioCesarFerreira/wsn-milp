"""
Heurística construtiva para o modelo mobile, usada como solução inicial (MIP start).

Ideia: uma solução viável é um conjunto Y de candidatos instalados tal que, para
cada par (móvel m, instante t) que não alcança o sorvedouro diretamente, algum nó
de N(m,t) ∩ Y tenha um caminho de nós de Y até o sorvedouro. Quando a capacidade
não limita, o roteamento ótimo dado Y são caminhos mínimos (custo e_ab), e o
objetivo de Y pode ser calculado exatamente sem resolver nenhum LP.

1. Construção gulosa (Steiner com pesos nos nós): a árvore começa no sorvedouro.
   A cada passo, uma busca em largura 0-1 a partir da árvore dá, para cada
   candidato j, o caminho com menos nós novos até a árvore. Escolhe o j que
   maximiza (conjuntos S = N(m,t) ainda não atendidos que o caminho atende) /
   (nós novos), e instala o caminho. Os conjuntos são bitsets (int do Python).
2. Busca local: remove nós (se a solução continua viável e o objetivo melhora)
   e acrescenta nós (se a economia de energia paga o custo do nó; só no
   objetivo ponderado).
3. Reinícios: as rodadas após a primeira perturbam os escores do guloso.
4. Busca local iterada: remove de 1 a 3 nós da melhor solução, repara com o
   guloso a partir do que continua conectado, aplica a busca local e aceita se
   melhorar.

O objetivo comparado é o do modelo: w|Y| + E(Y) no ponderado, (|Y|, E(Y)) no
lexicográfico. A solução completa (fluxos de v1/v2/v3) vem de
``LinearModel.solve_fixed``: fixado y, o LP dá o melhor roteamento.
"""
from __future__ import annotations

import heapq
import logging
import random
import time
from collections import deque

import numpy as np

from ..instance import SINK
from ..milp import BINARY
from .connectivity import fixed_arcs

log = logging.getLogger("wsnmilp")

INF = float("inf")


class CoverTreeHeuristic:
    def __init__(self, mm):
        self.mm = mm
        J = list(mm.inst.J)
        self.J = J
        self.idx = {j: i for i, j in enumerate(J)}
        self.weighted = mm.params.objective == "weighted"
        self.w = mm.params.w_install
        t0 = mm.slots[0]
        # rede fixa (simétrica entre candidatos); listas ordenadas para ser determinística
        self.nbr: dict = {j: [] for j in J}
        self.e_fix: dict = {}
        to_sink = []
        for (a, b) in fixed_arcs(mm):
            self.e_fix[(a, b)] = mm.e[(a, b, t0)]
            if b == SINK:
                to_sink.append(a)
            else:
                self.nbr[a].append(b)
        self.to_sink = sorted(to_sink, key=self.idx.get)
        for j in J:
            self.nbr[j].sort(key=self.idx.get)
        # pares (m, t): saídas com custo, achatadas para o cálculo vetorizado da energia.
        # Índice len(J) representa o sorvedouro (distância 0).
        n = len(J)
        k_idx, e_val, b_val, starts = [], [], [], []
        sets: dict = {}
        for t in mm.slots:
            outs: dict = {}
            for (i, j) in mm.arcs[t]:
                if i[0] == "m":
                    outs.setdefault(i, []).append((j, mm.e[(i, j, t)]))
            for mn in sorted(outs, key=lambda m: m[1]):
                b = mm.demand.get((mn[1], t), 0.0)
                if b <= 0:
                    continue
                lst = outs[mn]
                starts.append(len(k_idx))
                b_val.append(b)
                for k, e in lst:
                    k_idx.append(n if k == SINK else self.idx[k])
                    e_val.append(e)
                if all(k != SINK for k, _ in lst):
                    sets.setdefault(frozenset(k for k, _ in lst), None)
        self.k_idx = np.array(k_idx, dtype=np.int64)
        self.e_val = np.array(e_val, dtype=float)
        self.b_val = np.array(b_val, dtype=float)
        self.starts = np.array(starts, dtype=np.int64)
        self.sets = list(sets)
        self.all_mask = (1 << len(self.sets)) - 1
        self.mask = {j: 0 for j in J}
        for i, S in enumerate(self.sets):
            for j in S:
                self.mask[j] |= 1 << i

    # ------------------------------------------------------------------ avaliação
    def connected(self, Y: set) -> set:
        """Nós de Y com caminho em Y até o sorvedouro."""
        seen = {j for j in self.to_sink if j in Y}
        q = deque(seen)
        while q:
            u = q.popleft()
            for v in self.nbr[u]:
                if v in Y and v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen

    def covered(self, R) -> int:
        m = 0
        for j in R:
            m |= self.mask[j]
        return m

    def feasible(self, Y: set) -> bool:
        return self.covered(self.connected(Y)) == self.all_mask

    def dist_to_sink(self, Y: set) -> np.ndarray:
        """Custo do caminho mínimo de cada nó de Y ao sorvedouro (inf fora de Y)."""
        D = np.full(len(self.J) + 1, INF)
        D[-1] = 0.0
        heap = []
        for a in self.to_sink:
            if a in Y:
                d = self.e_fix[(a, SINK)]
                ia = self.idx[a]
                if d < D[ia]:
                    D[ia] = d
                    heap.append((d, ia, a))
        heapq.heapify(heap)
        while heap:
            d, iu, u = heapq.heappop(heap)
            if d > D[iu]:
                continue
            for v in self.nbr[u]:       # arco v -> u (a rede fixa é simétrica)
                if v in Y:
                    nd = d + self.e_fix[(v, u)]
                    iv = self.idx[v]
                    if nd < D[iv]:
                        D[iv] = nd
                        heapq.heappush(heap, (nd, iv, v))
        return D

    def energy(self, Y: set) -> float:
        """Energia ótima dado Y (caminhos mínimos; exata se a capacidade não limita)."""
        D = self.dist_to_sink(Y)
        best = np.minimum.reduceat(self.e_val + D[self.k_idx], self.starts)
        return float(self.b_val @ best)

    def score(self, Y: set):
        E = self.energy(Y)
        return self.w * len(Y) + E if self.weighted else (len(Y), E)

    # ------------------------------------------------------------------ construção
    def construct(self, rng: random.Random | None = None, noise: float = 0.0,
                  tree0: set | None = None) -> set:
        """Árvore gulosa; ``tree0`` (conectado ao sorvedouro) é o ponto de partida."""
        tree: set = set(tree0 or ())
        unc = self.all_mask & ~self.covered(tree)
        while unc:
            # BFS 0-1 a partir do sorvedouro: entrar num nó da árvore custa 0, num novo, 1
            dist, par, cum = {}, {}, {}
            dq = deque()
            for a in self.to_sink:
                c = 0 if a in tree else 1
                dist[a], par[a] = c, None
                cum[a] = 0 if c == 0 else self.mask[a]
                (dq.appendleft if c == 0 else dq.append)(a)
            done = set()
            while dq:
                u = dq.popleft()
                if u in done:
                    continue
                done.add(u)
                for v in self.nbr[u]:
                    c = 0 if v in tree else 1
                    nd = dist[u] + c
                    if nd < dist.get(v, 9**9):
                        dist[v], par[v] = nd, u
                        cum[v] = cum[u] | (0 if c == 0 else self.mask[v])
                        (dq.appendleft if c == 0 else dq.append)(v)
            best, best_sc = None, -1.0
            for j, d in dist.items():
                if d == 0:
                    continue
                gain = (cum[j] & unc).bit_count()
                if gain == 0:
                    continue
                sc = gain / d
                if rng is not None and noise > 0:
                    sc *= 1.0 + noise * rng.random()
                if sc > best_sc:
                    best, best_sc = j, sc
            if best is None:
                raise ValueError("heurística: há pares (móvel, instante) sem caminho possível "
                                 "até o sorvedouro na rede de candidatos")
            v = best
            while v is not None:
                tree.add(v)
                v = par[v]
            unc &= ~self.covered(tree)
        return tree

    # ------------------------------------------------------------------ busca local
    def improve(self, Y: set, rng: random.Random | None = None, add: bool = True):
        """Remoções e (no ponderado) inserções que melhoram o objetivo, até convergir."""
        Y = set(Y)
        cur = self.score(Y)
        changed = True
        while changed:
            changed = False
            order = sorted(Y, key=lambda j: (self.mask[j].bit_count(), self.idx[j]))
            if rng is not None:
                rng.shuffle(order)
                order.sort(key=lambda j: self.mask[j].bit_count())  # estável: embaralha empates
            for j in order:
                Z = Y - {j}
                if not self.feasible(Z):
                    continue
                sc = self.score(Z)
                if sc < cur:
                    Y, cur, changed = Z, sc, True
            if not (add and self.weighted):
                continue
            # inserções: só candidatos adjacentes à rede atual (ou ao sorvedouro) mudam rotas
            front = {v for u in Y for v in self.nbr[u] if v not in Y}
            front |= {a for a in self.to_sink if a not in Y}
            for j in sorted(front, key=self.idx.get):
                Z = Y | {j}
                sc = self.score(Z)
                if sc < cur:
                    Y, cur, changed = Z, sc, True
        return Y, cur

    def run(self, restarts: int = 20, ils_iters: int = 200, seed: int = 0,
            time_limit: float | None = None, noise: float = 0.3) -> tuple[set, float]:
        t0 = time.perf_counter()
        rng = random.Random(seed)

        def out_of_time():
            return time_limit is not None and time.perf_counter() - t0 > time_limit

        best, best_sc = None, None
        for r in range(max(1, restarts)):
            if r and out_of_time():
                break
            Y = self.construct(rng if r else None, noise if r else 0.0)
            Y, sc = self.improve(Y, rng if r else None, add=False)
            if best_sc is None or sc < best_sc:
                best, best_sc = Y, sc
        best, best_sc = self.improve(best)
        self.ils_improvements = 0
        for _ in range(ils_iters):
            if out_of_time():
                break
            order = sorted(best, key=self.idx.get)
            drop = set(rng.sample(order, min(len(order), rng.randint(1, 3))))
            Y = self.construct(rng, noise, tree0=self.connected(best - drop))
            Y, sc = self.improve(Y, rng)
            if sc < best_sc:
                best, best_sc = Y, sc
                self.ils_improvements += 1
        return best, self.energy(best)


def mobile_start(mm, *, restarts: int = 20, ils_iters: int = 200, seed: int = 0,
                 time_limit: float | None = None,
                 lp_solver: str = "highs") -> tuple[np.ndarray | None, dict]:
    """
    Solução inicial completa para ``mm.model`` e estatísticas
    (start_n, start_energy, start_obj, start_s, start_heur_s).
    Devolve (None, stats) se o LP de completamento falhar.
    """
    t0 = time.perf_counter()
    h = CoverTreeHeuristic(mm)
    Y, energy = h.run(restarts=restarts, ils_iters=ils_iters, seed=seed,
                      time_limit=time_limit)
    heur_s = time.perf_counter() - t0
    fixed = {v: (1.0 if j in Y else 0.0) for j, v in mm.y.items()}
    res = mm.model.solve_fixed(mm.obj_energy, fixed, lp_solver)
    stats = {"start_n": len(Y), "start_energy": energy, "start_heur_s": heur_s}
    if not res.has_solution or res.status != "optimal":
        log.warning("heurística: LP de completamento terminou com status %s; sem MIP start.",
                    res.status)
        stats["start_s"] = time.perf_counter() - t0
        return None, stats
    x = np.array(res.x, dtype=float)
    # binárias: y já é exato; z (v1) vai a 1 onde há fluxo (o LP já respeita x <= C z, z <= y)
    for k, vt in enumerate(mm.model.vtype):
        if vt == BINARY:
            x[k] = 1.0 if x[k] > 1e-9 else 0.0
    stats["start_energy"] = res.objective
    stats["start_obj"] = mm.params.w_install * len(Y) + res.objective
    stats["start_s"] = time.perf_counter() - t0
    log.info("heurística: %d nós, energia %.6g (%.2f s)", len(Y), res.objective,
             stats["start_s"])
    return x, stats
