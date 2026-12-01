"""
Geração de instâncias sintéticas para o modelo mobile.

As instâncias seguem o formato ``problem`` (docs/input-format.md) e imitam a
escala de ``problem2``: candidatos em grade com perturbação, espaçamento médio
~37,5 (para R_comm = 50, cerca de 5-6 vizinhos por candidato), sorvedouro no
centro e trajetórias de três tipos (retângulo fechado, elipse fechada e
poligonal de ida e volta), escritas como expressões em ``t``.

A região cresce com o número de candidatos (densidade constante), de modo que
aumentar ``n_candidates`` aumenta a rede, e não apenas a densidade.

Cada instância é validada: todo (móvel, instante) precisa ter, em R_comm, o
sorvedouro ou um candidato conectado ao sorvedouro pela rede completa de
candidatos. Caso contrário, a geração é refeita com outra semente derivada
(até ``max_tries`` vezes).

Uso:
    python -m wsnmilp generate mobile --candidates 120 --mobiles 14 --seed 1 \
        --out instances/mobile/synthetic/c120-m14-s1.json
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .geometry import dist, in_comm_range
from .instance import load_instance
from .trajectories import make_mobile_trajectory_fn

TRAJECTORY_KINDS = ("rectangle", "ellipse", "polyline")


def _r(v: float) -> float:
    return round(float(v), 1)


def _lin(a: float, b: float) -> str:
    """Expressão de a até b em t ∈ [0, 1]."""
    a, b = _r(a), _r(b)
    if b == a:
        return f"{a}"
    return f"{a} + {_r(b - a)} * t"


def _segments_polyline(pts) -> list[list[str]]:
    return [[_lin(p[0], q[0]), _lin(p[1], q[1])] for p, q in zip(pts[:-1], pts[1:])]


def _random_trajectory(rng: np.random.Generator, kind: str, box: tuple) -> dict:
    """Trajetória aleatória dentro de box = (xmin, ymin, xmax, ymax)."""
    xmin, ymin, xmax, ymax = box
    w, h = xmax - xmin, ymax - ymin
    if kind == "rectangle":
        rw, rh = rng.uniform(0.2, 0.6) * w, rng.uniform(0.2, 0.6) * h
        x0, y0 = rng.uniform(xmin, xmax - rw), rng.uniform(ymin, ymax - rh)
        pts = [(x0, y0), (x0 + rw, y0), (x0 + rw, y0 + rh), (x0, y0 + rh), (x0, y0)]
        return {"is_closed": True, "is_round_trip": False, "path_segments": _segments_polyline(pts)}
    if kind == "ellipse":
        ax, ay = rng.uniform(0.1, 0.3) * w, rng.uniform(0.1, 0.3) * h
        cx, cy = rng.uniform(xmin + ax, xmax - ax), rng.uniform(ymin + ay, ymax - ay)
        seg = [f"{_r(cx)} + {_r(ax)} * np.cos(2 * np.pi * t)",
               f"{_r(cy)} + {_r(ay)} * np.sin(2 * np.pi * t)"]
        return {"is_closed": True, "is_round_trip": False, "path_segments": [seg]}
    if kind == "polyline":
        k = int(rng.integers(2, 5))  # 2 a 4 pontos -> 1 a 3 segmentos
        pts = [(rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)) for _ in range(k)]
        return {"is_closed": False, "is_round_trip": True, "path_segments": _segments_polyline(pts)}
    raise ValueError(f"tipo de trajetória desconhecido: {kind!r}; opções: {TRAJECTORY_KINDS}")


def _candidates_jittered_grid(rng, n: int, region: tuple, jitter: float) -> list[list[float]]:
    xmin, ymin, xmax, ymax = region
    g = math.ceil(math.sqrt(n))
    sx, sy = (xmax - xmin) / g, (ymax - ymin) / g
    cells = [(i, j) for i in range(g) for j in range(g)]
    chosen = rng.choice(len(cells), size=n, replace=False)
    pts = []
    for c in sorted(chosen):
        i, j = cells[c]
        x = xmin + (i + 0.5) * sx + rng.uniform(-0.5, 0.5) * jitter * sx
        y = ymin + (j + 0.5) * sy + rng.uniform(-0.5, 0.5) * jitter * sy
        pts.append([_r(x), _r(y)])
    return pts


def _reachable_from_sink(sink, cands, R) -> set[int]:
    """Índices dos candidatos conectados ao sorvedouro (BFS em d <= R)."""
    seen = {k for k, c in enumerate(cands) if in_comm_range(dist(sink, c), R)}
    queue = deque(seen)
    while queue:
        a = queue.popleft()
        for b, c in enumerate(cands):
            if b not in seen and in_comm_range(dist(cands[a], c), R):
                seen.add(b)
                queue.append(b)
    return seen


def check_mobile_feasible(problem: dict) -> list[tuple[str, int]]:
    """
    Retorna os pares (móvel, instante) sem rota possível até o sorvedouro, mesmo
    com todos os candidatos instalados. Lista vazia = instância viável.
    """
    inst = load_instance({"problem": problem})
    T = problem.get("duration", 60)
    cands = [np.asarray(c, dtype=float) for c in inst.candidates]
    ok = _reachable_from_sink(inst.sink, cands, inst.R_comm)
    bad = []
    for m in inst.mobiles:
        traj = make_mobile_trajectory_fn(m.path_segments, m.is_closed, m.is_round_trip, T, m.speed)
        for t in range(1, T + 1):
            r = traj(t)
            if in_comm_range(dist(r, inst.sink), inst.R_comm):
                continue
            if not any(in_comm_range(dist(r, cands[k]), inst.R_comm) for k in ok):
                bad.append((m.name, t))
    return bad


def generate_mobile(n_candidates: int, n_mobiles: int, *, seed: int = 0,
                    spacing: float = 37.5, R_comm: float = 50.0, R_inter: float = 100.0,
                    duration: int = 60, jitter: float = 0.8, margin: float = 0.1,
                    kinds: tuple = TRAJECTORY_KINDS, name: str | None = None,
                    max_tries: int = 50) -> dict:
    """
    Gera uma instância mobile viável no formato ``{"problem": ..., "generator": ...}``.

    - região quadrada de lado ``spacing * sqrt(n_candidates)``, centrada no sorvedouro (0, 0);
    - candidatos em grade com perturbação ``jitter`` (fração da célula);
    - trajetórias sorteadas entre ``kinds`` dentro da região reduzida por ``margin``.
    """
    if n_candidates < 1 or n_mobiles < 1:
        raise ValueError("n_candidates e n_mobiles devem ser >= 1")
    half = spacing * math.sqrt(n_candidates) / 2
    region = (-half, -half, half, half)
    box = tuple(v * (1 - margin) for v in region)
    name = name or f"c{n_candidates}-m{n_mobiles}-s{seed}"

    for attempt in range(max_tries):
        rng = np.random.default_rng([seed, attempt])
        cands = _candidates_jittered_grid(rng, n_candidates, region, jitter)
        mobiles = []
        for k in range(n_mobiles):
            kind = kinds[int(rng.integers(len(kinds)))]
            mobiles.append({"name": f"mob{k + 1}", "source_code": "node.c", "speed": 5,
                            "time_step": 1, **_random_trajectory(rng, kind, box)})
        problem = {
            "name": name,
            "radius_of_reach": R_comm,
            "radius_of_inter": R_inter,
            "region": [_r(v) for v in region],
            "sink": [0, 0],
            "candidates": cands,
            "mobile_nodes": mobiles,
            "duration": duration,
        }
        if not check_mobile_feasible(problem):
            meta = {"function": "wsnmilp.generators.generate_mobile", "seed": seed,
                    "attempt": attempt, "n_candidates": n_candidates, "n_mobiles": n_mobiles,
                    "spacing": spacing, "jitter": jitter, "margin": margin,
                    "kinds": list(kinds)}
            return {"problem": problem, "generator": meta}
    raise RuntimeError(f"nenhuma instância viável em {max_tries} tentativas ({name}); "
                       "reduza spacing ou aumente n_candidates")
