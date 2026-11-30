"""
Leitura, validação e escrita de instâncias.

Formato canônico: o objeto ``problem`` do Simlab (snake_case), estendido com
``targets`` e ``radius_of_cov`` para o modelo de cobertura de alvos. O formato
legado ``simulationModel`` (camelCase, com ``fixedMotes``/``mobileMotes``) é
aceito e convertido na leitura. Ver docs/input-format.md.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Identificadores de nós usados por todos os modelos e pela visualização
SINK = ("sink", "root")


def cand_id(k: int) -> tuple[str, str]:
    """Nó candidato k (0-based) -> ("j", "node{k+1}")."""
    return ("j", f"node{k + 1}")


def mob_id(name: str) -> tuple[str, str]:
    return ("m", name)


@dataclass
class MobileNode:
    name: str
    path_segments: list
    speed: float = 1.0
    time_step: int = 1
    is_closed: bool = False
    is_round_trip: bool = False
    source_code: str = "node.c"


@dataclass
class Target:
    id: str
    position: np.ndarray


@dataclass
class Instance:
    name: str
    sink: np.ndarray
    candidates: list[np.ndarray]
    R_comm: float
    R_inter: float
    region: list[float]
    mobiles: list[MobileNode] = field(default_factory=list)
    targets: list[Target] = field(default_factory=list)
    R_cov: float | None = None
    duration: int | None = None
    raw: dict = field(default_factory=dict)   # objeto 'problem' original (para escrita)
    source: str | None = None

    @property
    def J(self) -> list[tuple[str, str]]:
        return [cand_id(k) for k in range(len(self.candidates))]

    @property
    def cand_pos(self) -> dict:
        return {cand_id(k): p for k, p in enumerate(self.candidates)}

    @property
    def R_cov_effective(self) -> float:
        return self.R_cov if self.R_cov is not None else self.R_comm

    def describe(self) -> str:
        return (f"{self.name}: |J|={len(self.candidates)} |M|={len(self.mobiles)} "
                f"|H|={len(self.targets)} R_comm={self.R_comm} R_inter={self.R_inter}"
                + (f" R_cov={self.R_cov}" if self.R_cov is not None else ""))


# ----------------------------------------------------------------------
# Leitura
# ----------------------------------------------------------------------
def _require(d: dict, key: str, where: str):
    if key not in d:
        raise KeyError(f"Campo obrigatório ausente em {where}: '{key}'")
    return d[key]


def _from_problem(p: dict, source: str | None) -> Instance:
    mobiles = [
        MobileNode(
            name=str(m["name"]),
            path_segments=m["path_segments"],
            speed=float(m.get("speed", 1.0)),
            time_step=int(m.get("time_step", 1)),
            is_closed=bool(m.get("is_closed", False)),
            is_round_trip=bool(m.get("is_round_trip", False)),
            source_code=m.get("source_code", "node.c"),
        )
        for m in p.get("mobile_nodes", [])
    ]
    targets = [
        Target(id=str(t.get("id", k)), position=np.asarray(t["position"], dtype=float))
        for k, t in enumerate(p.get("targets", []))
    ]
    return Instance(
        name=str(p.get("name", Path(source).stem if source else "instance")),
        sink=np.asarray(_require(p, "sink", "problem"), dtype=float),
        candidates=[np.asarray(c, dtype=float) for c in p.get("candidates", [])],
        R_comm=float(_require(p, "radius_of_reach", "problem")),
        R_inter=float(_require(p, "radius_of_inter", "problem")),
        R_cov=float(p["radius_of_cov"]) if "radius_of_cov" in p else None,
        region=list(map(float, p.get("region", [-200, -200, 200, 200]))),
        duration=int(p["duration"]) if "duration" in p else None,
        mobiles=mobiles, targets=targets, raw=copy.deepcopy(p), source=source,
    )


def legacy_to_problem(data: dict) -> dict:
    """Converte o formato legado {'simulationModel': ...} no objeto 'problem'."""
    sm = data["simulationModel"]
    fixed = sm["simulationElements"].get("fixedMotes", [])
    if not fixed:
        raise ValueError("simulationModel sem fixedMotes: não há sink.")
    # sink: mote chamado 'root' (sem diferenciar maiúsculas) ou, na falta, o primeiro
    sink_idx = next((k for k, f in enumerate(fixed) if f.get("name", "").lower() == "root"), 0)
    p = {
        "name": sm.get("name", "instance"),
        "radius_of_reach": sm["radiusOfReach"],
        "radius_of_inter": sm["radiusOfInter"],
        "region": sm.get("region", [-200, -200, 200, 200]),
        "sink": fixed[sink_idx]["position"],
        "candidates": [f["position"] for k, f in enumerate(fixed) if k != sink_idx],
        "mobile_nodes": [
            {
                "name": m["name"],
                "source_code": m.get("sourceCode", "node.c"),
                "speed": m.get("speed", 1.0),
                "time_step": m.get("timeStep", 1),
                "is_closed": m.get("isClosed", False),
                "is_round_trip": m.get("isRoundTrip", False),
                "path_segments": m["functionPath"],
            }
            for m in sm["simulationElements"].get("mobileMotes", [])
        ],
    }
    if "duration" in sm:
        p["duration"] = sm["duration"]
    if "radiusOfCov" in sm:
        p["radius_of_cov"] = sm["radiusOfCov"]
    targets = sm.get("targets", data.get("targets"))
    if targets:
        p["targets"] = targets
    return p


def load_instance(path_or_dict) -> Instance:
    """Aceita caminho para .json ou dict já carregado, em formato 'problem' ou legado."""
    source = None
    if isinstance(path_or_dict, (str, Path)):
        source = str(path_or_dict)
        with open(path_or_dict, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif isinstance(path_or_dict, dict):
        data = path_or_dict
    else:
        raise TypeError("Esperado caminho (str/Path) ou dict.")

    if "problem" in data:
        return _from_problem(data["problem"], source)
    if "simulationModel" in data:
        return _from_problem(legacy_to_problem(data), source)
    raise ValueError("JSON sem bloco 'problem' nem 'simulationModel'.")


# ----------------------------------------------------------------------
# Escrita
# ----------------------------------------------------------------------
def solution_problem_dict(inst: Instance, installed: list) -> dict:
    """
    Objeto 'problem' de saída: igual ao de entrada, mas com 'candidates'
    restrito às posições instaladas (formato consumido pelo Simlab).
    """
    out = copy.deepcopy(inst.raw)
    pos = inst.cand_pos
    out["candidates"] = [[float(pos[j][0]), float(pos[j][1])] for j in installed]
    return {"problem": out}


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=4, default=_json_default)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"Não serializável: {type(o)}")


# ----------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------
def add_random_candidates(inst: Instance, n_new: int, seed: int = 42) -> Instance:
    """Retorna cópia da instância com n_new candidatos uniformes na região."""
    new = copy.deepcopy(inst)
    xmin, ymin, xmax, ymax = new.region
    rng = np.random.default_rng(seed)
    for _ in range(n_new):
        p = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)])
        new.candidates.append(p)
        new.raw.setdefault("candidates", []).append(p.tolist())
    return new
