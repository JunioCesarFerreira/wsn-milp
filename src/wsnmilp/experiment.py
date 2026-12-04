"""
Execução de experimentos a partir de um config.json.

Cada experimento vive em experiments/AAAA-MM-DD-<nome>/ com:
    config.json   -> grade de casos (este módulo lê)
    results.csv   -> uma linha por (instância, caso, solver, repetição); retomável
    runs/         -> summary.json/output.json de cada execução (ignorado pelo git)
    README.md     -> pergunta, protocolo, resultados e conclusões

Formato do config.json:
{
  "model": "mobile",
  "instances": ["instances/mobile/problem2.json"],      # relativos à raiz do repo
  "solvers": ["gurobi", "highs", "scip"],
  "time_limit": 600, "mip_gap": 1e-4, "threads": null, "repeats": 1,
  "common": {"slot_stride": 10},                        # parâmetros comuns
  "cases": [{"label": "v1", "variant": "v1"},           # cada caso sobrescreve 'common'
            {"label": "v2", "variant": "v2", "solvers": ["gurobi"]}]   # 'solvers' restringe o caso
}

Uso:
    python -m wsnmilp.experiment experiments/<dir>/config.json [--only-solver highs]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
from pathlib import Path

from .cli import parse_overrides, run_case
from .milp import available_solvers
from .models import MODELS

log = logging.getLogger("wsnmilp")

CSV_FIELDS = [
    "instance", "case", "solver", "repeat", "status", "has_solution", "objective", "bound",
    "gap", "runtime_s", "nodes", "n_installed", "energy", "link_cost", "model_vars",
    "model_integer_vars", "model_constrs", "model_nonzeros", "T", "n_slots", "build_s",
    "solver_version", "time_limit", "mip_gap_target", "threads", "params", "timestamp",
    "phases", "cuts", "cut_rounds", "lp_root", "lp_cuts", "cut_s", "cut_lp_s", "cut_sep_s",
    "start_n", "start_energy", "start_obj", "start_s", "start_heur_s",
]
PHASE_KEYS = ("status", "objective", "bound", "gap", "runtime_s")


def _phases_cell(phases) -> str:
    """Fases do objetivo lexicográfico, compactadas em JSON (vazio se não houver)."""
    if not phases:
        return ""
    return json.dumps([{k: p.get(k) for k in PHASE_KEYS} for p in phases])


def repo_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    return start


def run_grid(config_path: Path, only_solver: str | None = None) -> Path:
    config_path = Path(config_path).resolve()
    exp_dir = config_path.parent
    root = repo_root(exp_dir)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    model = cfg["model"]
    params_cls, _ = MODELS[model]
    solvers = [only_solver] if only_solver else cfg.get("solvers", ["highs"])
    avail = available_solvers()
    for s in solvers:
        if s not in avail:
            log.warning("Solver %s indisponível; casos com ele serão pulados.", s)

    csv_path = exp_dir / "results.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((row["instance"], row["case"], row["solver"], row["repeat"]))

    new_file = not csv_path.exists()
    fields = CSV_FIELDS
    if not new_file:  # retomada: mantém o cabeçalho existente (versões antigas têm menos colunas)
        with open(csv_path, newline="", encoding="utf-8") as f:
            fields = next(csv.reader(f))
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        if new_file:
            w.writeheader()
        for inst_rel, case, solver, rep in itertools.product(
                cfg["instances"], cfg["cases"], solvers, range(cfg.get("repeats", 1))):
            if solver not in avail or solver not in case.get("solvers", [solver]):
                continue
            label = case.get("label") or json.dumps(case, sort_keys=True)
            inst_name = Path(inst_rel).stem
            key = (inst_name, label, solver, str(rep))
            if key in done:
                log.info("já executado, pulando: %s", key)
                continue
            overrides = {**cfg.get("common", {}),
                         **{k: v for k, v in case.items() if k not in ("label", "solvers")}}
            params = parse_overrides(params_cls, [f"{k}={v}" for k, v in overrides.items()])
            out_dir = exp_dir / "runs" / f"{inst_name}__{label}__{solver}__r{rep}"
            log.info("executando: %s", key)
            try:
                summ = run_case(model, root / inst_rel, params, solver=solver,
                                time_limit=cfg.get("time_limit"), mip_gap=cfg.get("mip_gap"),
                                threads=cfg.get("threads"), out_dir=out_dir)
            except Exception as exc:  # registra a falha e segue
                log.exception("falhou: %s", key)
                summ = {"status": f"error: {type(exc).__name__}: {exc}", "has_solution": False}
            row = {**summ, "instance": inst_name, "case": label, "solver": solver,
                   "repeat": rep, "params": json.dumps(overrides, sort_keys=True),
                   "phases": _phases_cell(summ.get("phases"))}
            w.writerow(row)
            f.flush()
    return csv_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Executa a grade de um experimento.")
    ap.add_argument("config", type=Path)
    ap.add_argument("--only-solver")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    print(run_grid(args.config, args.only_solver))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
