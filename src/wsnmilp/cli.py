"""
Linha de comando.

    python -m wsnmilp info INSTANCIA
    python -m wsnmilp solve {mobile,target} INSTANCIA [opções]
    python -m wsnmilp generate mobile --candidates N --mobiles M [--seed S] --out ARQ

Exemplos:
    python -m wsnmilp solve mobile instances/mobile/problem2.json --solver highs \
        --set variant=v2 --set slot_stride=10 --time-limit 300 --plots
    python -m wsnmilp solve target instances/target/simlab-targets.json --solver gurobi
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .instance import add_random_candidates, load_instance, save_json, solution_problem_dict
from .milp import SOLVERS, solver_version
from .models import MODELS

log = logging.getLogger("wsnmilp")


def parse_overrides(params_cls, items: list[str] | None):
    """Converte ['k=v', ...] em kwargs tipados conforme os defaults do dataclass."""
    fields = {f.name: f for f in dataclasses.fields(params_cls)}
    kwargs = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--set espera chave=valor, recebeu {item!r}")
        k, v = item.split("=", 1)
        if k not in fields:
            raise SystemExit(f"Parâmetro desconhecido {k!r}. Opções: {sorted(fields)}")
        default = fields[k].default
        if default is None and "bool" in str(fields[k].type):
            kwargs[k] = None if v.lower() in ("none", "auto") else \
                v.lower() in ("1", "true", "yes", "sim")
        elif isinstance(default, bool):
            kwargs[k] = v.lower() in ("1", "true", "yes", "sim")
        elif isinstance(default, int) or (default is None and v.lstrip("-").isdigit()):
            kwargs[k] = int(v)
        elif isinstance(default, float):
            kwargs[k] = float(v)
        else:
            kwargs[k] = v
    return params_cls(**kwargs)


def run_case(model: str, instance_path: str | Path, params, *, solver: str = "highs",
             time_limit: float | None = None, mip_gap: float | None = None,
             threads: int | None = None, verbose: bool = False, add_random: int = 0,
             seed: int = 42, out_dir: Path | None = None, plots: bool = False,
             gif: bool = False) -> dict:
    """Constrói, resolve e (opcionalmente) grava um caso. Retorna um resumo plano."""
    inst = load_instance(instance_path)
    if add_random:
        inst = add_random_candidates(inst, add_random, seed)
    _, build = MODELS[model]

    t0 = time.perf_counter()
    mm = build(inst, params)
    build_s = time.perf_counter() - t0
    stats = mm.model.stats()
    log.info("%s | %s | %s", inst.describe(), params.variant, stats)

    iis = str(out_dir / "model.ilp") if (out_dir and solver == "gurobi") else None
    res = mm.solve(solver, time_limit=time_limit, mip_gap=mip_gap, threads=threads,
                   verbose=verbose, iis_path=iis)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wsnmilp_version": __version__,
        "model": model,
        "instance": inst.name,
        "instance_path": str(instance_path),
        "params": dataclasses.asdict(mm.params),
        "solver": solver,
        "solver_version": solver_version(solver),
        "time_limit": time_limit,
        "mip_gap_target": mip_gap,
        "threads": threads,
        "host": {"python": platform.python_version(), "platform": platform.platform(),
                 "machine": platform.machine(), "processor": platform.processor(),
                 "cpus": os.cpu_count()},
        "build_s": build_s,
        **{f"model_{k}": v for k, v in stats.items()},
        **{k: v for k, v in res.summary().items()},
    }
    if model == "mobile":
        summary.update({"T": mm.T, "n_slots": len(mm.slots), **mm.cut_stats,
                        **mm.start_stats})

    if res.has_solution:
        sol = mm.extract(res)
        summary.update({k: v for k, v in sol.items()
                        if k not in ("installed", "active_links")})
        summary["installed"] = [j[1] for j in sol["installed"]]
        if out_dir:
            save_json(solution_problem_dict(inst, sol["installed"]), out_dir / "output.json")
            if plots or gif:
                _render(model, mm, res, sol, out_dir, plots, gif)
    if out_dir:
        save_json(summary, out_dir / "summary.json")
    return summary


def _render(model, mm, res, sol, out_dir: Path, plots: bool, gif: bool):
    from .viz import plots as P

    inst = mm.inst
    J, cpos = inst.J, inst.cand_pos
    installed = sol["installed"]
    if model == "mobile":
        names = [m.name for m in inst.mobiles]
        T, r = mm.T, mm.r_mobile
        tg = dict(targets=None, q_target=None)
    else:
        names, T, r = [], 0, None
        tg = dict(targets=list(range(len(inst.targets))),
                  q_target={k: t.position for k, t in enumerate(inst.targets)})
    if plots:
        P.plot_candidates_and_paths(F=J, q_fixed=cpos, q_sink=inst.sink, R_comm=inst.R_comm,
                                    mob_names=names, r_mobile=r, T=T, region=inst.region,
                                    out_path=out_dir / "pic_candidates.png",
                                    R_cov=inst.R_cov_effective, **tg)
        P.plot_solution(F=J, installed=installed, q_fixed=cpos, q_sink=inst.sink,
                        R_comm=inst.R_comm, R_inter=inst.R_inter, mob_names=names, T=T,
                        r_mobile=r, region=inst.region, out_path=out_dir / "pic_installed.png",
                        R_cov=inst.R_cov_effective, **tg)
        P.plot_installed_graph(installed=installed, q_fixed=cpos, q_sink=inst.sink,
                               R_comm=inst.R_comm, region=inst.region,
                               out_path=out_dir / "pic_installed_graph.png", **tg)
    if gif and model == "mobile":
        from .viz.gifs import save_routes2_gif, save_routes_gif

        x_val = mm.flows(res)
        args = (installed, mm.r_mobile, [m.name for m in inst.mobiles], inst.sink, cpos,
                inst.R_comm, inst.region, x_val, mm.arcs, mm.T, J)
        save_routes_gif(*args, out_dir_path=out_dir, slots=mm.slots)
        save_routes2_gif(*args, out_dir_path=out_dir, slots=mm.slots)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="wsnmilp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("info", help="descreve uma instância")
    a.add_argument("instance")

    g = sub.add_parser("generate", help="gera uma instância sintética")
    g.add_argument("model", choices=["mobile"])
    g.add_argument("--candidates", type=int, required=True)
    g.add_argument("--mobiles", type=int, required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--spacing", type=float, default=37.5, help="espaçamento médio dos candidatos")
    g.add_argument("--duration", type=int, default=60)
    g.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("solve", help="constrói e resolve um modelo")
    s.add_argument("model", choices=sorted(MODELS))
    s.add_argument("instance")
    s.add_argument("--solver", choices=SOLVERS, default="highs")
    s.add_argument("--set", action="append", metavar="CHAVE=VALOR",
                   help="sobrescreve parâmetros do modelo (repetível), ex.: --set variant=v1")
    s.add_argument("--time-limit", type=float)
    s.add_argument("--mip-gap", type=float)
    s.add_argument("--threads", type=int)
    s.add_argument("--add-random", type=int, default=0, help="n candidatos aleatórios extras")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", type=Path, help="diretório de saída (padrão: results/<...>)")
    s.add_argument("--plots", action="store_true")
    s.add_argument("--gif", action="store_true")
    s.add_argument("-v", "--verbose", action="store_true", help="log do solver")

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    if args.cmd == "info":
        inst = load_instance(args.instance)
        print(inst.describe())
        return 0

    if args.cmd == "generate":
        from .generators import generate_mobile
        data = generate_mobile(args.candidates, args.mobiles, seed=args.seed,
                               spacing=args.spacing, duration=args.duration,
                               name=args.out.stem)
        save_json(data, args.out)
        print(load_instance(args.out).describe())
        print(f"{'saída':>20}: {args.out}")
        return 0

    params_cls, _ = MODELS[args.model]
    params = parse_overrides(params_cls, args.set)
    inst_name = Path(args.instance).stem
    out = args.out or Path("results") / f"{args.model}-{params.variant}-{inst_name}-{args.solver}"
    out.mkdir(parents=True, exist_ok=True)

    summ = run_case(args.model, args.instance, params, solver=args.solver,
                    time_limit=args.time_limit, mip_gap=args.mip_gap, threads=args.threads,
                    verbose=args.verbose, add_random=args.add_random, seed=args.seed,
                    out_dir=out, plots=args.plots, gif=args.gif)

    keys = ("status", "objective", "bound", "gap", "runtime_s", "n_installed",
            "energy", "link_cost", "model_vars", "model_integer_vars", "model_constrs")
    for k in keys:
        if k in summ:
            print(f"{k:>20}: {summ[k]}")
    print(f"{'saída':>20}: {out}")
    return 0 if summ["has_solution"] else 1


if __name__ == "__main__":
    sys.exit(main())
