# wsn-milp

Mixed-integer linear programming (MILP) models for planning wireless sensor
networks (WSN): where to install fixed motes so that the network covers what it
must and stays connected to the sink. This repository is the home of the models
and of their evolution: versioned formulations, documented decisions and
reproducible experiments.

## Models

| Model | Question | Versions | Docs |
|---|---|---|---|
| `mobile` | Which fixed motes are needed so that every **mobile** mote can reach the sink at every time slot, at minimum routing cost? | v1 (reference), v2 (default), **v3** (recommended when capacity cannot bind) | [docs/models/mobile.md](docs/models/mobile.md) |
| `target` | Which fixed motes $k$-cover a set of **targets** while forming a network connected to the sink? | **v1** | [docs/models/target.md](docs/models/target.md) |

Shared notation is in [docs/notation.md](docs/notation.md), and design decisions,
with their rationale, are in [docs/decisions.md](docs/decisions.md). Open
questions are tracked in [docs/roadmap.md](docs/roadmap.md).

<p align="center">
  <img src="docs/reference/mobile-v1-gurobi-routes.gif" width="48%" alt="Mobile model: active routes per time slot">
  <img src="docs/reference/target-v1-gurobi-solution.png" width="48%" alt="Target model: installed sensors">
</p>

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[highs,dev]"        # or .[gurobi], .[scip], .[all]

# solve
python -m wsnmilp solve target instances/target/simlab-targets.json --solver highs --plots
python -m wsnmilp solve mobile instances/mobile/problem2.json --solver gurobi \
    --set variant=v2 --time-limit 600 --plots --gif

# change model parameters with --set (repeatable)
python -m wsnmilp solve mobile instances/mobile/problem2.json \
    --set variant=v1 --set slot_stride=10 --set objective=lexicographic

# generate a synthetic mobile instance (deterministic for a given seed)
python -m wsnmilp generate mobile --candidates 120 --mobiles 14 --seed 1 \
    --out instances/mobile/synthetic/c120-m14-s1.json

# tests
pytest
```

Each run writes `output.json` (the input `problem` with only the installed
candidates, ready for Simlab) and `summary.json` (parameters, solver, status,
objective, bound, gap, runtime, model size) to `results/<model>-<variant>-<instance>-<solver>/`.
The format is described in [docs/input-format.md](docs/input-format.md).

Solvers: Gurobi (`gurobipy`, licence required; the `gurobipy` major version must
match the licence, e.g. `pip install "gurobipy>=13,<14"` for a v13 licence), HiGHS (`highspy`) and SCIP
(`pyscipopt`). Each model is built once by a small solver-agnostic layer
([`milp.py`](src/wsnmilp/milp.py)), so every solver receives exactly the same
formulation.

## Repository layout

```
├── src/wsnmilp/
│   ├── instance.py        # load/validate/write instances (Simlab `problem` format; legacy accepted)
│   ├── geometry.py        # d_ij, A_ij, C_ij, e_ij
│   ├── trajectories.py    # discretisation of mobile trajectories
│   ├── milp.py            # solver-agnostic model + Gurobi/HiGHS/SCIP backends
│   ├── models/            # mobile.py (v1, v2, v3), target.py (v1)
│   ├── generators.py      # synthetic mobile instances
│   ├── viz/               # figures and GIFs
│   ├── cli.py             # `python -m wsnmilp ...`
│   └── experiment.py      # runs an experiment grid from a config.json
├── instances/             # input instances, by model (instances/mobile/synthetic: generated)
├── experiments/           # one dated folder per experiment: config, results.csv, README
├── docs/                  # notation, models, decisions, roadmap, input format, reference results
├── notebooks/             # exploratory notes (legacy input format)
└── tests/                 # formulas, I/O, backend agreement, equivalence between model versions
```

## Working conventions

- **A model change gets a new version** (`variant`) when it changes the formulation.
  Keep the previous one runnable, add a test showing what is preserved (same optimum,
  or the stated difference), and update the model's changelog.
- **A decision gets a `D-NNN` entry** in [docs/decisions.md](docs/decisions.md).
- **An experiment gets a folder** `experiments/YYYY-MM-DD-<name>/` with `config.json`
  and a `README.md` that states the question, protocol, results and conclusions.
  Run it with `python -m wsnmilp.experiment experiments/<dir>/config.json`. The runner
  can be resumed and records solver versions and host information in `results.csv`.
- Outputs are not versioned (`results/`, `experiments/*/runs/`). Curated reference
  results go to [docs/reference/](docs/reference/).

## Experiments

| Date | Experiment | Takeaway |
|---|---|---|
| 2026-01-06 | [Solver comparison](experiments/2026-01-06-solver-comparison/report.md) (mobile, pre-v1) | Only Gurobi solved the mobile instance (~172 s); not reproducible (no scripts kept) |
| 2026-11-30 | [Mobile formulations v1 vs v2](experiments/2026-11-30-mobile-formulations/README.md) | Same optimum; v2 always gives a stronger bound and lets HiGHS solve small horizons, but Gurobi is faster with v1 there; the full horizon (T=60) is open for every solver in 300 s |
| 2026-11-30 | [Mobile v3, entry aggregation](experiments/2026-11-30-mobile-v3-entry-aggregation/README.md) | v3 single-commodity solves T=60 to optimality (Gurobi, 85 s; optimum 23,088,319.27, 21 motes) and T=6 on all three solvers |
| 2026-11-30 | [Mobile v3, lexicographic objective](experiments/2026-11-30-mobile-v3-lexicographic/README.md) | Same solution as weighted on `problem2` (21 motes at T=60); faster on Gurobi (51 s), but returns poor energy when phase 1 hits the time limit |
| 2026-11-30 | [Mobile v3, scalability](experiments/2026-11-30-mobile-v3-scalability/README.md) | Gurobi solves up to 60 candidates × 28 mobiles or 120 × 7 in 300 s; 240 candidates stays open (gap 19–26%); HiGHS and SCIP solve none of the 9 instances. The weak LP bound, not model size, is the limit |
| 2026-12-04 | [Mobile v3, connectivity cuts](experiments/2026-12-04-mobile-v3-connectivity-cuts/README.md) | Root-separated connectivity cuts help every solver on every instance: Gurobi solves 7/10 (was 6/10) and is 1.3–6.7× faster; HiGHS and SCIP solve their first synthetic instance and roughly halve their gaps |

## License

See [LICENSE](LICENSE).
