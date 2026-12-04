import pytest

from wsnmilp.generators import generate_mobile
from wsnmilp.instance import load_instance
from wsnmilp.models.heuristic import CoverTreeHeuristic, mobile_start
from wsnmilp.models.mobile import MobileParams, build_mobile
from conftest import SOLVERS

needs_highs = pytest.mark.skipif("highs" not in SOLVERS, reason="HiGHS não instalado")


def _gen(seed):
    return load_instance(generate_mobile(25, 3, seed=seed, duration=8))


@needs_highs
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_heuristic_is_feasible_and_energy_is_exact(seed):
    """Y viável; a energia por caminhos mínimos coincide com o LP de completamento (v3)."""
    mm = build_mobile(_gen(seed), MobileParams(variant="v3", C0=100))
    h = CoverTreeHeuristic(mm)
    Y, energy = h.run(restarts=5, ils_iters=50)
    assert h.feasible(Y)
    x, st = mobile_start(mm, restarts=5, ils_iters=50)
    assert x is not None
    assert st["start_n"] == len(Y)
    assert st["start_energy"] == pytest.approx(energy, rel=1e-6)


@needs_highs
@pytest.mark.parametrize("variant", ["v1", "v2", "v3"])
def test_mip_start_keeps_the_optimum(tiny_mobile_path, variant):
    inst = load_instance(tiny_mobile_path)
    base = build_mobile(inst, MobileParams(variant=variant)).solve("highs", mip_gap=1e-9)
    mm = build_mobile(inst, MobileParams(variant=variant, mip_start=True))
    res = mm.solve("highs", mip_gap=1e-9)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(base.objective, rel=1e-7)
    assert mm.start_stats["start_obj"] >= res.objective - 1e-6
    # a solução inicial satisfaz todas as restrições do modelo
    x, _ = mobile_start(mm)
    m = mm.model
    for idx, val, lo, hi in zip(m.row_idx, m.row_val, m.row_lo, m.row_hi):
        act = float(val @ x[idx])
        assert lo - 1e-6 <= act <= hi + 1e-6


@needs_highs
def test_mip_start_lexicographic(tiny_mobile_path):
    inst = load_instance(tiny_mobile_path)
    kw = dict(variant="v3", objective="lexicographic")
    base = build_mobile(inst, MobileParams(**kw)).solve("highs", mip_gap=1e-9)
    res = build_mobile(inst, MobileParams(**kw, mip_start=True)).solve("highs", mip_gap=1e-9)
    assert res.objective == pytest.approx(base.objective, rel=1e-7)


@pytest.mark.parametrize("solver", [s for s in ("gurobi", "highs", "scip") if s in SOLVERS])
def test_solver_receives_start(solver):
    """Com tempo mínimo, o incumbente nunca é pior que a solução inicial."""
    mm = build_mobile(_gen(4), MobileParams(variant="v3", C0=100, mip_start=True,
                                            conn_cuts=False))
    res = mm.solve(solver, time_limit=1)
    assert res.has_solution
    assert res.objective <= mm.start_stats["start_obj"] + 1e-6


def test_heuristic_is_deterministic():
    mm = build_mobile(_gen(5), MobileParams(variant="v3", C0=100))
    a = CoverTreeHeuristic(mm).run(restarts=5, ils_iters=30, seed=7)
    b = CoverTreeHeuristic(mm).run(restarts=5, ils_iters=30, seed=7)
    assert a == b
