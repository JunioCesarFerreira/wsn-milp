import pytest

from wsnmilp.geometry import dist
from wsnmilp.instance import load_instance
from wsnmilp.models import MobileParams, TargetParams, build_mobile, build_target
from conftest import SOLVERS

REF = "highs" if "highs" in SOLVERS else (SOLVERS[0] if SOLVERS else None)
needs_solver = pytest.mark.skipif(REF is None, reason="nenhum solver instalado")


# ----------------------------------------------------------------- mobile
@needs_solver
def test_mobile_v2_matches_v1_optimum(tiny_mobile_path):
    """v2 (sem z, multi-commodity, cortes) deve ter o mesmo ótimo da v1."""
    inst = load_instance(tiny_mobile_path)
    objs = {}
    for variant, cuts in (("v1", True), ("v2", False), ("v2", True)):
        mm = build_mobile(inst, MobileParams(variant=variant, cover_cuts=cuts))
        res = mm.solve(REF, mip_gap=1e-9)
        assert res.status == "optimal"
        objs[(variant, cuts)] = res.objective
        sol = mm.extract(res)
        assert sol["objective_weighted"] == pytest.approx(res.objective, rel=1e-7)
    vals = list(objs.values())
    assert max(vals) - min(vals) <= 1e-6 * abs(vals[0]), objs


@needs_solver
def test_mobile_v2_has_no_arc_binaries(tiny_mobile_path):
    inst = load_instance(tiny_mobile_path)
    v1 = build_mobile(inst, MobileParams(variant="v1"))
    v2 = build_mobile(inst, MobileParams(variant="v2"))
    assert v2.model.num_integer == len(inst.candidates)
    assert v1.model.num_integer == len(inst.candidates) + sum(len(a) for a in v1.arcs.values())


@needs_solver
@pytest.mark.parametrize("variant", ["v1", "v2", "v3"])
def test_mobile_flows_reach_sink(tiny_mobile_path, variant):
    inst = load_instance(tiny_mobile_path)
    mm = build_mobile(inst, MobileParams(variant=variant))
    res = mm.solve(REF)
    flows = mm.flows(res)
    installed = set(mm.extract(res)["installed"])
    for t in mm.slots:
        into_sink = sum(v for (i, j, tt), v in flows.items() if tt == t and j[0] == "sink")
        assert into_sink == pytest.approx(len(inst.mobiles) * mm.params.B)
    # nenhum fluxo passa por candidato não instalado
    for (i, j, _), v in flows.items():
        for n in (i, j):
            if n[0] == "j":
                assert n in installed


@needs_solver
def test_mobile_lexicographic_never_installs_more(tiny_mobile_path):
    inst = load_instance(tiny_mobile_path)
    w = build_mobile(inst, MobileParams(objective="weighted", w_install=1.0))
    lx = build_mobile(inst, MobileParams(objective="lexicographic"))
    rw, rl = w.solve(REF), lx.solve(REF)
    assert lx.extract(rl)["n_installed"] <= w.extract(rw)["n_installed"]


def test_mobile_isolated_mobile_raises(tiny_mobile_path):
    inst = load_instance(tiny_mobile_path)
    inst.R_comm = 1.0
    with pytest.raises(ValueError, match="sem nenhum vizinho"):
        build_mobile(inst, MobileParams())


def test_mobile_slot_stride(tiny_mobile_path):
    inst = load_instance(tiny_mobile_path)
    mm = build_mobile(inst, MobileParams(slot_stride=2))
    assert mm.T == 6 and mm.slots == [1, 3, 5]


# ----------------------------------------------------------------- target
@needs_solver
def test_target_k_coverage(tiny_target_path):
    inst = load_instance(tiny_target_path)
    tm = build_target(inst, TargetParams(k_cov=1))
    res = tm.solve(REF)
    assert res.status == "optimal"
    installed = tm.extract(res)["installed"]
    pos = inst.cand_pos
    for tg in inst.targets:
        assert sum(dist(tg.position, pos[j]) <= inst.R_cov for j in installed) >= 1


@needs_solver
def test_target_uncoverable_is_infeasible(tiny_target_path):
    inst = load_instance(tiny_target_path)
    tm = build_target(inst, TargetParams(k_cov=5))
    assert tm.uncoverable
    res = tm.solve(REF)
    assert res.status == "infeasible" and not res.has_solution


# ----------------------------------------------------------------- backends
@pytest.mark.parametrize("solver", SOLVERS)
def test_backends_agree_on_mobile(tiny_mobile_path, solver):
    inst = load_instance(tiny_mobile_path)
    ref = build_mobile(inst, MobileParams()).solve(REF, mip_gap=1e-9).objective
    res = build_mobile(inst, MobileParams()).solve(solver, mip_gap=1e-9)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(ref, rel=1e-7)


@needs_solver
@pytest.mark.parametrize("seed", range(5))
def test_mobile_v1_v2_equivalence_random(tiny_mobile_path, seed):
    """Equivalência v1 x v2 em instâncias perturbadas (candidatos aleatórios extras)."""
    from wsnmilp.instance import add_random_candidates

    inst = add_random_candidates(load_instance(tiny_mobile_path), 12, seed=seed)
    o1 = build_mobile(inst, MobileParams(variant="v1", C0=1.5)).solve(REF, mip_gap=1e-9)
    o2 = build_mobile(inst, MobileParams(variant="v2", C0=1.5)).solve(REF, mip_gap=1e-9)
    assert o1.status == o2.status == "optimal"
    assert o2.objective == pytest.approx(o1.objective, rel=1e-7)


@needs_solver
@pytest.mark.parametrize("seed", [None, 0, 1, 2, 3, 4])
@pytest.mark.parametrize("entry_commodities", [True, False])
def test_mobile_v3_matches_v1_optimum(tiny_mobile_path, seed, entry_commodities):
    """v3 (rede fixa agregada por nó de entrada) tem o mesmo ótimo da v1."""
    from wsnmilp.instance import add_random_candidates

    inst = load_instance(tiny_mobile_path)
    if seed is not None:
        inst = add_random_candidates(inst, 12, seed=seed)
    o1 = build_mobile(inst, MobileParams(variant="v1")).solve(REF, mip_gap=1e-9)
    m3 = build_mobile(inst, MobileParams(variant="v3", entry_commodities=entry_commodities))
    o3 = m3.solve(REF, mip_gap=1e-9)
    assert o1.status == o3.status == "optimal"
    assert o3.objective == pytest.approx(o1.objective, rel=1e-7)
    # as rotas reconstruídas têm o mesmo custo de energia do modelo
    flows = m3.flows(o3)
    energy = sum(v * m3.e[k] for k, v in flows.items())
    assert energy == pytest.approx(m3.extract(o3)["energy"], rel=1e-6)


def test_mobile_v3_rejects_binding_capacity(tiny_mobile_path):
    inst = load_instance(tiny_mobile_path)
    with pytest.raises(ValueError, match="capacidade não limitante"):
        build_mobile(inst, MobileParams(variant="v3", C0=1.5))
