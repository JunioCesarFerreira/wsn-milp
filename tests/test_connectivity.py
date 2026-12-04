import pytest

from wsnmilp.generators import generate_mobile
from wsnmilp.instance import SINK, load_instance
from wsnmilp.models.connectivity import (ConnectivitySeparator, add_connectivity_cuts,
                                         terminal_sets)
from wsnmilp.models.mobile import MobileParams, build_mobile

A, B, C, D = ("j", "a"), ("j", "b"), ("j", "c"), ("j", "d")


def _sep():
    # a - b - c - sink, e um atalho a - d - sink
    arcs = [(A, B), (B, A), (B, C), (C, B), (C, SINK), (A, D), (D, A), (D, SINK)]
    return ConnectivitySeparator([A, B, C, D], arcs)


def test_separator_finds_vertex_cut():
    sep = _sep()
    y = {A: 1.0, B: 0.3, C: 1.0, D: 0.2}
    cuts = sep.separate(y, [A])
    # fluxo máximo = 0.3 (via b) + 0.2 (via d) = 0.5 < 1; os dois cortes mínimos
    # extremos têm valor 0.5: {b, d} e, do lado do sorvedouro, {b, d} também
    assert cuts and all(sum(y[j] for j in cut) == pytest.approx(0.5) for cut in cuts)
    assert frozenset({B, D}) in cuts


def test_separator_returns_nothing_when_connected():
    sep = _sep()
    assert sep.separate({A: 1.0, B: 0.0, C: 0.0, D: 1.0}, [A]) == []
    assert sep.separate({A: 0.5, B: 0.5, C: 0.5, D: 0.5}, [B, D]) == []  # d -> sink


def test_separator_cut_includes_terminal_set():
    sep = _sep()
    cuts = sep.separate({A: 0.4, B: 1.0, C: 1.0, D: 1.0}, [A])
    assert cuts == [frozenset({A})]


def _solve(inst, **kw):
    mm = build_mobile(inst, MobileParams(**kw))
    res = mm.solve("highs", time_limit=120)
    assert res.status == "optimal"
    return mm, res


@pytest.mark.parametrize("cut_lp", ["y", "full"])
def test_cuts_are_valid_and_keep_the_optimum(tiny_mobile_path, cut_lp):
    inst = load_instance(tiny_mobile_path)
    _, base = _solve(inst, variant="v3", conn_cuts=False)
    mm, res = _solve(inst, variant="v3", conn_cuts=True, cut_lp=cut_lp)
    assert res.objective == pytest.approx(base.objective, rel=1e-6)
    assert mm.cut_stats["lp_cuts"] >= mm.cut_stats["lp_root"] - 1e-6
    # todo corte adicionado é satisfeito pela solução inteira ótima
    rows = [k for k, n in enumerate(mm.model.row_names) if n == "conn"]
    assert len(rows) == mm.cut_stats["cuts"]
    for k in rows:
        val = sum(v * res.x[i] for i, v in zip(mm.model.row_idx[k], mm.model.row_val[k]))
        assert val >= 1 - 1e-6


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cuts_keep_the_optimum_on_generated_instances(seed):
    inst = load_instance(generate_mobile(25, 3, seed=seed, duration=8))
    _, base = _solve(inst, variant="v3", C0=100, conn_cuts=False)
    _, v3c = _solve(inst, variant="v3", C0=100, conn_cuts=True)
    _, v2c = _solve(inst, variant="v2", C0=100, conn_cuts=True)
    assert v3c.objective == pytest.approx(base.objective, rel=1e-6)
    assert v2c.objective == pytest.approx(base.objective, rel=1e-6)


def test_terminal_sets_skip_sink_neighbours(tiny_mobile_path):
    mm = build_mobile(load_instance(tiny_mobile_path), MobileParams(variant="v3"))
    sets = terminal_sets(mm)
    assert sets and all(SINK not in S and all(j[0] == "j" for j in S) for S in sets)


def test_y_lp_bound_increases(tiny_mobile_path):
    mm = build_mobile(load_instance(tiny_mobile_path), MobileParams(variant="v3"))
    st = add_connectivity_cuts(mm, "highs")
    assert st["lp_cuts"] >= st["lp_root"] - 1e-9


def test_conn_cuts_default_follows_variant(tiny_mobile_path):
    inst = load_instance(tiny_mobile_path)
    assert build_mobile(inst, MobileParams(variant="v3")).params.conn_cuts is True
    assert build_mobile(inst, MobileParams(variant="v2")).params.conn_cuts is False
    assert build_mobile(inst, MobileParams(variant="v3", conn_cuts=False)).params.conn_cuts is False
    p = MobileParams(variant="v3")
    build_mobile(inst, p)
    assert p.conn_cuts is None  # os parâmetros do chamador não são alterados


def test_parse_overrides_optional_bool():
    from wsnmilp.cli import parse_overrides
    assert parse_overrides(MobileParams, ["conn_cuts=false"]).conn_cuts is False
    assert parse_overrides(MobileParams, ["conn_cuts=true"]).conn_cuts is True
    assert parse_overrides(MobileParams, ["conn_cuts=auto"]).conn_cuts is None
