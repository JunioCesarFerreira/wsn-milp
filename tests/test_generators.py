import copy

import pytest

from wsnmilp.generators import check_mobile_feasible, generate_mobile
from wsnmilp.instance import load_instance
from wsnmilp.models.mobile import MobileParams, build_mobile


def test_deterministic_and_seed_dependent():
    a = generate_mobile(30, 4, seed=3)
    b = generate_mobile(30, 4, seed=3)
    c = generate_mobile(30, 4, seed=4)
    assert a == b
    assert a["problem"]["candidates"] != c["problem"]["candidates"]


def test_shape_and_feasibility():
    data = generate_mobile(50, 5, seed=1, duration=20)
    p = data["problem"]
    assert len(p["candidates"]) == 50 and len(p["mobile_nodes"]) == 5
    assert p["duration"] == 20
    assert check_mobile_feasible(p) == []
    xmin, ymin, xmax, ymax = p["region"]
    assert all(xmin <= x <= xmax and ymin <= y <= ymax for x, y in p["candidates"])
    # região cresce com o número de candidatos (densidade constante)
    big = generate_mobile(200, 1, seed=1)["problem"]["region"]
    assert big[2] - big[0] == pytest.approx(2 * (xmax - xmin), rel=1e-3)


def test_infeasibility_is_detected():
    p = copy.deepcopy(generate_mobile(30, 2, seed=2, duration=10)["problem"])
    p["mobile_nodes"][0]["path_segments"] = [["5000", "5000 + 10 * t"]]
    bad = check_mobile_feasible(p)
    assert bad and all(name == p["mobile_nodes"][0]["name"] for name, _ in bad)


def test_generated_instance_solves_v2_equals_v3():
    inst = load_instance(generate_mobile(16, 2, seed=5, duration=6))
    objs = {}
    for v in ("v2", "v3"):
        mm = build_mobile(inst, MobileParams(variant=v, C0=100))
        res = mm.solve("highs", time_limit=60)
        assert res.status == "optimal"
        objs[v] = res.objective
    assert objs["v2"] == pytest.approx(objs["v3"], rel=1e-6)
