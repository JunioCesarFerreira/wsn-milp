import numpy as np

from wsnmilp.instance import load_instance, solution_problem_dict

LEGACY = {
    "simulationModel": {
        "name": "legacy", "duration": 30, "radiusOfReach": 50, "radiusOfInter": 80,
        "region": [-10, -10, 10, 10],
        "simulationElements": {
            "fixedMotes": [
                {"position": [5, 5], "name": "node1", "sourceCode": "node.c"},
                {"position": [0, 0], "name": "root", "sourceCode": "root.c"},
                {"position": [7, 7], "name": "node2", "sourceCode": "node.c"},
            ],
            "mobileMotes": [
                {"name": "m1", "functionPath": [["t", "0"]], "isClosed": True,
                 "isRoundTrip": False, "speed": 2, "timeStep": 1, "sourceCode": "node.c"}
            ],
        },
        "targets": [{"id": "a", "position": [1, 1]}],
    }
}


def test_legacy_conversion():
    inst = load_instance(LEGACY)
    assert np.allclose(inst.sink, [0, 0])                 # 'root', não o primeiro
    assert [c.tolist() for c in inst.candidates] == [[5, 5], [7, 7]]
    assert inst.R_comm == 50 and inst.R_inter == 80 and inst.duration == 30
    assert inst.mobiles[0].path_segments == [["t", "0"]] and inst.mobiles[0].is_closed
    assert inst.targets[0].id == "a"


def test_solution_dict_keeps_input_and_filters_candidates(tiny_target_path):
    inst = load_instance(tiny_target_path)
    out = solution_problem_dict(inst, [inst.J[2], inst.J[0]])["problem"]
    assert out["candidates"] == [[0.0, 40.0], [40.0, 0.0]]
    assert out["targets"] == inst.raw["targets"]
    assert len(inst.raw["candidates"]) == 9               # entrada não é alterada
