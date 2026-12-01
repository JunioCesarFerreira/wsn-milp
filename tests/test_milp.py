import pytest

from wsnmilp.milp import BINARY, LinearModel, lin_sum
from conftest import SOLVERS


def _knapsack():
    m = LinearModel("knap")
    w, v = [3, 4, 5, 6], [4, 5, 7, 8]
    x = [m.add_var(vtype=BINARY) for _ in w]
    m.add_constr(lin_sum(wi * xi for wi, xi in zip(w, x)), "<=", 10)
    return m, x, -1 * lin_sum(vi * xi for vi, xi in zip(v, x))


@pytest.mark.parametrize("solver", SOLVERS)
def test_knapsack_all_backends(solver):
    m, x, obj = _knapsack()
    res = m.solve(obj, solver)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(-13)            # itens de peso 4 e 6
    assert res.value(obj) == pytest.approx(res.objective)


@pytest.mark.parametrize("solver", SOLVERS)
def test_lexicographic(solver):
    m = LinearModel("lex")
    a, b = m.add_var(ub=10), m.add_var(ub=10)
    m.add_constr(a + b, ">=", 4)
    res = m.solve_lexicographic([a + 0, b + 0], solver)
    assert res.value(a) == pytest.approx(0, abs=1e-5)
    assert res.value(b) == pytest.approx(4, abs=1e-5)
    assert len(res.phases) == 2
    assert m.num_constrs == 1                              # linhas temporárias removidas


def test_lexicographic_falls_back_when_a_later_phase_has_no_solution(monkeypatch):
    m = LinearModel("lex_fallback")
    a, b = m.add_var(ub=10), m.add_var(ub=10)
    m.add_constr(a + b, ">=", 4)
    real_solve = LinearModel.solve
    calls = []

    def fake_solve(self, objective, solver="highs", **kw):
        calls.append(objective)
        res = real_solve(self, objective, solver, **kw)
        if len(calls) == 2:  # simula a fase 2 sem solução (tempo esgotado)
            res.status, res.has_solution, res.objective, res.x = "time_limit", False, None, None
            res.bound = 1.0
        return res

    monkeypatch.setattr(LinearModel, "solve", fake_solve)
    res = m.solve_lexicographic([a + 0, b + 0], "highs")
    assert res.has_solution and res.status == "time_limit"
    assert res.value(a) == pytest.approx(0, abs=1e-5)
    assert res.objective == pytest.approx(res.value(b))     # avaliado na última função
    assert res.bound == 1.0
    assert len(res.phases) == 2 and res.phases[1]["has_solution"] is False


def test_rel_gap_convention():
    from wsnmilp.milp import rel_gap
    assert rel_gap(100.0, 80.0) == pytest.approx(0.2)   # dividido pelo melhor, não pelo limitante
    assert rel_gap(0.0, 0.0) == 0.0
