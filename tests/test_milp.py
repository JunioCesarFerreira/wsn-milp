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
