import pytest

from wsnmilp.geometry import capacity, energy_cost


def test_capacity_normalized_and_clipped_inside_square():
    R, C0 = 50.0, 10.0
    assert capacity(0.0, R, C0, 0.1) == pytest.approx(C0)
    assert capacity(R, R, C0, 0.1) == pytest.approx(C0 * 0.9 ** 2)
    # corte dentro do quadrado: zera a partir de dbar = 1/kdecay e não volta a crescer
    assert capacity(R / 2, R, C0, 2.0) == 0.0
    assert capacity(R, R, C0, 2.0) == 0.0
    # invariância de escala: mesma razão d/R -> mesma capacidade
    assert capacity(25, 50, C0, 0.5) == pytest.approx(capacity(250, 500, C0, 0.5))


def test_energy_cost_branches():
    assert energy_cost(0.0, 50, 100) == 0.0
    assert energy_cost(30, 50, 100) == 900
    assert energy_cost(70, 50, 100) == 900       # (R_inter - d)^2
    assert energy_cost(150, 50, 100) == 0.0
