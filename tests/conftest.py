from pathlib import Path

import pytest

from wsnmilp.milp import available_solvers

DATA = Path(__file__).parent / "data"
SOLVERS = available_solvers()


@pytest.fixture
def tiny_mobile_path():
    return DATA / "tiny_mobile.json"


@pytest.fixture
def tiny_target_path():
    return DATA / "tiny_target.json"


def pytest_report_header(config):
    return f"solvers disponíveis: {SOLVERS or 'nenhum'}"
