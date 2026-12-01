import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # test the package in this folder

import fodc  # noqa: E402


def _solver_available():
    try:
        fodc.find_solver()
        return True
    except fodc.SolverNotFound:
        return False


solver = pytest.mark.skipif(not _solver_available(),
                            reason='FODC Solver not found (set FODC_SOLVER or FODC_SOLVER_SCRIPT)')


def pytest_report_header(config):
    try:
        return f'FODC Solver: {" ".join(fodc.find_solver())}'
    except fodc.SolverNotFound:
        return 'FODC Solver: not found - solver tests are skipped'


@pytest.fixture
def quiet():
    return {'verbose': False, 'display': False}
