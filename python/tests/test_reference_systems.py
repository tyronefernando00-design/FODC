"""The 24 reference systems of FODC_acceptance_tests.m, through the Python interface.

For every system: q_min equals the certified value (or the solver stops with
reported as not functionally observable for t04), the minimum is PROVED, the independent audit
reports PASS, the solver's exact checks pass and the observer equations are re-verified
exactly here.  Systems with n >= 15 are marked slow (run with: pytest -m slow)."""
import json
from pathlib import Path

import pytest

import fodc
from conftest import solver
from test_design import verify_exactly

SYSTEMS = json.loads((Path(__file__).parent / 'reference_systems.json').read_text())


def _param(s):
    marks = [pytest.mark.slow] if len(s['A']) >= 15 else []
    return pytest.param(s, id=s['name'], marks=marks)


@solver
@pytest.mark.parametrize('s', [_param(s) for s in SYSTEMS])
def test_reference_system(s, quiet):
    if s['qExpected'] < 0:
        res = fodc.design(s['A'], s['B'], s['C'], s['L'], **quiet)
        assert res.functionally_observable is False
        assert res.status == 'NOT_FUNCTIONALLY_OBSERVABLE'
        return
    res = fodc.design(s['A'], s['B'], s['C'], s['L'], **quiet)
    assert res.q_min == s['qExpected']
    assert res.status == 'PROVED_MINIMUM'
    assert res.audit == 'PASS'
    verify_exactly(res)
