"""fodc.design / fodc.redesign against FODC Solver, mirroring the MATLAB tutorial and tests.
Every observer is re-verified here, independently and exactly (SymPy):
    P A - N P = J C,   H = P B,   L = [I_r 0] (P + E C),   eig(N) = the poles."""
import os
import stat
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

import fodc
from conftest import solver

sympy = pytest.importorskip('sympy')

PAPER1 = dict(
    A=[[-14, 3, -4, 5, -1, -1, 1, 0], [-3, 5, 3, -2, -6, 0, 8, 0], [22, -17, 1, -9, 8, 3, -11, 0],
       [9, -11, -2, -6, 7, 1, -5, 0], [21, -2, 12, -14, -6, 3, 2, 0], [0, 1, -1, 0, 0, -5, 3, 0],
       [10, -9, 1, -3, 5, 1, -10, 0], [0, 0, 0, 0, 0, 0, 0, -1]],
    B=[[1, 0], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 1]],
    C=[[2, -3, 0, 0, 2, 0, -4, 0], [-1, -10, -3, 2, 5, 0, -10, 0]],
    L=[[-2, 3, 1, 0, -2, 0, 1, 0], [-7, 8, 3, 0, -6, 0, 2, 0]])

LUENBERGER = dict(A=[[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [-1, -2, -3, -2, -1]],
                  B=[[0], [0], [0], [0], [1]], C=[[1, 0, 0, 0, 0]], L=[[0, 0, 1, 0, 0]])


def _dm(M):
    """An ExactMatrix as a SymPy DomainMatrix over QQ (fast exact arithmetic)."""
    from sympy import QQ
    from sympy.polys.matrices import DomainMatrix
    rows = [[QQ(x.numerator, x.denominator) for x in r] for r in M.tolist()]
    return DomainMatrix(rows, M.shape, QQ)


def verify_exactly(res, obs=None, poles=None):
    """Independent exact check of the observer equations and poles (DomainMatrix over QQ)."""
    from sympy import QQ
    from sympy.polys.matrices import DomainMatrix
    obs = obs or res.observer
    A, B, C, L = (_dm(res.system_exact[k]) for k in 'ABCL')
    N, J, H, E, P = (_dm(obs.exact[k]) for k in ('N', 'J', 'H', 'E', 'P'))
    q, r, n = N.shape[0], L.shape[0], A.shape[0]
    assert q == res.q_min == obs.order and P.shape == (q, n)
    assert (P * A - N * P - J * C).is_zero_matrix, 'Sylvester equation P A - N P = J C'
    assert (H - P * B).is_zero_matrix, 'input equation H = P B'
    Ir = DomainMatrix.eye(r, QQ).hstack(DomainMatrix.zeros((r, q - r), QQ))
    assert (Ir * (P + E * C) - L).is_zero_matrix, 'output equation L = [I 0] (P + E C)'
    assert E.shape == (q, C.shape[0]), 'E is q x p'
    assert E.to_Matrix()[r:, :].is_zero_matrix, 'rows r+1..q of E are zero'
    assert P.rank() == q
    if poles is not None:                      # small q only: compare characteristic polynomials
        lam = sympy.symbols('lam')
        want = sympy.Poly(sympy.prod([lam - sympy.nsimplify(p) for p in poles]), lam)
        got = sympy.Poly(N.to_Matrix().charpoly(lam).as_expr(), lam)
        assert sympy.expand(got.as_expr() - want.as_expr()) == 0, 'eig(N) = requested poles'
    for k in ('N', 'J', 'H', 'E'):             # float copies agree with the exact values
        if getattr(obs, k) is not None:
            assert np.allclose(getattr(obs, k), obs.exact[k].to_numpy(), rtol=1e-12, atol=1e-12)
    assert obs.checks_pass


@solver
def test_paper1_example(quiet):
    res = fodc.design(**PAPER1, **quiet)
    assert res.q_min == 4 and res.q0 == 4 and res.proved_minimum
    assert res.audit == 'PASS'
    assert res.lower_bound['q_LB'] == 4 and res.lower_bound['n0'] == 7
    verify_exactly(res, poles=[-1, -2, -3, -4] if not res.poles_changed else None)
    assert res.N.shape == (4, 4) and res.J.shape == (4, 2) and res.H.shape == (4, 2) and res.E.shape == (4, 2)
    assert 'q_min = 4' in res.summary()


@solver
def test_custom_poles_exact_and_unchanged(quiet):
    res = fodc.design(**PAPER1, **quiet)
    poles = [-2 + 1j, -2 - 1j, F(-7, 2), '-9/2']
    res2 = res.redesign(poles, **quiet)
    assert res2.custom is not None and res2.observer is res2.custom
    assert np.allclose(sorted(res2.poles, key=lambda z: (z.real, z.imag)),
                       sorted([-2 + 1j, -2 - 1j, -3.5, -4.5], key=lambda z: (z.real, z.imag)))
    verify_exactly(res2, poles=[-2 + sympy.I, -2 - sympy.I, sympy.Rational(-7, 2), sympy.Rational(-9, 2)])
    assert res2.default is res.default            # the default observer is kept
    assert res.custom is None                     # the original result is not modified


@solver
def test_simulation_converges(quiet):
    res = fodc.design(**PAPER1, **quiet)
    # the slowest default pole is -1, so the error decays at least like t^k e^{-t}
    sim = res.simulate(np.linspace(0, 20, 2001), u=lambda t: [np.sin(t), np.cos(2 * t)])
    err = np.abs(sim.error).max(axis=1)
    assert err[0] > 1e-2 and err[-1] < 1e-5 * err[0]
    assert sim.z.shape == (2001, 2) and sim.zhat.shape == (2001, 2) and sim.w.shape == (2001, 4)


@solver
def test_single_output_is_luenberger(quiet):
    res = fodc.design(**LUENBERGER, **quiet)
    assert res.q_min == 4 and res.proved_minimum and res.audit == 'PASS'
    assert res.luenberger_note and 'Luenberger' in res.luenberger_note
    verify_exactly(res)


@solver
def test_state_space_model_input(quiet):
    signal = pytest.importorskip('scipy.signal')
    S = LUENBERGER
    sys_ = signal.StateSpace(np.array(S['A'], float), np.array(S['B'], float),
                             np.array(S['C'], float), np.zeros((1, 1)))
    res = fodc.design(sys_, S['L'], **quiet)
    assert res.q_min == 4 and res.system_exact == fodc.design(**S, **quiet).system_exact
    with pytest.raises(ValueError, match='feedthrough'):
        fodc.design(signal.StateSpace(sys_.A, sys_.B, sys_.C, [[1.0]]), S['L'], **quiet)
    with pytest.raises(ValueError, match='discrete-time'):
        fodc.design(signal.StateSpace(sys_.A, sys_.B, sys_.C, sys_.D, dt=0.1), S['L'], **quiet)


@solver
def test_not_functionally_observable(quiet, capsys):
    res = fodc.design([[-1, 0], [0, -2]], [[1], [1]], [[1, 0]], [[0, 1]], **quiet)
    assert isinstance(res, fodc.NotObservableResult)
    assert res.functionally_observable is False and res.q_min is None
    assert res.status == 'NOT_FUNCTIONALLY_OBSERVABLE'
    assert 'not functionally observable' in res.message
    assert 'NOT FUNCTIONALLY OBSERVABLE' in res.summary()
    with pytest.raises(fodc.NotFunctionallyObservable):
        res.redesign([-1])
    # shown as a result, not as an error
    fodc.design([[-1, 0], [0, -2]], [[1], [1]], [[1, 0]], [[0, 1]], verbose=False, display=True,
                interactive=False)
    out = capsys.readouterr().out
    assert 'Result: NOT FUNCTIONALLY OBSERVABLE' in out and 'Traceback' not in out


@solver
def test_functionally_observable_flag(quiet):
    res = fodc.design(**PAPER1, **quiet)
    assert res.functionally_observable is True


@solver
def test_rank_deficient_C_L_is_refused(quiet):
    with pytest.raises(fodc.FODCError) as ei:
        fodc.design(np.eye(3), np.ones((3, 1)), [[1, 0, 0]], [[1, 0, 0]], **quiet)
    assert ei.value.code == 'BAD_INPUT' and 'full row rank' in ei.value.message


@solver
def test_pole_errors(quiet):
    res = fodc.design(**LUENBERGER, **quiet)
    with pytest.raises(ValueError, match='exactly 4 poles'):
        res.redesign([-1, -2])
    with pytest.raises(fodc.FODCError) as ei:
        res.redesign([1, -2, -3, -4], **quiet)      # unstable pole
    assert ei.value.code == 'BAD_POLES'


@solver
def test_float_fraction_and_int_inputs_agree(quiet):
    """0.5 (float), Fraction(1, 2) and '1/2' are the same exact number."""
    A = [[-1, 0.5, 0], [0, -2, 1], [0.25, 0, -3]]
    Af = [[-1, F(1, 2), 0], [0, -2, 1], [F(1, 4), 0, -3]]
    As = [['-1', '1/2', '0'], ['0', '-2', '1'], ['1/4', '0', '-3']]
    B, C, L = [[1], [0], [1]], [[1, 0, 0]], [[0, 0, 1]]
    rs = [fodc.design(M, B, C, L, **quiet) for M in (A, Af, As)]
    assert rs[0].system == rs[1].system == rs[2].system
    assert len({r.q_min for r in rs}) == 1
    assert rs[0].default.exact['N'] == rs[1].default.exact['N'] == rs[2].default.exact['N']


@solver
def test_auto_rounding_is_reported_and_used(quiet, capsys):
    A = [[-1, 1 / 3, 0], [0, -2, 1], [0, 0, -3]]
    res = fodc.design(A, [[1], [0], [1]], [[1, 0, 0]], [[0, 0, 1]], verbose=False, display=True)
    out = capsys.readouterr().out
    assert 'ROUNDED to 4 decimal places' in out
    assert res.system_exact['A'][0, 1] == F(3333, 10000)
    assert res.rounding['entries_changed'] == 1
    verify_exactly(res)


@solver
def test_executable_mode_and_set_solver(quiet, tmp_path, monkeypatch):
    """The executable path (as FODC.m uses it), via a small wrapper around the solver source."""
    cmd = fodc.find_solver()
    if len(cmd) == 1:
        exe = cmd[0]
    else:
        if os.name == 'nt':
            pytest.skip('wrapper test uses a POSIX shell script')
        exe = tmp_path / 'FODC_Solver'
        exe.write_text('#!/bin/sh\nexec "%s" "%s" "$@"\n' % (cmd[0], cmd[1]))
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    r1 = fodc.design(**LUENBERGER, executable=str(exe), **quiet)
    assert r1.options['command'] == [str(exe)] and r1.q_min == 4
    monkeypatch.setenv('FODC_SOLVER', str(exe))
    assert fodc.find_solver() == [str(exe)]
    monkeypatch.delenv('FODC_SOLVER')
    fodc.set_solver(executable=str(exe))
    try:
        assert fodc.find_solver() == [str(exe)]
    finally:
        fodc.set_solver()
    with pytest.raises(fodc.SolverNotFound):
        fodc.find_solver(executable=str(tmp_path / 'missing'))


@solver
def test_work_directory_and_reports(quiet, tmp_path):
    res = fodc.design(**LUENBERGER, work_directory=tmp_path / 'run1', **quiet)
    assert Path(res.work_directory) == tmp_path / 'run1'
    for f in ('observer_report.txt', 'observer_results.json', 'independent_audit.json',
              'matlab_request.json', 'matlab_response.json'):
        assert (tmp_path / 'run1' / f).is_file(), f


def test_version(capsys):
    v = fodc.version()
    assert v == fodc.__version__
    assert 'arXiv:2609.33615' in capsys.readouterr().out


# ---------------------------------------------------------------- interactive prompt (as in FODC.m)
from fodc._core import _prompt_for_poles, _want_prompt, parse_pole_text


def test_parse_pole_text():
    assert parse_pole_text('[-1+1i, -1-1i, -2]') == ['-1+1i', '-1-1i', '-2']
    assert parse_pole_text('-1 -3/2 -2') == ['-1', '-3/2', '-2']
    assert parse_pole_text('-1 + 2i, -1 - 2i') == ['-1+2i', '-1-2i']
    assert parse_pole_text('(-1+2j) (-1-2j) -3') == ['-1+2i', '-1-2i', '-3']
    assert parse_pole_text('   ') == []


def test_prompt_never_in_tests_by_default():
    assert _want_prompt(None) is False        # pytest: stdin is not an interactive console
    assert _want_prompt(False) is False
    assert _want_prompt(True) is True


def _answers(*lines):
    it = iter(lines)
    return lambda prompt='': next(it)


@solver
def test_prompt_no_keeps_default(quiet):
    R = fodc.design(**PAPER1, **quiet)
    assert _prompt_for_poles(R, ask=_answers('n')) is R
    assert _prompt_for_poles(R, ask=_answers('', )) is R


@solver
def test_prompt_redesigns_and_retries(quiet, capsys):
    R = fodc.design(**PAPER1, **quiet)
    # wrong answer, then yes; wrong count, then an unstable pole, then valid poles
    R2 = _prompt_for_poles(R, ask=_answers('maybe', 'y', '-1 -2', '1 -2 -3 -4',
                                           '-2+1i, -2-1i, -3, -7/2'))
    out = capsys.readouterr().out
    assert 'Please enter Y or N.' in out
    assert 'enter exactly 4 poles' in out
    assert 'Pole specification / design error' in out
    assert R2.custom is not None and R2.custom.checks_pass
    key = lambda z: (round(z.real, 9), round(z.imag, 9))
    assert sorted((complex(z) for z in R2.poles), key=key) == \
        sorted([-3.5, -3, complex(-2, -1), complex(-2, 1)], key=key)


@solver
def test_prompt_empty_poles_keeps_default(quiet):
    R = fodc.design(**PAPER1, **quiet)
    assert _prompt_for_poles(R, ask=_answers('yes', '')) is R
