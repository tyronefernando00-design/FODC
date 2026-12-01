"""Exact input encoding: the same rules as FODC.m (no solver needed)."""
import math
import warnings
from decimal import Decimal
from fractions import Fraction as F

import numpy as np
import pytest

import fodc
from fodc._inputs import _round_fraction


def enc(M, **kw):
    """Encode M as A of a trivially shaped system and return A's strings and rounding report."""
    n = M.rows if hasattr(M, 'rows') and not isinstance(M, list) else np.asarray(M, dtype=object).shape[0]
    rec, used, rep = fodc.encode_system(M, [[0]] * n, [[1] + [0] * (n - 1)], [[0] * (n - 1) + [1]], **kw)
    return rec['A']['rows'], used['A'], rep


@pytest.mark.parametrize('x,expected', [
    (0.25, 2), (100.0, 1), (120.5, 4), (1.25e-05, 3), (0.1, 1), (1 / 3, 16), (123456789.0, 9), (0.0, 0),
    (-0.125, 3), (2.5e10, 2), (12345678.0, 8),
])
def test_significant_digits_as_matlab(x, expected):
    assert fodc.significant_digits(x) == expected


def test_floats_are_exact_shortest_decimal():
    rows, used, rep = enc([[0.1, -2.5], [3.0, 1e-3]])
    assert rows == [['1/10', '-5/2'], ['3', '1/1000']]
    assert rep['entries_changed'] == 0


def test_auto_rounds_only_long_floats():
    rows, used, rep = enc([[1 / 3, 0.123], [1 / 2.37, 7.0]])
    assert rows[0][0] == '3333/10000'           # 0.3333
    assert rows[0][1] == '123/1000'             # exact, 3 digits
    assert rows[1][0] == '4219/10000'           # 1/2.37 = 0.42194... -> 0.4219
    assert rows[1][1] == '7'
    assert rep['entries_changed'] == 2 and rep['only_long_entries'] and rep['digits'] == 4


def test_half_away_from_zero():
    assert _round_fraction(F(12345, 100000), 4) == F(1235, 10000)
    assert _round_fraction(F(-12345, 100000), 4) == F(-1235, 10000)
    assert _round_fraction(F(1, 3), 2) == F(33, 100)


def test_exact_types_never_auto_rounded():
    rows, used, rep = enc([[F(1, 3), '2/7'], [Decimal('0.123456789123'), 5]])
    assert rows == [['1/3', '2/7'], ['123456789123/1000000000000', '5']]
    assert rep['entries_changed'] == 0


def test_explicit_round_digits_rounds_everything():
    rows, used, rep = enc([[F(1, 3), 0.25], ['2/7', 1.0]], round_digits=1)
    assert rows == [['3/10', '3/10'], ['3/10', '1']]
    assert rep['entries_changed'] == 3 and not rep['only_long_entries']


def test_round_digits_none_keeps_everything():
    rows, used, rep = enc([[1 / 3, 0.0], [0.0, 1.0]], round_digits=None)
    assert rows[0][0] == '3333333333333333/10000000000000000'   # shortest decimal, as in FODC.m
    assert rep['entries_changed'] == 0


def test_zeroed_entries_counted():
    rows, used, rep = enc([[1.234567891e-7, 1.0], [0.0, 1.0]])
    assert rows[0][0] == '0' and rep['zeroed'] == 1


def test_numpy_and_sympy_inputs():
    sympy = pytest.importorskip('sympy')
    a = np.array([[1, 2], [3, 4]], dtype=np.int64)
    rows, _, _ = enc(a)
    assert rows == [['1', '2'], ['3', '4']]
    rows, _, _ = enc(np.array([[0.5, -1.5], [2.0, 0.0]]))
    assert rows == [['1/2', '-3/2'], ['2', '0']]
    rows, _, _ = enc(sympy.Matrix([[sympy.Rational(1, 3), 2], [0, sympy.Integer(-4)]]))
    assert rows == [['1/3', '2'], ['0', '-4']]


def test_bool_and_flat_row():
    rec, used, rep = fodc.encode_system([[True, False], [0, 1]], [[1], [0]], [1, 0], [0, 1])
    assert rec['A']['rows'] == [['1', '0'], ['0', '1']]
    assert rec['C']['shape'] == [1, 2]          # a flat list is one row (as in MATLAB)


@pytest.mark.parametrize('bad,msg', [
    ([[math.nan, 0], [0, 1]], 'finite'), ([[math.inf, 0], [0, 1]], 'finite'),
    ([[1j, 0], [0, 1]], 'real'), ([['x', 0], [0, 1]], 'not a rational'),
])
def test_bad_entries(bad, msg):
    with pytest.raises(ValueError, match=msg):
        fodc.encode_system(bad, [[1], [0]], [[1, 0]], [[0, 1]])


@pytest.mark.parametrize('A,B,C,L,msg', [
    ([[1, 2, 3], [4, 5, 6]], [[1], [1]], [[1, 0, 0]], [[0, 1, 0]], 'square'),
    ([[1, 0], [0, 1]], [[1]], [[1, 0]], [[0, 1]], 'B must have 2 rows'),
    ([[1, 0], [0, 1]], [[1], [1]], [[1, 0, 0]], [[0, 1]], 'C must have 2 columns'),
    ([[1, 0], [0, 1]], [[1], [1]], [[1, 0]], [[0, 1, 0]], 'L must have 2 columns'),
    ([[1, 0], [0]], [[1], [1]], [[1, 0]], [[0, 1]], 'row 2 has 1 entries'),
])
def test_shape_errors(A, B, C, L, msg):
    with pytest.raises(ValueError, match=msg):
        fodc.encode_system(A, B, C, L)


def test_round_digits_validated():
    with pytest.raises(ValueError):
        fodc.encode_system([[1]], [[1]], [[1]], [[1]], round_digits=20)


def test_encode_poles_formats():
    sympy = pytest.importorskip('sympy')
    p = fodc.encode_poles([-1, -2.5, F(-3, 2), '-7', -1 + 2j, -1 - 2j, sympy.Rational(-1, 3) + sympy.I / 2])
    assert p == ['-1', '-5/2', '-3/2', '-7', '(-1)+(2)*i', '(-1)-(2)*i', '(-1/3)+(1/2)*i']
    assert fodc.encode_poles(np.array([-1.0, -2.0])) == ['-1', '-2']


def test_poles_accepted_by_the_solver_parser():
    import sys
    from pathlib import Path
    src = Path(__file__).resolve().parents[2] / 'solver_src'
    if not (src / 'pole_specification_v5_13_23.py').is_file():
        pytest.skip('solver source not available')
    sys.path.insert(0, str(src))
    from pole_specification_v5_13_23 import parse_pole_list
    import sympy
    got = parse_pole_list(fodc.encode_poles([-1 + 2j, -1 - 2j, F(-3, 2)]), 3)
    assert got == [-1 + 2 * sympy.I, -1 - 2 * sympy.I, sympy.Rational(-3, 2)]


def test_exact_matrix_roundtrip():
    M = fodc.ExactMatrix.from_record({'shape': [2, 2], 'rows': [['1/3', '2'], ['-5/7', '0']]})
    assert M[0, 0] == F(1, 3) and M.shape == (2, 2)
    assert np.allclose(np.asarray(M, float), [[1 / 3, 2], [-5 / 7, 0]])
    assert M.tolist()[1][0] == F(-5, 7)
    E = fodc.ExactMatrix.from_record({'shape': [0, 3], 'rows': []})
    assert E.shape == (0, 3) and E.to_numpy().shape == (0, 3)
