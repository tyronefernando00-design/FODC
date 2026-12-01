"""Exact encoding of system matrices and poles for FODC Solver.

The rules are the same as in FODC.m:

* Floating-point entries (Python ``float``, NumPy floating types) are used EXACTLY, as the
  shortest decimal that reproduces the number (``0.1`` is used as 1/10).
* By default (``round_digits='auto'``) only floating-point entries that need more than
  8 significant digits (random numbers, long computed values such as ``1/2.37``) are
  rounded to 4 decimal places, because 16-17 digit values make exact arithmetic
  extremely slow.  A message reports how many entries changed.
* Exact entries - ``int``, ``fractions.Fraction``, ``decimal.Decimal``, strings such as
  ``'1/3'`` or ``'0.25'``, and SymPy rationals - are never rounded unless
  ``round_digits`` is given explicitly (the analogue of ``sym`` input in MATLAB).
* ``round_digits=k`` rounds EVERY entry to k decimal places; ``round_digits=None`` keeps
  every entry exactly as given.
"""
from __future__ import annotations

import math
import numbers
from decimal import Decimal
from fractions import Fraction

__all__ = ['encode_system', 'encode_poles', 'significant_digits', 'RoundingReport']


class RoundingReport(dict):
    """How the input matrices were rounded (keys: digits, entries_changed, max_change,
    zeroed, only_long_entries)."""


def _is_float(v):
    return isinstance(v, float) or (type(v).__module__ == 'numpy' and isinstance(v, numbers.Real)
                                    and not isinstance(v, numbers.Integral))


def _shortest_decimal(x: float) -> str:
    """Shortest decimal string that reads back as exactly the same double (Python's repr)."""
    s = repr(float(x))
    return s


def significant_digits(x: float) -> int:
    """Number of significant digits FODC.m counts for the double x: the smallest precision d
    for which '%.{d}g' reads back as exactly x (0.25 -> 2, 100.0 -> 1, 1/3 -> 16)."""
    x = float(x)
    if x == 0:
        return 0
    for d in range(1, 18):
        s = f'{x:.{d}g}'
        if float(s) == x:
            break
    m = s.lower().split('e')[0].lstrip('+-').replace('.', '').lstrip('0').rstrip('0')
    return len(m) if m else 0


def _to_fraction(v, where):
    """Exact value of an entry as a Fraction, and whether it came from a float."""
    if isinstance(v, bool):
        return Fraction(int(v)), False
    if isinstance(v, numbers.Integral):
        return Fraction(int(v)), False
    if isinstance(v, Fraction):
        return v, False
    if isinstance(v, Decimal):
        if not v.is_finite():
            raise ValueError(f'{where} must be finite')
        return Fraction(v), False
    if isinstance(v, complex) or (type(v).__module__ == 'numpy' and isinstance(v, numbers.Complex)
                                  and not isinstance(v, numbers.Real)):
        if complex(v).imag != 0:
            raise ValueError(f'{where} must be real; it is {v!r}')
        v = complex(v).real
    if _is_float(v):
        x = float(v)
        if not math.isfinite(x):
            raise ValueError(f'{where} must be finite; it is {x!r}')
        return Fraction(Decimal(_shortest_decimal(x))), True
    if isinstance(v, str):
        try:
            return Fraction(v.strip()), False
        except (ValueError, ZeroDivisionError):
            raise ValueError(f'{where}: {v!r} is not a rational number such as 3, -2/5 or 0.125') from None
    if type(v).__module__.startswith('sympy'):
        import sympy
        if isinstance(v, sympy.Rational):
            return Fraction(int(v.p), int(v.q)), False
        if isinstance(v, sympy.Float):
            return _to_fraction(float(v), where)
        try:
            r = sympy.nsimplify(v, rational=False)
            if isinstance(r, sympy.Rational):
                return Fraction(int(r.p), int(r.q)), False
        except Exception:
            pass
        raise ValueError(f'{where}: {v} is not a rational number')
    if isinstance(v, numbers.Rational):
        return Fraction(v.numerator, v.denominator), False
    if isinstance(v, numbers.Real):
        return _to_fraction(float(v), where)
    raise ValueError(f'{where}: unsupported entry type {type(v).__name__}')


def _frac_text(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f'{f.numerator}/{f.denominator}'


def _round_fraction(f: Fraction, d: int) -> Fraction:
    """Round half away from zero to d decimal places (as MATLAB round(x, d))."""
    scaled = f * 10 ** d
    n = abs(scaled.numerator) * 2 + scaled.denominator      # floor(|scaled| + 1/2)
    k = n // (2 * scaled.denominator)
    return Fraction(k if scaled >= 0 else -k, 10 ** d)


def _as_rows(M, name):
    """Return M as a list of rows (lists of entries); accepts NumPy arrays, SymPy matrices,
    nested sequences, and a flat sequence for a single row."""
    if hasattr(M, 'tolist') and not isinstance(M, (list, tuple)):
        if type(M).__module__.startswith('sympy'):
            rows = [[M[i, j] for j in range(M.cols)] for i in range(M.rows)]
        else:
            import numpy as np
            arr = np.asarray(M, dtype=object)
            if arr.ndim == 0:
                rows = [[arr.item()]]
            elif arr.ndim == 1:
                rows = [list(arr)]
            elif arr.ndim == 2:
                rows = [list(r) for r in arr]
            else:
                raise ValueError(f'{name} must be a two-dimensional matrix')
    elif isinstance(M, (list, tuple)):
        if len(M) == 0:
            raise ValueError(f'{name} must be a nonempty two-dimensional matrix')
        if all(isinstance(r, (list, tuple)) or (hasattr(r, '__len__') and not isinstance(r, str))
               for r in M):
            rows = [list(r) for r in M]
        else:
            rows = [list(M)]
    else:
        rows = [[M]]
    if not rows or not rows[0]:
        raise ValueError(f'{name} must be a nonempty two-dimensional matrix')
    width = len(rows[0])
    for i, r in enumerate(rows):
        if len(r) != width:
            raise ValueError(f'{name}: row {i + 1} has {len(r)} entries, row 1 has {width}')
    return rows


def _check_shapes(shapes):
    (nA, mA), (nB, _), (_, nC), (_, nL) = shapes
    if nA != mA:
        raise ValueError(f'A must be square; it is {nA}x{mA}')
    if nB != nA:
        raise ValueError(f'B must have {nA} rows; it has {nB}')
    if nC != nA:
        raise ValueError(f'C must have {nA} columns; it has {nC}')
    if nL != nA:
        raise ValueError(f'L must have {nA} columns; it has {nL}')


def encode_system(A, B, C, L, round_digits='auto'):
    """Encode (A, B, C, L) as the solver's exact rational strings.

    Returns (record, used, report): record is the 'system' object of the request,
    used maps 'A'..'L' to lists of Fraction rows (the system actually used), and report
    is a RoundingReport."""
    auto = round_digits == 'auto'
    if auto:
        digits = 4
    elif round_digits is None:
        digits = None
    else:
        if isinstance(round_digits, bool) or not isinstance(round_digits, numbers.Integral) \
                or not 0 <= int(round_digits) <= 15:
            raise ValueError("round_digits must be 'auto', None or an integer 0..15")
        digits = int(round_digits)
    record, used = {}, {}
    changed = zeroed = 0
    max_change = Fraction(0)
    shapes = []
    for name, M in (('A', A), ('B', B), ('C', C), ('L', L)):
        rows = _as_rows(M, name)
        shapes.append((len(rows), len(rows[0])))
        out_rows, frac_rows = [], []
        for i, row in enumerate(rows):
            line, fl = [], []
            for j, v in enumerate(row):
                f, from_float = _to_fraction(v, f'{name}[{i}][{j}]')
                g = f
                if digits is not None:
                    if auto:
                        if from_float and significant_digits(float(f)) > 8:
                            g = _round_fraction(f, digits)
                    else:
                        g = _round_fraction(f, digits)
                if g != f:
                    changed += 1
                    max_change = max(max_change, abs(g - f))
                    if g == 0 and f != 0:
                        zeroed += 1
                fl.append(g)
                line.append(_frac_text(g))
            out_rows.append(line)
            frac_rows.append(fl)
        record[name] = {'shape': [len(rows), len(rows[0])], 'rows': out_rows}
        used[name] = frac_rows
    _check_shapes(shapes)
    report = RoundingReport(digits=digits, entries_changed=changed, max_change=float(max_change),
                            zeroed=zeroed, only_long_entries=auto)
    return record, used, report


def encode_poles(poles):
    """Encode poles as the solver's strings: '-2', '-3/2', '-1+2i', '(-1/2)+(1/3)*i'."""
    if poles is None:
        raise ValueError('poles must be given')
    if hasattr(poles, 'tolist') and not isinstance(poles, (list, tuple)):
        import numpy as np
        poles = list(np.asarray(poles, dtype=object).ravel())
    elif not isinstance(poles, (list, tuple)):
        poles = [poles]
    out = []
    for k, z in enumerate(poles):
        where = f'poles[{k}]'
        if isinstance(z, str):
            out.append(z.strip())
            continue
        if type(z).__module__.startswith('sympy'):
            import sympy
            re_, im_ = sympy.re(z), sympy.im(z)
            fr, _ = _to_fraction(re_, where)
            fi, _ = _to_fraction(im_, where)
        elif isinstance(z, numbers.Complex) and not isinstance(z, numbers.Real):
            c = complex(z)
            if not (math.isfinite(c.real) and math.isfinite(c.imag)):
                raise ValueError('Poles must be finite.')
            fr, _ = _to_fraction(c.real, where)
            fi, _ = _to_fraction(c.imag, where)
        else:
            fr, _ = _to_fraction(z, where)
            fi = Fraction(0)
        if fi == 0:
            out.append(_frac_text(fr))
        else:
            sign = '+' if fi > 0 else '-'
            out.append(f'({_frac_text(fr)}){sign}({_frac_text(abs(fi))})*i')
    return out
