"""Result objects returned by fodc.design and fodc.redesign."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional

import numpy as np

__all__ = ['ExactMatrix', 'Observer', 'Result']

_KEYS = ('N', 'J', 'H', 'E', 'P', 'Lcal')


class ExactMatrix:
    """An exact rational matrix (entries are fractions.Fraction).

    ``M[i, j]`` gives an entry, ``M.shape`` the shape, ``M.tolist()`` nested lists of
    Fraction, ``M.to_sympy()`` a SymPy Matrix and ``np.asarray(M, float)`` (or
    ``M.to_numpy()``) a float array."""

    def __init__(self, rows, shape=None):
        self._rows = tuple(tuple(Fraction(x) for x in r) for r in rows)
        if shape is not None:
            self.shape = (int(shape[0]), int(shape[1]))
        else:
            self.shape = (len(self._rows), len(self._rows[0]) if self._rows else 0)
        if self.shape[0] and len(self._rows) != self.shape[0]:
            raise ValueError('ExactMatrix: rows do not match the shape')

    @classmethod
    def from_record(cls, rec):
        if rec is None:
            return None
        shape = rec.get('shape', None)
        rows = rec.get('rows', [])
        if shape is not None and len(shape) == 2 and rows and not isinstance(rows[0], list):
            rows = [rows]                      # a single row
        if shape is not None and (shape[0] == 0 or shape[1] == 0):
            return cls([], shape=shape)
        return cls([[Fraction(str(x)) for x in r] for r in rows], shape=shape)

    def __getitem__(self, ij):
        i, j = ij
        return self._rows[i][j]

    def tolist(self):
        return [list(r) for r in self._rows]

    def to_numpy(self):
        if self.shape[0] == 0 or self.shape[1] == 0:
            return np.zeros(self.shape)
        return np.array([[float(x) for x in r] for r in self._rows], dtype=float)

    def __array__(self, dtype=None, copy=None):
        a = self.to_numpy()
        return a.astype(dtype) if dtype is not None else a

    def to_sympy(self):
        import sympy
        if self.shape[0] == 0 or self.shape[1] == 0:
            return sympy.zeros(*self.shape)
        return sympy.Matrix([[sympy.Rational(x.numerator, x.denominator) for x in r] for r in self._rows])

    def __eq__(self, other):
        if isinstance(other, ExactMatrix):
            return self.shape == other.shape and self._rows == other._rows
        return NotImplemented

    def __repr__(self):
        def t(x):
            return str(x.numerator) if x.denominator == 1 else f'{x.numerator}/{x.denominator}'
        body = ';\n '.join(' '.join(t(x) for x in r) for r in self._rows)
        return f'ExactMatrix({self.shape[0]}x{self.shape[1]}:\n [{body}])'


def _pole_array(pairs):
    if not pairs:
        return np.zeros(0, dtype=complex)
    return np.array([complex(p[0], p[1]) for p in pairs], dtype=complex)


@dataclass
class Observer:
    """One designed functional observer in standard form

        wdot = N w + J y + H u,     zhat = [I_r 0] (w + E y).

    E is q x p; its rows r+1..q are zero, so w + E y estimates Lcal x.

    N, J, H, E, P, Lcal are float arrays (None if an entry is too large for float64; the
    exact value is in ``exact``); ``exact`` holds ExactMatrix values; ``checks`` the exact
    checks (Sylvester, input, output, poles, rank)."""
    order: int
    r: int
    poles: np.ndarray
    exact_poles: list
    N: Optional[np.ndarray]
    J: Optional[np.ndarray]
    H: Optional[np.ndarray]
    E: Optional[np.ndarray]
    P: Optional[np.ndarray]
    Lcal: Optional[np.ndarray]
    exact: dict
    checks: dict
    accepted: bool
    source: str
    form: str
    equations: str
    max_abs: dict
    max_abs_NJHE: Optional[float]
    float64_transfer_error: Optional[float]
    float64_impulse_error: Optional[float]
    notes: str = ''
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_reply(cls, raw):
        exact = {k: ExactMatrix.from_record(raw.get('matrices', {}).get(k)) for k in _KEYS}
        dbl = raw.get('double_matrices', {}) or {}
        mats = {}
        for k in _KEYS:
            v = dbl.get(k)
            if v is None or (isinstance(v, list) and len(v) == 0 and exact[k] is not None
                             and exact[k].shape[0] * exact[k].shape[1] > 0):
                mats[k] = None
            else:
                a = np.array(v, dtype=float)
                if exact[k] is not None:
                    a = a.reshape(exact[k].shape)
                mats[k] = a
        return cls(order=int(raw.get('order')), r=int(raw.get('r')),
                   poles=_pole_array(raw.get('poles_numeric')), exact_poles=list(raw.get('poles', [])),
                   exact=exact, checks=dict(raw.get('exact_checks', {})),
                   accepted=bool(raw.get('accepted')), source=str(raw.get('source', '')),
                   form=str(raw.get('form', '')), equations=str(raw.get('equations', '')),
                   max_abs=dict(raw.get('max_abs', {})), max_abs_NJHE=raw.get('max_abs_NJHE'),
                   float64_transfer_error=raw.get('float64_transfer_rel_error'),
                   float64_impulse_error=raw.get('float64_impulse_rel_error'),
                   notes=str(raw.get('notes') or ''), raw=raw, **mats)

    @property
    def checks_pass(self):
        """True when every exact check passed."""
        return all(bool(v) for v in self.checks.values() if isinstance(v, bool))

    def summary(self):
        out = [f'Order q = {self.order},  r = {self.r}',
               f'Poles: {_pole_text(self.poles)}',
               'Observer:  wdot = N*w + J*y + H*u,   zhat = [I_r 0]*(w + E*y)',
               f'Design:    {self.source}',
               'Values:    computed exactly (fractions, in .exact[...]); shown below rounded to 4 decimals']
        with np.printoptions(precision=4, suppress=True, linewidth=110):
            for k in ('N', 'J', 'H', 'E'):
                m = getattr(self, k)
                out.append(f'\n{k} =')
                out.append('  (not representable in float64; exact values in .exact["%s"])' % k
                           if m is None else str(m))
            if self.Lcal is not None or 'Lcal' in (self.exact or {}):
                out.append('\nLcal =   (augmented functional: first r rows = L; w + E*y estimates Lcal*x)')
                out.append('  (not representable in float64; exact values in .exact["Lcal"])'
                           if self.Lcal is None else str(self.Lcal))
        if self.float64_transfer_error is not None:
            out.append(f'float64 check: transfer error {self.float64_transfer_error:.2g}, '
                       f'impulse error {self.float64_impulse_error:.2g}')
        if self.checks:
            out.append('Exact checks: ' + ', '.join(f'{k} {"PASS" if v else "FAIL"}'
                                                     for k, v in self.checks.items() if isinstance(v, bool)))
        if not self.accepted and self.notes:
            out.append(f'NOTE: {self.notes}')
        out.append('Exact values: .exact[...] (fractions).  The float64 check is a diagnostic of the rounded '
                   'values, not a proof of robustness in finite precision.')
        return '\n'.join(out)

    def __str__(self):
        return self.summary()


def _pole_text(z):
    parts = []
    for p in np.atleast_1d(z):
        parts.append(f'{p.real:.6g}' if p.imag == 0 else f'{p.real:.6g}{p.imag:+.6g}i')
    return '[ ' + ', '.join(parts) + ' ]'


class NotObservableResult:
    """The result of fodc.design when z = L x is not functionally observable from (A, C):
    a valid answer, not a failure.  No observer of any order exists, so there is no
    q_min and nothing to redesign or simulate.  ``functionally_observable`` is False and
    ``status`` is 'NOT_FUNCTIONALLY_OBSERVABLE'; ``message`` is the solver's explanation."""

    functionally_observable = False
    status = 'NOT_FUNCTIONALLY_OBSERVABLE'
    q_min = None
    q0 = None
    audit = None
    proved_minimum = False
    observer = None
    default = None
    custom = None

    def __init__(self, message, work_directory, system, system_exact, rounding, reply=None):
        self.message = message
        self.work_directory = work_directory
        self.system = system
        self.system_exact = system_exact
        self.rounding = rounding
        self.reply = reply

    def summary(self):
        return ('Result: NOT FUNCTIONALLY OBSERVABLE\n'
                'z = L x cannot be estimated from y = C x (with u known): no functional observer\n'
                'of any order exists for this (A, C, L). Changing B or the poles does not help;\n'
                'only more measurements (C) or a different functional (L) can.\n'
                f'Reports: {self.work_directory}')

    def __repr__(self):
        return 'fodc.NotObservableResult(status=NOT_FUNCTIONALLY_OBSERVABLE, q_min=None)'

    def redesign(self, poles, **options):
        from ._solver import NotFunctionallyObservable
        raise NotFunctionallyObservable('NOT_FUNCTIONALLY_OBSERVABLE',
                                        'this system is not functionally observable: no observer '
                                        'exists, so there is nothing to redesign.')

    def simulate(self, *args, **kwargs):
        from ._solver import NotFunctionallyObservable
        raise NotFunctionallyObservable('NOT_FUNCTIONALLY_OBSERVABLE',
                                        'this system is not functionally observable: there is no '
                                        'observer to simulate.')


@dataclass
class Result:
    """The result of fodc.design (and, with ``custom`` set, of fodc.redesign).

    Main fields: ``q_min`` (the observer order; proved minimal when ``status`` is
    PROVED_MINIMUM), ``q0``, ``lower_bound``, ``audit`` (PASS, PASS_PROBABILISTIC,
    UNVERIFIED or FAIL), ``default`` (the designed Observer), ``custom`` (the observer at
    your poles after redesign), and the latest observer's matrices N, J, H, E, P, Lcal and
    ``poles``.  ``A, B, C, L`` are the system actually used (float arrays; exact values in
    ``system_exact``); ``reply`` is the solver's full JSON reply."""
    q_min: int
    status: str
    proof: Optional[str]
    q0: Optional[int]
    lower_bound: Optional[dict]
    audit: Optional[str]
    luenberger_note: Optional[str]
    default: Observer
    nominal_poles: np.ndarray
    poles_changed: bool
    work_directory: str
    baseline_json: str
    system: dict = field(repr=False)
    system_exact: dict = field(repr=False)
    rounding: dict = field(repr=False)
    reply: dict = field(repr=False)
    options: dict = field(repr=False)
    custom: Optional[Observer] = None
    custom_reply: Optional[dict] = field(default=None, repr=False)

    # latest observer (custom if present, else default) -------------------------------
    @property
    def observer(self) -> Observer:
        return self.custom if self.custom is not None else self.default

    @property
    def poles(self):
        return self.observer.poles

    N = property(lambda self: self.observer.N)
    J = property(lambda self: self.observer.J)
    H = property(lambda self: self.observer.H)
    E = property(lambda self: self.observer.E)
    P = property(lambda self: self.observer.P)
    Lcal = property(lambda self: self.observer.Lcal)

    @property
    def minimum_order(self):
        return self.q_min

    @property
    def proved_minimum(self):
        return self.status == 'PROVED_MINIMUM'

    @property
    def A(self):
        return self.system_exact['A'].to_numpy()

    @property
    def B(self):
        return self.system_exact['B'].to_numpy()

    @property
    def C(self):
        return self.system_exact['C'].to_numpy()

    @property
    def L(self):
        return self.system_exact['L'].to_numpy()

    def redesign(self, poles, **options):
        """Design the observer exactly at your poles (the certificate is reused)."""
        from ._core import redesign
        return redesign(self, poles, **options)

    def simulate(self, t, u=None, x0=None, w0=None, use_custom=None):
        """Simulate plant and observer; see fodc.simulate."""
        from ._simulate import simulate
        return simulate(self, t, u=u, x0=x0, w0=w0, use_custom=use_custom)

    functionally_observable = True

    def summary(self):
        out = []
        if self.status == 'PROVED_MINIMUM':
            proof = {'MINIMUM_ORDER_FORMULA_EXACT': 'the exact minimum-order formula',
                     'CHAIN_DECISION_EXACT': 'exact certificates (incl. chain decision)',
                     'CHAIN_DECISION_RANDOMIZED': 'chain decision (partly randomized certificate)'}.get(
                         self.proof or '', 'exact certificates')
            out.append(f'Minimum observer order: q_min = {self.q_min}   (proved minimum; lower orders '
                       f'excluded by {proof})')
        else:
            out.append(f'Observer order found: q = {self.q_min}   ({self.status}: smaller orders not all '
                       f'excluded, so q_min <= {self.q_min})')
        if self.lower_bound and 'q_LB' in self.lower_bound:
            att = '   (attained)' if self.proved_minimum and self.q_min == self.lower_bound['q_LB'] else ''
            out.append('Proved lower bound: q_LB = n0 - p - sum_k min(rho0-1, rho_k) = '
                       f'{self.lower_bound["q_LB"]}{att}')
        if self.lower_bound and 'profile' in self.lower_bound and self.proved_minimum:
            b = self.lower_bound['profile']
            out.append('Minimum-order formula: q_min = n0 - p - sum(b), with greatest feasible '
                       f'chain-length profile b = {tuple(b)}')
        if self.luenberger_note:
            out.append(self.luenberger_note)
        if self.audit:
            out.append(f'Independent audit of the minimum-order certificate: {self.audit}')
            if self.audit == 'PASS_PROBABILISTIC':
                out.append('  (exact except for some lower orders proved by a randomized test, which the audit\n'
                           '   re-ran independently; error at most 2^-207 per partition - see the User Guide)')
        out.append(f'Nominal poles:              {_pole_text(self.nominal_poles)}')
        out.append(f'Default poles for this run: {_pole_text(self.default.poles)}')
        out.append('  (selected by the program to obtain good observer coefficients)' if self.poles_changed
                   else '  (the nominal poles already give good observer coefficients)')
        out.append('\n=== DEFAULT OBSERVER (standard form) ===')
        out.append(self.default.summary())
        if self.custom is not None:
            out.append('\n=== OBSERVER AT YOUR POLES (not changed by the program) ===')
            out.append(self.custom.summary())
        out.append(f'Reports: {self.work_directory}')
        return '\n'.join(out)

    def __str__(self):
        return self.summary()
