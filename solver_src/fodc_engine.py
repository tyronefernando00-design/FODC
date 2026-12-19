#!/usr/bin/env python3
"""FODC Solver - the standalone solver called by FODC.m (FODC V2.0, Functional Observer Design Calculator).

Protocol (FODC-MATLAB-1.0, file based, no Python needed on the MATLAB side):

    FODC_Solver --request  <work>/matlab_request.json
                --response <work>/matlab_response.json

The request is written by FODC.m; the reply is always written (status 'OK',
or status 'FAILED' with 'code' and 'message'), so MATLAB never has to parse
console text.  Everything runs in ONE process (no watchdog re-launch, which
does not work inside a frozen executable); the chart workers still use
multiprocessing 'spawn', which is why multiprocessing.freeze_support() is
called first.

Modes
  initial : certify q_min, design at nominal poles -1..-q, then (unless
            optimize_default_poles is false) let the program select the run's
            default poles so that the STANDARD observer form has
            max|N|,|J|,|H|,|E| < coefficient_limit.  Returns default_observer.
  custom  : reuse the saved certificate (baseline_json) and design EXACTLY at
            the user's poles.  User poles are never changed.  Returns
            custom_observer.

Other entry points
  FODC_Solver --version
  FODC_Solver --self-test [--work DIR]     (initial + custom on a small system)
"""
from __future__ import annotations

import multiprocessing
import os
import sys

# Exact rational arithmetic in C (GMP via gmpy2): ~2.5x faster, identical results.  Must be set
# before SymPy is imported; SymPy falls back to pure Python if gmpy2 is missing.
os.environ.setdefault('SYMPY_GROUND_TYPES', 'gmpy')

PROTOCOL = 'FODC-MATLAB-1.0'
ENGINE_VERSION = 'V2.0'
ENGINE_BUILD_NOTE = 'exact minimum-order formula; based on internal development version V5.26'
ACCEPTED_PROTOCOLS = {'FODC-MATLAB-1.0', 'V5.22-MATLAB-0.1', None}


def _lift_int_digit_limit():
    """Exact arithmetic on decimal data (e.g. MATLAB rand) creates integers with
    thousands of digits; Python >= 3.11 refuses to print those by default."""
    if hasattr(sys, 'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)


_lift_int_digit_limit()


def _here():
    if getattr(sys, 'frozen', False):           # PyInstaller one-file bundle
        return getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
class EngineError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def _scrub(text):
    try:
        from display_terms_v5_23 import scrub
    except ImportError:
        return text
    return scrub(text)


class _Tee:
    """Console (filtered: no parameter-magnitude messages) + full log in <work>/solver_log.txt."""
    def __init__(self, stream, path):
        try:
            from display_terms_v5_23 import ScrubbedStream
            stream = ScrubbedStream(stream)
        except ImportError:
            pass
        self.stream = stream
        self.file = open(path, 'a', encoding='utf-8')

    def write(self, text):
        text = _scrub(text)
        try:
            self.stream.write(text)
        except Exception:
            pass
        self.file.write(text)
        return len(text)

    def flush(self):
        try:
            self.stream.flush()
        except Exception:
            pass
        self.file.flush()

    def isatty(self):
        return False


def _write_json(path, obj):
    import json
    from pathlib import Path
    tmp = Path(str(path) + '.part')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


_ENTRY = None


def _parse_entry(text, where):
    """Exact rational from '3', '-1/3', '0.1', '1e-3' (decimals are exact)."""
    import re
    from fractions import Fraction
    import sympy as sp
    global _ENTRY
    if _ENTRY is None:
        _ENTRY = re.compile(r'\s*[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?(\s*/\s*[+-]?\d+)?\s*')
    if isinstance(text, bool):
        raise EngineError('BAD_INPUT', f'{where}: logical value not allowed')
    if isinstance(text, int):
        return sp.Integer(text)
    if isinstance(text, float):
        text = repr(text)
    s = str(text)
    if not _ENTRY.fullmatch(s):
        raise EngineError('BAD_INPUT', f'{where}: entry {s!r} is not a rational number '
                          '(use integers, fractions such as 1/3, or decimals)')
    f = Fraction(s.replace(' ', ''))
    return sp.Rational(f.numerator, f.denominator)


def _matrix(rec, name):
    import sympy as sp
    if not isinstance(rec, dict) or 'rows' not in rec:
        raise EngineError('BAD_INPUT', f'system.{name} must have fields shape and rows')
    rows = rec['rows']
    shape = rec.get('shape')
    # MATLAB jsonencode collapses a 1x1 cell or a single row; accept all forms.
    if isinstance(rows, (str, int, float)):
        rows = [[rows]]
    elif rows and not isinstance(rows[0], list):
        if shape and int(shape[0]) == len(rows) and (len(shape) < 2 or int(shape[1]) == 1):
            rows = [[x] for x in rows]
        else:
            rows = [rows]
    M = sp.Matrix([[_parse_entry(x, f'{name}({i+1},{j+1})') for j, x in enumerate(r)]
                   for i, r in enumerate(rows)])
    if shape is not None:
        shape = [int(v) for v in (shape if isinstance(shape, list) else [shape])]
        if len(shape) == 2 and [M.rows, M.cols] != shape:
            raise EngineError('BAD_INPUT', f'{name}: shape {shape} does not match the rows given '
                              f'({M.rows}x{M.cols})')
    if M.rows == 0 or M.cols == 0:
        raise EngineError('BAD_INPUT', f'{name} is empty')
    return M


def _system(req):
    sysrec = req.get('system') or {}
    A, B, C, L = (_matrix(sysrec.get(k), k) for k in ('A', 'B', 'C', 'L'))
    n = A.rows
    if A.cols != n:
        raise EngineError('BAD_INPUT', f'A must be square; it is {A.rows}x{A.cols}')
    if B.rows != n:
        raise EngineError('BAD_INPUT', f'B must have {n} rows; it has {B.rows}')
    if C.cols != n:
        raise EngineError('BAD_INPUT', f'C must have {n} columns; it has {C.cols}')
    if L.cols != n:
        raise EngineError('BAD_INPUT', f'L must have {n} columns; it has {L.cols}')
    _check_ranks(C, L)
    return A, B, C, L


def _exact_rank(M):
    from sympy import QQ
    from sympy.polys.matrices import DomainMatrix
    return DomainMatrix.from_Matrix(M).convert_to(QQ).rank()


def _check_ranks(C, L):
    """V1.0: [C; L] must have full row rank p + r (no redundant outputs or functionals).
    Checked exactly before any search; a clear input error is reported instead
    (found by benchmark case 367)."""
    p, r = C.rows, L.rows
    rc = _exact_rank(C)
    if rc < p:
        raise EngineError('BAD_INPUT',
            f'[C; L] must have full row rank, but C itself has rank {rc} with {p} rows: '
            f'{p - rc} output(s) are redundant (linear combinations of the others). '
            'Remove the redundant rows of C and run FODC again. No search was carried out.')
    rl = _exact_rank(L)
    if rl < r:
        raise EngineError('BAD_INPUT',
            f'[C; L] must have full row rank, but L itself has rank {rl} with {r} rows: '
            f'{r - rl} functional(s) are redundant (linear combinations of the others). '
            'Remove the redundant rows of L, design the observer for the rest, and form the '
            'redundant functionals from their estimates. No search was carried out.')
    rcl = _exact_rank(C.col_join(L))
    if rcl < p + r:
        k = p + r - rcl
        raise EngineError('BAD_INPUT',
            f'[C; L] must have full row rank p + r = {p + r}, but its rank is {rcl}: there is '
            f'redundancy between the outputs and the functionals. {k} independent combination(s) '
            'of the functionals Lx can be read directly from the outputs y = Cx, so they need no '
            'observer. Change coordinates in z so that these combinations are separate '
            'functionals, obtain them from y, and design the observer for the remaining '
            'functionals. No search was carried out.')

class _SkipFlint(Exception):
    """Self-test: python-flint absent when running from source (allowed)."""


def _float_matrix(M):
    import math
    import sympy as sp
    out = []
    for i in range(M.rows):
        row = []
        for j in range(M.cols):
            x = M[i, j]
            try:
                v = float(x) if x.is_Rational else float(sp.N(x, 20))
            except (OverflowError, TypeError, ValueError):
                return []
            if not math.isfinite(v):
                return []
            row.append(v)
        out.append(row)
    return out


def _stored(rec):
    import sympy as sp
    return sp.Matrix([[sp.Rational(x) for x in r] for r in rec['rows']]) if rec['rows'] else \
        sp.zeros(*rec['shape'])


def _observer_record(json_obs, r, *, source, accepted, notes=None):
    """Build the reply object FODC.m unpacks (exact strings + doubles)."""
    import sympy as sp
    mats = {}
    dbl = {}
    for k in ('N', 'J', 'H', 'E', 'P', 'Lcal'):
        if k not in json_obs:
            continue
        M = _stored(json_obs[k])
        mats[k] = {'shape': [M.rows, M.cols], 'rows': [[str(x) for x in row] for row in M.tolist()]}
        dbl[k] = _float_matrix(M)
    def _lg10_exact(k):
        # V2.0.0: largest |entry| of matrix k as log10, from the exact rationals (never overflows)
        import math, sympy as sp
        if k not in json_obs:
            return None
        best = None
        for x in _stored(json_obs[k]):
            x = sp.Rational(x) if not isinstance(x, sp.Rational) else x
            if x == 0:
                continue
            p, q = abs(int(x.p)), int(x.q)
            lg = (math.log10(p) if p.bit_length() < 1000 else p.bit_length()*math.log10(2)) - \
                 (math.log10(q) if q.bit_length() < 1000 else q.bit_length()*math.log10(2))
            best = lg if best is None else max(best, lg)
        return best

    def mx_log10(*keys):
        vals = [v for v in (_lg10_exact(k) for k in keys) if v is not None]
        return max(vals) if vals else None

    def mx(*keys):
        # V2.0.0: from the exact values.  Earlier a matrix too large for double precision was left out,
        # so the maximum came from the other matrices, or was 0 when all were too large.  A value
        # beyond double range is reported as the largest double (read: at least this large).
        import sys, sympy as sp
        best = None
        for k in keys:
            if k not in json_obs:
                continue
            for x in _stored(json_obs[k]):
                a = abs(sp.Rational(x))
                if best is None or a > best:
                    best = a
        if best is None or best == 0:
            return 0.0
        try:
            v = float(best)
        except OverflowError:
            return sys.float_info.max
        return v if v != float('inf') else sys.float_info.max

    rec = {'form': 'STANDARD',
           'equations': 'wdot = N*w + J*y + H*u ;  zhat = [I_r 0]*(w + E*y)  '
                        '(w + E*y estimates Lcal*x; its first r rows estimate z = L*x; '
                        'rows r+1..q of E are zero)',
           'poles': list(json_obs.get('poles', [])),
           'source': source,
           'accepted': bool(accepted),
           'exact_checks': json_obs.get('exact_checks', json_obs.get('checks', {})),
           'matrices': mats,
           'double_matrices': dbl,
           'max_abs': {k: mx(k) for k in ('N', 'J', 'H', 'E')},
           'max_abs_NJHE': mx('N', 'J', 'H', 'E'),
           'max_abs_NJHE_log10': mx_log10('N', 'J', 'H', 'E'),
           'max_abs_Lcal': mx('Lcal'),
           'markov_floor_max_abs': json_obs.get('markov_floor_max_abs'),
           'float64_transfer_rel_error': json_obs.get('float64_transfer_rel_error'),
           'float64_impulse_rel_error': json_obs.get('float64_impulse_rel_error'),
           'poles_numeric': [_pole_pair(z) for z in json_obs.get('poles', [])],
           'order': len(json_obs.get('poles', [])),
           'r': r}
    if notes:
        rec['notes'] = notes
    return rec


def _pole_pair(text):
    """'-1 + 2*I' -> [-1.0, 2.0] (for MATLAB's complex pole vector)."""
    import sympy as sp
    z = sp.sympify(str(text), locals={'I': sp.I})
    return [float(sp.re(z)), float(sp.im(z))]


def _minimum_proof(rep):
    """'EXACT' when every order below q_min was excluded by an exact certificate,
    'CHAIN_DECISION' when some were excluded by the V5.25 chain decision procedure."""
    try:
        certs = rep.get('structural_certificates') or []
        if any((c or {}).get('type') == 'CHAIN_DECISION_RANDOMIZED' for c in certs):
            return 'CHAIN_DECISION_RANDOMIZED'
        if any((c or {}).get('type') == 'CHAIN_DECISION_EXACT' for c in certs):
            return 'CHAIN_DECISION_EXACT'
        if any((c or {}).get('type') == 'MINIMUM_ORDER_FORMULA_EXACT' for c in certs):
            return 'MINIMUM_ORDER_FORMULA_EXACT'
        return 'EXACT' if rep.get('minimum', {}).get('status') == 'PROVED_MINIMUM' else 'NONE'
    except Exception:
        return 'UNKNOWN'


def _best_note(so):
    """Neutral note when the delivered observer is the best found rather than one meeting the target."""
    if so.get('accepted'):
        return None
    if so.get('numerically_ok'):
        return 'This is the best-conditioned observer found; the float64 check passed.'
    return ('This is the best-conditioned observer found, but the float64 check did not pass; '
            'use the exact values or higher precision.')


def _fallback_from_exact(out, r):
    """The certified exact design is already in standard form (zhat = [I_r 0] (w + E y))."""
    obs = {k: out[k] for k in ('N', 'J', 'H', 'E', 'P', 'Lcal') if k in out}
    obs['poles'] = out.get('poles') or out.get('requested_poles') or []
    obs['exact_checks'] = out.get('checks') or out.get('exact_checks') or {}
    return obs


def auto_limits(n):
    """Default time limits scaled with the state dimension n (used when the user sets none).

    Measured on dense integer systems (V5.23.1, 2-core machine): certification takes up to
    ~6 min and the full design ~8-15 min for n = 27-30; larger n needs proportionally more.
    """
    n = int(n or 0)
    extra = max(0, n - 25)
    return {'pole_search_budget': 1800 + 120*extra,       # 30 min up to n=25, +2 min per state
            'hard_timeout': 7200 + 900*extra}              # 2 h up to n=25, +15 min per state


def _options(req):
    o = dict(req.get('options') or {})
    try:
        n = int((((req.get('system') or {}).get('A') or {}).get('shape') or [0])[0])
    except (TypeError, ValueError, IndexError):
        n = 0
    auto = auto_limits(n)
    def num(key, default, lo=None):
        v = o.get(key)
        if v is None or v == []:                     # not given: default (or automatic)
            v = auto.get(key, default)
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise EngineError('BAD_INPUT', f'options.{key} must be numeric')
        if v != v or (lo is not None and v < lo):
            raise EngineError('BAD_INPUT', f'options.{key} must be >= {lo}')
        return v
    out = {'optimize_default_poles': bool(o.get('optimize_default_poles', True)),
           'pole_objective': str(o.get('pole_objective', 'least-change')),
           'min_pole_decay': str(o.get('min_pole_decay', '1/8')),
           'coefficient_limit': num('coefficient_limit', 2000, 0),
           'max_float64_error': num('max_float64_error', 1e-6, 0),
           'pole_search_budget': num('pole_search_budget', 1800, 1),
           'tight_search_budget': num('tight_search_budget', 600, 0),
           'fixed_pole_search_budget': num('fixed_pole_search_budget', 900, 0),
           'run_timeout': num('run_timeout', 300, 1),
           'chart_timeout': num('chart_timeout', 40, 1),
           'hard_timeout': num('hard_timeout', 7200, 10),
           'audit_certificates': bool(o.get('audit_certificates', True)),
           'witness_retries': int(num('witness_retries', 0, 0)),
           'witness_pick': bool(o.get('witness_pick', True))}
    out['limits_automatic'] = {k: o.get(k) in (None, []) for k in ('pole_search_budget', 'hard_timeout')}
    if out['pole_objective'] not in ('least-change', 'minimize'):
        raise EngineError('BAD_INPUT', "options.pole_objective must be 'least-change' or 'minimize'")
    _parse_entry(out['min_pole_decay'], 'options.min_pole_decay')
    return out


# --------------------------------------------------------------------------
# the two modes
# --------------------------------------------------------------------------
def _initial(req, work, opt):
    import json
    import sympy as sp
    import run_observer_design_v5_13 as R
    from audit_certificates_v5_13_9 import source_digest, make_manifest, audit
    from pole_specification_v5_13_23 import default_poles

    A, B, C, L = _system(req)
    R.POLE_OPTS.update(enabled=opt['optimize_default_poles'], objective=opt['pole_objective'],
                       min_decay=opt['min_pole_decay'], budget=opt['pole_search_budget'])
    R.TIGHT_OPTS.update(budget=opt['tight_search_budget'])
    R.DESIGN_OPTS['witness_retries'] = opt.get('witness_retries', 0)
    R.DESIGN_OPTS['witness_pick'] = opt.get('witness_pick', True)
    # V1.0: optional parameter tuning must finish before the run's hard time limit, leaving a
    # reserve for the audit and the reports, so a certified result is never lost (case 156).
    import time as _time
    reserve = min(900.0, max(120.0, 0.15 * opt['hard_timeout']))
    R.DESIGN_OPTS['deadline_at'] = _time.time() + max(60.0, opt['hard_timeout'] - reserve)
    print(f'FODC Solver {ENGINE_VERSION}: n={A.rows}, m={B.cols}, p={C.rows}, r={L.rows}', flush=True)
    res = R.analyse_and_design(A, B, C, L, checkpoint_dir=str(work / 'checkpoints'),
                               chart_seconds=opt['chart_timeout'], run_seconds=opt['run_timeout'],
                               coefficient_limit=opt['coefficient_limit'],
                               max_float64_error=opt['max_float64_error'],
                               fixed_pole_search_budget=opt['fixed_pole_search_budget'])
    res['input_sha256'] = source_digest(A, B, C, L)
    rep = R._report_json(res)
    baseline = work / 'observer_results.json'
    baseline.write_text(json.dumps(rep, indent=2) + '\n', encoding='utf-8')
    for name, fn in (('observer_report.txt', lambda: R.format_report(res, A, B, C, L)),
                     ('observer_parameters.txt', lambda: R.format_observer_parameters(res)),
                     ('order_diagnostics.txt', lambda: R.format_certification_diagnostics(res)),
                     ('standard_observer.txt',
                      lambda: R.format_standard_observer(res) if res.get('standard_stage') is not None else None)):
        try:
            text = fn()
            if text:
                (work / name).write_text(text, encoding='utf-8')
        except Exception as exc:                    # reports are a convenience only
            print(f'[ENGINE] could not write {name}: {exc}', flush=True)

    if not res.get('functional_observable'):
        raise EngineError('NOT_FUNCTIONALLY_OBSERVABLE',
                          'z = L x is not functionally observable from (A,C): no observer of any order '
                          'exists. Details: ' + str(work / 'observer_report.txt'))
    audit_status = {'status': 'NOT_RUN'}
    manifest = make_manifest(A, B, C, L, res)
    (work / 'certification_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    if opt['audit_certificates']:
        print('[AUDIT] Starting independent exact certificate audit...', flush=True)
        try:
            ar = audit(A, B, C, L, manifest)
            (work / 'independent_audit.json').write_text(json.dumps(ar, indent=2) + '\n', encoding='utf-8')
            audit_status = {'status': ar['minimum']['status'],
                            'file': str(work / 'independent_audit.json')}
        except Exception as exc:
            audit_status = {'status': 'AUDIT_NOT_COMPLETED', 'reason': str(exc)[:300]}
        print('[AUDIT] independent minimum check: ' + audit_status['status'], flush=True)

    minimum = rep['minimum']
    q = minimum.get('q') if minimum.get('status') == 'PROVED_MINIMUM' else rep.get('selected_order')
    if rep.get('observer_status') != 'EXACTLY_VERIFIED' or 'N' not in rep:
        raise EngineError('NO_OBSERVER', 'No exactly verified observer was constructed '
                          f"(minimum status {minimum.get('status')}). See {work / 'observer_report.txt'}")
    r = L.rows
    stage = rep.get('standard_stage') or {}
    if rep.get('standard_observer'):
        so = rep['standard_observer']
        source = ' / '.join(str(x) for x in (so.get('source'), so.get('construction')) if x)
        obs = _observer_record(so, r, source=source or 'standard form', accepted=bool(so.get('accepted')),
                               notes=_best_note(so))
    else:
        if res.get('tuning_status') == 'NOT_COMPLETED_TIME_LIMIT':
            note = ('The time limit was reached while optimizing the observer parameters; the certified '
                    'exact observer at the nominal poles is returned. Allow more time (HardTimeout) for '
                    'optimized parameters. Check the float64 errors before using it in double precision.')
        else:
            note = ('The parameter optimization did not find an improved realization; the certified exact '
                    'observer at the nominal poles is returned. Check the float64 errors before using it '
                    'in double precision.')
        obs = _observer_record(_fallback_from_exact(rep, r), r,
                               source='certified exact design (nominal poles)',
                               accepted=False, notes=note)
    nominal = [str(z) for z in default_poles(q)] if q else []
    lb = rep.get('lower_bound') or {}
    luen = None
    if (minimum.get('status') == 'PROVED_MINIMUM' and isinstance(lb, dict) and lb.get('n0') is not None
            and q == lb['n0'] - C.rows):
        luen = (f"q_min = n0 - p = {lb['n0']} - {C.rows} = {q}: the reduced-order Luenberger observer of the "
                f"observable subsystem (dimension n0 = {lb['n0']}) is a minimum-order functional observer"
                + (' (always the case for p = 1).' if C.rows == 1 else '.'))
    return {'status': 'OK', 'mode': 'initial',
            'baseline_json': str(baseline),
            'default_observer': obs,
            'nominal_poles': nominal,
            'nominal_poles_numeric': [_pole_pair(z) for z in nominal],
            'run_default_poles': obs['poles'],
            'poles_changed': bool(stage.get('poles_changed', False)),
            'standard_stage_status': stage.get('status', 'NOT_RUN'),
            'tuning_status': res.get('tuning_status', 'COMPLETED'),
            'selected_observer_source': obs['source'],
            'minimum': {'q': q, 'status': minimum.get('status'),
                        'q0': rep.get('q0'), 'proof': _minimum_proof(rep)},
            'lower_bound': rep.get('lower_bound'),
            'luenberger_note': luen,
            'functional_observable': True,
            'independent_audit': audit_status,
            'coefficient_limit': opt['coefficient_limit'],
            'reports': {k: str(work / k) for k in ('observer_report.txt', 'standard_observer.txt',
                                                    'observer_results.json', 'solver_log.txt')}}


def _custom(req, work, opt):
    import json
    from pathlib import Path
    import run_observer_design_v5_13 as R
    from pole_specification_v5_13_23 import PoleSpecificationError
    A, B, C, L = _system(req)
    bpath = Path(str(req.get('baseline_json') or work / 'observer_results.json')).expanduser()
    if not bpath.is_file():
        raise EngineError('NO_BASELINE', f'Saved certificate not found: {bpath}. Run FODC(A,B,C,L) first.')
    baseline = json.loads(bpath.read_text(encoding='utf-8'))
    poles = req.get('poles')
    if isinstance(poles, str):
        poles = [poles]
    if not poles:
        raise EngineError('BAD_INPUT', 'Custom mode requires poles')
    poles = [str(p) for p in poles]
    R.TIGHT_OPTS.update(budget=opt['tight_search_budget'])
    R.DESIGN_OPTS['witness_retries'] = opt.get('witness_retries', 0)
    R.DESIGN_OPTS['witness_pick'] = opt.get('witness_pick', True)
    import time as _time
    reserve = min(900.0, max(120.0, 0.15 * opt['hard_timeout']))
    R.DESIGN_OPTS['deadline_at'] = _time.time() + max(60.0, opt['hard_timeout'] - reserve)
    try:
        out = R.redesign_after_minimum(A, B, C, L, baseline, poles, bpath.parent,
                                       coefficient_limit=opt['coefficient_limit'],
                                       max_float64_error=opt['max_float64_error'],
                                       fixed_pole_search_budget=opt['fixed_pole_search_budget'])
    except PoleSpecificationError as exc:
        raise EngineError('BAD_POLES', str(exc))
    except ValueError as exc:
        raise EngineError('REDESIGN_REFUSED', str(exc))
    r = L.rows
    if out.get('standard_observer'):
        so = out['standard_observer']
        source = ' / '.join(str(x) for x in (so.get('source'), so.get('construction')) if x)
        obs = _observer_record(so, r, source=source or 'standard form', accepted=bool(so.get('accepted')),
                               notes=_best_note(so))
    else:
        if out.get('tuning_status') == 'NOT_COMPLETED_TIME_LIMIT':
            note = ('Exact equations verified at your poles (not changed). The time limit was reached while '
                    'optimizing the parameters; allow more time (HardTimeout) for optimized parameters. Check '
                    'the float64 errors before using it in double precision.')
        else:
            note = ('Exact equations verified at your poles (not changed). The parameter optimization did not '
                    'find an improved realization; check the float64 errors before using it in double precision.')
        obs = _observer_record(_fallback_from_exact(out, r), r,
                               source='exact design at the requested poles',
                               accepted=False, notes=note)
    if [str(x) for x in obs['poles']] != list(out['requested_poles']):
        raise EngineError('INTERNAL', 'Returned poles differ from the requested poles')
    return {'status': 'OK', 'mode': 'custom',
            'custom_observer': obs,
            'tuning_status': out.get('tuning_status', 'COMPLETED'),
            'requested_poles': out['requested_poles'],
            'requested_poles_numeric': [_pole_pair(z) for z in out['requested_poles']],
            'minimum': {'q': out['order'], 'status': 'PROVED_MINIMUM (baseline certificate)'},
            'coefficient_limit': opt['coefficient_limit'],
            'reports': {k: str(bpath.parent / 'custom_poles' / k)
                        for k in ('observer_results.json', 'standard_observer.txt')}}


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def handle(request_path, response_path):
    import json
    import threading
    import time
    import traceback
    from pathlib import Path

    response_path = Path(response_path)
    started = time.time()

    def reply(obj):
        obj.setdefault('protocol', PROTOCOL)
        obj.setdefault('engine_version', ENGINE_VERSION)
        obj['elapsed_seconds'] = round(time.time() - started, 1)
        try:
            from display_terms_v5_23 import scrub_obj
            obj = scrub_obj(obj)
        except ImportError:
            pass
        _write_json(response_path, obj)

    try:
        req = json.loads(Path(request_path).read_text(encoding='utf-8'))
    except Exception as exc:
        reply({'status': 'FAILED', 'code': 'BAD_REQUEST', 'message': f'Cannot read request: {exc}'})
        return 2
    work = Path(str(req.get('work_directory') or Path(request_path).parent)).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    log = work / 'solver_log.txt'
    sys.stdout = _Tee(sys.__stdout__, log)
    sys.stderr = _Tee(sys.__stderr__, log)

    try:
        if req.get('protocol') not in ACCEPTED_PROTOCOLS:
            raise EngineError('PROTOCOL', f"Unsupported protocol {req.get('protocol')!r}; "
                              f'this solver speaks {PROTOCOL}')
        opt = _options(req)
    except EngineError as exc:
        reply({'status': 'FAILED', 'code': exc.code, 'message': exc.message})
        return 2

    def on_timeout():
        msg = (f"Engine wall-clock limit of {opt['hard_timeout']:g} s reached. This is a resource "
               'limit, not an infeasibility result; increase HardTimeout and run again.')
        print('\n[HARD RESOURCE LIMIT] ' + msg, flush=True)
        try:
            for child in multiprocessing.active_children():
                child.kill()
            reply({'status': 'FAILED', 'code': 'RESOURCE_LIMIT', 'message': msg})
        finally:
            os._exit(124)
    timer = threading.Timer(opt['hard_timeout'], on_timeout)
    timer.daemon = True
    timer.start()

    sys.path.insert(0, _here())
    try:
        mode = req.get('mode')
        if mode == 'initial':
            out = _initial(req, work, opt)
        elif mode == 'custom':
            out = _custom(req, work, opt)
        else:
            raise EngineError('BAD_REQUEST', f"mode must be 'initial' or 'custom', not {mode!r}")
        try:
            from display_terms_v5_23 import scrub_text_files
            scrub_text_files(work)
        except ImportError:
            pass
        reply(out)
        code = 0
    except EngineError as exc:
        reply({'status': 'FAILED', 'code': exc.code, 'message': exc.message})
        code = 1
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        reply({'status': 'FAILED', 'code': 'INTERNAL_ERROR',
               'message': f'{type(exc).__name__}: {exc}. Traceback in {log}'})
        code = 3
    finally:
        timer.cancel()
    return code


def self_test(work=None):
    """Initial + custom run on a 5-state system; exits 0 on success."""
    import json
    import tempfile
    from pathlib import Path
    work = Path(work or tempfile.mkdtemp(prefix='fodc_selftest_'))
    work.mkdir(parents=True, exist_ok=True)
    # Large exact integers: Python loads _pylong (and decimal) lazily for these, so a
    # frozen build that is missing them only fails on big systems.  Exercise them here.
    try:
        if sys.version_info >= (3, 12):
            import _pylong  # noqa: F401
        big = 3 ** 40000
        q_, r_ = divmod(big, 7 ** 15000 + 1)
        assert q_ * (7 ** 15000 + 1) + r_ == big
        assert int(str(7 ** 3000)) == 7 ** 3000
        import decimal  # noqa: F401
        print('SELF-TEST big integers: OK')
        # V1.0: the packaged solver must use GMP arithmetic (gmpy2); without it SymPy silently
        # falls back to pure Python, which is several times slower and exposed a SymPy LLL bug.
        from sympy.external.gmpy import GROUND_TYPES
        if os.environ.get('SYMPY_GROUND_TYPES', 'gmpy') in ('gmpy', 'gmpy2') and GROUND_TYPES != 'gmpy':
            raise RuntimeError(f'SymPy ground types are {GROUND_TYPES!r}, not gmpy: gmpy2 is not '
                               'available in this build')
        print(f'SELF-TEST exact arithmetic backend: {GROUND_TYPES}')
    except Exception as exc:
        sys.stdout = sys.__stdout__
        print('SELF-TEST big integers FAILED:', type(exc).__name__, exc)
        return 1
    rows = lambda M: {'shape': [len(M), len(M[0])], 'rows': [[str(x) for x in r] for r in M]}
    system = {'A': rows([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [-1, -2, -3, -2, -1]]),
              'B': rows([[0], [0], [0], [0], [1]]),
              'C': rows([[1, 0, 0, 0, 0]]),
              'L': rows([[0, 0, 1, 0, 0]])}
    # V1.0: the audit's independent re-run of randomized proofs must work inside the packaged
    # solver (a version that loaded a module from its .py file silently fell back to UNVERIFIED)
    try:
        import sympy as _sp
        import chain_decision_modp_v5_25 as _cd
        from audit_certificates_v5_13_9 import chain_randomized_recheck
        _M = {k: _sp.Matrix([[_sp.Rational(x) for x in r] for r in system[k]['rows']]) for k in 'ACL'}
        _P0 = _cd.P
        _rc = chain_randomized_recheck(_M['A'], _M['C'], _M['L'], 3)   # q = 3 < q_min = 4
        if _rc.get('status') != 'PASS_PROBABILISTIC' or _cd.P != _P0:
            raise RuntimeError(f"randomized re-check returned {_rc.get('status')}: {_rc.get('reason', '')}")
        print('SELF-TEST audit re-check of randomized proofs: OK')
    except Exception as exc:
        sys.stdout = sys.__stdout__
        print('SELF-TEST audit re-check FAILED:', type(exc).__name__, exc)
        return 1
    # V1.0: exact rule E7 (fixed invariant part, lattice proof) must run in the packaged solver,
    # certify the q = 3 partition [1] of this example and reject a forged subspace
    try:
        import chain_fixed_invariant_e7 as _e7
        from chain_witness_search_v5_24 import ChainSpaces as _CS
        _Ab, _Cb, _Lb, _ = _cd.n_inf_quotient(_M['A'], _M['C'], _M['L'])
        _spc = _CS(_Ab, _Cb, _Lb)
        _c = _e7.e7_certificate(_Ab, _Cb, _Lb, 3, [1], _spc, seconds=60)
        if not _c or _c.get('rule') != 'E7_FIXED_INVARIANT' or _c.get('nu_lower_bound') != 3:
            raise RuntimeError(f'E7 gave {_c and _c.get("rule")}: {_e7.last_reason}')
        _F = _sp.Matrix([[0, 0, 1, 0, 0], [0, 0, 0, 1, 0]])   # in V, but A F is not in F + S
        _ok, _why = _e7.verify_e7(_Ab, _Cb, [1], [_spc.basis(1)], _F)
        if _ok or not str(_why).startswith('(d)'):
            raise RuntimeError(f'E7 lattice check did not reject a forged subspace ({_why})')
        print('SELF-TEST exact rule E7: OK')
    except Exception as exc:
        sys.stdout = sys.__stdout__
        print('SELF-TEST exact rule E7 FAILED:', type(exc).__name__, exc)
        return 1
    # V2.0.0: the packaged solver must use python-flint for exact linear algebra; without it FODC
    # silently falls back to SymPy, which gives the same results several times more slowly
    try:
        import flint_accel as _fa
        if os.environ.get('FODC_NO_FLINT'):
            print('SELF-TEST python-flint: disabled by FODC_NO_FLINT')
        else:
            if not _fa.enable():
                if getattr(sys, 'frozen', False):    # the packaged solver must include it
                    raise RuntimeError('python-flint is not available in this build')
                print('SELF-TEST python-flint: not installed; exact linear algebra uses SymPy '
                      '(same results, slower; pip install python-flint)')
                raise _SkipFlint()
            import flint as _flint
            _n = 9                                            # 81 entries: above flint_accel.MIN_ENTRIES
            _X = _sp.Matrix(_n, _n, lambda i, j: _sp.Rational((i + 2) ** (j % 4) + 3 * i * j + (i == j) * 7, j + 1))
            _I = _sp.eye(_n)
            if _X.inv() * _X != _I or _X.rref()[0] != _I:
                raise RuntimeError('inverse or rref check failed')
            _Y = _X.row_join(_X[:, :2] * _sp.Matrix([[_sp.Rational(1, 3)], [-2]]))
            _ns = _Y.nullspace()
            if len(_ns) != 1 or _Y * _ns[0] != _sp.zeros(_n, 1) or _X.det() == 0:
                raise RuntimeError('nullspace or determinant check failed')
            print(f'SELF-TEST python-flint {_flint.__version__}: OK (exact linear algebra accelerated)')
    except _SkipFlint:
        pass
    except Exception as exc:
        sys.stdout = sys.__stdout__
        print('SELF-TEST python-flint FAILED:', type(exc).__name__, exc)
        return 1
    opts ={'coefficient_limit': 2000, 'audit_certificates': True, 'pole_search_budget': 300}
    req = {'protocol': PROTOCOL, 'mode': 'initial', 'system': system, 'work_directory': str(work), 'options': opts}
    (work / 'req1.json').write_text(json.dumps(req), encoding='utf-8')
    handle(work / 'req1.json', work / 'resp1.json')
    r1 = json.loads((work / 'resp1.json').read_text())
    sys.stdout = sys.__stdout__
    print('\nSELF-TEST initial:', r1['status'], r1.get('code', ''), r1.get('message', ''))
    if r1['status'] != 'OK':
        return 1
    q = r1['minimum']['q']
    print('  q_min =', q, ' status', r1['minimum']['status'], ' audit', r1['independent_audit']['status'])
    print('  default poles', r1['default_observer']['poles'])
    poles = [str(-k - 1) + '/2' for k in range(q)]          # -1/2, -1, -3/2, ...
    req2 = {'protocol': PROTOCOL, 'mode': 'custom', 'system': system, 'work_directory': str(work),
            'baseline_json': r1['baseline_json'], 'poles': poles, 'options': opts}
    (work / 'req2.json').write_text(json.dumps(req2), encoding='utf-8')
    handle(work / 'req2.json', work / 'resp2.json')
    r2 = json.loads((work / 'resp2.json').read_text())
    sys.stdout = sys.__stdout__
    print('SELF-TEST custom:', r2['status'], r2.get('code', ''), r2.get('message', ''))
    if r2['status'] != 'OK':
        return 1
    print('  requested', r2['requested_poles'], ' returned', r2['custom_observer']['poles'],
          ' checks', all(v for v in r2['custom_observer']['exact_checks'].values() if isinstance(v, bool)))
    print('SELF-TEST PASSED; files in', work)
    return 0


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog='FODC_Solver', description=__doc__.split('\n')[0])
    p.add_argument('--request')
    p.add_argument('--response')
    p.add_argument('--version', action='store_true')
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--work')
    a = p.parse_args(argv)
    if a.version:
        print(f'FODC_Solver {ENGINE_VERSION} ({ENGINE_BUILD_NOTE}; protocol {PROTOCOL}, python {sys.version.split()[0]})')
        return 0
    if a.self_test:
        return self_test(a.work)
    if not (a.request and a.response):
        p.error('--request and --response are required')
    return handle(a.request, a.response)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    sys.exit(main())
