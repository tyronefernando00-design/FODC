"""fodc.design and fodc.redesign: the Python counterparts of FODC(A,B,C,L) and
FODC(results,'Poles',poles) in MATLAB."""
from __future__ import annotations

import numbers
import re
import sys
import tempfile
import warnings
from pathlib import Path

from ._inputs import encode_poles, encode_system
from ._results import ExactMatrix, NotObservableResult, Observer, Result, _pole_array
from ._solver import PROTOCOL, FODCError, NotFunctionallyObservable, find_solver, run_solver
from ._version import __version__

__all__ = ['design', 'redesign', 'version']

CITATION = ('T. Fernando, "A Minimum-Order Functional Observer Beyond the Darouach and Luenberger '
            'Constructions", arXiv:2609.33615, 2026; T. Fernando, "Complete Characterization of '
            'Minimum-Order Functional Observers from Darouach to Luenberger", arXiv:2609.37992, 2026; '
            'and the software: T. Fernando, "FODC: Functional Observer Design Calculator", version 1.0, 2026, '
            'doi:10.5281/zenodo.24741679.')


def version(display=True):
    """Return the FODC version; with display=True also print the licence and how to cite."""
    if display:
        print(f'FODC {__version__} (Python) - Functional Observer Design Calculator')
        print('Certified minimum-order functional observers, computed exactly')
        print('Copyright (c) 2026 Tyrone Fernando. BSD 3-Clause licence (LICENSE.txt).')
        print('Please cite: T. Fernando, arXiv:2609.33615 and arXiv:2609.37992.')
    return __version__


def _num(name, v, lo=None, allow_none=False):
    if v is None and allow_none:
        return None
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ValueError(f'{name} must be a number')
    if lo is not None and v < lo:
        raise ValueError(f'{name} must be >= {lo}')
    return float(v)


def _engine_options(optimize_default_poles, pole_objective, min_pole_decay, coefficient_limit,
                    max_float64_error, pole_search_budget, hard_timeout):
    if pole_objective not in ('least-change', 'minimize'):
        raise ValueError("pole_objective must be 'least-change' or 'minimize'")
    if coefficient_limit is not None and _num('coefficient_limit', coefficient_limit) <= 0:
        raise ValueError('coefficient_limit must be > 0')
    if _num('max_float64_error', max_float64_error) <= 0:
        raise ValueError('max_float64_error must be > 0')
    if pole_search_budget is not None and _num('pole_search_budget', pole_search_budget) <= 0:
        raise ValueError('pole_search_budget must be > 0')
    return {'optimize_default_poles': bool(optimize_default_poles),
            'pole_objective': pole_objective,
            'min_pole_decay': min_pole_decay if isinstance(min_pole_decay, str) else repr(float(min_pole_decay)),
            'coefficient_limit': float(coefficient_limit),
            'max_float64_error': float(max_float64_error),
            'pole_search_budget': _num('pole_search_budget', pole_search_budget, allow_none=True),
            'hard_timeout': _num('hard_timeout', hard_timeout, lo=10, allow_none=True),
            'audit_certificates': True}


def _from_state_space(sys, L):
    """Unpack a python-control or SciPy StateSpace model given as design(sys, L)."""
    dt = getattr(sys, 'dt', None)
    if dt not in (None, 0, False):
        raise ValueError('FODC designs continuous-time observers; the state-space model is '
                         f'discrete-time (dt = {dt}).')
    D = getattr(sys, 'D', None)
    if D is not None:
        try:
            import numpy as np
            if np.any(np.asarray(D, dtype=float) != 0):
                raise ValueError('FODC assumes y = C x (no direct feedthrough); the model has a '
                                 'nonzero D matrix.')
        except TypeError:
            pass
    return sys.A, sys.B, sys.C, L


def design(A, B=None, C=None, L=None, *, optimize_default_poles=True, pole_objective='least-change',
           min_pole_decay='1/8', coefficient_limit=2000, max_float64_error=1e-6,
           pole_search_budget=None, hard_timeout=None, round_digits='auto', verbose=True,
           display=True, interactive=None, work_directory=None, executable=None, solver_script=None,
           python=None):
    """Certify the minimum observer order q_min and design an exact observer of that order.

    System:    xdot = A x + B u,   y = C x,   z = L x   (z: the functionals to estimate)
    Observer:  wdot = N w + J y + H u,   zhat = [I_r 0] (w + E y)

    A state-space model may be given instead: design(sys, L), where sys is a
    python-control or SciPy StateSpace (continuous-time, D = 0).

    Entries may be int, float, fractions.Fraction, decimal.Decimal, strings such as
    '1/3', SymPy numbers, or NumPy/SymPy matrices.  Floats are used EXACTLY (0.1 is 1/10);
    by default only floats needing more than 8 significant digits are rounded to 4
    decimal places (round_digits='auto').  round_digits=k rounds every entry to k
    decimal places, round_digits=None never rounds.

    Options (as in FODC.m): optimize_default_poles, pole_objective, min_pole_decay,
    coefficient_limit (target, not a requirement), max_float64_error, pole_search_budget
    and hard_timeout (seconds; None = automatic, scaled with n), verbose (show the
    solver's progress), display (print the summary), work_directory (default: a new
    temporary folder), executable / solver_script / python (which solver to run).

    interactive: as in FODC.m, after the default observer ask whether to enter different
    poles and, if so, redesign at them.  None (default) asks only in an interactive Python
    or IPython console, never in scripts, notebooks or tests; True always asks; False never.

    Returns a fodc.Result.  When z = L x is not functionally observable (no observer of any
    order exists) it returns a fodc.NotObservableResult instead: check
    ``res.functionally_observable``.  Raises fodc.FODCError when the solver stops for
    another reason (e.g. BAD_INPUT when [C; L] lacks full row rank)."""
    if C is None and L is None and all(hasattr(A, k) for k in ('A', 'B', 'C')):
        A, B, C, L = _from_state_space(A, B)
    if B is None or C is None or L is None:
        raise TypeError('design needs A, B, C and L (or a state-space model and L: design(sys, L)).')
    opts = _engine_options(optimize_default_poles, pole_objective, min_pole_decay, coefficient_limit,
                           max_float64_error, pole_search_budget, hard_timeout)
    record, used, rounding = encode_system(A, B, C, L, round_digits=round_digits)
    if rounding['entries_changed'] and display:
        d = rounding['digits']
        if rounding['only_long_entries']:
            print(f'\nFODC: {rounding["entries_changed"]} entries of A, B, C, L need more than 8 significant '
                  f'digits and were ROUNDED to {d} decimal places\n'
                  f'      (largest change {rounding["max_change"]:.3g}); all other entries are used exactly '
                  'as given.\n      The observer is designed exactly for this system (result.A, .B, .C, .L).\n'
                  '      Use round_digits=None to keep every entry exactly as given.')
        else:
            print(f'\nFODC: A, B, C, L ROUNDED to {d} decimal places (round_digits={d}).\n'
                  f'      {rounding["entries_changed"]} entries changed; largest change '
                  f'{rounding["max_change"]:.3g}.\n'
                  '      The observer is designed exactly for the ROUNDED system (result.A, .B, .C, .L).')
    if rounding['zeroed']:
        warnings.warn(f'{rounding["zeroed"]} nonzero entries became 0 after rounding to {rounding["digits"]} '
                      'decimal places. This can change the structure of the system (ranks, observability, '
                      'q_min). Rescale the model, or use a larger round_digits (or None for no rounding).',
                      stacklevel=2)
    command = find_solver(executable=executable, solver_script=solver_script, python=python)
    work = Path(work_directory) if work_directory else Path(tempfile.mkdtemp(prefix='fodc_'))
    work.mkdir(parents=True, exist_ok=True)
    request = {'protocol': PROTOCOL, 'mode': 'initial', 'system': record,
               'work_directory': str(work), 'options': opts}
    if display:
        print(f'\nFODC {__version__} (Python) - Functional Observer Design Calculator')
        print('Please cite arXiv:2609.33615 and arXiv:2609.37992 (see fodc.version()).')
        print(f'Running FODC Solver (work folder {work})')
    try:
        reply = run_solver(request, work, command, verbose=verbose)
    except NotFunctionallyObservable as err:      # a valid answer, reported as a result
        res = NotObservableResult(err.message, str(work), record,
                                  {k: ExactMatrix(v) for k, v in used.items()}, dict(rounding), err.reply)
        if display:
            print()
            print(res.summary())
        return res
    mn = reply.get('minimum', {}) or {}
    ia = reply.get('independent_audit')
    res = Result(q_min=int(mn.get('q')), status=str(mn.get('status')), proof=mn.get('proof'),
                 q0=mn.get('q0'), lower_bound=reply.get('lower_bound') or None,
                 audit=ia.get('status') if isinstance(ia, dict) else None,
                 luenberger_note=reply.get('luenberger_note') or None,
                 default=Observer.from_reply(reply['default_observer']),
                 nominal_poles=_pole_array(reply.get('nominal_poles_numeric')),
                 poles_changed=bool(reply.get('poles_changed')), work_directory=str(work),
                 baseline_json=str(reply.get('baseline_json')), system=record,
                 system_exact={k: ExactMatrix(v) for k, v in used.items()}, rounding=dict(rounding),
                 reply=reply,
                 options={'opts': opts, 'command': command, 'verbose': verbose, 'display': display})
    if display:
        print()
        print(res.summary())
    if _want_prompt(interactive):
        res = _prompt_for_poles(res)
    return res


def _want_prompt(interactive):
    if interactive is not None:
        return bool(interactive)
    try:
        tty = sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError):
        tty = False
    if not tty:
        return False
    if hasattr(sys, 'ps1') or sys.flags.interactive:
        return True
    try:                                   # IPython terminal (not a notebook kernel)
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and type(ip).__name__ == 'TerminalInteractiveShell'
    except Exception:
        return False


def parse_pole_text(text):
    """Split typed poles such as '[-1+1i, -1-1i, -2]', '-1 -3/2 -2' or '(-1+2j) (-1-2j)'."""
    t = text.strip().strip('[](){}').strip()
    if not t:
        return []
    t = re.sub(r'\s*([+-])\s*(?=[0-9.(/]*\s*[ij]\b)', r'\1', t)   # '-1 + 2i' -> '-1+2i'
    parts = [x for x in re.split(r'[,;\s]+', t) if x]
    out = []
    for x in parts:
        x = x.strip('()')
        x = re.sub(r'(?<=[0-9.)])j$', 'i', x)
        x = re.sub(r'^([+-]?)j$', r'\1i', x)
        out.append(x)
    return out


def _prompt_for_poles(res, ask=None):
    """The interactive step of FODC.m: offer to redesign the observer at the user's poles."""
    ask = ask or input
    q = res.q_min
    while True:
        answer = ask('\nWould you like to specify different observer poles? (Y/N): ').strip()
        if not answer or answer.upper() in ('N', 'NO'):
            return res
        if answer.upper() in ('Y', 'YES'):
            break
        print('Please enter Y or N.')
    print(f'\nEnter exactly {q} poles with negative real parts, separated by commas or spaces.')
    print("Complex poles must appear in conjugate pairs, e.g. -1+1i, -1-1i, -2, ...")
    print('Fractions are exact, e.g. -3/2. Press Enter to keep the default observer.')
    while True:
        poles = parse_pole_text(ask('Poles: '))
        if not poles:
            return res
        if len(poles) != q:
            print(f'The observer order is {q}: enter exactly {q} poles.')
            continue
        try:
            return redesign(res, poles)
        except (FODCError, ValueError, TypeError) as err:
            print(f'Pole specification / design error: {err}')
            print('Try again, or press Enter to keep the default observer.')


def redesign(result, poles, *, coefficient_limit=None, max_float64_error=None, hard_timeout=None,
             verbose=None, display=None, executable=None, solver_script=None, python=None):
    """Design the observer exactly at YOUR poles, reusing the certificate of ``result``.

    Poles are never changed by the program.  Give exactly q_min poles with negative real
    parts; complex poles in conjugate pairs.  Entries may be numbers, complex numbers,
    Fractions, SymPy numbers or strings such as '-3/2' or '-1+2i'.  Returns a new Result
    whose ``custom`` field (and N, J, H, E, poles) is the observer at your poles."""
    if not isinstance(result, Result):
        raise TypeError('redesign needs the Result of fodc.design')
    q = result.q_min
    plist = list(poles) if not isinstance(poles, (str, numbers.Number)) else [poles]
    if hasattr(poles, 'tolist') and not isinstance(poles, (list, tuple)):
        import numpy as np
        plist = list(np.asarray(poles, dtype=object).ravel())
    if len(plist) != q:
        raise ValueError(f'The observer order is {q}: enter exactly {q} poles.')
    prev = result.options['opts']
    opts = dict(prev)
    if coefficient_limit is not None:
        opts['coefficient_limit'] = _num('coefficient_limit', coefficient_limit)
    if max_float64_error is not None:
        opts['max_float64_error'] = _num('max_float64_error', max_float64_error)
    if hard_timeout is not None:
        opts['hard_timeout'] = _num('hard_timeout', hard_timeout, lo=10)
    verbose = result.options['verbose'] if verbose is None else verbose
    display = result.options['display'] if display is None else display
    if executable or solver_script:
        command = find_solver(executable=executable, solver_script=solver_script, python=python)
    else:
        command = result.options['command']
    request = {'protocol': PROTOCOL, 'mode': 'custom', 'system': result.system,
               'work_directory': result.work_directory, 'baseline_json': result.baseline_json,
               'poles': encode_poles(plist), 'options': opts}
    reply = run_solver(request, result.work_directory, command, verbose=verbose)
    import copy
    new = copy.copy(result)
    new.custom = Observer.from_reply(reply['custom_observer'])
    new.custom_reply = reply
    if display:
        print('\n=== OBSERVER AT YOUR POLES (not changed by the program) ===')
        print(new.custom.summary())
    return new
