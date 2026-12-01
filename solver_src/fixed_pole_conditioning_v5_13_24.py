"""V5.13.24: optional fixed-pole conditioning search for verified observers.

Nothing here chooses or changes pole locations.  Candidate selection uses
float64 *diagnostics*; every accepted result is reapplied to the original
rational system and checked with exact Sylvester, input and characteristic
polynomial identities.  A coordinate similarity does not improve the exact
input-output measurement-noise transfer, and no robust deployment claim is
made by this search.
"""
from __future__ import annotations
import math
import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment
import sympy as sp
from observer_coordinate_scaling_v5_13_15 import max_log10_coefficient
from adaptive_coordinate_balancing_v5_13_23 import change_exact, _rows_and_logs, suggest_exponents
from pole_specification_v5_13_23 import parse_pole_list, real_target_polynomial


def pole_polynomial(poles, order):
    """Exact characteristic polynomial; pole ordering does not matter."""
    pp = parse_pole_list(poles, order)
    return real_target_polynomial(pp, sp.Symbol('s'))


def check_fixed_pole_observer(A, B, C, L, Lcal, ob, poles):
    """Independently audit original system equations and the ONE desired spectrum."""
    A, B, C, L, Lcal = map(sp.Matrix, (A, B, C, L, Lcal))
    q = Lcal.rows
    if Lcal[:L.rows, :] != L:
        raise AssertionError('Required functional Lx was altered')
    if ob['N'].shape != (q, q):
        raise AssertionError('Observer order changed')
    required = pole_polynomial(poles, q)
    if pole_polynomial(ob['poles'], q) != required:
        raise AssertionError('Recorded poles do not match fixed prescribed poles')
    if not (sp.Poly(ob['N'].charpoly(sp.Symbol('s')).as_expr(), sp.Symbol('s')) - required).is_zero:
        raise AssertionError('Observer poles were changed by a candidate')
    P = Lcal - ob['E']*C
    if P != ob['P'] or P*A-ob['N']*P-ob['J']*C != sp.zeros(q, A.rows):
        raise AssertionError('Original Sylvester equation not satisfied')
    if P*B != ob['H']:
        raise AssertionError('Original input equation not satisfied')
    if any(sp.simplify(sp.im(x)) != 0 for key in ('N','J','H','E','P') for x in ob[key]):
        raise AssertionError('Observer matrices are not real')
    return True


def _diagnostics_for_N(N, poles):
    """Eigenpair condition numbers and spectrum computed in float64 only."""
    try:
        M = np.array(N.tolist() if isinstance(N, sp.MatrixBase) else N, dtype=float)
        if M.size == 0 or not np.isfinite(M).all():
            raise ArithmeticError('empty or non-finite matrix')
        eigen, vl, vr = la.eig(M, left=True, right=True, check_finite=True)
        tgt = np.array([complex(sp.N(z, 17)) for z in poles], dtype=complex)
        rows, cols = linear_sum_assignment(np.abs(eigen[:, None]-tgt[None, :]))
        pole_error = float(max(np.abs(eigen[rows]-tgt[cols])))
        pair = np.array([abs(np.vdot(vl[:, i], vr[:, i])) for i in range(len(eigen))])
        cond = float(1/min(pair)) if np.min(pair) > 0 else math.inf
        distinct = [abs(tgt[i]-tgt[j]) for i in range(len(tgt)) for j in range(i)]
        separation = min(distinct) if distinct else math.inf
        # Large pole error makes eigenvector-conditioning comparisons suspect.
        # For repeated poles first-order eigenvalue condition numbers may not exist.
        reliable = (bool(np.isfinite(cond) and math.isfinite(pole_error)) and
                    (not distinct or separation > 0) and
                    pole_error <= 0.1*min(1.0, separation))
        return dict(status='FLOAT64_DIAGNOSTIC_NOT_CERTIFICATE' if reliable else 'FLOAT64_UNRELIABLE',
                    max_pole_error=pole_error, max_first_order_eigenvalue_condition=cond,
                    min_prescribed_pole_separation=None if not distinct else float(separation))
    except (ValueError, ArithmeticError, OverflowError, np.linalg.LinAlgError) as exc:
        return dict(status='FLOAT64_UNRELIABLE', reason=str(exc)[:200],
                    max_pole_error=None, max_first_order_eigenvalue_condition=None,
                    min_prescribed_pole_separation=None)


def fixed_pole_diagnostics(Lcal, ob, poles):
    out = _diagnostics_for_N(ob['N'], poles)
    out['max_coefficient_log10'] = max_log10_coefficient(Lcal, ob)
    return out


def optimise_fixed_pole_coordinates(A, B, C, L, Lcal, ob, *,
                                    poles=None, max_spread=6, coefficient_headroom=0.0,
                                    max_sweeps=3):
    """Greedy bounded diagonal coordinate search, exact verification on output.

    Objective: improve the largest first-order eigenvalue condition number
    while not increasing the largest coefficient (by default) and while
    respecting log10(cond_2(T)) <= max_spread.  No pole moves.  Does not
    optimize noise-transfer norms, which are similarity-invariant.
    """
    A, B, C, L, Lcal = map(sp.Matrix, (A, B, C, L, Lcal))
    q, r = Lcal.rows, L.rows
    desired = ob['poles'] if poles is None else poles
    desired = parse_pole_list(desired, q)
    check_fixed_pole_observer(A, B, C, L, Lcal, ob, desired)
    if not isinstance(max_spread, (int, float)) or not math.isfinite(max_spread) or max_spread < 0:
        raise ValueError('max_spread must be a finite nonnegative number')
    if not math.isfinite(coefficient_headroom) or coefficient_headroom < 0:
        raise ValueError('coefficient_headroom must be nonnegative')
    original = fixed_pole_diagnostics(Lcal, ob, desired)
    start_cond = original['max_first_order_eigenvalue_condition']
    report = dict(status='NO_CHANGE', prescribed_poles=[str(p) for p in desired],
                  before=original, after=original, selected_exponents=[0]*q,
                  spread_log10=0., coefficient_headroom_log10=coefficient_headroom,
                  candidates_screened=0, pole_locations_optimized=False,
                  note='Float64 eigenpair scores are heuristic, not certified stability or numerical-robustness bounds; exact measurement-noise transfer is unchanged under similarity.')
    if q <= r or max_spread == 0 or original['status'] != 'FLOAT64_DIAGNOSTIC_NOT_CERTIFICATE':
        if original['status'] != 'FLOAT64_DIAGNOSTIC_NOT_CERTIFICATE':
            report['status'] = 'SKIPPED_UNRELIABLE_FLOAT64'
        return {'Lcal':Lcal,'observer':ob,'report':report}

    # Compute candidate scores from the verified rational realization, without
    # costly exact-matrix construction at each heuristic screening step.
    original_N = np.asarray(ob['N'].tolist(), dtype=float)
    logs, vecs = _rows_and_logs(Lcal, ob, r)
    initial_score = max_log10_coefficient(Lcal, ob)
    step = math.log10(2)
    m = q-r
    cache = {}
    def evaluate(e):
        e = tuple(int(t) for t in e)
        if e not in cache:
            total = np.array((0,)*r + e, dtype=int)
            if (total.max()-total.min())*step > max_spread+1e-9:
                cache[e] = None;return None
            score = float(np.max(logs + vecs@(np.asarray(e)*step))) if len(logs) else -math.inf
            if score > initial_score+coefficient_headroom+1e-9:
                cache[e] = None;return None
            factors = np.power(2.0, total.astype(float))
            if not np.isfinite(factors).all() or np.min(factors) <= 0:
                cache[e] = None;return None
            N = (original_N*factors[:, None])/factors[None, :]
            d = _diagnostics_for_N(N, desired)
            if d['status'] != 'FLOAT64_DIAGNOSTIC_NOT_CERTIFICATE':
                cache[e] = None;return None
            cache[e] = (math.log10(d['max_first_order_eigenvalue_condition']), score, d)
        return cache[e]
    best = tuple([0]*m)
    base = evaluate(best)
    if base is None:
        report['status'] = 'SKIPPED_UNRELIABLE_FLOAT64'
        return {'Lcal':Lcal,'observer':ob,'report':report}
    # Include the existing coefficient-optimizing scale as a seed, but never
    # accept it without an actual improvement in the eigenpair objective.
    seed = suggest_exponents(Lcal, ob, r, max_spread=int(max_spread))[r:]
    seed = tuple(seed)
    if evaluate(seed) is not None and evaluate(seed)[0] < base[0] - 1e-5:
        best = seed
    for start in (best, tuple([0]*m)):
        current = start
        for _ in range(max_sweeps):
            changed = False
            for i in range(m):
                winner = current
                for jump in (-4,-2,-1,1,2,4):
                    candidate = list(current);candidate[i] += jump;candidate = tuple(candidate)
                    cscore, wscore = evaluate(candidate), evaluate(winner)
                    if cscore is not None and (wscore is None or cscore[:2] < (wscore[0]-1e-5, wscore[1])):
                        winner = candidate
                if winner != current:
                    current = winner;changed = True
            if not changed:break
        if evaluate(current) is not None and evaluate(current)[0] < evaluate(best)[0]-1e-5:
            best = current
    report['candidates_screened'] = len(cache)
    if evaluate(best)[0] >= base[0]-1e-5:
        return {'Lcal':Lcal,'observer':ob,'report':report}
    exps = [0]*r + list(best)
    Lnew, Onew = change_exact(A, B, C, L, Lcal, ob, exps, radix=2)
    check_fixed_pole_observer(A, B, C, L, Lnew, Onew, desired)
    after = fixed_pole_diagnostics(Lnew, Onew, desired)
    if after['status'] != 'FLOAT64_DIAGNOSTIC_NOT_CERTIFICATE' or after['max_coefficient_log10'] > initial_score+coefficient_headroom+1e-7:
        raise AssertionError('Selected candidate failed checked numerical constraints')
    report.update(status='EXACTLY_VERIFIED_FIXED_POLE_SIMILARITY', after=after,
                  selected_exponents=exps, spread_log10=(max(exps)-min(exps))*step)
    return {'Lcal':Lnew,'observer':Onew,'report':report}
