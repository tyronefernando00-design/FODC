"""V5.22: OPT-IN pole optimization to bound ALL observer parameters (N, J, H, E).

Rationale.  The feed-through E (and with it max|N,J,H,E|) is fixed once the order and the poles are
fixed, and coordinate changes cannot reduce it.  The certified minimum order is certified for
ARBITRARY pole assignment, so moving the poles keeps the certified order valid.  This module moves
the poles, but only when the user enables it (--optimize-poles), never silently.

Candidate pole sets (all exact rationals, all distinct, slowest |Re| >= min_decay):
  * scaled:      sigma * base poles,  sigma = 1, 3/4, 1/2, 3/8, 1/4, 3/16, 1/8, ...
  * compressed:  (real base only) poles -a, -a-h, ..., equally spaced with half the scaled spread.
Speed is lost only as far as needed: candidates are ordered by decreasing slowest pole |Re|.

For each pole set the existing exact machinery is reused unchanged:
  1. V5.16 fixed-pole search (modal-row families; exact; sampled float64 screens);
  2. V5.18 balanced rational similarity for candidates that meet the limit but fail the screens;
  3. fallback: certified standard design at the new poles + V5.15 bounded stage (covers r >= 3).
A pole set is ACCEPTED only with exact checks, max|N,J,H,E| < limit and both sampled screens.

Objectives:
  least-change (default): first accepted pole set in the ordered list (fastest observer);
  minimize: smallest size of ALL parameters among accepted sets within the budget, measured
            scaling-invariantly as max(|N|, |E|, sqrt(max|J,H| * max|C_z|)); the winner is then
            rescaled exactly by a power of two so J,H and C_z are balanced.  Ties -> faster poles.
            min_decay keeps this from driving poles to zero.
"""
from __future__ import annotations
import math, time
import sympy as sp

SCALES = [sp.Rational(1), sp.Rational(3, 4), sp.Rational(1, 2), sp.Rational(3, 8), sp.Rational(1, 4),
          sp.Rational(3, 16), sp.Rational(1, 8), sp.Rational(3, 32), sp.Rational(1, 16), sp.Rational(3, 64),
          sp.Rational(1, 32)]


def candidate_pole_sets(base, min_decay):
    base = [sp.nsimplify(sp.sympify(x)) for x in base]
    real = all(sp.im(x) == 0 for x in base)
    out = []
    for s in SCALES:
        scaled = [s*x for x in base]
        slow = min(abs(sp.re(x)) for x in scaled)
        if slow < min_decay:
            break
        out.append(dict(label=f'scaled x{s}', poles=scaled, slowest=slow))
        if real and len(base) > 2:
            mags = sorted(abs(x) for x in scaled)
            a, b = mags[0], mags[-1]
            for div, name in ((2, 'halved'), (4, 'quartered'), (8, 'divided by 8')):
                h = (b - a)/(len(base) - 1)/div
                comp = [-(a + k*h) for k in range(len(base))]
                if h > 0 and len(set(comp)) == len(comp):
                    out.append(dict(label=f'scaled x{s}, spread {name}', poles=comp, slowest=a))
    return out


def _lg(M):
    vals = [abs(float(v)) for v in sp.Matrix(M) if v != 0]
    return max((math.log10(v) for v in vals), default=-math.inf)


def balanced_score(rz):
    """Scaling-invariant size of ALL parameters: max(log|N|, log|E|, (log max|J,H| + log max|C_z|)/2).
    A uniform state scaling exchanges J,H against C_z, so their geometric mean is what matters."""
    lN, lE = _lg(rz['N']), _lg(rz['E'])
    lJH = max(_lg(rz['J']), _lg(rz['H']))
    if rz.get('C_z') is not None:
        return max(lN, lE, (lJH + _lg(rz['C_z']))/2)
    return max(lN, lE, lJH)


def rebalance_uniform(rz, A, B, C, L):
    """Exact power-of-two state scaling making max|J,H| ~ max|C_z| (modal/balanced forms)."""
    if rz.get('C_z') is None:
        return rz
    k = round((_lg(rz['C_z']) - max(_lg(rz['J']), _lg(rz['H'])))/2/math.log10(2))
    if k == 0:
        return rz
    f = sp.Integer(2)**k if k > 0 else sp.Rational(1, 2**(-k))
    out = dict(rz)
    out.update(J=sp.Matrix(rz['J'])*f, H=sp.Matrix(rz['H'])*f, P=sp.Matrix(rz['P'])*f, C_z=sp.Matrix(rz['C_z'])/f)
    from realization_v5_18 import exact_checks
    out['checks'] = exact_checks(out, A, B, C, L, rz['poles'])
    if not all(out['checks'].values()):
        return rz
    out['uniform_rescaling_power_of_two'] = k
    return out


def evaluate_pole_set(A, B, C, L, Lcal, poles, *, limit, max_err, attempts=400, log=print,
                      fixed_budget=300):
    """Best exact observer for ONE pole set; returns dict(accepted, worst_log10, source, realization...)."""
    from fixed_pole_search_v5_16 import fixed_pole_search_stage
    from realization_v5_18 import balanced_realization
    best = dict(accepted=False, worst_log10=math.inf, source=None, realization=None)

    def consider(acc, worst, source, rz, errs):
        nonlocal best
        key = (0 if acc else 1, worst)
        if key < (0 if best['accepted'] else 1, best['worst_log10']):
            best = dict(accepted=acc, worst_log10=worst, source=source, realization=rz,
                        float64_transfer_rel_error=errs[0], float64_impulse_rel_error=errs[1])

    quiet = lambda m: None
    # 1-2) modal-row families (+ balancing)
    allc = []
    try:
        rep, sel = fixed_pole_search_stage(A, B, C, L, poles, limit=limit, max_float_error=max_err,
                                           orders=('natural', 'interleaved'),
                                           time_budget=fixed_budget, log=quiet, collect=allc)
        for order, o in allc:
            rec = next((c for c in rep['candidates'] if c.get('order') == order), {})
            ok = rec.get('status') == 'ACCEPTED_SAMPLED'
            consider(ok, o['worst_log10'], f'V5.16 modal ({order})', o,
                     (rec.get('float64_transfer_rel_error'), rec.get('float64_impulse_rel_error')))
            if not ok and o['meets_limit']:
                b = balanced_realization(o, A, B, C, L, o['poles'], limit=limit, max_float_error=max_err)
                consider(b['accepted'], b['worst_log10'], f'V5.18 balanced ({order})', b,
                         (b['float64_transfer_rel_error'], b['float64_impulse_rel_error']))
    except Exception as ex:                      # never abort the search on one pole set
        log(f'[POLE OPT]   modal-row search unavailable: {str(ex)[:120]}')
    if best['accepted']:
        return best
    # 3) standard design at these poles + V5.15 bounded stage (covers r >= 3)
    try:
        from standard_design_v5_12 import standard_design
        from bounded_realization_v5_15 import bounded_stage
        from bounded_realization_v5_15 import bounded_realizations
        ob = standard_design(A, B, C, Lcal, poles=poles, attempts=attempts)
        r_ = sp.Matrix(L).rows
        lE = _lg(sp.Matrix(ob['E'])[:r_, :])
        if lE >= math.log10(limit):
            # E (the y -> zhat feedthrough) is realization-invariant: no realization can meet the limit
            consider(False, lE, 'standard design (feedthrough E over the limit; realizations skipped)', None,
                     (None, None))
            return best
        brep, bsel = bounded_stage(A, B, C, L, Lcal, ob, limit=limit, max_float_error=max_err, log=quiet)
        if bsel:
            rz = bsel['realization']
            ok = brep.get('status') == 'LIMIT_MET' and str(brep.get('numerical_status', '')).startswith('PASS')
            form = brep.get('selected_form', rz.get('form'))
            consider(ok, rz['worst_log10'], f'V5.15 {form}', dict(rz, poles=ob['poles']),
                     (brep.get('float64_transfer_rel_error'), None))
        if not best['accepted']:
            # V5.18 balancing of the exact modal form when it meets the limit but fails the screens
            R = bounded_realizations(A, B, C, L, Lcal, ob, limit)
            md = R.get('modal')
            if md and 'error' not in md and md['worst_log10'] < math.log10(limit):
                modal = dict(N=md['N'], J=md['J'], H=md['H'], E=md['E'], C_z=md['C_z'], P=md['P'],
                             poles=list(ob['poles']))
                b = balanced_realization(modal, A, B, C, L, ob['poles'], limit=limit, max_float_error=max_err)
                consider(b['accepted'], b['worst_log10'], 'V5.18 balanced (standard-design modal form)', b,
                         (b['float64_transfer_rel_error'], b['float64_impulse_rel_error']))
    except Exception as ex:
        log(f'[POLE OPT]   standard fallback unavailable: {str(ex)[:120]}')
    return best


def optimize_poles(A, B, C, L, Lcal, base_poles, *, limit=2000, max_err=1e-6, objective='least-change',
                   min_decay=sp.Rational(1, 8), budget=1800, attempts=400, log=print, skip_unscaled=False):
    t0 = time.time()
    min_decay = sp.nsimplify(sp.sympify(min_decay))
    cands = candidate_pole_sets(base_poles, min_decay)
    if skip_unscaled:      # the unchanged poles were already evaluated by the fixed-pole stages
        cands = [c for c in cands if c['label'] != 'scaled x1']
    report = dict(version='V5.22', stage='POLE_OPTIMIZATION', objective=objective, limit=limit,
                  max_float64_error=max_err, min_pole_decay=str(min_decay),
                  base_poles=[str(x) for x in base_poles], poles_changed=None, evaluated=[],
                  note='Poles are changed ONLY because the user enabled --optimize-poles. The certified '
                       'minimum order is certified for arbitrary pole assignment and is unchanged.')
    chosen = None
    for c in cands:
        if time.time() - t0 > budget:
            report['evaluated'].append(dict(label=c['label'], status='SKIPPED_TIME_BUDGET')); continue
        t1 = time.time()
        res = evaluate_pole_set(A, B, C, L, Lcal, c['poles'], limit=limit, max_err=max_err,
                                attempts=attempts, log=log)
        sc = balanced_score(res['realization']) if res['realization'] is not None else math.inf
        rec = dict(label=c['label'], poles=[str(x) for x in c['poles']], slowest_pole_abs_re=str(c['slowest']),
                   all_parameters_score_log10=round(sc, 3) if math.isfinite(sc) else None,
                   status='ACCEPTED_SAMPLED' if res['accepted'] else 'NOT_ACCEPTED',
                   worst_NJHE_log10=None if not math.isfinite(res['worst_log10']) else round(res['worst_log10'], 3),
                   source=res['source'], float64_transfer_rel_error=res.get('float64_transfer_rel_error'),
                   float64_impulse_rel_error=res.get('float64_impulse_rel_error'), time_s=round(time.time()-t1, 1))
        report['evaluated'].append(rec)
        w = rec['worst_NJHE_log10']
        log(f"[POLE OPT] {c['label']} (slowest pole {-c['slowest']}): {rec['status']}; max|N,J,H,E| = "
            + (f'{10**w:.4g}' if w is not None else 'n/a')
            + (f"; all-parameter size (incl. C_z) {10**sc:.4g}" if math.isfinite(sc) else '')
            + f" via {res['source']} ({rec['time_s']} s)")
        if res['accepted']:
            if chosen is None or (objective == 'minimize' and sc < chosen[3] - 1e-9):
                chosen = (c, res, rec, sc)
            if objective == 'least-change':
                break
    report['time_s'] = round(time.time() - t0, 1)
    if chosen is None:
        report.update(status='NO_POLE_SET_ACCEPTED', poles_changed=False)
        return report, None
    c, res, rec, sc = chosen
    if objective == 'minimize':
        res = dict(res, realization=rebalance_uniform(dict(res['realization'], poles=c['poles']), A, B, C, L))
    changed = [sp.nsimplify(x) for x in c['poles']] != [sp.nsimplify(sp.sympify(x)) for x in base_poles]
    report.update(status='ACCEPTED_SAMPLED', poles_changed=changed, selected=rec)
    return report, dict(res, poles=c['poles'], label=c['label'])
