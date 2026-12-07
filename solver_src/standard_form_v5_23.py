"""V5.23: deliver every observer in the STANDARD observer form, with optimized parameters.

Standard form (the framework's own observer form):

    wdot = N w + J y + H u,     zhat = [I_r 0] (w + E y),
    P = Lcal - E C,  P A - N P - J C = 0,  H = P B,  first r rows of Lcal = L,
    auxiliary rows of E = 0  (so zhat = w_1..r + E_r y).

There is no free output matrix, so no coefficient can be hidden in C_z.

Exact facts used here.  For a given observer (transfer function) the standard form is unique up
to w' = T w with T = [[I_r, 0], [M, S]].  Hence the first r rows of J, H and E are INVARIANT:
they are the observer's Markov parameters  E,  C_z J,  C_z H  (in any realization).  They are
the honest coefficient floor of the observer; only the remaining entries (all of N and the
auxiliary rows of J, H) depend on the realization and are optimized here.

Construction from an exact modal observer (N block-diagonal, J, H, C_z, E, P):
  1. V5.18 near-balanced rational similarity (well-conditioned coordinates);
  2. T = [C_zb ; X], X = rational rounding of an orthonormal basis of the orthogonal complement of
     rowspace(C_zb), or (preferred) the orthogonal block-Arnoldi STAIRCASE basis of the
     output-observability chain of (N_b, C_zb) - a block-Hessenberg standard form;
  3. exact standard realization  N_s = T N T^{-1}, J_s = T J, H_s = T H, P_s = T P,
     E_s = [E; 0], Lcal_s = P_s + E_s C;
  4. exact power-of-two minimax scaling of the auxiliary rows (V5.15 standard-form routine).
Every result is verified exactly (Sylvester, input, output, poles, rank P = q) and screened in
float64 (V5.15 10-frequency transfer screen; 7-time impulse screen against the exact modal
kernel).  Acceptance: max|N, J, H, E| < limit over ALL rows, exact checks, both screens.
"""
from __future__ import annotations
import math
import sympy as sp
import mpmath as mp


def _lg(M):
    vals = [abs(float(v)) for v in sp.Matrix(M) if v != 0]
    return max((math.log10(v) for v in vals), default=-math.inf)


def markov_floor_log10(modal):
    """log10 max(|E|, |C_z J|, |C_z H|): realization-invariant floor of the standard form."""
    Cz, J, H, E = (sp.Matrix(modal[k]) for k in ('C_z', 'J', 'H', 'E'))
    return max(_lg(E), _lg(Cz*J), _lg(Cz*H))


def _complement_rows(Cz, digits=25):
    """Rational (q-r) x q matrix whose rows span (approximately orthonormally) the orthogonal
    complement of rowspace(Cz)."""
    import numpy as np
    from fractions import Fraction
    Cf = np.array([[float(v) for v in Cz.row(i)] for i in range(Cz.rows)], dtype=float)
    q, r = Cz.cols, Cz.rows
    # high-precision SVD for robustness when C_z rows are badly scaled
    with mp.workdps(60):
        Cm = mp.matrix([[mp.mpf(sp.Rational(v).p)/sp.Rational(v).q for v in Cz.row(i)] for i in range(r)])
        # orthonormal basis of the complement: trailing right singular vectors of Cz
        U, S, V = mp.svd_r(Cm, full_matrices=True)
        X = [[V[r + i, j] for j in range(q)] for i in range(q - r)]

    def rq(x):
        if x == 0:
            return sp.Integer(0)
        e = int(mp.floor(mp.log10(abs(x)))) - digits
        return sp.Integer(int(mp.nint(x/mp.mpf(10)**e)))*sp.Rational(10)**e
    return sp.Matrix([[rq(v) for v in row] for row in X])


# Precision of the (exact, rational) coordinate changes.  Any invertible rational change of
# coordinates gives an exactly equivalent observer; these only set how closely the numerically
# computed balanced/staircase coordinates are followed.  Fewer digits keep the exact arithmetic fast.
BALANCE_DIGITS = 25
AUX_DENOMINATOR = 10**15


def _staircase_rows(real):
    """Rational auxiliary rows from an orthogonal block-Arnoldi (staircase / block-Hessenberg) basis
    of the output-observability chain of (N, C_z).  Returns (q-r) x q rational matrix."""
    import numpy as np
    from fractions import Fraction
    f = lambda M: np.array([[float(v) for v in sp.Matrix(M).row(i)] for i in range(sp.Matrix(M).rows)], dtype=float)
    Nb, Cb = f(real['N']), f(real['C_z'])
    q, r = Nb.shape[0], Cb.shape[0]
    Qc, _ = np.linalg.qr(Cb.T)
    rows = [Qc.T]; blk = Qc.T
    while sum(x.shape[0] for x in rows) < q:
        Q = np.vstack(rows)
        nxt = blk @ Nb
        for _ in range(2):
            nxt = nxt - (nxt @ Q.T) @ Q
        u, sv, vt = np.linalg.svd(nxt, full_matrices=False)
        k = min(int((sv > sv[0]*1e-13).sum()) if sv.size and sv[0] > 0 else 0, q - Q.shape[0])
        if k == 0:                                   # chain exhausted: complete with any orthonormal rows
            u2, s2, vt2 = np.linalg.svd(Q, full_matrices=True)
            rows.append(vt2[Q.shape[0]:]); break
        blk = vt[:k]; rows.append(blk)
    Q = np.vstack(rows)[:q]
    scale = math.sqrt(sum(float(v)**2 for v in sp.Matrix(real['C_z']))/max(1, r))
    aux = Q[r:]*scale
    return sp.Matrix([[sp.Rational(Fraction(float(v)).limit_denominator(AUX_DENOMINATOR)) for v in row] for row in aux])


def _to_standard(real, A, B, C, L, poles, limit, label, aux_rows=None):
    """Exact standard form from an exact realization with output matrix C_z (any coordinates)."""
    from sympy.polys.matrices import DomainMatrix
    from sympy import QQ
    from bounded_realization_v5_15 import standard_form_bounded
    dm = lambda M: DomainMatrix.from_Matrix(sp.Matrix(M)).convert_to(QQ)
    N, J, H, Cz, E, P = (sp.Matrix(real[k]) for k in ('N', 'J', 'H', 'C_z', 'E', 'P'))
    q, r, p = N.rows, Cz.rows, sp.Matrix(C).rows
    if q == r:                                   # no auxiliary states: T = C_z (square)
        X = sp.zeros(0, q)
    else:
        X = aux_rows if aux_rows is not None else _complement_rows(Cz)
    import statistics
    rn = [math.sqrt(sum(float(v)**2 for v in Cz.row(i))) for i in range(Cz.rows)]
    g = statistics.geometric_mean([x for x in rn if x > 0]) if any(rn) else 1.0
    k = round(math.log2(g)) if g > 0 else 0
    if aux_rows is None and X.rows:
        X = X*(sp.Integer(2)**k if k >= 0 else sp.Rational(1, 2**(-k)))
    T = sp.Matrix.vstack(Cz, X) if X.rows else sp.Matrix(Cz)
    Td = dm(T)
    if Td.rank() != q:
        raise ValueError('standard-form transformation singular')
    Ti = Td.inv()
    Ns = (Td*dm(N)*Ti).to_Matrix(); Js = (Td*dm(J)).to_Matrix(); Hs = (Td*dm(H)).to_Matrix()
    Ps = (Td*dm(P)).to_Matrix()
    Es = sp.Matrix.vstack(E, sp.zeros(q - r, p)) if q > r else sp.Matrix(E)
    Lcal = Ps + Es*sp.Matrix(C)
    ob = dict(N=Ns, J=Js, H=Hs, E=Es, P=Ps, poles=list(poles))
    st = standard_form_bounded(A, B, C, L, Lcal, ob, limit=limit)
    st['form'] = 'STANDARD'
    st['construction'] = label
    return st


def standard_candidates(modal, A, B, C, L, poles, *, limit=2000, max_float_error=1e-6, balanced=None):
    """All standard-form realizations of ONE exact modal observer; returns list of dicts
    (each with exact checks, magnitudes, screens, accepted flag)."""
    from realization_v5_18 import balanced_realization, dense_impulse_float64_diagnostic
    from bounded_realization_v5_15 import transfer_float64_diagnostic
    out = []
    sources = []
    try:
        if balanced is None:
            from realization_v5_18 import balancing_transform, rationalize, similar
            Tb, hsv = balancing_transform(modal['N'], modal['J'], modal['H'], modal['C_z'])
            balanced = similar(modal, rationalize(Tb, BALANCE_DIGITS))   # pure balanced: |C_z| ~ |[J H]|
        sources.append(('staircase (block-Hessenberg) coordinates', balanced))
        sources.append(('balanced coordinates', balanced))
    except Exception as ex:                      # noqa: BLE001 - keep the modal route
        out.append(dict(construction='balanced coordinates', status='NOT_CONSTRUCTED', reason=str(ex)[:200]))
    r = sp.Matrix(L).rows
    for label, real in sources:
        try:
            aux = _staircase_rows(real) if (label.startswith('staircase') and sp.Matrix(real['N']).rows > r) else None
            st = _to_standard(real, A, B, C, L, poles, limit, label, aux_rows=aux)
        except Exception as ex:                  # noqa: BLE001
            import traceback
            out.append(dict(construction=label, status='NOT_CONSTRUCTED', reason=(str(ex) or repr(ex))[:300],
                            trace=traceback.format_exc()[-600:])); continue
        Czs = sp.Matrix.hstack(sp.eye(r), sp.zeros(r, st['N'].rows - r))
        fd = transfer_float64_diagnostic(st['N'], st['J'], st['H'], Czs, st['E'][:r, :])
        td = dense_impulse_float64_diagnostic(modal, dict(N=st['N'], J=st['J'], H=st['H'], C_z=Czs))
        fe, te = fd.get('max_relative_error'), td.get('max_relative_error')
        checks = dict(st['checks'])
        from sympy.polys.matrices import DomainMatrix
        from sympy import QQ
        checks['rank_P_equals_q'] = DomainMatrix.from_Matrix(st['P']).convert_to(QQ).rank() == st['P'].rows
        ok = (all(checks.values()) and st['worst_log10'] < math.log10(limit)
              and fd.get('status') == 'PASS_SCREEN' and td.get('status') == 'PASS_SCREEN'
              and fe is not None and te is not None and math.isfinite(fe) and math.isfinite(te)
              and max(fe, te) <= max_float_error)
        num_ok = (all(checks.values()) and fd.get('status') == 'PASS_SCREEN' and td.get('status') == 'PASS_SCREEN'
                  and fe is not None and te is not None and math.isfinite(fe) and math.isfinite(te)
                  and max(fe, te) <= max_float_error)
        st.update(checks=checks, float64_transfer_rel_error=fe, float64_impulse_rel_error=te,
                  transfer_screen=fd.get('status'), impulse_screen=td.get('status'), accepted=ok,
                  numerically_ok=num_ok,
                  poles=list(poles), status='ACCEPTED_SAMPLED' if ok else
                  ('LIMIT_EXCEEDED' if st['worst_log10'] >= math.log10(limit) else 'NUMERIC_REJECTED_OR_INCONCLUSIVE'))
        out.append(st)
        if ok:
            break        # V5.23.1: the target is met; the remaining construction is not needed
    return out


# The coefficient limit is a TARGET, not a requirement: realizations whose invariant floor is
# within this many decades of the target are built; the lowest-floor candidate is always built.
FLOOR_MARGIN_LOG10 = 1


def candidate_key(st):
    """Ranking: target met (with float64 screens) < float64 screens pass < rest; then smaller max|N,J,H,E|."""
    return (0 if st.get('accepted') else 1 if st.get('numerically_ok') else 2, st['worst_log10'])


def best_standard(modal_list, A, B, C, L, *, limit=2000, max_float_error=1e-6, log=print):
    """modal_list: [(source_label, modal_observer)] (all with the same poles or their own 'poles').
    Converts each to standard form (skipping observers whose Markov floor already exceeds the limit)
    and returns (best_dict_or_None, records)."""
    best, recs = None, []
    floors = []
    for src, m in modal_list:
        try:
            floors.append(markov_floor_log10(m))
        except Exception:                            # noqa: BLE001
            floors.append(math.inf)
    lowest = min(range(len(floors)), key=lambda i: floors[i]) if floors else None
    for idx, (src, m) in enumerate(modal_list):
        poles = m['poles']
        fl = floors[idx]
        # build when the floor is near the target, and always the most promising candidate
        # (so that a best observer exists even when the target cannot be met)
        if not (fl < math.log10(limit) + FLOOR_MARGIN_LOG10 or (idx == lowest and math.isfinite(fl))):
            recs.append(dict(source=src, status='FLOOR_ABOVE_TARGET', floor_log10=round(fl, 3)))
            continue
        for st in standard_candidates(m, A, B, C, L, poles, limit=limit, max_float_error=max_float_error):
            rec = dict(source=src, construction=st.get('construction'), status=st.get('status'),
                       floor_log10=round(fl, 3), reason=st.get('reason'), trace=st.get('trace'))
            if 'worst_log10' in st:
                rec.update(worst_NJHE_log10=round(st['worst_log10'], 3),
                           float64_transfer_rel_error=st['float64_transfer_rel_error'],
                           float64_impulse_rel_error=st['float64_impulse_rel_error'])
                key = candidate_key(st)
                if best is None or key < best[0]:
                    best = (key, dict(st, source=src))
            recs.append(rec)
            if 'worst_NJHE_log10' in rec:
                log(f"[STANDARD FORM] {src} via {rec['construction']}: {rec['status']}; max|N,J,H,E| = "
                    f"{10**rec['worst_NJHE_log10']:.4g} (floor {10**fl:.4g}); float64 transfer "
                    f"{rec['float64_transfer_rel_error']:.1e}, impulse {rec['float64_impulse_rel_error']:.1e}")
    return (best[1] if best else None), recs


def _modal_of_design(A, B, C, L, ob, limit):
    from bounded_realization_v5_15 import modal_form_bounded
    md = modal_form_bounded(A, B, C, L, ob, limit)
    return dict(N=md['N'], J=md['J'], H=md['H'], E=md['E'], C_z=md['C_z'], P=md['P'], poles=list(ob['poles']))


def candidates_at_poles(A, B, C, L, Lcal, poles, *, limit, attempts=200, orders=('natural', 'interleaved'),
                        include_design=True):
    """Exact modal observers with exactly these poles: modal-row search + certified standard design."""
    from fixed_pole_search_v5_16 import sequential_modal_search
    from standard_design_v5_12 import standard_design
    out = []
    for order in orders:
        try:
            out.append((f'modal-row search ({order})',
                        sequential_modal_search(A, B, C, L, poles, pole_order=order, log=lambda m: None)))
        except Exception:                        # noqa: BLE001 - not constructible for this case
            pass
    if include_design:
        try:
            ob = standard_design(A, B, C, Lcal, poles=poles, attempts=attempts)
            out.append(('certified standard design', _modal_of_design(A, B, C, L, ob, limit)))
        except Exception:                        # noqa: BLE001
            pass
    return out


def design_best_at_poles(A, B, C, L, Lcal, poles, *, limit, max_err, attempts=200):
    """Stage 1: standard forms of the certified design only (cheap)."""
    m1 = candidates_at_poles(A, B, C, L, Lcal, poles, limit=limit, attempts=attempts, orders=())
    return best_standard(m1, A, B, C, L, limit=limit, max_float_error=max_err, log=lambda m: None)


def modal_best_at_poles(A, B, C, L, Lcal, poles, *, limit, max_err, attempts=200):
    """Stage 2: standard forms of the modal-row observers (expensive on large systems)."""
    m2 = candidates_at_poles(A, B, C, L, Lcal, poles, limit=limit, attempts=attempts, include_design=False)
    if not m2:
        return None, []
    return best_standard(m2, A, B, C, L, limit=limit, max_float_error=max_err, log=lambda m: None)


def staged_best_at_poles(A, B, C, L, Lcal, poles, *, limit, max_err, attempts=200):
    """V5.23.1 two-stage search at one pole set.

    Stage 1 builds only the certified design (cheap).  Only if it does not meet the target are the
    modal-row candidates (much more expensive on large systems) built in stage 2; the better of all
    candidates is returned.  A pole set accepted by the full search is still accepted, because
    stage 2 runs whenever stage 1 fails."""
    m1 = candidates_at_poles(A, B, C, L, Lcal, poles, limit=limit, attempts=attempts, orders=())
    best, recs = best_standard(m1, A, B, C, L, limit=limit, max_float_error=max_err, log=lambda m: None)
    if best is not None and best['accepted']:
        return best, recs
    m2 = candidates_at_poles(A, B, C, L, Lcal, poles, limit=limit, attempts=attempts, include_design=False)
    if m2:
        best2, recs2 = best_standard(m2, A, B, C, L, limit=limit, max_float_error=max_err, log=lambda m: None)
        recs = recs + recs2
        if best2 is not None and (best is None or candidate_key(best2) < candidate_key(best)):
            best = best2
    return best, recs


_FLOOR_CACHE = {}


def design_floor_log10(A, B, C, Lcal, r, poles, attempts=200):
    """Fast floor of the certified exact design at these poles: log10 max over the first r rows
    of J, H, E.  Same exact gain construction as standard_design (identical design), but the
    pole-independent linear solve is cached and only the r output rows are formed; the full exact
    verification is left to the design that is actually delivered."""
    import standard_design_v5_12 as D
    from fo_common_v5_11 import vstack
    key = (tuple(sp.Matrix(Lcal)), Lcal.rows, Lcal.cols)
    ent = _FLOOR_CACHE.get(key)
    if ent is None:
        q, p = Lcal.rows, C.rows
        sigma = vstack(Lcal, C*A, C)
        X0, Q = D._particular_system_solution(sigma, Lcal*A)
        ent = dict(q=q, p=p, X0=X0, Q=Q, F=X0[:, :q], G=Q[:q, :].T)
        _FLOOR_CACHE.clear(); _FLOOR_CACHE[key] = ent
    q, p, X0, Q, F, G = (ent[k] for k in ('q', 'p', 'X0', 'Q', 'F', 'G'))
    if G.rows == 1:
        from fast_exact_single_gain_v5_13_22 import single_output_pole_gain
        Z, N = single_output_pole_gain(F, G, poles)
    else:
        Z, N = D._eigenvector_pole_gain(F, G, poles, attempts=attempts)
    Xr = X0[:r, :] - Z[:r, :]*Q.T
    E = Xr[:, q:q+p]; K = Xr[:, q+p:q+2*p]
    # J = K + N E needs all rows of E for the first r rows of N
    Xall_E = (X0 - Z*Q.T)[:, q:q+p]
    J = K + N[:r, :]*Xall_E
    P = Lcal[:r, :] - E*C
    H = P*B
    return max(_lg(J), _lg(H), _lg(E))


def optimize_poles_standard(A, B, C, L, Lcal, base_poles, *, limit=2000, max_err=1e-6,
                            min_decay=sp.Rational(1, 8), budget=1800, attempts=200, log=print,
                            skip_unscaled=True):
    """Least-change pole search on the STANDARD-FORM criterion (poles ordered by speed)."""
    import time
    from pole_optimization_v5_22 import candidate_pole_sets
    t0 = time.time()
    cands = candidate_pole_sets(base_poles, sp.nsimplify(sp.sympify(min_decay)))
    if skip_unscaled:
        cands = [c for c in cands if c['label'] != 'scaled x1']
    report = dict(objective='least-change (standard form)', min_pole_decay=str(min_decay),
                  base_poles=[str(x) for x in base_poles], evaluated=[])
    overall = None                 # best (key, observer, candidate) over all evaluated pole sets
    lowest_skipped = None          # (floor, candidate) of the most promising skipped pole set
    deferred = []                  # pole sets for the second (modal-row) pass
    for c in cands:
        if time.time() - t0 > budget:
            report['evaluated'].append(dict(label=c['label'], status='SKIPPED_TIME_BUDGET')); continue
        t1 = time.time()
        # cheap pre-check: the certified standard design is already in standard form, so its first r
        # rows of J, H, E ARE its realization-invariant floor; hopeless pole sets are skipped
        try:
            dfl = design_floor_log10(A, B, C, sp.Matrix(Lcal), sp.Matrix(L).rows, c['poles'], attempts=attempts)
        except Exception:                            # noqa: BLE001
            dfl = None
        if dfl is not None and dfl > math.log10(limit) + math.log10(50):
            if lowest_skipped is None or dfl < lowest_skipped[0]:
                lowest_skipped = (dfl, c)
            rec = dict(label=c['label'], poles=[str(x) for x in c['poles']], slowest_pole_abs_re=str(c['slowest']),
                       status='SKIPPED_FLOOR', floor_log10=round(dfl, 3), worst_NJHE_log10=None,
                       time_s=round(time.time() - t1, 1))
            report['evaluated'].append(rec)
            log(f"[POLE SELECTION] {c['label']} (slowest pole {-c['slowest']}): skipped, standard-design floor "
                f"{10**dfl:.3g} > 50 x limit ({rec['time_s']} s)")
            continue
        if dfl is not None and dfl >= math.log10(limit):
            # the design's invariant rows already exceed the target: stage 1 cannot meet it, so no
            # build here; the pole set stays a candidate for pass 2 and for the best-available fallback
            if lowest_skipped is None or dfl < lowest_skipped[0]:
                lowest_skipped = (dfl, c)
            rec = dict(label=c['label'], poles=[str(x) for x in c['poles']], slowest_pole_abs_re=str(c['slowest']),
                       status='FLOOR_ABOVE_TARGET', floor_log10=round(dfl, 3), worst_NJHE_log10=None,
                       time_s=round(time.time() - t1, 1))
            report['evaluated'].append(rec)
            log(f"[POLE SELECTION] {c['label']} (slowest pole {-c['slowest']}): skipped, standard-design floor "
                f"{10**dfl:.3g} above the target ({rec['time_s']} s)")
            deferred.append((c, None))
            continue
        # pass 1: certified design only; the expensive modal-row stage is deferred to pass 2
        best, recs = design_best_at_poles(A, B, C, L, Lcal, c['poles'], limit=limit, max_err=max_err,
                                          attempts=attempts)
        fl = min((r_['floor_log10'] for r_ in recs if 'floor_log10' in r_), default=None)
        rec = dict(label=c['label'], poles=[str(x) for x in c['poles']], slowest_pole_abs_re=str(c['slowest']),
                   status='ACCEPTED_SAMPLED' if best and best['accepted'] else 'NOT_ACCEPTED',
                   floor_log10=fl, worst_NJHE_log10=round(best['worst_log10'], 3) if best else None,
                   time_s=round(time.time() - t1, 1))
        report['evaluated'].append(rec)
        log(f"[POLE SELECTION] {c['label']} (slowest pole {-c['slowest']}): {rec['status']}; "
            + (f"standard max|N,J,H,E| = {10**rec['worst_NJHE_log10']:.4g}" if rec['worst_NJHE_log10'] is not None else 'no standard form')
            + (f" (floor {10**fl:.4g})" if fl is not None else '') + f" ({rec['time_s']} s)")
        if best and best['accepted']:
            report.update(status='ACCEPTED_SAMPLED', selected=rec, time_s=round(time.time() - t0, 1))
            return report, dict(best, poles=c['poles'], pole_label=c['label'])
        if best is not None and (overall is None or candidate_key(best) < overall[0]):
            overall = (candidate_key(best), best, c, rec)
        deferred.append((c, best))
    # pass 2: no pole set met the target with the certified design; add the modal-row observers at
    # the pole sets that passed the pre-check, in the same least-change order
    for c, b1 in deferred:
        if time.time() - t0 > budget:
            break
        t1 = time.time()
        try:
            b2, _ = modal_best_at_poles(A, B, C, L, Lcal, c['poles'], limit=limit, max_err=max_err,
                                        attempts=attempts)
        except Exception:                            # noqa: BLE001
            b2 = None
        best = b1
        if b2 is not None and (best is None or candidate_key(b2) < candidate_key(best)):
            best = b2
        ok = bool(best and best['accepted'])
        rec = dict(label=c['label'], poles=[str(x) for x in c['poles']], slowest_pole_abs_re=str(c['slowest']),
                   status='ACCEPTED_SAMPLED' if ok else 'NOT_ACCEPTED', stage='modal-row (pass 2)',
                   worst_NJHE_log10=round(best['worst_log10'], 3) if best else None,
                   time_s=round(time.time() - t1, 1))
        report['evaluated'].append(rec)
        log(f"[POLE SELECTION] {c['label']} (slowest pole {-c['slowest']}): {rec['status']}; second pass "
            f"({rec['time_s']} s)")
        if ok:
            report.update(status='ACCEPTED_SAMPLED', selected=rec, time_s=round(time.time() - t0, 1))
            return report, dict(best, poles=c['poles'], pole_label=c['label'])
        if best is not None and (overall is None or candidate_key(best) < overall[0]):
            overall = (candidate_key(best), best, c, rec)
    if overall is None and lowest_skipped is not None:
        # nothing was built (all pole sets above the target): build the most promising one anyway
        c = lowest_skipped[1]
        best, recs = staged_best_at_poles(A, B, C, L, Lcal, c['poles'], limit=limit, max_err=max_err,
                                          attempts=attempts)
        if best is not None:
            overall = (candidate_key(best), best, c, dict(label=c['label'], status='BEST_AVAILABLE'))
            log(f"[POLE SELECTION] {c['label']} (slowest pole {-c['slowest']}): BEST_AVAILABLE ")
    if overall is not None:
        _, best, c, rec = overall
        report.update(status='BEST_AVAILABLE', selected=rec, time_s=round(time.time() - t0, 1))
        log(f"[POLE SELECTION] best observer found: {c['label']}")
        return report, dict(best, poles=c['poles'], pole_label=c['label'], target_met=False)
    report.update(status='NO_POLE_SET_ACCEPTED', time_s=round(time.time() - t0, 1))
    return report, None


def standard_json(st, json_mat):
    r = st.get('r') or st['E'].rows
    return {'form': 'STANDARD', 'equations': 'wdot = N w + J y + H u ;  zhat = [I_r 0] (w + E y) ;  '
            'P = Lcal - E C ;  P A - N P - J C = 0 ;  H = P B ;  first r rows of Lcal = L',
            'poles': [str(x) for x in st['poles']], 'source': st.get('source'), 'construction': st.get('construction'),
            **{k: json_mat(sp.Matrix(st[k])) for k in ('N', 'J', 'H', 'Lcal', 'P')},
            'E': json_mat(sp.Matrix(st['E'])), 'E_note': 'q x p; rows r+1..q (the auxiliary rows) are zero in standard form',
            'max_abs': {k: float(10**st['log10'][k]) if math.isfinite(st['log10'][k]) else 0.0
                        for k in ('N', 'J', 'H', 'E', 'Lcal')},
            'max_abs_NJHE': float(10**st['worst_log10']),
            'markov_floor_max_abs': float(10**st['output_row_floor_log10']),
            'float64_transfer_rel_error': st.get('float64_transfer_rel_error'),
            'float64_impulse_rel_error': st.get('float64_impulse_rel_error'),
            'exact_checks': st['checks'], 'accepted': st.get('accepted'),
            'numerically_ok': st.get('numerically_ok')}
