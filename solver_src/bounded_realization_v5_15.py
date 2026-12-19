"""V5.14: exact observer realizations with bounded N, J, H, E coefficients.

Input: an exactly verified standard-form observer of order q for Lcal=[L;R],
    wdot = N w + J y + H u,   zhat = w + E y   (estimates Lcal x),
    P = Lcal - E C,  P A - N P - J C = 0,  H = P B.

Two exact, output-preserving realizations are produced.

1. STANDARD FORM (zhat = w + E y, first r components estimate L x).
   Admissible coordinate changes are w' = T w with T = [[I_r, 0], [M, S]] and
   Lcal' = T Lcal + D C with D = [[0],[D_a]]; then N'=TNT^-1, J'=TJ, H'=TH,
   E'=TE+D, P'=TP.  D_a is chosen to make the auxiliary rows of E' zero, and
   S = diag(2^e) balances the auxiliary rows.  The first r rows of J, H, E
   cannot change ("output-row floor"), so the bound may be unreachable in
   this form for a given observer.

2. MODAL FORM (general output map, as in Definition 4 of the first paper):
       wdot' = N' w' + J' y + H' u,   zhat_L = C_z w' + E_z y ,
   with w' = T w, T built from exact left eigenvectors of N.  For distinct
   real poles N' is diagonal; a conjugate pair a+-ib gives the real block
   [[a,-b],[b,a]].  Each modal row is then scaled by an exact power of two so
   that the rows of [J' H'] are bounded; the scaling is absorbed by the
   output map C_z.  E_z = E[:r,:] is invariant (it is the y->zhat
   feed-through of the observer), so it is the only coefficient that cannot
   be reduced by coordinates.

Every returned realization is verified in exact rational arithmetic:
    P' A - N' P' - J' C = 0,  H' = P' B,  L = C_z P' + E_z C,
    det(sI - N') = prod(s - lambda_i).
Bounded coefficients are a representation property; they are not a
certificate of numerical robustness of an implementation.
"""
from __future__ import annotations
import math
import sympy as sp

LIMIT_DEFAULT = 2000


def _log10max(M):
    best = float('-inf')
    for x in M:
        if x == 0:
            continue
        x = abs(x)
        if isinstance(x, sp.Rational):
            v = _log10_int(int(x.p)) - _log10_int(int(x.q))
        else:
            v = math.log10(abs(complex(sp.N(x))))
        best = max(best, v)
    return best


def _log10_int(k):
    s = str(k)
    if len(s) <= 15:
        return math.log10(k)
    return (len(s) - 15) + math.log10(int(s[:15]))


def _maxabs(M):
    v = _log10max(M)
    return 0.0 if v == float('-inf') else 10**v


def _pow2_near(x):
    """Exact power of two closest (in log) to positive float x."""
    if x <= 0 or not math.isfinite(x):
        return sp.Integer(1)
    e = round(math.log2(x))
    return sp.Integer(2)**e if e >= 0 else sp.Rational(1, 2**(-e))


def _verify(A, B, C, L, P, N, J, H, Cz, Ez, poles):
    n = A.rows
    s = sp.Symbol('s')
    from pole_specification_v5_13_23 import real_target_polynomial
    target = real_target_polynomial(poles, s)
    ok = dict(
        sylvester=(P*A - N*P - J*C) == sp.zeros(N.rows, n),
        input=(H - P*B) == sp.zeros(H.rows, H.cols),
        output=(Cz*P + Ez*C - L) == sp.zeros(L.rows, n),
        poles=sp.expand(N.charpoly(s).as_expr() - target.as_expr()) == 0,
    )
    return ok


def _logmat(M):
    out = []
    for i in range(M.rows):
        row = []
        for j in range(M.cols):
            x = M[i, j]
            row.append(float('-inf') if x == 0 else _log10max(sp.Matrix([[x]])))
        out.append(row)
    return out


def _lp_exponents(Nl, rowJH, q, r, max_exp):
    """V2.0.0: integer exponents e (auxiliary rows; e = 0 on the first r) minimising
    max( rowJH[i] + c2 e_i , Nl[i][j] + c2 (e_i - e_j) ) by a linear programme, then rounding."""
    import numpy as np
    from scipy.optimize import linprog
    c2 = math.log10(2); a = q - r
    A_rows, b = [], []
    def add(ci, cj, v):
        row = np.zeros(a + 1); row[-1] = -1.0
        if ci is not None and ci >= r: row[ci - r] += c2
        if cj is not None and cj >= r: row[cj - r] -= c2
        A_rows.append(row); b.append(-v)
    for i in range(q):
        if rowJH[i] != float('-inf'):
            add(i, None, rowJH[i])
        for j in range(q):
            if Nl[i][j] != float('-inf'):
                add(i, j, Nl[i][j])
    if not A_rows:
        return None
    res = linprog(np.r_[np.zeros(a), 1.0], A_ub=np.array(A_rows), b_ub=np.array(b),
                  bounds=[(-max_exp, max_exp)]*a + [(None, None)], method='highs')
    if res.status != 0:
        return None
    return [0]*r + [int(round(float(x))) for x in res.x[:a]]


def standard_form_bounded(A, B, C, L, Lcal, ob, limit=LIMIT_DEFAULT, max_exp=200):
    """standard-form realization: zero auxiliary E rows, balance auxiliary rows.

    The power-of-two exponents are chosen by a minimax greedy search on the
    exact base-10 logarithms of |N_ij|, |J_i.|, |H_i.| (floats used only for
    the search); the transformation is then applied and verified exactly.
    """
    A, B, C, L, Lcal = map(sp.Matrix, (A, B, C, L, Lcal))
    N, J, H, E, P = (sp.Matrix(ob[k]) for k in ('N', 'J', 'H', 'E', 'P'))
    q, r, p = N.rows, L.rows, C.rows
    floor = max(_log10max(J[:r, :]), _log10max(H[:r, :]), _log10max(E[:r, :]))
    c2 = math.log10(2)
    exps = [0]*q
    if q > r:
        Nl = _logmat(N)
        rowJH = [max(_log10max(J[i, :]), _log10max(H[i, :])) for i in range(q)]
        def score(ex):
            v = float('-inf')
            for i in range(q):
                v = max(v, rowJH[i] + c2*ex[i])
                for j in range(q):
                    if Nl[i][j] != float('-inf'):
                        v = max(v, Nl[i][j] + c2*(ex[i] - ex[j]))
            return v
        cur = score(exps)
        for step in (64, 16, 4, 1):
            improved = True
            while improved:
                improved = False
                for i in range(r, q):
                    for sgn in (-1, 1):
                        trial = exps.copy(); trial[i] += sgn*step
                        if abs(trial[i]) > max_exp:
                            continue
                        val = score(trial)
                        if val < cur - 1e-12:
                            cur, exps, improved = val, trial, True
        # V2.0.0: the same minimax problem solved as a linear programme on the logarithms (the greedy
        # search above can stop at a poor local choice); the better of the two exponent sets is kept
        try:
            lp = _lp_exponents(Nl, rowJH, q, r, max_exp)
            if lp is not None and score(lp) < cur - 1e-12:
                cur, exps = score(lp), lp
        except Exception:                            # noqa: BLE001 - the greedy result stands
            pass
    pw = lambda e: sp.Integer(2)**e if e >= 0 else sp.Rational(1, 2**(-e))
    Tm = sp.diag(*[pw(e) for e in exps])
    Ti = sp.diag(*[1/pw(e) for e in exps])
    Dm = sp.zeros(q, p)
    Dm[r:, :] = -(Tm*E)[r:, :]          # auxiliary rows of E' become zero
    Nn, Jn, Hn = Tm*N*Ti, Tm*J, Tm*H
    En = Tm*E + Dm
    Ln = Tm*Lcal + Dm*C
    Pn = Ln - En*C
    if Pn != Tm*P:
        raise AssertionError('standard-form transformation inconsistency')
    Cz = sp.Matrix.hstack(sp.eye(r), sp.zeros(r, q - r))
    ok = _verify(A, B, C, L, Pn, Nn, Jn, Hn, Cz, En[:r, :], ob['poles'])
    if not all(ok.values()):
        raise AssertionError(f'standard-form exact verification failed: {ok}')
    coeff = {k: _log10max(M) for k, M in (('N', Nn), ('J', Jn), ('H', Hn), ('E', En), ('Lcal', Ln))}
    worst = max(coeff[k] for k in ('N', 'J', 'H', 'E'))
    return dict(form='STANDARD', Lcal=Ln, N=Nn, J=Jn, H=Hn, E=En, P=Pn, T=Tm, D=Dm,
                exponents_base2=exps, checks=ok, log10=coeff, worst_log10=worst,
                output_row_floor_log10=floor,
                meets_limit=worst < math.log10(limit),
                floor_meets_limit=floor < math.log10(limit))


def _left_eigvecs(N, poles):
    """Exact real left-modal rows and the real block-diagonal N'."""
    q = N.rows
    rows, blocks, seen = [], [], []
    for la in poles:
        la = sp.sympify(la)
        if any(sp.simplify(la - x) == 0 for x in seen):
            continue
        im = sp.im(la)
        basis = (N.T - la*sp.eye(q)).nullspace()
        if len(basis) != 1:
            raise ValueError('Repeated or non-simple pole: modal form needs distinct poles')
        v = basis[0].T  # left eigenvector row: v N = la v
        if im == 0:
            rows.append(v); blocks.append(sp.Matrix([[la]])); seen.append(la)
        else:
            vr = v.applyfunc(lambda x: sp.re(sp.expand_complex(x)))
            vi = v.applyfunc(lambda x: sp.im(sp.expand_complex(x)))
            a, b = sp.re(la), im
            # vr N = a vr - b vi ; vi N = b vr + a vi
            rows.extend([vr, vi]); blocks.append(sp.Matrix([[a, -b], [b, a]]))
            seen.extend([la, sp.conjugate(la)])
    T = sp.Matrix.vstack(*rows)
    Lam = sp.diag(*blocks)
    if T*N != Lam*T:
        raise AssertionError('Exact modal decomposition failed')
    return T, Lam, [blk.rows for blk in blocks]


def modal_form_bounded(A, B, C, L, ob, limit=LIMIT_DEFAULT, row_target=None):
    """Exact modal realization with power-of-two row scaling.

    row_target: cap on max|[J' H']| per modal row (default limit/2).
    Each block row-scale balances against the corresponding output-map
    column, subject to the cap.
    """
    A, B, C, L = map(sp.Matrix, (A, B, C, L))
    N, J, H, E, P = (sp.Matrix(ob[k]) for k in ('N', 'J', 'H', 'E', 'P'))
    q, r = N.rows, L.rows
    cap = (limit/2) if row_target is None else row_target
    T0, Lam, sizes = _left_eigvecs(N, ob['poles'])
    J0, H0 = T0*J, T0*H
    Cz0 = sp.Matrix.hstack(sp.eye(r), sp.zeros(r, q - r))*T0.inv()
    scales, i = [], 0
    for sz in sizes:
        rowmax = max(_maxabs(J0[i:i+sz, :]), _maxabs(H0[i:i+sz, :]))
        colmax = _maxabs(Cz0[:, i:i+sz])
        if rowmax == 0:
            alpha = 1.0 if colmax == 0 else 1.0/colmax
        else:
            alpha = math.sqrt(colmax/rowmax) if colmax > 0 else 1.0/rowmax
            alpha = min(alpha, cap/rowmax)
        a = _pow2_near(alpha)
        if rowmax > 0 and rowmax*float(a) > cap:      # keep strictly under the cap
            a = a/2
        scales.extend([a]*sz); i += sz
    S = sp.diag(*scales)
    T = S*T0
    Nn = S*Lam*S.inv()          # blocks use equal scales, so Nn == Lam
    Jn, Hn, Pn = T*J, T*H, T*P
    Cz = Cz0*S.inv()
    Ez = E[:r, :]
    ok = _verify(A, B, C, L, Pn, Nn, Jn, Hn, Cz, Ez, ob['poles'])
    if not all(ok.values()):
        raise AssertionError(f'Modal-form exact verification failed: {ok}')
    coeff = {k: _log10max(M) for k, M in (('N', Nn), ('J', Jn), ('H', Hn), ('E', Ez), ('C_z', Cz), ('P', Pn))}
    worst = max(coeff[k] for k in ('N', 'J', 'H', 'E'))
    return dict(form='MODAL', N=Nn, J=Jn, H=Hn, E=Ez, C_z=Cz, P=Pn, T=T,
                checks=ok, log10=coeff, worst_log10=worst,
                E_floor_log10=coeff['E'],
                meets_limit=worst < math.log10(limit))


def bounded_realizations(A, B, C, L, Lcal, ob, limit=LIMIT_DEFAULT):
    out = {'limit': limit}
    try:
        out['standard'] = standard_form_bounded(A, B, C, L, Lcal, ob, limit)
    except Exception as ex:  # optional stage: never discard the verified observer
        out['standard'] = {'form': 'STANDARD', 'error': str(ex), 'meets_limit': False}
    try:
        out['modal'] = modal_form_bounded(A, B, C, L, ob, limit)
    except Exception as ex:
        out['modal'] = {'form': 'MODAL', 'error': str(ex), 'meets_limit': False}
    return out


# The default acceptance grid contains a DC point and a logarithmically
# spaced sweep.  It is still a finite sampled test, NOT a full-frequency
# numerical error bound.
V515_OMEGAS = (sp.Integer(0), sp.Rational(1, 100), sp.Rational(3, 100),
               sp.Rational(1, 10), sp.Rational(3, 10), sp.Integer(1),
               sp.Integer(3), sp.Integer(10), sp.Integer(30), sp.Integer(100))


def transfer_float64_diagnostic(Nm, Jm, Hm, Cz, Ez,
                                omegas=V515_OMEGAS, digits=50, max_digits=400,
                                reference_tolerance='1e-25'):
    """Sample float64 transfer accuracy against a converged MP reference.

    The high-precision reference is NEVER converted to float64 before its
    convergence check. All error scores are diagnostics, not certificates of
    implementation robustness between sampled frequencies.

    status: PASS_SCREEN / FAIL_SCREEN / INCONCLUSIVE. Non-finite data,
    inability to converge a reference, or failed floating-point solves
    CANNOT pass the screen.
    """
    import numpy as np
    import mpmath as mp

    Nm, Jm, Hm, Cz, Ez = map(sp.Matrix, (Nm, Jm, Hm, Cz, Ez))
    q = Nm.rows
    BB = Jm.row_join(Hm)
    DD = Ez.row_join(sp.zeros(Ez.rows, Hm.cols))
    samples = tuple(sp.Rational(w) for w in omegas)
    info = dict(status='INCONCLUSIVE', frequencies=[str(x) for x in samples],
                frequencies_count=len(samples), max_relative_error=None,
                maximum_absolute_error=None, reference_digits=None,
                reference_converged=False, reason=None,
                per_frequency_relative_error=[])
    if not samples or any(w < 0 for w in samples):
        info['reason'] = 'Frequency grid must contain nonnegative rational samples'
        return info
    if not (digits >= 30 and max_digits >= 2 * digits):
        info['reason'] = 'Reference precision limit is insufficient for a convergence comparison'
        return info

    try:
        matrices=(Nm, BB, Cz, DD)
        arrays=[]
        with np.errstate(over='ignore', invalid='ignore'):
            for M in matrices:
                # Conversion of any exact coefficient beyond double range
                # must cause a failed screen, not a spurious success.
                arr=np.array([[float(x) for x in M.row(i)]
                              for i in range(M.rows)], dtype=np.float64)
                if not np.isfinite(arr).all():
                    info.update(status='FAIL_SCREEN',reason='Nonfinite float64 matrix coefficient')
                    return info
                arrays.append(arr)
        Nf, Bf, Cf, Df = arrays
    except (OverflowError, ValueError, TypeError) as ex:
        info.update(status='FAIL_SCREEN',reason=f'Float64 matrix conversion failed: {ex}')
        return info

    def evaluate_reference(dps):
        with mp.workdps(dps):
            def rational_matrix(M):
                return mp.matrix([[mp.mpf(int(sp.Rational(x).p)) /
                                   int(sp.Rational(x).q) for x in M.row(i)]
                                  for i in range(M.rows)])
            Nn, Bn, Cn, Dn = (rational_matrix(M) for M in matrices)
            eye=mp.eye(q)
            result=[]
            for w in samples:
                s=mp.mpc(0, mp.mpf(int(w.p))/int(w.q))
                G=Cn * mp.inverse(s*eye-Nn) * Bn + Dn
                result.append(G)
            return result

    try:
        prec=digits
        ref=evaluate_reference(prec)
        while 2*prec <= max_digits:
            high=evaluate_reference(2*prec)
            # Compare while STILL in high precision. An early cast to
            # complex128 would invalidate this convergence check.
            with mp.workdps(2*prec):
                converged=True
                for i, high_mat in enumerate(high):
                    ref_mag=max((abs(x) for x in high_mat),default=mp.mpf(0))
                    delta=max((abs(high_mat[j,k]-ref[i][j,k])
                               for j in range(high_mat.rows)
                               for k in range(high_mat.cols)),default=mp.mpf(0))
                    if delta > mp.mpf(reference_tolerance)*max(ref_mag,mp.mpf('1e-100')):
                        converged=False
                        break
            prec*=2
            ref=high
            if converged:
                info.update(reference_digits=prec,reference_converged=True)
                break
        if not info['reference_converged']:
            info['reason']=f'Reference did not converge through {prec} decimal digits'
            return info

        errors=[]; abs_errors=[]
        # A sample is unreliable if a float solve raises or gives nonfinite data.
        for w, exact in zip(samples,ref):
            s=complex(0,float(w))
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                # V2.0.0: fixed-order float64 arithmetic (det_float64), identical on every processor
                import det_float64 as _D
                _X=_D.solve_shifted_imag(Nf,Bf,float(w))
                Gf=(_D.matmul(Cf,_X.real)+Df)+1j*_D.matmul(Cf,_X.imag)
            if not np.isfinite(Gf).all():
                info.update(status='FAIL_SCREEN',reason=f'Nonfinite float64 transfer at omega={w}')
                return info
            with mp.workdps(prec):
                gscale=max((abs(z) for z in exact), default=mp.mpf(0))
                errs=[abs(exact[j,k]-mp.mpc(float(Gf[j,k].real),float(Gf[j,k].imag)))
                      for j in range(exact.rows) for k in range(exact.cols)]
                abserr=max(errs,default=mp.mpf(0))
                rel=abserr/gscale if gscale else abserr
                if not mp.isfinite(rel):
                    info.update(status='FAIL_SCREEN',reason=f'Nonfinite transfer error at omega={w}')
                    return info
                # Scores may exceed double range; record infinity as a string
                # instead of emitting invalid JSON or accepting it.
                errors.append(float(rel) if rel < mp.mpf('1e300') else None)
                abs_errors.append(float(abserr) if abserr < mp.mpf('1e300') else None)
        if any(x is None or not math.isfinite(x) for x in errors):
            info.update(status='FAIL_SCREEN',reason='Transfer error exceeds representable diagnostic range')
            return info
        info.update(status='PASS_SCREEN',max_relative_error=max(errors),
                    maximum_absolute_error=max(x for x in abs_errors if x is not None),
                    per_frequency_relative_error=errors)
        return info
    except (ArithmeticError, ValueError, OverflowError, ZeroDivisionError) as ex:
        info.update(status='INCONCLUSIVE',reason=f'Numerical reference or solve failed: {ex}')
        return info
    except Exception as ex:
        # A diagnostic failure cannot certify a realization. Preserve the
        # verified exact observer and identify the diagnostic limitation.
        info.update(status='INCONCLUSIVE',reason=f'Diagnostic unavailable: {type(ex).__name__}: {ex}')
        return info


# Optional sampled impulse-response check for moderate observer orders.
# This tests Cz*exp(N*t)*[J,H], not the delta-distribution feedthrough,
# which is checked in the frequency response. It is NOT a general time-domain
# correctness certificate, and is not applied for expensive high-order cases.
V515_TIMES=(sp.Integer(0),sp.Rational(1,100),sp.Rational(1,10),
            sp.Rational(1,2),sp.Integer(1),sp.Integer(2))


def sampled_impulse_float64_diagnostic(Nm,Jm,Hm,Cz,times=V515_TIMES,
                                        digits=50,max_digits=200):
    import numpy as np
    import mpmath as mp
    from scipy.linalg import expm
    N,B,C=sp.Matrix(Nm),sp.Matrix(Jm).row_join(sp.Matrix(Hm)),sp.Matrix(Cz)
    samples=tuple(sp.Rational(t) for t in times)
    result={'status':'INCONCLUSIVE','times':[str(t) for t in samples],
            'max_relative_error':None,'reference_digits':None,
            'reason':None}
    if N.rows>10:
        result.update(status='NOT_RUN_DIMENSION_LIMIT',
                      reason='High-precision matrix exponentials limited to q<=10 in this screening stage')
        return result
    if any(t<0 for t in samples) or not samples:
        result.update(reason='Invalid time samples')
        return result
    try:
        with np.errstate(over='ignore',invalid='ignore'):
            nf,bf,cf=(np.array(M.tolist(),dtype=float) for M in (N,B,C))
        if not all(np.isfinite(x).all() for x in (nf,bf,cf)):
            result.update(status='FAIL_SCREEN',reason='Nonfinite float64 coefficients')
            return result
        float_impulses=[]
        for t in samples:
            import det_float64 as _D              # V2.0.0: identical on every processor
            v=_D.matmul(_D.matmul(cf,_D.expm(float(t)*nf)),bf)
            if not np.isfinite(v).all():
                result.update(status='FAIL_SCREEN',reason=f'Nonfinite double impulse response at t={t}')
                return result
            float_impulses.append(v)

        def reference(dps):
            with mp.workdps(dps):
                def mpmat(M):
                    return mp.matrix([[mp.mpf(int(sp.Rational(x).p))/int(sp.Rational(x).q)
                                       for x in M.row(i)] for i in range(M.rows)])
                nn,bb,cc=(mpmat(M) for M in (N,B,C))
                return [cc*mp.expm(nn*(mp.mpf(int(t.p))/int(t.q)))*bb for t in samples]
        prec=digits;old=reference(prec);ref=None
        while prec*2<=max_digits:
            high=reference(prec*2)
            with mp.workdps(prec*2):
                agrees=True
                for i,h in enumerate(high):
                    mag=max((abs(x) for x in h),default=mp.mpf(0))
                    diff=max((abs(h[j,k]-old[i][j,k]) for j in range(h.rows)
                              for k in range(h.cols)),default=mp.mpf(0))
                    if diff>mp.mpf('1e-25')*max(mag,mp.mpf('1e-100')):
                        agrees=False;break
            prec*=2;old=high
            if agrees:
                ref=high;break
        if ref is None:
            result.update(reason=f'High-precision impulse reference not converged at {prec} digits')
            return result
        errors=[]
        with mp.workdps(prec):
            for high,flt in zip(ref,float_impulses):
                scale=max((abs(x) for x in high),default=mp.mpf(0))
                maximum=max((abs(high[j,k]-mp.mpf(float(flt[j,k])))
                             for j in range(high.rows) for k in range(high.cols)),default=mp.mpf(0))
                rel=maximum/scale if scale else maximum
                if not mp.isfinite(rel) or rel>mp.mpf('1e300'):
                    result.update(status='FAIL_SCREEN',reason='Impulse relative error nonfinite or unrepresentable')
                    return result
                errors.append(float(rel))
        result.update(status='PASS_SCREEN',max_relative_error=max(errors),
                      reference_digits=prec,per_time_relative_error=errors)
        return result
    except Exception as ex:
        result.update(reason=f'{type(ex).__name__}: {ex}')
        return result


def transfer_float64_check(Nm, Jm, Hm, Cz, Ez, omegas=V515_OMEGAS,
                           digits=50, max_digits=400):
    """Backwards-compatible scalar wrapper; failure returns NaN (never accepted)."""
    d=transfer_float64_diagnostic(Nm,Jm,Hm,Cz,Ez,omegas,digits,max_digits)
    return d['max_relative_error'] if d['status']=='PASS_SCREEN' else float('nan')


def _summary(rz, r, limit, max_float_error=1e-6):
    if 'error' in rz:
        return {'form': rz['form'], 'status': 'NOT_AVAILABLE', 'reason': rz['error'],
                'meets_limit': False, 'numerically_accepted': False}
    Cz=rz.get('C_z',sp.Matrix.hstack(sp.eye(r),sp.zeros(r,rz['N'].rows-r)))
    diag=transfer_float64_diagnostic(rz['N'],rz['J'],rz['H'],Cz,rz['E'][:r,:])
    # Moderate-order observers receive a second, independent sampled screen
    # of the impulse-response kernel; q>10 is explicitly reported as untested.
    tdiag=sampled_impulse_float64_diagnostic(rz['N'],rz['J'],rz['H'],Cz)
    err=diag['max_relative_error']
    terr=tdiag['max_relative_error']
    time_ok=(tdiag['status']=='NOT_RUN_DIMENSION_LIMIT' or
             (tdiag['status']=='PASS_SCREEN' and terr is not None and
              math.isfinite(terr) and terr <= max_float_error))
    accepted=(bool(rz['meets_limit']) and diag['status']=='PASS_SCREEN' and
              err is not None and math.isfinite(err) and err <= max_float_error and time_ok)
    out={'form':rz['form'], 'meets_limit':bool(rz['meets_limit']),
         'numerically_accepted':accepted,
         'status':'ACCEPTED_SAMPLED' if accepted else ('LIMIT_EXCEEDED' if not rz['meets_limit']
                       else 'NUMERIC_REJECTED_OR_INCONCLUSIVE'),
         'max_abs_log10':{k:round(v,3) for k,v in rz['log10'].items()},
         'worst_NJHE_log10':round(rz['worst_log10'],3),
         'float64_relative_transfer_error':err, 'finite_precision_diagnostic':diag,
         'sampled_time_domain_diagnostic':tdiag,
         'exact_checks':rz['checks']}
    if 'output_row_floor_log10' in rz:
        out['output_row_floor_log10']=round(rz['output_row_floor_log10'],3)
    if 'E_floor_log10' in rz:
        out['feedthrough_floor_log10']=round(rz['E_floor_log10'],3)
    return out


def bounded_stage(A, B, C, L, Lcal, ob, limit=LIMIT_DEFAULT, auto_poles=False,
                  attempts=400, max_scalings=8, max_float_error=1e-6,
                  log=print, time_budget=300):
    """Fixed-pole bounded-realization stage with fail-closed numerical screen.

    Other pole locations are a NEW USER SPECIFICATION, not an optimization
    dimension. The legacy `auto_poles` option is expressly rejected.
    The exact observer and its proof are retained even when numeric screening
    fails. No candidate with a changed pole set can be selected.
    """
    if auto_poles:
        raise ValueError('V5.15 does not permit automatic pole changes; specify new '
                         'poles explicitly using the second-stage --poles option')
    if not (math.isfinite(limit) and limit>0):
        raise ValueError('Coefficient limit must be finite and positive')
    if not (math.isfinite(max_float_error) and max_float_error>=0):
        raise ValueError('Float64 tolerance must be finite and nonnegative')
    r=sp.Matrix(L).rows
    from pole_specification_v5_13_23 import real_target_polynomial
    s=sp.Symbol('s')
    requested=real_target_polynomial(ob['poles'],s)
    realized=sp.Matrix(ob['N']).charpoly(s).as_expr()
    if sp.expand(realized-requested.as_expr()) != 0:
        raise AssertionError('Input observer has different poles from requested set')
    R=bounded_realizations(A,B,C,L,Lcal,ob,limit)
    forms={f:_summary(R[f],r,limit,max_float_error) for f in ('standard','modal')}
    accepted=[f for f in ('standard','modal') if forms[f]['numerically_accepted']]
    def numerical_score(form):
        vals=forms[form]
        freq=vals['float64_relative_transfer_error']
        time_val=vals['sampled_time_domain_diagnostic']['max_relative_error']
        return (max(freq,time_val if time_val is not None else freq),
                R[form]['worst_log10'],0 if form=='standard' else 1)
    selected=min(accepted,key=numerical_score) if accepted else None
    report={'version':'V5.15','limit':limit,'auto_poles':False,
            'prescribed_poles':[str(x) for x in ob['poles']],
            'attempts':[{'poles':[str(x) for x in ob['poles']],
                         'scale':'1','forms':forms,'selected_form':selected}],
            'screen_description':'10 sampled frequencies; six impulse-response time samples for q<=10; adaptive exact-rational '
                                 'high-precision transfer reference; fail-closed; '
                                 'NOT full-frequency or time-domain certification',
            'time_domain_screen_rule':'q>10: frequency only, time-domain test reported as NOT_RUN_DIMENSION_LIMIT',
            'selection_policy':'fixed poles only; among both screened forms, select lowest '
                               'worst sampled frequency/impulse error, then smaller coefficient; '
                               'exact design checks separate from finite-precision screening'}
    for form in ('standard','modal'):
        sm=forms[form]
        log(f'[COEFFICIENTS] fixed-pole{"" if form=="standard" else " "+form}: coefficient log10='
            f'{sm.get("worst_NJHE_log10")}; screen={sm["status"]}; '
            f'float64 error={sm.get("float64_relative_transfer_error")}')
    if selected:
        rz=R[selected]
        if not all(rz['checks'].values()):
            raise AssertionError('A selected realization must satisfy exact equations')
        report.update(status='LIMIT_MET',numerical_status=('PASS_SAMPLED_FREQ_AND_TIME'
                  if rz['N'].rows<=10 else 'PASS_SAMPLED_FREQ_ONLY'),
                      selected_form=rz['form'],selected_pole_scale='1',
                      poles_changed=False,selected_poles=[str(x) for x in ob['poles']],
                      float64_transfer_rel_error=forms[selected]['float64_relative_transfer_error'])
        return report,{'realization':rz,'observer':ob}
    valid=[f for f in ('standard','modal') if 'error' not in R[f]]
    fail_status=('NUMERICAL_SCREEN_NOT_PASSED' if any(forms[f]['meets_limit']
                for f in ('standard','modal')) else 'COEFFICIENT_LIMIT_NOT_MET')
    report.update(status=fail_status,numerical_status='NOT_VALIDATED',
                  poles_changed=False,selected_poles=[str(x) for x in ob['poles']],
                  note='No candidate passed BOTH the coefficient threshold and the sampled '
                       'finite-precision screen. A fallback is an EXACT observer only; '
                       'it is NOT numerically accepted. Invariant feedthrough for this '
                       'observer may bound what coordinate changes can achieve; '
                       'different admissible kernels may yield different feedthrough.')
    if valid:
        fb=min(valid,key=lambda f:R[f]['worst_log10'])
        report.update(selected_form=R[fb]['form']+' (unvalidated fallback)',
                      float64_transfer_rel_error=forms[fb]['float64_relative_transfer_error'])
        return report,{'realization':R[fb],'observer':ob}
    return report,None
