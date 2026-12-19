"""V5.18: exact rational near-balanced realizations of exact observers.

For an exact observer (N, J, H, C_z, E, P) with N real block-diagonal (modal form: 1x1 real blocks
and 2x2 [[a,-b],[b,a]] blocks), compute in high precision the balancing transform

    T = Sigma^{1/2} U^T R^{-1},   Wc = R R^T,   R^T Wo R = U Sigma^2 U^T,

round it to a rational matrix, and form the EXACTLY similar realization

    N_b = T N T^{-1},  J_b = T J,  H_b = T H,  C_zb = C_z T^{-1},  P_b = T P,  E unchanged.

Every observer equation stays exact for any rational invertible T (P_b A - N_b P_b - J_b C =
T (P A - N P - J C) = 0, C_zb P_b + E C = C_z P + E C), and the poles are unchanged.  Only the
conditioning of the realization changes; E (the feed-through) is invariant.  A uniform power of
two then keeps max|J_b|, |H_b| <= limit/2 (C_z absorbs it; C_z is not limited).

Screens (fail-closed, sampled diagnostics, not certificates):
  * the unchanged V5.15 10-frequency transfer screen;
  * a 7-time impulse screen at ANY order: float64 scipy expm(N_b t) against the exact closed-form
    modal kernel (the two realizations are exactly similar, so the kernels coincide).
"""
from __future__ import annotations
import math
import sympy as sp
import mpmath as mp
from sympy.polys.matrices import DomainMatrix
from sympy import QQ

TIMES = ('0', '1/100', '1/10', '1/2', '1', '2', '5')


def _mp(x):
    x = sp.Rational(x)
    return mp.mpf(int(x.p))/int(x.q)


def _dm(M):
    return DomainMatrix.from_Matrix(sp.Matrix(M)).convert_to(QQ)


def _blocks(N):
    q, out, i = N.rows, [], 0
    while i < q:
        if i + 1 < q and N[i, i+1] != 0:
            out.append((i, 2)); i += 2
        else:
            out.append((i, 1)); i += 1
    for (i0, w) in out:
        for j in range(q):
            if not (i0 <= j < i0 + w):
                for a in range(w):
                    if N[i0+a, j] != 0 or N[j, i0+a] != 0:
                        raise ValueError('N is not block-diagonal')
    return out


def _gramian(Nm, Q, blocks):
    """Solve N X + X N^T + Q = 0 for block-diagonal N, block by block (each block <= 4 unknowns)."""
    q = Nm.rows
    X = mp.matrix(q, q)
    for (i0, wi) in blocks:
        for (j0, wj) in blocks:
            Ni = Nm[i0:i0+wi, i0:i0+wi]; Nj = Nm[j0:j0+wj, j0:j0+wj]
            # vec form: (I_wj (x) Ni + Nj (x) I_wi) vec(X) = -vec(Q_ij)   (column-major vec)
            K = mp.matrix(wi*wj, wi*wj)
            for b in range(wj):
                for a in range(wi):
                    r_ = b*wi + a
                    for c in range(wi):            # (Ni X)_{a b} = sum_c Ni[a,c] X[c,b]
                        K[r_, b*wi + c] += Ni[a, c]
                    for d in range(wj):            # (X Nj^T)_{a b} = sum_d X[a,d] Nj[b,d]
                        K[r_, d*wi + a] += Nj[b, d]
            rhs = mp.matrix(wi*wj, 1)
            for b in range(wj):
                for a in range(wi):
                    rhs[b*wi + a] = -Q[i0+a, j0+b]
            x = mp.lu_solve(K, rhs)
            for b in range(wj):
                for a in range(wi):
                    X[i0+a, j0+b] = x[b*wi + a]
    return X


def balancing_transform(N, J, H, Cz, dps=150):
    blocks = _blocks(N)
    q = N.rows
    with mp.workdps(dps):
        Nm = mp.matrix([[_mp(v) for v in N.row(i)] for i in range(q)])
        BB = sp.Matrix.hstack(J, H)
        Bm = mp.matrix([[_mp(v) for v in BB.row(i)] for i in range(q)])
        Cm = mp.matrix([[_mp(v) for v in Cz.row(k)] for k in range(Cz.rows)])
        Wc = _gramian(Nm, Bm*Bm.T, blocks)
        Wo = _gramian(Nm.T, Cm.T*Cm, blocks)          # N^T Y + Y N + C^T C = 0
        Wc = (Wc + Wc.T)/2; Wo = (Wo + Wo.T)/2
        R = mp.cholesky(Wc)
        Mx = R.T*Wo*R; Mx = (Mx + Mx.T)/2
        ev, U = mp.eigsy(Mx)
        hsv = [mp.sqrt(abs(e)) for e in ev]
        T = mp.diag([mp.sqrt(h) for h in hsv])*U.T*mp.inverse(R)
        return T, sorted([float(h) for h in hsv], reverse=True)


def rationalize(Tm, digits=25):
    def rq(x):
        if x == 0:
            return sp.Integer(0)
        e = int(mp.floor(mp.log10(abs(x)))) - digits
        return sp.Integer(int(mp.nint(x/mp.mpf(10)**e)))*sp.Rational(10)**e
    return sp.Matrix(Tm.rows, Tm.cols, lambda i, j: rq(Tm[i, j]))


def similar(obs, T):
    Td = _dm(T); Ti = Td.inv()
    out = dict(obs)
    out.update(N=(Td*_dm(obs['N'])*Ti).to_Matrix(), J=(Td*_dm(obs['J'])).to_Matrix(),
               H=(Td*_dm(obs['H'])).to_Matrix(), C_z=(_dm(obs['C_z'])*Ti).to_Matrix(),
               P=(Td*_dm(obs['P'])).to_Matrix(), T=T)
    return out


def exact_checks(o, A, B, C, L, poles):
    s = sp.Symbol('s')
    Pd = _dm(o['P'])
    return dict(sylvester=(Pd*_dm(A) - _dm(o['N'])*Pd - _dm(o['J'])*_dm(C)).to_Matrix().is_zero_matrix,
                input=(Pd*_dm(B)).to_Matrix() == sp.Matrix(o['H']),
                output=(_dm(o['C_z'])*Pd + _dm(o['E'])*_dm(C)).to_Matrix() == sp.Matrix(L),
                poles=sp.expand(sp.Matrix(o['N']).charpoly(s).as_expr()
                                - sp.expand(sp.prod([s - sp.nsimplify(l) for l in poles]))) == 0,
                rank_P_equals_q=_dm(o['P']).rank() == o['P'].rows)


def dense_impulse_float64_diagnostic(modal, bal, times=TIMES, dps=80, max_digits=640):
    """float64 kernel of the balanced realization vs the exact modal closed form (block-diagonal N)."""
    import numpy as np
    from scipy.linalg import expm
    N, BB, Cz = modal['N'], sp.Matrix.hstack(modal['J'], modal['H']), modal['C_z']
    blocks = _blocks(N)
    f = lambda M: np.array([[float(v) for v in M.row(i)] for i in range(M.rows)], dtype=float)
    Nf, Bf, Cf = f(bal['N']), f(sp.Matrix.hstack(bal['J'], bal['H'])), f(bal['C_z'])

    def ref(t, d):
        with mp.workdps(d):
            tt = _mp(t)
            Ex = mp.matrix(N.rows, N.rows)
            for (i0, w) in blocks:
                if w == 1:
                    Ex[i0, i0] = mp.exp(_mp(N[i0, i0])*tt)
                else:
                    a, b = _mp(N[i0, i0]), _mp(N[i0+1, i0])
                    g = mp.exp(a*tt)
                    Ex[i0, i0], Ex[i0, i0+1] = g*mp.cos(b*tt), -g*mp.sin(b*tt)
                    Ex[i0+1, i0], Ex[i0+1, i0+1] = g*mp.sin(b*tt), g*mp.cos(b*tt)
            Cm = mp.matrix([[_mp(v) for v in Cz.row(k)] for k in range(Cz.rows)])
            Bm = mp.matrix([[_mp(v) for v in BB.row(i)] for i in range(BB.rows)])
            return Cm*Ex*Bm

    worst, d, info = 0.0, dps, dict(status='INCONCLUSIVE', max_relative_error=None)
    refs = None
    while d <= max_digits:                                     # converged reference
        cur = [ref(sp.Rational(t), d) for t in times]
        if refs is not None:
            with mp.workdps(d):
                if all(mp.mnorm(c - r_, 'inf') <= mp.mpf(10)**-25*mp.mnorm(c, 'inf') for c, r_ in zip(cur, refs)):
                    break
        refs, d = cur, 2*d
    else:
        info['reason'] = 'reference did not converge'; return info
    with np.errstate(all='ignore'):
        for t, R_ in zip(times, cur):
            import det_float64 as _D          # V2.0.0: fixed-order float64, identical on every processor
            Kf = _D.matmul(_D.matmul(Cf, _D.expm(Nf*float(sp.Rational(t)))), Bf)
            if not np.isfinite(Kf).all():
                info.update(status='FAIL_SCREEN', reason='non-finite float64 kernel'); return info
            with mp.workdps(d):
                sc = mp.mnorm(R_, 'inf')
                err = mp.mnorm(R_ - mp.matrix(Kf.tolist()), 'inf')
            worst = max(worst, float(err/sc))
    info.update(status='PASS_SCREEN', max_relative_error=worst)
    return info


def balanced_realization(modal, A, B, C, L, poles, *, limit=2000, max_float_error=1e-6, digits=25):
    """Exact rational near-balanced realization of an exact modal observer, screened.
    Returns dict with the realization, magnitudes, screens and acceptance."""
    from bounded_realization_v5_15 import transfer_float64_diagnostic
    T, hsv = balancing_transform(modal['N'], modal['J'], modal['H'], modal['C_z'])
    Tr = rationalize(T, digits)
    b = similar(modal, Tr)
    # uniform power of two: max|J|,|H| <= limit/2
    mx = max([abs(v) for v in b['J']] + [abs(v) for v in b['H']])
    k = math.floor(math.log2((limit/2)/float(mx)))
    sc = sp.Integer(2)**k
    b.update(J=b['J']*sc, H=b['H']*sc, P=b['P']*sc, C_z=b['C_z']/sc, T=Tr*sc)
    checks = exact_checks(b, A, B, C, L, poles)
    lg = lambda M: max((math.log10(abs(float(v))) for v in M if v != 0), default=-math.inf)
    log10 = {k_: lg(b[k_]) for k_ in ('N', 'J', 'H', 'E', 'C_z', 'P')}
    worst = max(log10[k_] for k_ in 'NJHE')
    fd = transfer_float64_diagnostic(b['N'], b['J'], b['H'], b['C_z'], b['E'])
    td = dense_impulse_float64_diagnostic(modal, b)
    fe, te = fd.get('max_relative_error'), td.get('max_relative_error')
    ok = (all(checks.values()) and worst < math.log10(limit) and fd['status'] == 'PASS_SCREEN'
          and td['status'] == 'PASS_SCREEN' and fe is not None and te is not None
          and math.isfinite(fe) and math.isfinite(te) and max(fe, te) <= max_float_error)
    b.update(form='BALANCED_RATIONAL_SIMILARITY', checks=checks, log10=log10, worst_log10=worst,
             meets_limit=worst < math.log10(limit), hankel_singular_values=hsv,
             float64_transfer_rel_error=fe, float64_impulse_rel_error=te,
             transfer_screen=fd['status'], impulse_screen=td['status'], accepted=ok, T_digits=digits)
    return b
