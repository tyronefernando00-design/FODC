"""V5.16 fixed-pole numerical design search for SINGLE functionals (r = 1).

Setting.  Order q (the certified minimum) and the user's pole list are FIXED.
With distinct prescribed poles the observer matrix N is diagonalizable, so
EVERY admissible observer, whatever its augmentation kernel Z or gain, has an
exact modal form in which each observer row t_i lies in

    W_lambda = { t : t (A - lambda I) = j C }  =  rowspace C (A - lambda I)^{-1}

(lambda not an eigenvalue of A), and the output equation reads

    L = sum_i c_i t_i + E C .

For r = 1 the c_i can be absorbed into t_i, so the set of all admissible
order-q observers with these poles is the AFFINE family

    { (x, e) :  x S + e C = L },   S = [C R_1; ...; C R_q],  R_i=(A-l_i I)^{-1}

(complex pairs contribute the real and imaginary parts of C R_lambda).
This single linear family contains every kernel and every gain freedom.

Search.  A linear program picks the member with the smallest cancellation
    sum_i ||t_i||_1 + ||e C||_1      subject to |e| <= E_max,
and keeps EVERY mode active (rank P = q, so the order is not silently
reduced).  The LP point is rationalized and projected EXACTLY back onto the
affine family; the resulting observer is verified in rational arithmetic and
row-scaled by powers of two so that max|J|,|H| <= limit/2.

Pole locations are never changed.  Results are finite-sample screened with
the unchanged V5.15 fail-closed diagnostics; screening is not certification.
"""
from __future__ import annotations
import math, time
from fractions import Fraction
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy import QQ

LIMIT_DEFAULT = 2000


def _dm(M):
    return DomainMatrix.from_Matrix(sp.Matrix(M)).convert_to(QQ)


def _f(x):
    x = Fraction(int(x.numerator), int(x.denominator)) if hasattr(x, 'numerator') else Fraction(x)
    return x


def _q(x):
    x = sp.Rational(x)
    return QQ(int(x.p), int(x.q))


def _pole_blocks(A, C, poles):
    """Return [(kind, lam, [basis matrices])] with exact QQ DomainMatrices.

    real pole : ('real', l, [M])        M = C (A - l I)^{-1}            (p x n)
    pair a+-bi: ('pair', (a,b), [X, Y]) C (A - lam I)^{-1} = X + iY     (p x n each)
    """
    n = A.shape[0]
    I = DomainMatrix.eye(n, QQ)
    out, seen = [], set()
    for lam in poles:
        lam = sp.nsimplify(lam) if not isinstance(lam, sp.Basic) else lam
        a, b = sp.re(lam), sp.im(lam)
        if b == 0:
            Al = A - I*_q(a)
            M = Al.transpose().lu_solve(C.transpose()).transpose()
            out.append(('real', sp.Rational(a), [M]))
        else:
            key = (sp.Rational(a), abs(sp.Rational(b)))
            if key in seen:
                continue
            seen.add(key)
            a, b = key
            Q = A - I*_q(a)
            R2C = (Q*Q + I*_q(b*b)).transpose().lu_solve(C.transpose()).transpose()   # C (Q^2+b^2)^{-1}
            X = R2C*Q          # C Q (Q^2+b^2)^{-1}   (Q commutes with (Q^2+b^2)^{-1})
            Y = R2C*_q(b)      # b C (Q^2+b^2)^{-1}
            out.append(('pair', (a, b), [X, Y]))
    return out


def _rows_float(Mdm):
    import numpy as np
    return np.array([[float(v) for v in row] for row in Mdm.to_list()], dtype=float)


def _observer_rows(blocks, x):
    """x: list of per-block coefficient lists -> exact T rows, J rows, N blocks, Cz."""
    T, J, Nb, Cz = [], [], [], []
    for (kind, lam, mats), xi in zip(blocks, x):
        if kind == 'real':
            j = DomainMatrix([xi], (1, len(xi)), QQ)
            T.append(j*mats[0]); J.append(j); Nb.append(sp.Matrix([[lam]])); Cz += [QQ(1)]
        else:
            p = len(xi)//2
            u = DomainMatrix([xi[:p]], (1, p), QQ); v = DomainMatrix([xi[p:]], (1, p), QQ)
            X, Y = mats
            (a, b) = lam
            T += [u*X + v*Y, u*Y - v*X]
            J += [u, -v]
            Nb.append(sp.Matrix([[a, -b], [b, a]])); Cz += [QQ(1), QQ(0)]
    return T, J, Nb, Cz


def _row_maps(blocks, p, fixed_rows=()):
    """Exact maps from the stacked coefficient vector x to every observer row t.
    Returns (maps, kidx, out_rows) with maps[i] = (k0, Mi) such that t_i = x[k0:k0+w] * Mi,
    and out_rows = list of (k0, Mi) contributing to the output (real rows, real part of pairs)."""
    maps, kidx, outs, k = [], [], [], 0
    for kind, lam, mats in blocks:
        if kind == 'real':
            maps.append((k, mats[0])); outs.append((k, mats[0])); kidx.append((k, p)); k += p
        else:
            X, Y = mats
            Mr = DomainMatrix.vstack(X, Y); Mi = DomainMatrix.vstack(Y, -X)
            maps += [(k, Mr), (k, Mi)]; outs.append((k, Mr)); kidx.append((k, 2*p)); k += 2*p
    for t in fixed_rows:                       # previously built observer rows: coefficient c_j, contribution c_j t_j
        maps.append((k, t)); outs.append((k, t)); k += 1
    return maps, kidx, outs, k


def _affine_family(blocks, Cdm, Ldm, fixed_rows=()):
    """Exact particular solution x0 and nullspace basis Nn of  [x c e] Sfull = L."""
    p = Cdm.shape[0]
    maps, kidx, outs, nx = _row_maps(blocks, p, fixed_rows)
    Sfull = DomainMatrix.vstack(*[M for (_, M) in outs], Cdm)          # (nx+p) x n
    _, piv = Sfull.transpose().rref(); piv = list(piv)
    Ss = Sfull.extract(piv, list(range(Sfull.shape[1])))
    G = Ss*Ss.transpose()
    if not (Ldm*Ss.transpose()*G.inv()*Ss - Ldm).to_Matrix().is_zero_matrix:
        raise ValueError('INFEASIBLE: L is not in rowspace [C; C R_1; ...; C R_q] for these poles')
    xs = (Ldm*Ss.transpose()*G.inv()).to_list()[0]
    x0 = [QQ(0)]*(nx+p)
    for kk, ii in enumerate(piv): x0[ii] = xs[kk]
    Nn = Sfull.transpose().nullspace()                                   # rows: x with x Sfull = 0
    if Nn.shape[0] == 0:
        Nn = DomainMatrix.zeros((0, nx+p), QQ)
    x0 = DomainMatrix([x0], (1, nx+p), QQ)
    assert (x0*Sfull - Ldm).to_Matrix().is_zero_matrix
    return x0, Nn, maps, kidx, nx


def _ell1_step(x0, Nn, maps, kidx, nx, p, Cdm, e_max, taus, dirs, weight_e=1.0):
    """min_w  sum_i ||t_i(x0 + w Nn)||_1 + w_e ||e C||_1  s.t. |e|<=e_max, activity; float LP."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix, csr_matrix
    nw = Nn.shape[0]
    blocks_a, blocks_b = [], []
    for (k0, M) in maps:
        w = M.shape[0]
        a = (x0.extract([0], list(range(k0, k0+w)))*M).to_Matrix()
        B = (Nn.extract(list(range(nw)), list(range(k0, k0+w)))*M).to_Matrix()
        blocks_a.append(np.array([float(v) for v in a], dtype=float))
        blocks_b.append(np.array([[float(v) for v in B.row(i)] for i in range(nw)], dtype=float).T)
    ec_a = (x0.extract([0], list(range(nx, nx+p)))*Cdm).to_Matrix()
    ec_b = (Nn.extract(list(range(nw)), list(range(nx, nx+p)))*Cdm).to_Matrix()
    blocks_a.append(np.array([float(v) for v in ec_a])*weight_e)
    blocks_b.append(np.array([[float(v) for v in ec_b.row(i)] for i in range(nw)]).T*weight_e)
    a = np.concatenate(blocks_a); Bm = np.vstack(blocks_b)               # residual a + Bm w
    m = a.size
    sc = max(1.0, np.abs(a).max())
    a_s, B_s = a/sc, Bm/sc
    # variables [w (nw), s (m)] ; min sum s ; -s <= a + B w <= s
    c = np.concatenate([np.zeros(nw), np.ones(m)])
    Aub = np.vstack([np.hstack([B_s, -np.eye(m)]), np.hstack([-B_s, -np.eye(m)])])
    bub = np.concatenate([-a_s, a_s])
    extra_A, extra_b = [], []
    e0 = np.array([float(v) for v in x0.to_list()[0][nx:nx+p]])
    Ne = np.array([[float(v) for v in Nn.to_list()[i][nx:nx+p]] for i in range(nw)]).T   # p x nw
    for jj in range(p):                                                  # |e| <= e_max
        extra_A.append(np.concatenate([Ne[jj], np.zeros(m)])); extra_b.append(e_max - e0[jj])
        extra_A.append(np.concatenate([-Ne[jj], np.zeros(m)])); extra_b.append(e_max + e0[jj])
    if dirs is not None:
        X0 = np.array([float(v) for v in x0.to_list()[0]])
        NnF = np.array([[float(v) for v in r] for r in Nn.to_list()])
        for (k0, w), d in zip(kidx, dirs):                               # d.x_i >= tau
            extra_A.append(np.concatenate([-(NnF[:, k0:k0+w] @ d), np.zeros(m)]))
            extra_b.append(float(X0[k0:k0+w] @ d) - taus)
    Aub = np.vstack([Aub] + [np.array(extra_A)]) if extra_A else Aub
    bub = np.concatenate([bub, np.array(extra_b)]) if extra_b else bub
    res = linprog(c, A_ub=Aub, b_ub=bub, bounds=[(None, None)]*nw + [(0, None)]*m, method='highs')
    if res.status != 0:
        return None, res.message
    return res.x[:nw], res.fun*sc


def _objective_exact(x, maps, nx, p, Cdm):
    tot = 0.0
    for (k0, M) in maps:
        t = (x.extract([0], list(range(k0, k0+M.shape[0])))*M).to_Matrix()
        tot += sum(abs(float(v)) for v in t)
    t = (x.extract([0], list(range(nx, nx+p)))*Cdm).to_Matrix()
    return tot + sum(abs(float(v)) for v in t)


def _optimize_family(blocks, Cdm, Ldm, e_max, tau_abs, keep_active, rounds=4, den=10**12, fixed_rows=()):
    import numpy as np
    p = Cdm.shape[0]
    x0, Nn, maps, kidx, nx = _affine_family(blocks, Cdm, Ldm, fixed_rows)
    dirs = None
    if keep_active and Nn.shape[0]:
        # generic exact member: x0 + integer combination of the nullspace (every mode active)
        import random as _r
        rng = _r.Random(7)
        for _try in range(20):
            cand = x0 + DomainMatrix([[QQ(rng.randint(-3, 3)) for _ in range(Nn.shape[0])]], (1, Nn.shape[0]), QQ)*Nn
            XC = cand.to_list()[0]
            if all(any(v != 0 for v in XC[k0:k0+w]) for (k0, w) in kidx):
                x0 = cand; break
    if keep_active:
        X0 = np.array([float(v) for v in x0.to_list()[0]])
        dirs = []
        for (k0, w) in kidx:
            v = X0[k0:k0+w]; nv_ = np.abs(v).sum()
            dirs.append(v/nv_ if nv_ > 0 else np.eye(w)[0])
    x = x0; best = _objective_exact(x, maps, nx, p, Cdm); hist = [best]
    for _ in range(rounds if Nn.shape[0] else 0):
        w, fun = _ell1_step(x, Nn, maps, kidx, nx, p, Cdm, e_max, tau_abs, dirs)
        if w is None and e_max is not None:
            w, fun = _ell1_step(x, Nn, maps, kidx, nx, p, Cdm, 1e300, tau_abs, dirs)
        if w is None:
            break
        wr = DomainMatrix([[QQ(Fraction(float(v)).limit_denominator(den)) for v in w]], (1, Nn.shape[0]), QQ)
        xn = x + wr*Nn                                                   # EXACTLY feasible
        val = _objective_exact(xn, maps, nx, p, Cdm)
        if val < best*(1 - 1e-9):
            x, best = xn, val; hist.append(val)
        else:
            break
    return x, best, hist, kidx, nx, Nn.shape[0]



def _stage_feasible(blocks, Cdm, Lk, fixed_rows):
    p = Cdm.shape[0]
    maps, kidx, outs, nx = _row_maps(blocks, p, fixed_rows)
    S = DomainMatrix.vstack(*[M for (_, M) in outs], Cdm)
    return S.rank() == DomainMatrix.vstack(S, Lk).rank()


def _pole_groups(poles):
    """Group conjugate pairs together; return list of groups (each 1 real pole or a pair)."""
    groups, used = [], set()
    for i, l in enumerate(poles):
        if i in used: continue
        if sp.im(l) == 0:
            groups.append([l]); used.add(i)
        else:
            j = next(j for j in range(len(poles)) if j not in used and j != i and poles[j] == sp.conjugate(l))
            groups.append([l, poles[j]]); used |= {i, j}
    return groups


def sequential_modal_search(A, B, C, L, poles, *, limit=LIMIT_DEFAULT, tau=1e-3,
                            pole_order='natural', row_order=None, log=print):
    """Exact fixed-pole modal observer of order q=len(poles) for any r (sequential construction).

    Row k of L is built from a new group of modes A_k plus every observer row built before it
    (free coefficients) plus E_k C. Each stage is an exact affine family optimized by an l1 LP.
    The pole MULTISET is never changed; only its assignment to stages is chosen.
    Raises ValueError if this construction cannot reach all rows with the given poles.
    """
    t0 = time.time()
    Adm, Bdm, Cdm, Ldm = map(_dm, (A, C if False else B, C, L)) if False else map(_dm, (A, B, C, L))
    n, p, r = Adm.shape[0], Cdm.shape[0], Ldm.shape[0]
    poles = [sp.sympify(x) for x in poles]
    if len(set(poles)) != len(poles):
        raise ValueError('Repeated poles: modal family not implemented (N not diagonalizable)')
    q = len(poles)
    groups = _pole_groups(poles)
    if pole_order == 'reversed': groups = groups[::-1]
    elif pole_order == 'interleaved': groups = groups[::2] + groups[1::2]
    elif pole_order == 'outside_in':
        g2 = []; lo, hi = 0, len(groups)-1
        while lo <= hi:
            g2.append(groups[hi]); hi -= 1
            if lo <= hi: g2.append(groups[lo]); lo += 1
        groups = g2
    if isinstance(pole_order, str) and pole_order.startswith('random:'):
        import random as _r
        _r.Random(int(pole_order.split(':')[1])).shuffle(groups)
    rows = list(range(r)) if row_order is None else list(row_order)
    e_max = limit/2
    # stage sizes: minimal number of groups per row (exact rank tests), slack to the last stage
    Trows, Jrows, Nblocks, Cz_cols, E_rows, stage_info = [], [], [], [], {}, []
    gi = 0
    for si, k in enumerate(rows):
        Lk = Ldm.extract([k], list(range(n)))
        take = 0
        last = (si == len(rows)-1)
        if last:
            take = len(groups) - gi
        else:
            while True:
                bl = _pole_blocks(Adm, Cdm, [l for g in groups[gi:gi+take] for l in g])
                if _stage_feasible(bl, Cdm, Lk, Trows):
                    break
                take += 1
                if gi + take > len(groups):
                    raise ValueError(f'sequential construction: row {k} not reachable with remaining poles')
            # leave enough groups for the remaining rows is checked when they are built
        sel = [l for g in groups[gi:gi+take] for l in g]; gi += take
        bl = _pole_blocks(Adm, Cdm, sel) if sel else []
        if not _stage_feasible(bl, Cdm, Lk, Trows):
            raise ValueError(f'sequential construction: row {k} not reachable with remaining poles')
        Lnorm = float(sum(abs(float(v)) for v in Lk.to_list()[0]))
        taus = tau*Lnorm/max(1, len(sel))
        xb, fun, hist, kidx, nx, nfree = _optimize_family(bl, Cdm, Lk, e_max, taus, True, fixed_rows=list(Trows))
        xl = xb.to_list()[0]
        nmode = kidx[-1][0] + kidx[-1][1] if kidx else 0
        xs = [xl[k0:k0+w] for (k0, w) in kidx]
        cprev = xl[nmode:nx]
        ek = xl[nx:]
        newT, newJ, newN, newCz = _observer_rows(bl, xs) if bl else ([], [], [], [])
        # output row k coefficients on previous rows, then on new rows
        start = len(Trows)
        Trows += newT; Jrows += newJ; Nblocks += newN
        Cz_cols.append((k, list(cprev) + list(newCz), start))
        E_rows[k] = ek
        stage_info.append(dict(row=k, new_modes=[str(l) for l in sel], free_directions=nfree,
                               l1_objective=fun, cancellation_ratio=fun/Lnorm if Lnorm else None))
    if len(Trows) != q:
        raise AssertionError('mode count mismatch')
    # assemble exact matrices
    T = DomainMatrix.vstack(*Trows).to_Matrix(); J = DomainMatrix.vstack(*Jrows).to_Matrix()
    N = sp.diag(*Nblocks)
    Cz = sp.zeros(r, q)
    for (k, coeffs, start) in Cz_cols:
        for jj, v in enumerate(coeffs):
            Cz[k, jj] = sp.Rational(int(v.numerator), int(v.denominator))
    E = sp.Matrix([[sp.Rational(int(v.numerator), int(v.denominator)) for v in E_rows[k]] for k in range(r)])
    Bm = sp.Matrix(B); H = T*Bm
    # exact power-of-two row scaling: max(|J_i|,|H_i|) <= limit/2; a conjugate pair shares one factor
    scale = []; i = 0
    for blk in Nblocks:
        w = blk.rows
        mx = max([abs(v) for v in J[i:i+w, :]] + [abs(v) for v in H[i:i+w, :]])
        if mx == 0:
            raise AssertionError('Inactive mode in final design')
        kk = math.floor(math.log2(limit/2/float(mx)))
        scale += [sp.Integer(2)**kk]*w; i += w
    D = sp.diag(*scale); Dinv = sp.diag(*[1/x for x in scale])
    T, J, H, Cz = D*T, D*J, D*H, Cz*Dinv
    s = sp.Symbol('s')
    from pole_specification_v5_13_23 import real_target_polynomial
    Tdm = _dm(T)
    checks = dict(sylvester=(Tdm*Adm - _dm(N)*Tdm - _dm(J)*Cdm).to_Matrix().is_zero_matrix,
                  input=(H == T*Bm),
                  output=((_dm(Cz)*Tdm + _dm(E)*Cdm).to_Matrix() == sp.Matrix(L)),
                  poles=sp.expand(N.charpoly(s).as_expr() - real_target_polynomial(poles, s).as_expr()) == 0,
                  rank_P_equals_q=(Tdm.rank() == q))
    if not all(checks.values()):
        raise AssertionError(f'exact verification failed {checks}')
    lg = lambda M: max(math.log10(abs(float(v))) for v in M if v != 0) if any(v != 0 for v in M) else -math.inf
    out = dict(form='MODAL_FIXED_POLE_SEARCH', N=N, J=J, H=H, E=E, C_z=Cz, P=T, poles=poles,
               checks=checks, stages=stage_info, pole_order=pole_order, row_order=rows,
               log10={'N': lg(N), 'J': lg(J), 'H': lg(H), 'E': lg(E), 'C_z': lg(Cz), 'P': lg(T)},
               time_s=time.time()-t0)
    out['worst_log10'] = max(out['log10'][k] for k in 'NJHE')
    out['meets_limit'] = out['worst_log10'] < math.log10(limit)
    log(f'[FIXED-POLE SEARCH] q={q}, r={r}, order={pole_order}, rows={rows}: exact checks PASS; '
        f'stage sizes {[len(st["new_modes"]) for st in stage_info]}; max|N,J,H,E| = 10^{out["worst_log10"]:.2f}; '
        f'max|C_z| = 10^{out["log10"]["C_z"]:.2f}; {out["time_s"]:.1f}s')
    return out


def r1_fixed_pole_search(A, B, C, L, poles, **kw):
    return sequential_modal_search(A, B, C, L, poles, **kw)


MODAL_TIMES = ('0', '1/100', '1/10', '1/2', '1', '2', '5')


def modal_impulse_float64_diagnostic(N, J, H, Cz, times=MODAL_TIMES, digits=50, max_digits=800,
                                     reference_tolerance='1e-25'):
    """Sampled float64 check of the impulse kernel Cz exp(N t) [J H] for BLOCK-DIAGONAL N
    (1x1 real blocks and 2x2 [[a,-b],[b,a]] blocks), at any order q.

    exp(N t) is evaluated blockwise in closed form.  The mpmath reference is computed from the
    exact rationals at doubling precision until successive references agree (compared in mpmath,
    per time sample).  Fail-closed: non-finite values or an unconverged reference cannot pass.
    Diagnostic only; not a certificate between the sampled times.
    """
    import numpy as np
    import mpmath as mp
    N, J, H, Cz = map(sp.Matrix, (N, J, H, Cz))
    q = N.rows
    # recognise blocks
    blocks, i = [], 0
    while i < q:
        if i+1 < q and N[i, i+1] != 0:
            a, b = N[i, i], N[i+1, i]
            if not (N[i+1, i+1] == a and N[i, i+1] == -b):
                return dict(status='INCONCLUSIVE', reason='N is not in real modal block form')
            blocks.append((i, 2, a, b)); i += 2
        else:
            if any(N[i, j] != 0 for j in range(q) if j != i):
                return dict(status='INCONCLUSIVE', reason='N is not block diagonal')
            blocks.append((i, 1, N[i, i], 0)); i += 1
    BB = J.row_join(H)
    info = dict(status='INCONCLUSIVE', times=list(times), max_relative_error=None,
                reference_converged=False, reference_digits=None, per_time_relative_error=[])

    def kernel(t, ctx):
        if ctx == 'mp':
            num = lambda x: mp.mpf(int(sp.Rational(x).p))/int(sp.Rational(x).q)
            ex, co, si = mp.exp, mp.cos, mp.sin
            M = mp.matrix(Cz.rows, BB.cols)
            Czn = [[num(v) for v in Cz.row(k)] for k in range(Cz.rows)]
            BBn = [[num(v) for v in BB.row(k)] for k in range(BB.rows)]
            tt = num(t)
        else:
            Czn = np.array([[float(v) for v in Cz.row(k)] for k in range(Cz.rows)])
            BBn = np.array([[float(v) for v in BB.row(k)] for k in range(BB.rows)])
            ex, co, si = np.exp, np.cos, np.sin
            tt = float(sp.Rational(t))
            M = np.zeros((Cz.rows, BB.cols))
        for (i0, w, a, b) in blocks:
            if ctx == 'mp':
                a_, b_ = num(a), num(b)
            else:
                a_, b_ = float(a), float(b)
            if w == 1:
                E1 = [[ex(a_*tt)]]
            else:
                g = ex(a_*tt); E1 = [[g*co(b_*tt), -g*si(b_*tt)], [g*si(b_*tt), g*co(b_*tt)]]
            for rr in range(Cz.rows):
                for cc in range(BB.cols):
                    acc = 0
                    for u in range(w):
                        for v in range(w):
                            acc += Czn[rr][i0+u]*E1[u][v]*BBn[i0+v][cc]
                    M[rr, cc] += acc
        return M

    try:
        dps = digits; prev = None; conv = False
        while dps <= max_digits:
            with mp.workdps(dps):
                cur = [kernel(t, 'mp') for t in times]
                if prev is not None:
                    tol = mp.mpf(reference_tolerance)
                    conv = all(mp.mnorm(c - p_, 'inf') <= tol*max(mp.mnorm(c, 'inf'), mp.mpf(1)*tol)
                               for c, p_ in zip(cur, prev))
            if conv: break
            prev = cur; dps *= 2
        if not conv:
            info['reason'] = 'high-precision reference did not converge'; return info
        info['reference_converged'] = True; info['reference_digits'] = dps
        worst = 0.0
        with np.errstate(all='ignore'):
            for t, ref in zip(times, cur):
                Kf = kernel(t, 'f')
                if not np.isfinite(Kf).all():
                    info.update(status='FAIL_SCREEN', reason='non-finite float64 kernel'); return info
                with mp.workdps(dps):
                    scale = mp.mnorm(ref, 'inf')
                    err = mp.mnorm(ref - mp.matrix(Kf.tolist()), 'inf')
                    rel = float(err/scale) if scale else float(err)
                info['per_time_relative_error'].append(rel); worst = max(worst, rel)
        info.update(status='PASS_SCREEN' if math.isfinite(worst) else 'FAIL_SCREEN', max_relative_error=worst)
        return info
    except (ArithmeticError, ValueError, OverflowError) as ex:
        info.update(status='INCONCLUSIVE', reason=str(ex)[:200]); return info


def _screen(o, max_float_error):
    from bounded_realization_v5_15 import transfer_float64_diagnostic
    fd = transfer_float64_diagnostic(o['N'], o['J'], o['H'], o['C_z'], o['E'])
    td = modal_impulse_float64_diagnostic(o['N'], o['J'], o['H'], o['C_z'])
    fe, te = fd.get('max_relative_error'), td.get('max_relative_error')
    ok = (o['meets_limit'] and fd['status'] == 'PASS_SCREEN' and td['status'] == 'PASS_SCREEN'
          and fe is not None and te is not None and math.isfinite(fe) and math.isfinite(te)
          and fe <= max_float_error and te <= max_float_error and all(o['checks'].values()))
    return ok, fd, td


def fixed_pole_search_stage(A, B, C, L, poles, *, limit=LIMIT_DEFAULT, max_float_error=1e-6,
                            orders=('natural', 'interleaved', 'reversed'), random_orders=0,
                            time_budget=900, log=print, collect=None):
    """Search distinct admissible observers of order q=len(poles) with EXACTLY these poles.

    Candidates differ in which modes serve which functional row and in the l1-optimal member of
    each stage's exact affine family (this covers every kernel/gain for r=1).  Every candidate is
    exactly verified; acceptance needs max|N,J,H,E| < limit and BOTH sampled float64 screens
    (10-frequency transfer from V5.15; 7-time closed-form modal impulse kernel) <= max_float_error.
    Returns (report, best) - best is the accepted candidate with the smallest sampled error, or
    None.  Pole locations are never modified.
    """
    t0 = time.time()
    poles = [sp.sympify(x) for x in poles]
    report = dict(version='V5.16', stage='FIXED_POLE_DESIGN_SEARCH', limit=limit,
                  max_float64_error=max_float_error, prescribed_poles=[str(x) for x in poles],
                  poles_changed=False, candidates=[],
                  method='modal-row sequential construction; each stage an exact affine family; '
                         'l1 least-cancellation member chosen by LP; exact rational snap; '
                         'fail-closed sampled frequency + modal impulse screens')
    if len(set(poles)) != len(poles):
        report.update(status='NOT_APPLICABLE', reason='repeated poles (N not diagonalizable)')
        return report, None
    order_list = list(orders) + [f'random:{k+1}' for k in range(random_orders)]
    best = None
    for order in order_list:
        if time.time() - t0 > time_budget:
            report['candidates'].append(dict(order=order, status='SKIPPED_TIME_BUDGET')); continue
        try:
            o = sequential_modal_search(A, B, C, L, poles, limit=limit, pole_order=order, log=log)
        except (ValueError, AssertionError) as ex:
            report['candidates'].append(dict(order=order, status='NOT_CONSTRUCTED', reason=str(ex)[:300]))
            log(f'[FIXED-POLE SEARCH] {order}: not constructed ({str(ex)[:120]})')
            continue
        ok, fd, td = _screen(o, max_float_error)
        if collect is not None:
            collect.append((order, o))
        err = max(x for x in (fd.get('max_relative_error'), td.get('max_relative_error')) if x is not None) \
            if (fd.get('max_relative_error') is not None or td.get('max_relative_error') is not None) else None
        rec = dict(order=order, status='ACCEPTED_SAMPLED' if ok else
                   ('LIMIT_EXCEEDED' if not o['meets_limit'] else 'NUMERIC_REJECTED_OR_INCONCLUSIVE'),
                   stage_modes=[len(s['new_modes']) for s in o['stages']],
                   stage_free_directions=[s['free_directions'] for s in o['stages']],
                   max_abs_log10={k: round(v, 3) for k, v in o['log10'].items()},
                   worst_NJHE_log10=round(o['worst_log10'], 3),
                   float64_transfer_rel_error=fd.get('max_relative_error'),
                   float64_impulse_rel_error=td.get('max_relative_error'),
                   transfer_screen=fd.get('status'), impulse_screen=td.get('status'),
                   exact_checks=o['checks'], time_s=round(o['time_s'], 1))
        report['candidates'].append(rec)
        log(f'[FIXED-POLE SEARCH] {order}: {rec["status"]}; worst log10 {rec["worst_NJHE_log10"]}; '
            f'float64 transfer {rec["float64_transfer_rel_error"]}, impulse {rec["float64_impulse_rel_error"]}')
        key = (0 if ok else 1, err if err is not None and math.isfinite(err) else math.inf, o['worst_log10'])
        if best is None or key < best[0]:
            best = (key, o, rec)
    p = sp.Matrix(C).rows
    report['p_equals_one_note'] = ('p=1: each W_lambda is one-dimensional, so for these poles the observer '
                                   'is unique up to row scaling; its feedthrough E is intrinsic.') if p == 1 else None
    if best is None:
        report.update(status='NO_CANDIDATE', time_s=round(time.time()-t0, 1)); return report, None
    key, o, rec = best
    report.update(status='ACCEPTED_SAMPLED' if key[0] == 0 else 'NO_CANDIDATE_ACCEPTED',
                  selected_order=rec['order'], selected=rec, time_s=round(time.time()-t0, 1))
    return report, o


def fixed_pole_min_order_r1(A, C, L, pole_list_for_q, q_from, q_to):
    """Exact (r = 1) test for each q in [q_from, q_to]: an order-q observer with poles
    pole_list_for_q(q) exists iff L in rowspace[C; C R_1; ...; C R_q] (distinct poles not in spec A).
    Returns [(q, exists)], ranks computed exactly over QQ."""
    Adm, Cdm, Ldm = map(_dm, (A, C, L))
    if Ldm.shape[0] != 1:
        raise ValueError('exact iff test is for a single functional (r = 1)')
    out = []
    for q in range(q_from, q_to+1):
        bl = _pole_blocks(Adm, Cdm, pole_list_for_q(q))
        S = DomainMatrix.vstack(*[m for (_, _, ms) in bl for m in ms], Cdm)
        out.append((q, S.rank() == DomainMatrix.vstack(S, Ldm).rank()))
    return out
