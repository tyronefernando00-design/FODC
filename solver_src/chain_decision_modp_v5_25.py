"""Fast modular version of the chain decision procedure (V5.25 research).

Same mathematics as chain_decision_v5_25, but the generic-point tests are done
over GF(P), P = 2^61-1, at uniformly random points.  Chain spaces N_k are
computed exactly over QQ and reduced mod P (denominators checked invertible).

Error model (one-sided): a PASS at a point mod P shows that the relevant
minor is a nonzero polynomial, hence nonzero over QQ, so FEASIBLE is never
wrong (with exact_confirm=True an explicit exact witness is also rebuilt and
checked by the independent exact checker; this is slow for large n).  An order reported INFEASIBLE could be wrong only if
every draw for some partition hit the zero set of a nonzero polynomial mod P
(Schwartz-Zippel bound D/P per draw, D < 2^20 here, so < 2^-41 per draw), or
the relevant integer polynomial vanishes identically mod P.
"""
import collections, random, time
import sympy as sp
from chain_witness_search_v5_24 import ChainSpaces, partitions, chain_matrix
from audit_certificates_v5_13_9 import independent_witness_check
import chain_exact_rules_v5_26 as XR

P = (1 << 61) - 1


def red(x):
    x = sp.Rational(x)
    den = int(x.q) % P
    if den == 0:
        raise ZeroDivisionError('denominator divisible by P')
    return int(x.p) * pow(den, P - 2, P) % P


def tomod(M):
    return [[red(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]


def mul(X, Y):
    if not X or not Y:
        return [[0] * (len(Y[0]) if Y else 0) for _ in X]
    Yt = list(zip(*Y))
    return [[sum(a * b for a, b in zip(r, c)) % P for c in Yt] for r in X]


def rref(M, ncols=None):
    M = [row[:] for row in M]
    rows = len(M); cols = ncols if ncols is not None else (len(M[0]) if M else 0)
    piv = []; r = 0
    for c in range(cols):
        k = next((i for i in range(r, rows) if M[i][c]), None)
        if k is None:
            continue
        M[r], M[k] = M[k], M[r]
        inv = pow(M[r][c], P - 2, P)
        M[r] = [v * inv % P for v in M[r]]
        for i in range(rows):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(a - f * b) % P for a, b in zip(M[i], M[r])]
        piv.append(c); r += 1
        if r == rows:
            break
    return M[:r], piv


def rank(M):
    return len(rref(M)[1]) if M and M[0] else 0


def nullspace(M, ncols):
    """Right nullspace basis (list of column vectors as lists)."""
    R, piv = rref(M, ncols) if M else ([], [])
    free = [c for c in range(ncols) if c not in piv]
    basis = []
    for f in free:
        v = [0] * ncols; v[f] = 1
        for i, pc in enumerate(piv):
            v[pc] = (-R[i][f]) % P
        basis.append(v)
    return basis


def T(X):
    return [list(r) for r in zip(*X)] if X else []


def inv(M):
    n = len(M)
    aug = [row[:] + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(M)]
    R, piv = rref(aug, n)
    if piv != list(range(n)):
        raise ValueError('singular')
    return [row[n:] for row in R]


def witness_check_modp(A, C, L, Z, q, CA=None):
    """Return ('PASS', 0) or ('FAIL', n_finite) or ('BAD', reason). Matrices are mod-P lists."""
    n = len(A); p = len(C); d = len(Z[0]) if Z else 0
    Zt = T(Z)
    rows = [r[:] for r in C] + [r[:] for r in L]
    cur = rank(rows)
    if cur != len(rows):
        return 'BAD', 'C,L not jointly full rank'
    for v in nullspace(Zt, n):
        if len(rows) == p + q:
            break
        if rank(rows + [v]) > len(rows):
            rows.append(v)
    if len(rows) != p + q:
        return 'BAD', 'no completion'
    Lcal = rows[p:]
    CA = CA if CA is not None else mul(C, A)
    if rank(C + mul(C, A) + Lcal) != rank(C + CA + Lcal + mul(Lcal, A)):
        return 'FAIL_A', None
    V = T(nullspace(C + CA, n))
    if not V or not V[0]:
        return 'PASS', 0
    H = mul(Lcal, V); F = mul(mul(Lcal, A), V)
    h = rank(H)
    if rank(H + F) != h:
        return 'FAIL_A', None
    if h == 0:
        return 'PASS', 0
    _, pc = rref(H)
    H0 = [[r[c] for c in pc] for r in H]; F0 = [[r[c] for c in pc] for r in F]
    _, pr = rref(T(H0))
    nr = [i for i in range(len(H0)) if i not in pr]
    H1i = inv([H0[i] for i in pr])
    Ared = mul([F0[i] for i in pr], H1i)
    if nr:
        H2 = [H0[i] for i in nr]; F2 = [F0[i] for i in nr]
        X = mul(F2, H1i); Y = mul(mul(H2, H1i), Ared)
        Cred = [[(a - b) % P for a, b in zip(r1, r2)] for r1, r2 in zip(X, Y)]
    else:
        Cred = []
    stacked = []; nxt = Cred; rk = 0
    for _ in range(h):
        if not nxt:
            break
        stacked = stacked + nxt
        r2 = rank(stacked)
        if r2 == rk:
            break
        rk = r2
        if rk == h:
            break
        nxt = mul(nxt, Ared)
    return ('PASS', 0) if rk == h else ('FAIL', h - rk)


def decide_order(Aq, Cq, Lq, q, spaces, Am, Cm, Lm, CApows, draws=2, rng=None, exact_confirm=True,
                 exact=True, exact_seconds=60, memo=None, t_val=None, exit_cache=None):
    """Aq.. exact sympy; Am.. mod P lists; CApows[k] = C A^k mod P."""
    n, p = Aq.rows, Cq.rows
    d = n - p - q
    rng = rng or random.Random(0x5eed)
    recs = []
    if d < 0:
        return False, None, [{'partition': None, 'outcome': 'order above n-p', 'kind': 'exact'}]
    if d == 0:
        Z0 = sp.zeros(n, 0)
        ok = independent_witness_check(Aq, Cq, Lq, Z0, q).get('status') == 'PASS'
        return ok, (Z0 if ok else None), [{'partition': [], 'outcome': 'PASS' if ok else 'empty witness fails (S)', 'kind': 'exact'}]
    Bm = {}
    memo = {} if memo is None else memo
    exit_cache = {} if exit_cache is None else exit_cache
    if exact and t_val is None:
        t_val = XR._t(Aq, Cq)
    for lengths in partitions(d, min(p, d)):
        cnt = collections.Counter(lengths)
        dims = {k: spaces.basis(k).cols for k in cnt}
        cert = XR.cheap_rules(Aq, Cq, list(lengths), spaces, t_val, exit_cache) if exact else None
        if cert is None and any(dims[k] == 0 for k in cnt):
            cert = {'rule': 'E1_START_SPACE_EMPTY'}
        if cert is None and any(cnt[k] > dims[k] for k in cnt):
            cert = {'rule': 'E1_TOO_MANY_CHAINS'}
        if cert is not None:
            recs.append({'partition': list(lengths), 'outcome': cert['rule'], 'kind': 'exact', 'certificate': cert}); continue
        for k in cnt:
            if k not in Bm:
                Bm[k] = tomod(spaces.basis(k))
        # exact necessary condition (Rado/Hall): exit spaces E_k = C A^k N_k
        outs = []
        for _ in range(draws):
            coeffs = [[rng.randrange(P) for _ in range(dims[k])] for k in lengths]
            starts = [[sum(Bm[k][i][j] * c[j] for j in range(dims[k])) % P for i in range(n)]
                      for k, c in zip(lengths, coeffs)]
            exits = [[sum(CApows[k][i][j] * z[j] for j in range(n)) % P for i in range(p)]
                     for z, k in zip(starts, lengths)]
            if rank(exits) < len(lengths):
                outs.append('exits dependent'); continue
            cols = []
            for z, k in zip(starts, lengths):
                v = z
                for _ in range(k):
                    cols.append(v)
                    v = [sum(Am[i][j] * v[j] for j in range(n)) % P for i in range(n)]
            if rank(cols) != d:
                outs.append('chains dependent'); continue
            st, nf = witness_check_modp(Am, Cm, Lm, T(cols), q)
            if st == 'PASS':
                if not exact_confirm:
                    recs.append({'partition': list(lengths), 'outcome': 'PASS (mod P)', 'kind': 'randomized'})
                    return True, None, recs
                # rebuild an exact witness over QQ with small integer coefficients
                Bs = [spaces.basis(k) for k in lengths]
                R2 = random.Random(rng.random())
                for _t in range(6):
                    st_ = [B * sp.Matrix([R2.randint(-50, 50) for _ in range(B.cols)]) for B in Bs]
                    ex = sp.Matrix.hstack(*[Cq * (Aq**k) * z for z, k in zip(st_, lengths)])
                    if ex.rank() < len(lengths):
                        continue
                    Z = chain_matrix(Aq, st_, lengths)
                    if Z.rank() != d:
                        continue
                    if independent_witness_check(Aq, Cq, Lq, Z, q).get('status') == 'PASS':
                        recs.append({'partition': list(lengths), 'outcome': 'PASS', 'kind': 'exact'})
                        return True, Z, recs
                recs.append({'partition': list(lengths), 'outcome': 'PASS mod P, exact rebuild failed', 'kind': 'randomized'})
                return True, None, recs
            outs.append('(S) fails: %d finite eigenvalue(s)' % nf if st == 'FAIL' else st)
        cert = XR.expensive_rules(Aq, Cq, Lq, q, list(lengths), spaces, exact_seconds, memo) if exact else None
        if cert is not None:
            recs.append({'partition': list(lengths), 'outcome': cert['rule'], 'kind': 'exact',
                         'certificate': cert, 'random_outcome': ' / '.join(sorted(set(outs)))})
        else:
            recs.append({'partition': list(lengths), 'outcome': ' / '.join(sorted(set(outs))),
                         'kind': 'randomized', 'draws': draws})
    return False, None, recs


def lift_quotient_witness(A, C, L, Zq):
    """V1.0 (case s352): lift a witness Zq of the quotient by N_inf (n0 x (n0-p-q)) to a full witness
    Z = [Pp Zq, basis(N_inf)] (n x (n-p-q)); the caller verifies Z exactly before use."""
    A, C, L = sp.Matrix(A), sp.Matrix(C), sp.Matrix(L)
    Pm = n_inf_quotient(A, C, L, return_map=True)
    if Pm is None:
        return sp.Matrix(Zq)
    from sympy.polys.matrices import DomainMatrix
    from sympy import QQ
    Pd = DomainMatrix.from_Matrix(Pm).convert_to(QQ)
    Pp = (Pd.transpose() * (Pd * Pd.transpose()).inv()).to_Matrix()   # same right inverse as the quotient
    N = Pd.nullspace().to_Matrix().T     # columns span N_inf = ker Pm
    return sp.Matrix.hstack(Pp * sp.Matrix(Zq), N)


def n_inf_quotient(A, C, L, return_map=False):
    """Return (Abar,Cbar,Lbar,dimNinf): quotient by N_inf = largest A-invariant subspace of ker C ∩ ker L.
    With return_map=True return only the n0 x n map Pm (None when N_inf = 0)."""
    n = A.rows
    M = sp.Matrix.vstack(C, L)
    # fast exact shortcut: rank mod P is a lower bound for the rank over QQ
    Am, Mm = tomod(A), tomod(M)
    st, blk_m = [], Mm
    for _ in range(n):
        st = st + blk_m
        if rank(st) == n:
            return None if return_map else (A, C, L, 0)
        blk_m = mul(blk_m, Am)
    # V1.0 (cases s475, s501): the same quotient coordinates as before (pivot rows of the Krylov
    # stack [M; MA; MA^2; ...] and the right inverse Pm^T (Pm Pm^T)^-1), but every rank, pivot and
    # inverse is computed on DomainMatrix over QQ.  Matrix.rank()/columnspace()/inv() on these
    # blocks stalled for > 25 min at n = 29 (entries grow without bound).
    from sympy.polys.matrices import DomainMatrix
    from sympy import QQ
    Ad = DomainMatrix.from_Matrix(A).convert_to(QQ)
    blk = DomainMatrix.from_Matrix(M).convert_to(QQ)
    rows = None; rk = 0
    for _ in range(n):
        new = blk if rows is None else DomainMatrix.vstack(rows, blk)
        rk_new = new.rank()
        if rk_new == rk:
            break
        rows, rk = new, rk_new; blk = blk * Ad
    piv = rows.transpose().rref()[1]     # pivot columns of rows^T = independent rows, in order
    n0 = len(piv)
    if n0 == n:
        return None if return_map else (A, C, L, 0)
    Pd = DomainMatrix.vstack(*[rows[k:k + 1, :] for k in piv])
    Pm = Pd.to_Matrix()                  # n0 x n, rows span the annihilator of N_inf
    if return_map:
        return Pm
    Ppd = Pd.transpose() * (Pd * Pd.transpose()).inv()   # right inverse
    Ab = (Pd * Ad * Ppd).to_Matrix()
    Pp = Ppd.to_Matrix()
    Cb, Lb = C * Pp, L * Pp
    assert Ab * Pm == Pm * A and Cb * Pm == C and Lb * Pm == L
    return Ab, Cb, Lb, n - n0


def decide_qmin(A, C, L, q_lo=0, q_hi=None, draws=2, time_limit=None, log=None, seed=0x5eed, exact_confirm=False,
                exact=True, exact_seconds=60):
    A, C, L = sp.Matrix(A), sp.Matrix(C), sp.Matrix(L)
    n, p = A.rows, C.rows
    Ab, Cb, Lb, ninf = n_inf_quotient(A, C, L)
    n0 = Ab.rows
    q_hi = n0 - p if q_hi is None else min(q_hi, n0 - p)
    spaces = ChainSpaces(Ab, Cb, Lb)
    Am, Cm, Lm = tomod(Ab), tomod(Cb), tomod(Lb)
    CApows = [Cm]
    for _ in range(n0):
        CApows.append(mul(CApows[-1], Am))
    rng = random.Random(seed)
    memo = {}; exit_cache = {}; t_val = XR._t(Ab, Cb)
    t0 = time.time(); orders = {}
    for q in range(max(0, q_lo), q_hi + 1):
        if time_limit and time.time() - t0 > time_limit:
            return {'status': 'TIME_LIMIT', 'orders': orders, 'reached': q, 'n_inf': ninf}
        feas, Z, rec = decide_order(Ab, Cb, Lb, q, spaces, Am, Cm, Lm, CApows, draws, rng, exact_confirm,
                                    exact, exact_seconds, memo, t_val, exit_cache)
        exact_all = all(r.get('kind') == 'exact' for r in rec)
        orders[q] = {'feasible': feas, 'partitions': rec, 'exact': exact_all}
        if log:
            log(f'q={q}: ' + ('FEASIBLE' if feas else 'infeasible') + f'  ({len(rec)} partitions'
                + ('' if feas else (', exact' if exact_all else ', randomized')) + ')')
        if feas:
            return {'status': 'DECIDED', 'q_min': q, 'witness_quotient': Z, 'orders': orders,
                    'n_inf': ninf, 'seconds': round(time.time() - t0, 2)}
    return {'status': 'NO_ORDER_FOUND', 'orders': orders, 'n_inf': ninf}


def exact_witness_for_order(A, C, L, q, draws=2, seed=0x5eed):
    """V1.0: exact witness Zq on the N_inf quotient for one order q already decided feasible
    (decide_qmin with exact_confirm=False).  Building it can be expensive (> 270 s for
    structured case 549 against 0.3 s for the decision), so callers bound it with a deadline
    and use it only where it is needed, i.e. for unobservable systems (n0 < n)."""
    A, C, L = sp.Matrix(A), sp.Matrix(C), sp.Matrix(L)
    Ab, Cb, Lb, ninf = n_inf_quotient(A, C, L)
    spaces = ChainSpaces(Ab, Cb, Lb)
    Am, Cm, Lm = tomod(Ab), tomod(Cb), tomod(Lb)
    CApows = [Cm]
    for _ in range(Ab.rows):
        CApows.append(mul(CApows[-1], Am))
    feas, Z, _ = decide_order(Ab, Cb, Lb, q, spaces, Am, Cm, Lm, CApows, draws, random.Random(seed),
                              True, True, 60, {}, XR._t(Ab, Cb), {})
    return Z if feas else None


def chain_lower_bound(A, C, L, q0=None):
    """Proved lower bound used by FODC (explained in USER_GUIDE.md, section 5):

        q_min >= q_LB = max(q0, n0 - p - sum_j min(t - 1, e_j)),

    computed exactly on the quotient by N_inf, where n0 = n - dim N_inf,
    t = rank[C; CA] - p and e_j = dim N_j - dim N_(j+1) (j >= 1)."""
    A, C, L = sp.Matrix(A), sp.Matrix(C), sp.Matrix(L)
    Ab, Cb, Lb, ninf = n_inf_quotient(A, C, L)
    n0, p = Ab.rows, Cb.rows
    spaces = ChainSpaces(Ab, Cb, Lb)
    dims = []
    k = 1
    while True:
        dk = spaces.basis(k).cols
        dims.append(dk)
        if dk == 0 or k > n0:
            break
        k += 1
    dims.append(0)
    e = [dims[j] - dims[j + 1] for j in range(len(dims) - 1)]
    t = sp.Matrix.vstack(Cb, Cb * Ab).rank() - p
    bound = n0 - p - sum(min(max(t - 1, 0), x) for x in e)
    q_lb = max(bound, int(q0)) if q0 is not None else bound
    return {'q_LB': int(q_lb), 'chain_bound': int(bound), 'q0': (int(q0) if q0 is not None else None),
            'n0': int(n0), 'p': int(p), 't': int(t), 'e': [int(x) for x in e],
            'formula': 'max(q0, n0 - p - sum_j min(t - 1, e_j))'}
