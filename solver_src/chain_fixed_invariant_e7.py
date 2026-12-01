"""Exact rule E7 for chain-length partitions: a fixed invariant part (in V1.0).

Setting (as in chain_exact_rules_v5_26, on the quotient by N_inf): chains of lengths
k_1..k_m start at z_j = B_j theta_j, where the columns of B_j span N_{k_j}; Z(theta) holds the
chain vectors A^i z_j (i < k_j), S = span Z, d = sum k_j, V = ker [C; CA], and
R0(theta) = span{A^i z_j : i <= k_j - 2} (dimension d - m).  R_inf is the largest subspace
R of V with A R in R + S, and nu = dim R_inf - (d - m) counts the finite eigenvalues; a
partition is excluded when the generic nu is positive (nu is upper semicontinuous).

E7 certifies nu_generic >= f > 0 with a CONSTANT subspace F = span(F_1..F_f):

  (a) C F = 0 and C A F = 0                                    (F in V, exact)
  (b) C A^i B_j = 0 for i < k_j                                (R0(theta) in V, exact)
  (c) rank [F | Z(theta*)] = f + d at one rational point        (exact)
  (d) rank [F | Z(theta) | A F] <= f + d identically in theta.

(d) is proved without symbolic algebra or randomness.  With Q a basis of the left null space
of F, (d) says rank [Q Z(theta) | Q A F] <= d, i.e. every (d+1)-minor of that matrix is the
zero polynomial.  A minor uses at most k_j columns of chain j, each linear in theta_j, so on
the chart theta_j0 = 1 it is a polynomial of degree <= k_j in the other coordinates of theta_j.
The product of the simplex lattices {alpha in N^(v_j) : |alpha| <= k_j} (v_j = dim N_kj - 1)
is unisolvent for such polynomials, so the minors vanish identically once the rank is <= d at
every lattice point.  Each lattice rank is decided exactly: mod a prime it is a lower bound,
and rank <= d mod primes whose product exceeds twice the Hadamard bound of the
(d+1)-minors proves that those integer minors are zero.

Fewer parameters (same S).  Chains are taken longest first.  Replacing z_j by z_j plus a
combination of the vectors A^i z_l (l < j, i <= k_l - k_j) leaves S unchanged, so at a generic
point the coordinates of theta_j on a set I_j of rows where those vectors are independent can be
made zero.  (d) depends on theta only through S (rank [F | Z | A F] = dim(F + S + A F)), so it
suffices to prove (d) on this reduced family: the reduced bases B_j[:, free_j] are used in (c)
and (d), and the certificate records I_j together with an exact check, at one rational point,
that the elimination is possible (the block of the removable vectors on I_j is invertible).

Fewer columns.  If Q A F lies in the span of a subset Y(theta) of the columns of Q Z(theta),
taking c_j <= k_j columns of chain j (found modularly), it suffices to prove
rank [Y(theta) | Q A F] <= |Y| identically: then Q A F is in col Y, hence in col Q Z,
wherever Y has full rank (checked at the rational point in (c)).  Minors of [Y | Q A F] have
degree <= c_j in theta_j, so the lattice uses c_j in place of k_j (factor 1 when c_j = 0).

Small minors.  U = col(Q A F) is a constant space of dimension r_H; with R a basis of its
left null space, rank(R Q Y) = |Y| - dim(col QY ∩ U) >= |Y| - r_H, with equality exactly when
U lies in col QY.  So (d) is proved as rank(R Q Y(theta)) <= |Y| - r_H identically: its
minors have size e = |Y| - r_H + 1, hence degree <= min(c_j, e) in theta_j, and the lattice
uses min(c_j, e).  (When r_H = 0, F is A-invariant and (d) holds trivially.)  The full
column rank of Q Y at a generic point follows from rank [F | Y] = f + |Y| at the test point.

Monotonicity (E7 with E6).  For a sub-partition (some chains removed, d_sub = sum of the
remaining lengths) every admissible S contains an admissible S_sub, and
nu(S) >= nu(S_sub) - (d - d_sub) >= nu_generic(sub) - (d - d_sub).  An E7 certificate for
the sub-partition gives nu_generic(sub) >= f_sub, so f_sub > d - d_sub excludes the partition.

Then, wherever [F | Z(theta)] has full rank (a dense open set, by (c)), R = R0 + F is a
subspace of V with A R in R + S (A R0 is in S by construction), so R is in R_inf and
nu >= dim R - (d - m) = f.  Hence nu_generic >= f > 0 and the partition is excluded, exactly.
The certificate records F; the audit re-verifies (a)-(d) from A, C, L and F.
"""
import itertools
import math
import random
import time

import sympy as sp
from sympy import QQ, ZZ
from sympy.polys.matrices import DomainMatrix

__all__ = ['e7_certificate', 'verify_e7', 'lattice_size']

_PRIMES = [(1 << 61) - 1, (1 << 89) - 1, (1 << 107) - 1, (1 << 127) - 1, (1 << 521) - 1,
           (1 << 607) - 1, (1 << 1279) - 1, (1 << 2203) - 1, (1 << 2281) - 1, (1 << 3217) - 1,
           (1 << 4253) - 1, (1 << 4423) - 1]


def _dm(X):
    if isinstance(X, DomainMatrix):
        return X.convert_to(QQ)
    return DomainMatrix.from_Matrix(sp.Matrix(X)).convert_to(QQ)


def _cols(M):
    """List of the columns of a DomainMatrix as n x 1 DomainMatrices."""
    return [M.extract(list(range(M.shape[0])), [j]) for j in range(M.shape[1])]


def _hstack(n, mats):
    mats = [M for M in mats if M.shape[1]]
    return DomainMatrix.hstack(*mats) if mats else DomainMatrix.zeros((n, 0), QQ)


def _colbasis(M):
    if M.shape[1] == 0:
        return M
    _, piv = M.rref()
    return M.extract(list(range(M.shape[0])), list(piv))


def _null_cols(M, ncols):
    """Right null space of M (rows x ncols) as the columns of a DomainMatrix."""
    if M.shape[0] == 0:
        return DomainMatrix.eye(ncols, QQ)
    N = M.nullspace()
    if N.shape[0] == 0:
        return DomainMatrix.zeros((ncols, 0), QQ)
    return N.transpose()


def lattice_size(dims, lengths):
    return math.prod(math.comb(max(dk - 1, 0) + k, k) for dk, k in zip(dims, lengths))


def _chains(Ad, Bs, lengths, thetas):
    n = Ad.shape[0]
    Z, R0 = [], []
    for B, k, th in zip(Bs, lengths, thetas):
        v = B * DomainMatrix([[QQ(x)] for x in th], (len(th), 1), QQ)
        for i in range(k):
            Z.append(v)
            if i <= k - 2:
                R0.append(v)
            v = Ad * v
    return _hstack(n, Z), _hstack(n, R0)


def _extra_part(Ad, Vd, Bs, lengths, thetas):
    """Exact canonical extra part of R_inf at a rational point: columns of R_inf vanishing on
    the pivot rows of R0, in reduced echelon form (rows of the returned matrix), or None."""
    n = Ad.shape[0]
    Z, R0 = _chains(Ad, Bs, lengths, thetas)
    d = Z.shape[1]
    if Z.rank() != d:
        return None
    AV = Ad * Vd
    Rb = Vd
    for _ in range(n + 2):
        Mx = DomainMatrix.hstack(AV, -Rb, -Z) if Rb.shape[1] else DomainMatrix.hstack(AV, -Z)
        N = Mx.nullspace()
        if N.shape[0] == 0:
            Rb = DomainMatrix.zeros((n, 0), QQ)
            break
        a = N.extract(list(range(N.shape[0])), list(range(Vd.shape[1]))).transpose()
        new = _colbasis(Vd * a)
        done = new.shape[1] == Rb.shape[1]
        Rb = new
        if done:
            break
    if Rb.shape[1] == 0 or R0.shape[1] == 0:
        X = Rb
    else:
        _, I = R0.transpose().rref()               # rows of R0 forming an invertible block
        K = _null_cols(Rb.extract(list(I), list(range(Rb.shape[1]))), Rb.shape[1])
        X = Rb * K if K.shape[1] else DomainMatrix.zeros((n, 0), QQ)
    if X.shape[1] == 0:
        return DomainMatrix.zeros((0, n), QQ)
    R, piv = X.transpose().rref()
    return R.extract(list(range(len(piv))), list(range(n)))


def _row_intersection(F1, F2):
    """Rows spanning rowspace(F1) ∩ rowspace(F2), in reduced echelon form."""
    n = F1.shape[1]
    if F1.shape[0] == 0 or F2.shape[0] == 0:
        return DomainMatrix.zeros((0, n), QQ)
    M = DomainMatrix.vstack(F1, -F2).transpose()          # n x (f1+f2)
    N = M.nullspace()
    if N.shape[0] == 0:
        return DomainMatrix.zeros((0, n), QQ)
    a = N.extract(list(range(N.shape[0])), list(range(F1.shape[0])))
    X = a * F1
    R, piv = X.rref()
    return R.extract(list(range(len(piv))), list(range(n)))


def _int_cols(M):
    """Integer matrix (list of rows) with each column of the rational DomainMatrix M scaled."""
    rows, cols = M.shape
    E = M.to_Matrix()
    out = [[0] * cols for _ in range(rows)]
    for j in range(cols):
        den = 1
        for i in range(rows):
            den = math.lcm(den, int(sp.fraction(E[i, j])[1]))
        for i in range(rows):
            x = E[i, j] * den
            out[i][j] = int(x)
    return out


def _rank_mod(cols, P):
    """Rank mod P of the matrix with the given integer columns."""
    M = [[x % P for x in c] for c in cols]           # rows of the transpose
    rank = 0
    ncol = len(M[0]) if M else 0
    for c in range(ncol):
        piv = next((r for r in range(rank, len(M)) if M[r][c]), None)
        if piv is None:
            continue
        M[rank], M[piv] = M[piv], M[rank]
        inv = pow(M[rank][c], P - 2, P)
        pr = M[rank]
        for r in range(rank + 1, len(M)):
            f = M[r][c]
            if f:
                f = f * inv % P
                M[r] = [(a - f * b) % P for a, b in zip(M[r], pr)]
        rank += 1
        if rank == len(M):
            break
    return rank


def _primes_for(H):
    """Primes from the list whose product exceeds 2 H (None if the list is too short)."""
    out, prod = [], 1
    for P in _PRIMES:
        out.append(P); prod *= P
        if prod > 2 * H:
            return out
    return None


def _rank_at_most(cols, d, primes=None):
    """Exact test: the integer matrix with these columns has rank <= d over QQ.  primes: a
    list whose product exceeds twice a bound on |every (d+1)-minor| (else it is computed)."""
    if len(cols) <= d:
        return True
    if primes is None:
        norms = sorted((math.isqrt(sum(x * x for x in c)) + 1 for c in cols), reverse=True)
        primes = _primes_for(math.prod(norms[:d + 1]))
    if primes is not None:
        for P in primes:
            if _rank_mod(cols, P) > d:
                return False                  # rank over QQ >= rank mod P > d
        return True                           # every (d+1)-minor is 0 mod prod(primes), |minor| <= H
    # Hadamard bound beyond the prime list: decide exactly over QQ
    M = DomainMatrix([[ZZ(x) for x in r] for r in zip(*cols)], (len(cols[0]), len(cols)), ZZ)
    return M.convert_to(QQ).rank() <= d


def _simplex(v, k):
    """All alpha in N^v with |alpha| <= k."""
    if v == 0:
        yield ()
        return
    for a in range(k + 1):
        for rest in _simplex(v - 1, k - a):
            yield (a,) + rest


def reduce_bases(Ab, lengths, Bs, seed=0xE7):
    """Chains longest first.  Returns (lengths, reduced bases, removed row sets I_j, point) where
    the elimination of the removable vectors is checked exactly at the rational point (one
    theta_j per chain, on the free coordinates).  Raises ValueError if it is not possible."""
    Ad = _dm(Ab)
    order = sorted(range(len(lengths)), key=lambda j: -lengths[j])
    ls = [lengths[j] for j in order]
    Bs = [_dm(Bs[j]) for j in order]
    rnd = random.Random(seed)
    zs, red, removed, point = [], [], [], []
    for j, (k, B) in enumerate(zip(ls, Bs)):
        rem = []
        for l in range(j):
            v = zs[l]
            for i in range(ls[l] - k + 1):
                rem.append(v)
                v = Ad * v
        I = []
        if rem:
            W = _hstack(B.shape[0], rem)
            # coordinates of the removable vectors in the basis B (exact; must exist)
            sol = DomainMatrix.hstack(B, W).rref()[0]
            nb = B.shape[1]
            if any(x for x in sol.extract(list(range(nb, sol.shape[0])), list(range(sol.shape[1]))).to_list_flat()):
                raise ValueError('removable vectors are not in the start space')
            coef = sol.extract(list(range(nb)), list(range(nb, nb + W.shape[1])))   # nb x |rem|
            _, pc = coef.transpose().rref()            # rows of coef (coordinates) to eliminate
            Wc = _colbasis(coef)
            if len(pc) != Wc.shape[1]:
                raise ValueError('pivot selection failed')
            I = list(pc)
            blk = coef.extract(I, list(range(coef.shape[1])))
            if blk.rank() != len(I):
                raise ValueError('elimination block singular')
        free = [i for i in range(B.shape[1]) if i not in I]
        if not free:
            raise ValueError('no free coordinate')
        Br = B.extract(list(range(B.shape[0])), free)
        th = [1] + [rnd.randint(-9, 9) for _ in range(len(free) - 1)]
        z = Br * DomainMatrix([[QQ(x)] for x in th], (len(th), 1), QQ)
        zs.append(z); red.append(Br); removed.append(I); point.append(th)
    return ls, red, removed, point


def verify_e7(Ab, Cb, lengths, Bs, F, deadline=None, max_points=200000, removed=None, keep=None):
    """Check (a)-(d) for the rows of F (a DomainMatrix f x n, or nested rationals).
    Bs are the full bases of N_{k_j}.  With removed=None the coordinate reduction is derived
    (and checked exactly); removed=[] disables it; a given list is re-checked.
    keep: for each chain (longest first, as after the reduction) the list of column indices i
    (of A^i z_j) used in (d); None uses all.  Returns (True, info) or (False, reason)."""
    Ad, Cd = _dm(Ab), _dm(Cb)
    Fd = _dm(F)
    n = Ad.shape[0]
    f = Fd.shape[0]
    lengths = list(lengths)
    if removed == []:
        Bs = [_dm(B) for B in Bs]
    else:
        try:
            ls, Bred, rem, _ = reduce_bases(Ab, lengths, Bs)
        except ValueError as e:
            return False, f'reduction: {e}'
        if removed is not None and [list(r) for r in removed] != [list(r) for r in rem]:
            return False, 'reduction rows differ from the certificate'
        lengths, Bs, removed = ls, Bred, rem
    d, m = sum(lengths), len(lengths)
    if f == 0:
        return False, 'F is empty'
    if Fd.rank() != f:
        return False, 'rows of F are dependent'
    Fc = Fd.transpose()
    CA = Cd * Ad
    # (a) F in V
    if any(x for x in (Cd * Fc).to_list_flat()) or any(x for x in (CA * Fc).to_list_flat()):
        return False, '(a) F is not in ker [C; CA]'
    # (b) R0 in V for every theta: C A^i B_j = 0 for i < k_j
    for B, k in zip(Bs, lengths):
        X = B
        for i in range(k):
            if any(x for x in (Cd * X).to_list_flat()):
                return False, f'(b) C A^{i} B is not zero for a chain of length {k}'
            X = Ad * X
    dims = [B.shape[1] for B in Bs]
    if any(dk == 0 for dk in dims):
        return False, 'empty start space'
    keep = [list(range(k)) for k in lengths] if keep is None else [sorted(set(c)) for c in keep]
    if len(keep) != len(lengths) or any(i < 0 or i >= k for c, k in zip(keep, lengths) for i in c):
        return False, 'bad column selection'
    # (c) full rank at one rational point
    rnd = random.Random(20261129)
    th = [[1] + [rnd.randint(-7, 7) for _ in range(dk - 1)] for dk in dims]
    Z, _ = _chains(Ad, Bs, lengths, th)
    if DomainMatrix.hstack(Fc, Z).rank() != f + d:
        return False, '(c) [F | Z] is not of full rank at the test point'
    # (c') [F | Y] has full rank at the same point (so Q Y has full column rank generically)
    Zc = _cols(Z); pos = 0; sel = []
    for c, k in zip(keep, lengths):
        sel += [Zc[pos + i] for i in c]; pos += k
    dsel = len(sel)
    Y = _hstack(n, sel)
    if DomainMatrix.hstack(Fc, Y).rank() != f + dsel:
        return False, "(c') [F | Y] is not of full rank at the test point"
    # (d) U = col(Q A F); with R U = 0:  rank(R Q Y(theta)) <= |Y| - r_H on the lattice
    Q = Fc.transpose().nullspace()                          # rows q with q F = 0
    U = _colbasis(Q * Ad * Fc)
    rH = U.shape[1]
    RQ = U.transpose().nullspace() * Q if rH else Q          # rows annihilating U, times Q
    bound = dsel - rH
    e = bound + 1
    degs = [min(len(c), e) for c in keep]
    N = lattice_size(dims, degs)
    if N > max_points:
        return False, f'lattice of {N} points exceeds the limit {max_points}'
    G = []                                                  # G[j] = [R Q A^i B_j] (integer cols)
    for B, k, c in zip(Bs, lengths, keep):
        X, Gi = B, []
        for i in range(k):
            if i in c:
                Gi.append(_int_cols(RQ * X))
            X = Ad * X
        G.append(Gi)
    rows = RQ.shape[0]
    per_chain = [list(_simplex(dk - 1, g)) for dk, g in zip(dims, degs)]
    # one Hadamard bound for every lattice point: |theta_j|_2 <= sqrt(1 + deg_j^2)
    fro = lambda M: math.isqrt(sum(x * x for r in M for x in r)) + 1
    norms = sorted((fro(Gi) * (math.isqrt(1 + g * g) + 1) for Gis, g in zip(G, degs) for Gi in Gis),
                   reverse=True)
    primes = _primes_for(math.prod(norms[:e]))
    count = 0
    for alpha in itertools.product(*per_chain):
        cols = []
        for j, a in enumerate(alpha):
            t = (1,) + a
            for Gi in G[j]:
                cols.append([sum(Gi[r][c] * t[c] for c in range(len(t))) for r in range(rows)])
        cols = [c for c in cols if any(c)]
        if not _rank_at_most(cols, bound, primes):
            return False, f'(d) rank(R Q Y) exceeds |Y| - r_H at lattice point {alpha}'
        count += 1
        if deadline and count % 64 == 0 and time.time() > deadline:
            return False, 'time limit'
    return True, {'lattice_points': count, 'f': f, 'd': d, 'm': m, 'removed': removed, 'keep': keep,
                  'r_H': rH, 'minor_size': e,
                  'primes': len(primes) if primes else 0}


# ---- candidate F by modular computation (any error is caught by the exact checks) ----------
_CAND_PRIME = (1 << 127) - 1


def _m_rref(M, P):
    M = [r[:] for r in M]
    piv, rk = [], 0
    ncol = len(M[0]) if M else 0
    for c in range(ncol):
        pr = next((r for r in range(rk, len(M)) if M[r][c]), None)
        if pr is None:
            continue
        M[rk], M[pr] = M[pr], M[rk]
        inv = pow(M[rk][c], P - 2, P)
        M[rk] = [x * inv % P for x in M[rk]]
        for r in range(len(M)):
            if r != rk and M[r][c]:
                f = M[r][c]
                M[r] = [(a - f * b) % P for a, b in zip(M[r], M[rk])]
        piv.append(c); rk += 1
        if rk == len(M):
            break
    return M[:rk], piv


def _m_null(M, ncols, P):
    """Right null space of M (list of rows) as a list of vectors."""
    if not M:
        return [[1 if i == j else 0 for i in range(ncols)] for j in range(ncols)]
    R, piv = _m_rref(M, P)
    free = [c for c in range(ncols) if c not in piv]
    out = []
    for fc in free:
        v = [0] * ncols; v[fc] = 1
        for r, pc in enumerate(piv):
            v[pc] = (-R[r][fc]) % P
        out.append(v)
    return out


def _m_rank(vecs, P):
    return len(_m_rref(vecs, P)[1]) if vecs else 0


def _m_matvec(A, v, P):
    return [sum(a * x for a, x in zip(row, v)) % P for row in A]


def _to_mod(M, P):
    E = M.to_Matrix() if isinstance(M, DomainMatrix) else sp.Matrix(M)
    out = []
    for i in range(E.rows):
        row = []
        for j in range(E.cols):
            a, b = sp.fraction(sp.Rational(E[i, j]))
            row.append(int(a) * pow(int(b) % P, P - 2, P) % P)
        out.append(row)
    return out


def _extra_part_mod(Am, Cm, Bm, lengths, thetas, P):
    """Canonical extra part of R_inf mod P (rows, reduced echelon form) or None."""
    n = len(Am)
    Z, R0 = [], []
    for B, k, th in zip(Bm, lengths, thetas):
        v = [sum(B[i][j] * th[j] for j in range(len(th))) % P for i in range(n)]
        for i in range(k):
            Z.append(v)
            if i <= k - 2:
                R0.append(v)
            v = _m_matvec(Am, v, P)
    d = len(Z)
    if _m_rank(Z, P) != d:
        return None
    CA = [[sum(Cm[r][t] * Am[t][c] for t in range(n)) % P for c in range(n)] for r in range(len(Cm))]
    V = _m_null(Cm + CA, n, P)
    AV = [_m_matvec(Am, v, P) for v in V]
    Rb = V
    for _ in range(n + 2):
        cols = AV + [[(-x) % P for x in u] for u in Rb] + [[(-x) % P for x in u] for u in Z]
        Mx = [[cols[j][i] for j in range(len(cols))] for i in range(n)]
        N = _m_null(Mx, len(cols), P)
        new = [[sum(V[j][i] * w[j] for j in range(len(V))) % P for i in range(n)] for w in N]
        new = _m_rref(new, P)[0] if new else []
        done = len(new) == len(Rb)
        Rb = new
        if done or not Rb:
            break
    if not Rb:
        return []
    I = _m_rref(R0, P)[1] if R0 else []
    if I:
        Mi = [[Rb[j][i] for j in range(len(Rb))] for i in I]
        K = _m_null(Mi, len(Rb), P)
    else:
        K = [[1 if i == j else 0 for i in range(len(Rb))] for j in range(len(Rb))]
    X = [[sum(Rb[j][i] * w[j] for j in range(len(Rb))) % P for i in range(n)] for w in K]
    return _m_rref(X, P)[0] if X else []


def _m_intersect(F1, F2, P):
    n = len(F1[0]) if F1 else 0
    if not F1 or not F2:
        return []
    M = [[x for x in col] for col in zip(*(F1 + [[(-x) % P for x in r] for r in F2]))]
    N = _m_null(M, len(F1) + len(F2), P)
    X = [[sum(w[j] * F1[j][i] for j in range(len(F1))) % P for i in range(n)] for w in N]
    return _m_rref(X, P)[0] if X else []


def _ratrec(r, P):
    """Rational a/b = r mod P with |a|, |b| < sqrt(P/2), or None."""
    bound = math.isqrt(P // 2)
    r0, r1, s0, s1 = P, r % P, 0, 1
    while r1 > bound:
        qt = r0 // r1
        r0, r1, s0, s1 = r1, r0 - qt * r1, s1, s0 - qt * s1
    if s1 == 0 or abs(s1) > bound:
        return None
    return sp.Rational(r1, s1)


def select_columns(Ab, lengths, Bred, F, seed=5):
    """Greedy (mod P): drop chain columns while Q A F stays in the span of the others,
    largest lattice factor first.  Returns keep (column index lists per chain)."""
    P = _CAND_PRIME
    Am = _to_mod(_dm(Ab), P); Fm = _to_mod(F, P); n = len(Am)
    Q = _m_null(Fm, n, P)
    Bm = [_to_mod(B, P) for B in Bred]
    dims = [len(B[0]) for B in Bm]
    rnd = random.Random(seed)
    cols = {}
    for j, (B, k) in enumerate(zip(Bm, lengths)):
        t = [1] + [rnd.randrange(P) for _ in range(dims[j] - 1)]
        v = [sum(B[r][c] * t[c] for c in range(len(t))) % P for r in range(n)]
        for i in range(k):
            cols[(j, i)] = [sum(qq[r] * v[r] for r in range(n)) % P for qq in Q]
            v = _m_matvec(Am, v, P)
    H = [[sum(qq[r] * sum(Am[r][c] * f[c] for c in range(n)) for r in range(n)) % P for qq in Q]
         for f in Fm]
    def ok(keys):
        Y = [cols[k] for k in keys]
        return _m_rank(Y + H, P) == _m_rank(Y, P) == len(Y)
    keys = list(cols)
    rH = _m_rank(H, P) if H else 0
    if not ok(keys):
        return [list(range(k)) for k in lengths], rH
    changed = True
    while changed:
        changed = False
        cnt = {j: sum(1 for k in keys if k[0] == j) for j in range(len(lengths))}
        for j in sorted(range(len(lengths)), key=lambda j: -math.comb(dims[j] - 1 + cnt[j], cnt[j])):
            for key in sorted([k for k in keys if k[0] == j], key=lambda k: -k[1]):
                trial = [x for x in keys if x != key]
                if ok(trial):
                    keys, changed = trial, True
                    break
            if changed:
                break
    return [sorted(i for (jj, i) in keys if jj == j) for j in range(len(lengths))], rH


def candidate_F(Ab, Cb, lengths, Bs, seed, points=2, P=None):
    """Constant part of the extra space of R_inf, found mod a large prime at `points` random
    points and lifted by rational reconstruction.  DomainMatrix (rows) or None."""
    P = _CAND_PRIME
    Am, Cm = _to_mod(_dm(Ab), P), _to_mod(_dm(Cb), P)
    Bm = [_to_mod(B, P) for B in Bs]
    rnd = random.Random(seed)
    F = None
    for _ in range(points):
        th = [[1] + [rnd.randrange(P) for _ in range(len(B[0]) - 1)] for B in Bm]
        X = _extra_part_mod(Am, Cm, Bm, lengths, th, P)
        if X is None:
            continue
        F = X if F is None else _m_intersect(F, X, P)
        if not F:
            return None
    if not F:
        return None
    rows = []
    for r in F:
        row = [_ratrec(x, P) for x in r]
        if any(x is None for x in row):
            return 'RATREC'
        rows.append(row)
    return DomainMatrix.from_Matrix(sp.Matrix(rows)).convert_to(QQ)


def _rinf_mod(Am, Cm, Bm, lengths, th, P):
    """R_inf (rows, mod P) and the chain vectors Z at one point, or None if not admissible."""
    n = len(Am)
    Z = []
    for B, k, t in zip(Bm, lengths, th):
        v = [sum(B[i][j] * t[j] for j in range(len(t))) % P for i in range(n)]
        for _ in range(k):
            Z.append(v)
            v = _m_matvec(Am, v, P)
    if _m_rank(Z, P) != len(Z):
        return None
    CA = [[sum(Cm[r][t_] * Am[t_][c] for t_ in range(n)) % P for c in range(n)] for r in range(len(Cm))]
    V = _m_null(Cm + CA, n, P)
    AV = [_m_matvec(Am, v, P) for v in V]
    Rb = V
    for _ in range(n + 2):
        cols = AV + [[(-x) % P for x in u] for u in Rb] + [[(-x) % P for x in u] for u in Z]
        Mx = [[cols[j][i] for j in range(len(cols))] for i in range(n)]
        N = _m_null(Mx, len(cols), P)
        new = [[sum(V[j][i] * w[j] for j in range(len(V))) % P for i in range(n)] for w in N]
        new = _m_rref(new, P)[0] if new else []
        done = len(new) == len(Rb)
        Rb = new
        if done or not Rb:
            break
    return Rb, Z


def candidate_F_invariant(Ab, Cb, lengths, Bs, seed, points=3, P=None):
    """Largest constant F with A F in F + S(theta) at all sample points (mod P), started from the
    intersection of R_inf over the points, minus constant vectors lying in S; lifted by rational
    reconstruction.  For partitions whose R_inf also has a moving part (V1.1 investigation)."""
    P = P or _CAND_PRIME
    Am, Cm = _to_mod(_dm(Ab), P), _to_mod(_dm(Cb), P)
    Bm = [_to_mod(B, P) for B in Bs]
    n = len(Am)
    rnd = random.Random(seed)
    pts = []
    for _ in range(points):
        th = [[rnd.randrange(P) for _ in range(len(B[0]))] for B in Bm]
        r = _rinf_mod(Am, Cm, Bm, lengths, th, P)
        if r is None:
            return None
        pts.append(r)
    F = pts[0][0]
    for Rb, _ in pts[1:]:
        F = _m_intersect(F, Rb, P)
        if not F:
            return None
    for _ in range(n + 1):                       # F <- {f in F : A f in F + S_i for every point}
        G = F
        for _, Z in pts:
            if not G:
                return None
            AG = [_m_matvec(Am, f, P) for f in G]
            cols = AG + [[(-x) % P for x in u] for u in F] + [[(-x) % P for x in u] for u in Z]
            Mx = [[cols[j][i] for j in range(len(cols))] for i in range(n)]
            N = _m_null(Mx, len(cols), P)
            new = [[sum(G[j][i] * w[j] for j in range(len(G))) % P for i in range(n)] for w in N]
            G = _m_rref(new, P)[0] if new else []
        if len(G) == len(F):
            break
        F = G
    if not F:
        return None
    Z1 = pts[0][1]
    keep, base = [], _m_rank(Z1, P)
    for f in F:                                   # drop constant vectors lying in S
        if _m_rank(Z1 + keep + [f], P) > base + len(keep):
            keep.append(f)
    if not keep:
        return None
    keep = _m_rref(keep, P)[0]
    rows = []
    for r in keep:
        row = [_ratrec(x, P) for x in r]
        if any(x is None for x in row):
            return 'RATREC'
        rows.append(row)
    return DomainMatrix.from_Matrix(sp.Matrix(rows)).convert_to(QQ)


_RETRY_PRIMES = ((1 << 127) - 1, (1 << 521) - 1, (1 << 1279) - 1)


def _with_retry(fn, *args):
    """Run a candidate search; when rational reconstruction fails, retry with larger primes."""
    for P in _RETRY_PRIMES:
        F = fn(*args, P=P)
        if not (isinstance(F, str) and F == 'RATREC'):
            return F
    return None


last_reason = None     # why the latest e7_certificate call gave no certificate (diagnostics)


def _direct(Ab, Cb, q, lengths, spc, t_end, max_points):
    global last_reason
    lengths = list(lengths)
    Bs = [_dm(spc.basis(k)) for k in lengths]
    dims = [B.shape[1] for B in Bs]
    if any(dk == 0 for dk in dims):
        last_reason = 'empty start space'; return None
    use_reduction = None
    try:
        ls, Bred, _, _ = reduce_bases(Ab, lengths, Bs)
    except ValueError:
        ls, Bred, use_reduction = lengths, Bs, []
    F = _with_retry(candidate_F, Ab, Cb, lengths, Bs, 0xE7 + 131 * q)
    if F is None or F.shape[0] == 0:
        F = _with_retry(candidate_F_invariant, Ab, Cb, lengths, Bs, 0xE7 + 137 * q)
    if F is None or F.shape[0] == 0:
        last_reason = 'no constant part of R_inf found'; return None
    keep, rH = select_columns(Ab, ls, Bred, F)
    e = sum(len(c) for c in keep) - rH + 1
    N = lattice_size([B.shape[1] for B in Bred], [min(len(c), e) for c in keep])
    if N > max_points:
        last_reason = f'lattice of {N} points (limit {max_points})'; return None
    ok, info = verify_e7(Ab, Cb, lengths, Bs, F, deadline=t_end, max_points=max_points,
                         removed=use_reduction, keep=keep)
    if not ok:
        last_reason = info; return None
    return {'rule': 'E7_FIXED_INVARIANT', 'partition': sorted(lengths, reverse=True),
            'nu_lower_bound': F.shape[0], 'lattice_points': info['lattice_points'],
            'removed_rows': info['removed'], 'columns': info['keep'],
            'F': [[str(x) for x in row] for row in F.to_Matrix().tolist()]}


def e7_certificate(Ab, Cb, Lb, q, lengths, spc, seconds=60, max_points=200000, memo=None,
                   monotone=True):
    """Try rule E7 for one partition: directly, or through a sub-partition (monotonicity).
    Returns a certificate dict or None (see last_reason)."""
    global last_reason
    last_reason = None
    t_end = time.time() + seconds if seconds else None
    lengths = sorted(lengths, reverse=True)
    n0, p = Ab.rows if hasattr(Ab, 'rows') else Ab.shape[0], Cb.rows if hasattr(Cb, 'rows') else Cb.shape[0]
    d, m = sum(lengths), len(lengths)
    memo = {} if memo is None else memo

    def sub_cert(sub):
        key = tuple(sub)
        if key not in memo:
            memo[key] = _direct(Ab, Cb, n0 - p - sum(sub), sub, spc, t_end, max_points)
        return memo[key]

    c = sub_cert(lengths)
    if c is not None:
        return c
    reason = last_reason
    if monotone and m > 1:
        subs = {tuple(sorted((lengths[i] for i in keep), reverse=True))
                for r in range(m - 1, 0, -1) for keep in itertools.combinations(range(m), r)}
        for sub in sorted(subs, key=lambda s_: (-sum(s_), len(s_))):
            need = d - sum(sub)
            if t_end and time.time() > t_end:
                break
            sc = sub_cert(list(sub))
            if sc is not None and sc['nu_lower_bound'] > need:
                return {'rule': 'E7_MONOTONE', 'partition': lengths, 'sub': list(sub),
                        'q_sub': n0 - p - sum(sub), 'bound': sc['nu_lower_bound'] - need,
                        'sub_certificate': sc}
    last_reason = reason
    return None
