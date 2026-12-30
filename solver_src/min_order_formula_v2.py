"""FODC V2.0: exact minimum order by the greatest feasible chain-length profile.

Implements Section VIII of the paper
    T. Fernando, "Complete characterization of minimum-order functional observers from
    Darouach to Luenberger" (arXiv:2609.37992v3),
for arbitrary pole assignment, in the original state coordinates:

    q_min = n0 - p - (b_1 + ... + b_{rho0-1}),

where (b_1, b_2, ...) is the componentwise greatest feasible chain-length profile.  A
prefix (b_1, ..., b_{j-1}, k) is tested by the prefix criterion (Theorem 11 of the paper):

    (i)   rho_k >= j,
    (ii)  mu_k  >= j,
    (iii) if sigma_k = j: the coefficient matrix of a nonzero maximal minor of
          P_j(lambda) = [T(lambda) z_1 ... z_j] has rank one,

with T(lambda) = [U, (lambda I - A) V_c], U a basis of the unobservable subspace N_inf
and V = (U V_c) a basis of ker C ∩ ker CA.

Every decision is exact (rational arithmetic, exact ranks over number fields):
  * (i), (ii) and sigma_k are fixed ranks (Remark 8 of the paper; ranks at the roots of a
    minor polynomial are computed exactly in the number field of each irreducible factor);
  * (iii) is decided by an exact witness (accept) or by an exact pair of nonproportional
    coefficient vectors (reject); if neither is found quickly, the full coefficient matrix
    is formed and its rank computed exactly (deterministic fallback);
  * the final witness (21) is checked exactly at every complex frequency.
No decision is probabilistic.  Random numbers are used only to find witnesses and
nonproportional pairs, which are then verified exactly.

The certificate returned lists, for every candidate length tried and rejected, the exact
reason, so that an independent audit can recheck it (audit_certificates_v5_13_9).
"""
from __future__ import annotations

import itertools
import random
import time

import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy.polys.agca.extensions import FiniteExtension

QQ = sp.QQ
LAM = sp.Symbol('lam')


class FormulaError(Exception):
    """Raised when the formula computation cannot be completed (the caller falls back)."""


# --------------------------------------------------------------------------- exact linear algebra
def _dm(M):
    return DomainMatrix.from_Matrix(sp.Matrix(M)).convert_to(QQ)


def _rank(M):
    M = sp.Matrix(M)
    if M.rows == 0 or M.cols == 0:
        return 0
    return _dm(M).rank()


def _null(M, ncols=None):
    """Basis matrix (columns) of ker M over QQ."""
    M = sp.Matrix(M)
    n = M.cols if ncols is None else ncols
    if M.rows == 0:
        return sp.eye(n)
    N = _dm(M).nullspace()
    if N.shape[0] == 0:
        return sp.zeros(n, 0)
    return N.to_Matrix().T


def _vstack(*Ms):
    Ms = [sp.Matrix(m) for m in Ms if sp.Matrix(m).rows > 0]
    return sp.Matrix.vstack(*Ms) if Ms else sp.zeros(0, 0)


def _hstack(*Ms):
    Ms = [sp.Matrix(m) for m in Ms]
    rows = Ms[0].rows
    Ms = [m for m in Ms if m.cols > 0]
    return sp.Matrix.hstack(*Ms) if Ms else sp.zeros(rows, 0)


def _pivots(M):
    """Pivot column indices of rref(M) over QQ."""
    if sp.Matrix(M).cols == 0 or sp.Matrix(M).rows == 0:
        return []
    _, piv = _dm(M).rref()
    return list(piv)


def _det_q(M):
    """Exact determinant as a SymPy Rational."""
    M = sp.Matrix(M)
    if M.rows == 0:
        return sp.Integer(1)
    d = _dm(M).det()
    return QQ.to_sympy(d)


def _interp(points, values):
    """Polynomial in LAM through (points, values), exact."""
    return sp.Poly(sp.interpolate(list(zip(points, values)), LAM), LAM, domain=QQ) if len(points) > 1 \
        else sp.Poly(values[0], LAM, domain=QQ)


def _rank_over_factor_fe(H0, H1, g):
    """Exact rank of H0 + x H1 over the number field QQ[x]/(g), by elimination in SymPy's
    FiniteExtension (reference implementation; slow for factors of high degree)."""
    g = sp.Poly(g, LAM, domain=QQ)
    if g.degree() == 1:
        root = -g.all_coeffs()[1] / g.all_coeffs()[0]
        return _rank(H0 + root * H1)
    X = sp.Symbol('x_')
    K = FiniteExtension(sp.Poly(g.as_expr().subs(LAM, X), X, domain=QQ))
    xx = K.convert(X)
    n, m = H0.shape
    if n == 0 or m == 0:
        return 0
    rows = [[K.convert(H0[i, j]) + xx * K.convert(H1[i, j]) for j in range(m)] for i in range(n)]
    return DomainMatrix(rows, (n, m), K).rank()


_PRIMES = list(sp.primerange(1000003, 1003000))


def _gfp(M, p):
    """Rational matrix -> DomainMatrix over GF(p) (denominators prime to p)."""
    M = sp.Matrix(M)
    Fp = sp.GF(p)
    rows = []
    for i in range(M.rows):
        row = []
        for j in range(M.cols):
            x = sp.Rational(M[i, j])
            row.append(Fp(int(x.p) * pow(int(x.q), -1, p) % p))
        rows.append(row)
    return DomainMatrix(rows, M.shape, Fp)


def _rank_over_factor(H0, H1, g):
    """Exact rank of H(theta) = H0 + theta H1 at a root theta of the irreducible polynomial g,
    i.e. over the number field QQ(theta), without arithmetic in the number field.

    1. Lower bound: at a prime p for which g has a root a mod p, the rank r of H(a) over GF(p)
       satisfies rank H(theta) >= r, because the r x r minor on the pivot rows I and columns J
       is nonzero mod the prime ideal (p, theta - a); this is confirmed exactly by checking that
       d(lam) = det H_IJ(lam), computed over QQ by interpolation, is not divisible by g.
    2. Upper bound: rank H(theta) = r + rank of the Schur complement of H_IJ(theta), and that
       complement is zero exactly when g divides every entry of the polynomial matrix
       S(lam) = d(lam) (H_22 - H_21 H_IJ^{-1} H_12)(lam), computed over QQ by interpolation.
    If the upper-bound check fails (the reduction mod p lost rank), another prime is tried; the
    number-field elimination is the last resort.  The result is exact in every case."""
    g = sp.Poly(g, LAM, domain=QQ)
    n, m = H0.shape
    if n == 0 or m == 0:
        return 0
    if g.degree() == 1:
        root = -g.all_coeffs()[1] / g.all_coeffs()[0]
        return _rank(H0 + root * H1)
    gz = sp.Poly(g.clear_denoms()[1].as_expr(), LAM, domain=sp.ZZ).primitive()[1]
    den = sp.ilcm(*[sp.Rational(x).q for x in list(H0) + list(H1)] or [1])
    lam_cols = [j for j in range(m) if any(H1[i, j] != 0 for i in range(n))]
    tried = 0
    for p in _PRIMES:
        if tried >= 4:
            break
        if gz.LC() % p == 0 or den % p == 0:
            continue
        gp = sp.Poly(gz.as_expr(), LAM, modulus=p)
        roots = [(-f.all_coeffs()[1] * pow(int(f.all_coeffs()[0]), -1, p)) % p
                 for f, _ in gp.factor_list()[1] if f.degree() == 1]
        if not roots:
            continue
        tried += 1
        a = int(roots[0])
        Ha = _gfp(H0 + a * H1, p)
        _, J = Ha.rref()
        J = list(J)
        r = len(J)
        if r == 0:
            # H(a) = 0 mod p; the rank is 0 over QQ(theta) iff g divides every entry
            if all(sp.Poly(H0[i, j] + LAM * H1[i, j], LAM, domain=QQ).rem(g).is_zero
                   for i in range(n) for j in range(m)):
                return 0
            continue
        _, I = _gfp((H0 + a * H1)[:, J].T, p).rref()
        I = list(I)
        R2 = [i for i in range(n) if i not in I]
        C2 = [j for j in range(m) if j not in J]
        degd = sum(1 for j in J if j in lam_cols)
        degS = degd + 1
        npts = max(degd, degS) + 1
        pts, dvals, svals = [], [], []
        l = 0
        while len(pts) < npts:
            Hl = H0 + l * H1
            P = Hl.extract(I, J)
            dP = _dm(P)
            dl = QQ.to_sympy(dP.det())
            if dl != 0:
                pts.append(l)
                dvals.append(dl)
                if R2 and C2:
                    X = dP.lu_solve(_dm(Hl.extract(I, C2))).to_Matrix()
                    svals.append(dl * (Hl.extract(R2, C2) - Hl.extract(R2, J) * X))
            l += 1
            if l > 10 * npts + 50:
                raise FormulaError('could not find interpolation points')
        # all points with d(l) != 0 were used, so d is interpolated at npts points where it is
        # nonzero; d itself has degree <= degd < npts, so the interpolation is exact
        dpoly = _interp(pts[:degd + 1], dvals[:degd + 1]) if degd > 0 else sp.Poly(dvals[0], LAM, domain=QQ)
        if dpoly.rem(g).is_zero:
            continue                                   # minor vanishes at theta: try another prime
        if not (R2 and C2):
            return r
        Vinv = _dm(sp.Matrix(npts, npts, lambda i, j: sp.Integer(pts[i]) ** j)).inv().to_Matrix()
        zero = True
        for ii in range(len(R2)):
            for jj in range(len(C2)):
                vals = sp.Matrix([sv[ii, jj] for sv in svals])
                coeffs = Vinv * vals
                poly = sp.Poly(list(reversed(list(coeffs))), LAM, domain=QQ)
                if not poly.rem(g).is_zero:
                    zero = False
                    break
            if not zero:
                break
        if zero:
            return r
    return _rank_over_factor_fe(H0, H1, g)


def _pencil_min_rank(H0, H1, nlam, rng, compressions=3):
    """For the pencil H(lam) = H0 + lam H1 whose entries have degree <= nlam in lam (only nlam
    columns depend on lam), return (normal rank s, min rank over C, certificate of the minimum).

    The minimum is exact: rank H(lam) < s exactly where every s x s minor vanishes, hence only at
    common roots of the determinants of random s x s compressions; the rank at each irreducible
    factor of their gcd is computed exactly in its number field."""
    n, m = H0.shape
    if n == 0 or m == 0:
        return 0, 0, None
    pts = list(range(nlam + 1))
    s = max(_rank(H0 + l * H1) for l in pts)
    if s == 0:
        return 0, 0, None
    G = None
    nonzero = 0
    for _ in range(compressions + 8):
        if nonzero >= compressions:
            break
        # (a compression is singular only by bad luck: retry with fresh random matrices)
        R = sp.Matrix(s, n, lambda i, j: rng.randint(-1000, 1000))
        Q = sp.Matrix(m, s, lambda i, j: rng.randint(-1000, 1000))
        # degree in lam of det(R H Q) is at most s, but only nlam columns of H depend on lam;
        # after the right compression all columns may depend on lam, so interpolate at s+1 points
        dp = list(range(s + 1))
        dR, dQ = _dm(R), _dm(Q)
        K0 = dR.matmul(_dm(H0)).matmul(dQ)
        K1 = dR.matmul(_dm(H1)).matmul(dQ)
        vals = [QQ.to_sympy((K0 + K1 * QQ(l)).det()) for l in dp]
        f = _interp(dp, vals)
        if f.is_zero:
            continue
        nonzero += 1
        G = f if G is None else sp.gcd(G, f)
        if G.degree() == 0:
            return s, s, None
    if G is None:
        raise FormulaError('could not form a nonzero compressed minor')
    best, cert = s, None
    for fac, _mult in sp.factor_list(G.as_expr(), LAM)[1]:
        fp = sp.Poly(fac, LAM, domain=QQ)
        if fp.degree() < 1:
            continue
        rk = _rank_over_factor(H0, H1, fp)
        if rk < best:
            best, cert = rk, {'factor': str(fp.as_expr()), 'rank': int(rk)}
    return s, best, cert


# --------------------------------------------------------------------------- the formula
class MinOrderFormula:
    def __init__(self, A, C, L, seed=2026):
        A, C, L = (sp.Matrix(X) for X in (A, C, L))
        self.A, self.C, self.L = A, C, L
        self.n, self.p, self.r = A.rows, C.rows, L.rows
        self.rng = random.Random(seed)
        OC = _vstack(*[C * A ** k for k in range(self.n)])
        self.n0 = _rank(OC)
        if _rank(_vstack(OC, L)) != self.n0:
            raise FormulaError('not functionally observable')
        self.U = _null(OC, self.n)                               # basis of N_inf
        V0 = _null(_vstack(C, C * A), self.n)                    # basis of ker C ∩ ker CA
        # V = (U Vc): complete U by columns of V0
        piv = _pivots(_hstack(self.U, V0))
        k0 = self.U.cols
        self.Vc = _hstack(*[V0[:, j - k0] for j in piv if j >= k0]) if any(j >= k0 for j in piv) \
            else sp.zeros(self.n, 0)
        self.rho0 = _rank(_vstack(C, C * A)) - self.p
        self.rV = self.U.cols + self.Vc.cols
        self.v = self.Vc.cols
        assert self.rV == self.n - self.p - self.rho0
        # T(lam) = T0 + lam T1
        self.T0 = _hstack(self.U, -A * self.Vc)
        self.T1 = _hstack(sp.zeros(self.n, self.U.cols), self.Vc)
        # chain data
        M = _vstack(C, L)
        self.B, self.rho = {}, {}
        Mk = sp.zeros(0, self.n)
        k = 1
        while True:
            Mk = _vstack(Mk, M * A ** (k - 1))
            Bk = _null(Mk, self.n)
            rk = _rank(_vstack(Mk, C * A ** k)) - _rank(Mk)
            self.B[k], self.rho[k] = Bk, rk
            if rk == 0 or k >= self.n:
                break
            k += 1
        self.b0 = max([kk for kk, v in self.rho.items() if v > 0] or [0])
        self.q0 = self.n0 - self.p - sum(self.rho.values())
        self.qLB = self.n0 - self.p - sum(min(self.rho0 - 1, v) for v in self.rho.values())
        self._sm = {}

    # ----- spectral ranks of H_k(lam) = [T(lam) B_k]
    def sigma_mu(self, k):
        if k not in self._sm:
            H0 = _hstack(self.T0, self.B[k])
            H1 = _hstack(self.T1, sp.zeros(self.n, self.B[k].cols))
            s, mn, cert = _pencil_min_rank(H0, H1, self.v, self.rng)
            self._sm[k] = (s - self.rV, mn - self.rV, cert)
        return self._sm[k]

    # ----- exact test: [T(lam) Y] has full column rank at every complex lam
    def full_rank_all_lambda(self, Y):
        Y = sp.Matrix(Y)
        N = self.rV + Y.cols
        H0, H1 = _hstack(self.T0, Y), _hstack(self.T1, sp.zeros(self.n, Y.cols))
        if N > self.n:
            return False
        s, mn, _ = _pencil_min_rank(H0, H1, self.v, self.rng)
        return s == N and mn == N

    def _starts(self, ks, height):
        return [self.B[k] * sp.Matrix([self.rng.randint(-height, height) for _ in range(self.B[k].cols)])
                for k in ks]

    def _exits_independent(self, ks, starts):
        if not starts:
            return True
        E = _hstack(*[self.C * self.A ** k * z for k, z in zip(ks, starts)])
        return _rank(E) == len(starts)

    def witness(self, ks, tries=4, height=20):
        """Random integer starts verified exactly: exits independent and (21) for all lambda."""
        for _ in range(tries):
            st = self._starts(ks, height)
            if self._exits_independent(ks, st) and self.full_rank_all_lambda(_hstack(*st)):
                return st
        return None

    # ----- condition (iii) at a saturated position
    def _chart(self, ks):
        """Rows I of a maximal minor of P_j that is not identically zero (from a random point)."""
        for _ in range(8):
            lam = self.rng.randint(2, 97)
            st = self._starts(ks, 9)
            P = _hstack(self.T0 + lam * self.T1, *st)
            I = _pivots(P.T)
            if len(I) == self.rV + len(ks):
                return I
        return None

    def _minor(self, I, lam, starts):
        P = _hstack(self.T0 + lam * self.T1, *starts)
        return _det_q(P.extract(I, list(range(P.cols))))

    def nonproportional_pair(self, ks, tries=6):
        I = self._chart(ks)
        if I is None:
            return None
        for _ in range(tries):
            l1, l2 = self.rng.randint(101, 997), self.rng.randint(1001, 9973)
            ca = [sp.Matrix([self.rng.randint(-9, 9) for _ in range(self.B[k].cols)]) for k in ks]
            cb = [sp.Matrix([self.rng.randint(-9, 9) for _ in range(self.B[k].cols)]) for k in ks]
            a = [self.B[k] * c for k, c in zip(ks, ca)]
            b = [self.B[k] * c for k, c in zip(ks, cb)]
            if self._minor(I, l1, a) * self._minor(I, l2, b) - self._minor(I, l1, b) * self._minor(I, l2, a) != 0:
                return {'rows': I, 'lambdas': [l1, l2],
                        'theta_a': [[int(x) for x in c] for c in ca],
                        'theta_b': [[int(x) for x in c] for c in cb]}
        return None

    def coefficient_rank_one(self, ks, column_limit=200000):
        """Deterministic: form the full coefficient matrix on one nonzero chart (columns indexed by
        one basis vector of each N_{k_i}, rows by v+1 evaluation points) and test rank one."""
        I = self._chart(ks)
        if I is None:
            raise FormulaError('no nonzero chart for the coefficient test')
        dims = [self.B[k].cols for k in ks]
        ncol = 1
        for d in dims:
            ncol *= d
        if ncol > column_limit:
            raise FormulaError(f'coefficient matrix too large ({ncol} columns)')
        pts = list(range(self.v + 1))
        ref = None
        for alpha in itertools.product(*[range(d) for d in dims]):
            st = [self.B[k][:, a] for k, a in zip(ks, alpha)]
            col = [self._minor(I, l, st) for l in pts]
            if all(c == 0 for c in col):
                continue
            if ref is None:
                ref = (alpha, col)
                continue
            a0, rc = ref
            h = next(i for i, c in enumerate(rc) if c != 0)
            for i in range(len(pts)):
                if rc[h] * col[i] - col[h] * rc[i] != 0:
                    e = lambda al: [[1 if t == a else 0 for t in range(d)] for a, d in zip(al, dims)]
                    return False, {'rows': I, 'lambdas': [pts[h], pts[i]], 'theta_a': e(a0), 'theta_b': e(alpha)}
        return True, None

    # ----- the prefix criterion at position j = len(ks)
    def test_prefix(self, ks):
        j, k = len(ks), ks[-1]
        if self.rho.get(k, 0) < j:
            return False, {'reason': 'EXITS', 'rho_k': self.rho.get(k, 0)}
        sig, mu, mucert = self.sigma_mu(k)
        if mu < j:
            return False, {'reason': 'SPECTRAL_RANK', 'mu_k': mu, 'at': mucert}
        if sig > j:
            return True, {'reason': 'NONSATURATED', 'sigma_k': sig, 'mu_k': mu}
        # saturated: condition (iii)
        for _ in range(3):
            w = self.witness(ks, tries=1)
            if w is not None:
                return True, {'reason': 'SATURATED_WITNESS', 'sigma_k': sig}
            pair = self.nonproportional_pair(ks, tries=2)
            if pair is not None:
                return False, {'reason': 'COEFFICIENT_RANK', 'sigma_k': sig, 'pair': pair}
        ok, pair = self.coefficient_rank_one(ks)
        if ok:
            return True, {'reason': 'SATURATED_RANK_ONE', 'sigma_k': sig}
        return False, {'reason': 'COEFFICIENT_RANK', 'sigma_k': sig, 'pair': pair}

    # ----- greatest profile, minimum order and witness
    def solve(self, time_limit=None):
        t0 = time.time()
        b, decisions = [], []
        kmax = self.b0
        for j in range(1, max(self.rho0, 1)):
            bj = 0
            for k in range(kmax, 0, -1):
                if time_limit is not None and time.time() - t0 > time_limit:
                    raise FormulaError('time limit')
                ok, info = self.test_prefix(tuple(b) + (k,))
                decisions.append({'prefix': list(b) + [k], 'feasible': bool(ok), **info})
                if ok:
                    bj = k
                    break
            if bj == 0:
                break
            b.append(bj)
            kmax = bj
        qmin = self.n0 - self.p - sum(b)
        # final witness (21) for the greatest profile, then Z* = (U, chains)
        starts = []
        if b:
            starts = None
            height = 20
            for _round in range(10):
                if time_limit is not None and time.time() - t0 > time_limit:
                    raise FormulaError('time limit while constructing the witness')
                starts = self.witness(tuple(b), tries=4, height=height)
                if starts is not None:
                    break
                height *= 2
            if starts is None:
                raise FormulaError('no exact witness found for the greatest profile')
        chains = []
        for k, z in zip(b, starts):
            w = z
            for _ in range(k):
                chains.append(w)
                w = self.A * w
        Zstar = _hstack(self.U, *chains)
        if _rank(Zstar) != self.n - self.p - qmin:
            raise FormulaError('witness rank mismatch')
        return {'status': 'DECIDED', 'q_min': int(qmin), 'profile': [int(x) for x in b],
                'n0': int(self.n0), 'p': int(self.p), 'rho0': int(self.rho0),
                'rho': {int(k): int(v) for k, v in self.rho.items()},
                'q0': int(self.q0), 'q_LB': int(self.qLB), 'rV': int(self.rV), 'v': int(self.v),
                'decisions': decisions, 'Z': Zstar,
                'starts': [[str(x) for x in z] for z in starts],
                'seconds': round(time.time() - t0, 2)}


def minimum_order(A, C, L, time_limit=None, seed=2026):
    """Convenience wrapper: exact q_min, greatest profile, decisions and witness Z*."""
    return MinOrderFormula(A, C, L, seed=seed).solve(time_limit=time_limit)


def recheck_certificate(A, C, L, cert):
    """Independent recheck of a formula certificate from A, C, L (used by the audit):
    recompute the chain data, and re-verify every rejection exactly from its stored evidence.
    Acceptances need no recheck here: the witness at q_min is audited separately, and every
    prefix of a feasible profile is feasible.  Returns (ok, reason)."""
    F = MinOrderFormula(A, C, L, seed=7)
    if F.n0 != cert['n0'] or F.rho0 != cert['rho0'] or F.p != cert['p']:
        return False, 'chain data mismatch'
    b = cert['profile']
    if cert['q_min'] != F.n0 - F.p - sum(b):
        return False, 'q_min does not equal n0 - p - sum(b)'
    rej = {tuple(d['prefix']): d for d in cert['decisions'] if not d['feasible']}
    # every candidate the recursion must have rejected: at position j, all k with b_j < k <= b_{j-1}
    prev = F.b0
    for j in range(1, max(F.rho0, 1)):
        bj = b[j - 1] if j - 1 < len(b) else 0
        if bj > prev:
            return False, 'profile is not nonincreasing or exceeds the longest exit length'
        for k in range(prev, bj, -1):
            pre = tuple(b[:j - 1]) + (k,)
            d = rej.get(pre)
            if d is None:
                return False, f'no rejection recorded for prefix {list(pre)}'
            reason = d['reason']
            if reason == 'EXITS':
                if not F.rho.get(k, 0) < j:
                    return False, f'prefix {list(pre)}: rho_k >= j'
            elif reason == 'SPECTRAL_RANK':
                at = d.get('at')
                H0 = _hstack(F.T0, F.B[k]); H1 = _hstack(F.T1, sp.zeros(F.n, F.B[k].cols))
                if at is None:
                    rk = max(_rank(H0 + l * H1) for l in range(F.v + 1))      # normal rank
                else:
                    rk = _rank_over_factor(H0, H1, sp.sympify(at['factor'], locals={'lam': LAM}))
                if not rk - F.rV < j:
                    return False, f'prefix {list(pre)}: rank at the stated frequency is not deficient'
            elif reason == 'COEFFICIENT_RANK':
                sig = F.sigma_mu(k)[0]
                if sig != j:
                    return False, f'prefix {list(pre)}: position not saturated'
                pr = d['pair']; I = pr['rows']; l1, l2 = pr['lambdas']
                a = [F.B[kk] * sp.Matrix(c) for kk, c in zip(pre, pr['theta_a'])]
                bb = [F.B[kk] * sp.Matrix(c) for kk, c in zip(pre, pr['theta_b'])]
                val = F._minor(I, l1, a) * F._minor(I, l2, bb) - F._minor(I, l1, bb) * F._minor(I, l2, a)
                if val == 0:
                    return False, f'prefix {list(pre)}: stated coefficient vectors are proportional'
            else:
                return False, f'prefix {list(pre)}: unknown rejection reason {reason}'
        if bj == 0:
            break
        prev = bj
    return True, 'every rejection rechecked exactly; q_min = n0 - p - sum(b)'
