"""V2.0.0: optional acceleration of exact rational linear algebra with python-flint.

When python-flint is installed, three exact operations over QQ and ZZ are computed with FLINT instead
of SymPy's pure-Python code: DomainMatrix.rref (and so Matrix.rref and Matrix.nullspace), matrix
products, characteristic polynomials, inverses and determinants.  Each result is mathematically unique (reduced row
echelon form, product, characteristic polynomial), so the results are identical; only the speed
changes.  Without python-flint nothing is patched and SymPy is used as before.

Call enable() once, early.  FODC_NO_FLINT=1 in the environment disables it.
"""
import os

_ENABLED = False
MIN_ENTRIES = 64          # small matrices stay in SymPy (conversion would cost more than it saves)


def _num_den(x):
    try:
        return int(x.numerator), int(x.denominator)
    except AttributeError:
        return int(x.p), int(x.q)


def enable():
    global _ENABLED
    if _ENABLED or os.environ.get('FODC_NO_FLINT'):
        return _ENABLED
    try:
        from flint import fmpq_mat, fmpq
        from sympy.polys.matrices import DomainMatrix
        from sympy import QQ, ZZ
    except Exception:                                   # python-flint not available
        return False
    orig_rref, orig_rref_den = DomainMatrix.rref, DomainMatrix.rref_den

    def _flint_rref(M):
        """(list of rows of (p, q), pivots) for the rational rref of M."""
        m, n = M.shape
        vals = []
        for row in M.to_list():
            for x in row:
                p, q = _num_den(x)
                vals.append(fmpq(p, q))
        R, rank = fmpq_mat(m, n, vals).rref()
        pivots, c = [], 0
        for i in range(rank):
            while R[i, c] == 0:
                c += 1
            pivots.append(c)
            c += 1
        rows = [[(int(R[i, j].p), int(R[i, j].q)) for j in range(n)] for i in range(m)]
        return rows, tuple(pivots)

    def _usable(M):
        m, n = M.shape
        return M.domain in (QQ, ZZ) and m * n >= MIN_ENTRIES

    def _wrap(M, rows):
        out = DomainMatrix(rows, M.shape, M.domain)
        return out.to_sparse() if M.rep.fmt == 'sparse' else out

    def rref(self, *, method='auto'):
        if not _usable(self) or self.domain != QQ:
            return orig_rref(self, method=method)
        rows, piv = _flint_rref(self)
        K = self.domain
        return _wrap(self, [[K(p, q) for p, q in r] for r in rows]), piv

    def rref_den(self, *, method='auto', keep_domain=True):
        if not _usable(self) or not keep_domain:
            return orig_rref_den(self, method=method, keep_domain=keep_domain)
        rows, piv = _flint_rref(self)
        den = 1
        for r in rows:
            for _, q in r:
                if q != 1:
                    den = den * q // __import__('math').gcd(den, q)
        K = self.domain
        Rd = [[K(p * (den // q)) for p, q in r] for r in rows]
        return _wrap(self, Rd), K(den), piv

    orig_matmul = DomainMatrix.matmul
    from flint import fmpz_mat

    def matmul(A, B):
        m, k = A.shape
        k2, n = B.shape
        if (A.domain != B.domain or A.domain not in (QQ, ZZ) or k != k2 or m * k * n < 4096):
            return orig_matmul(A, B)
        K = A.domain
        if K == ZZ:
            FA = fmpz_mat(m, k, [int(x) for r in A.to_list() for x in r])
            FB = fmpz_mat(k, n, [int(x) for r in B.to_list() for x in r])
            P = FA * FB
            rows = [[K(int(P[i, j])) for j in range(n)] for i in range(m)]
        else:
            FA = fmpq_mat(m, k, [fmpq(*_num_den(x)) for r in A.to_list() for x in r])
            FB = fmpq_mat(k, n, [fmpq(*_num_den(x)) for r in B.to_list() for x in r])
            P = FA * FB
            rows = [[K(int(P[i, j].p), int(P[i, j].q)) for j in range(n)] for i in range(m)]
        out = DomainMatrix(rows, (m, n), K)
        return out.to_sparse() if A.rep.fmt == 'sparse' else out

    DomainMatrix.rref = rref
    # rref_den is not replaced: its denominator (and so the scaling of DomainMatrix.nullspace bases,
    # which the design depends on) is specific to SymPy's fraction-free algorithm.
    DomainMatrix.matmul = matmul

    orig_charpoly = DomainMatrix.charpoly

    def charpoly(self):
        m, n = self.shape
        if self.domain not in (QQ, ZZ) or m != n or m < 6:
            return orig_charpoly(self)
        K = self.domain
        F = fmpq_mat(m, n, [fmpq(*_num_den(x)) for r in self.to_list() for x in r])
        c = F.charpoly().coeffs()                       # low to high
        c = list(c) + [fmpq(0)] * (m + 1 - len(c))
        out = []
        for x in reversed(c[:m + 1]):
            p, q = int(x.p), int(x.q)
            out.append(K(p, q) if K == QQ else K(p))
        return out

    DomainMatrix.charpoly = charpoly

    orig_inv, orig_det = DomainMatrix.inv, DomainMatrix.det

    def _to_fmpq(M):
        m, n = M.shape
        return fmpq_mat(m, n, [fmpq(*_num_den(x)) for r in M.to_list() for x in r])

    def inv(self):
        m, n = self.shape
        if self.domain != QQ or m != n or m * n < MIN_ENTRIES:
            return orig_inv(self)
        F = _to_fmpq(self)
        if F.det() == 0:
            return orig_inv(self)                      # let SymPy raise its usual error
        G = F.inv()
        K = self.domain
        out = DomainMatrix([[K(int(G[i, j].p), int(G[i, j].q)) for j in range(n)] for i in range(m)], (m, n), K)
        return out.to_sparse() if self.rep.fmt == 'sparse' else out

    def det(self):
        m, n = self.shape
        if self.domain not in (QQ, ZZ) or m != n or m * n < MIN_ENTRIES:
            return orig_det(self)
        d = _to_fmpq(self).det()
        p, q = int(d.p), int(d.q)
        return self.domain(p, q) if self.domain == QQ else self.domain(p)

    DomainMatrix.inv = inv
    DomainMatrix.det = det
    _ENABLED = True
    return True
