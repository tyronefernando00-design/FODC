"""V5.24 (experimental): Krylov-chain witness search for unresolved observer orders.

A witness at order q is a subspace S = span(Z), dim d = n - p - q, with S in ker C and ker L,
for which the independent checker accepts conditions (A) and (S).  Condition (A) is equivalent to

        A S  intersect  ker C   is contained in   S,

and such subspaces are built from Krylov chains  z, Az, ..., A^(k-1) z  whose vectors all lie in
ker C and ker L (at most p chains, total length d).  For chain lengths k_1..k_m the starting
vectors range over the linear spaces  N_k = ker [M; MA; ...; MA^(k-1)],  M = [C; L].  The
remaining requirements (independence, condition (S)) are open conditions, so a random rational
choice succeeds with probability 1 whenever any choice does.

SOUNDNESS: every witness returned has passed audit_certificates_v5_13_9.independent_witness_check
(exact arithmetic), so a returned witness PROVES feasibility of that order.  A failed search proves
nothing: it is a heuristic upper-bound tool, not an infeasibility test.
"""
from __future__ import annotations

import random
import time

import sympy as sp

from audit_certificates_v5_13_9 import independent_witness_check


def partitions(d, maxparts, maxpart=None):
    """Partitions of d into at most maxparts positive parts (non-increasing)."""
    if maxpart is None:
        maxpart = d
    if d == 0:
        yield ()
        return
    if maxparts == 0:
        return
    for first in range(min(d, maxpart), 0, -1):
        for rest in partitions(d - first, maxparts - 1, first):
            yield (first,) + rest


class ChainSpaces:
    """Caches N_k = ker [M; MA; ...; MA^(k-1)] for M = [C; L] (DomainMatrix over QQ; the
    blocks M A^j are built incrementally and the stack is kept in reduced echelon form)."""

    def __init__(self, A, C, L):
        from sympy.polys.matrices import DomainMatrix
        from sympy import QQ
        self._DM, self._QQ = DomainMatrix, QQ
        self.A, self.C, self.L = sp.Matrix(A), sp.Matrix(C), sp.Matrix(L)
        self.M = sp.Matrix.vstack(self.C, self.L)
        self.Ad = DomainMatrix.from_Matrix(self.A).convert_to(QQ)
        self._B = {}                                   # k -> DomainMatrix (n x dim) basis, columns
        self._basis = {}
        self._Bk(1)

    def _null_cols(self, X):
        """Basis of the right null space of X as the columns of an n x m DomainMatrix."""
        n = X.shape[1]
        if X.shape[0] == 0:
            return self._DM.eye(n, self._QQ)
        N = X.nullspace()                              # rows are basis vectors
        if N.shape[0] == 0:
            return self._DM.zeros((n, 0), self._QQ)
        return N.transpose()

    def _Bk(self, k):
        """N_k = ker [M; MA; ...; MA^(k-1)].  The block M A^j is built as (M A^(j-1)) A and the
        stacked rows are kept in reduced echelon form, so fractions stay small."""
        if not hasattr(self, '_rows'):
            Md = self._DM.from_Matrix(self.M).convert_to(self._QQ)
            self._block = Md                                  # M A^(j-1) for the current j
            self._rows = self._echelon(Md)                    # rref of [M; ...; M A^(j-1)]
            self._j = 1
        while self._j < k:
            self._block = self._block * self.Ad
            stacked = self._DM.vstack(self._rows, self._block) if self._rows.shape[0] else self._block
            self._rows = self._echelon(stacked)
            self._j += 1
            self._B[self._j] = self._null_cols(self._rows)
        if k not in self._B:
            self._B[k] = self._null_cols(self._rows)
        return self._B[k]

    def _echelon(self, X):
        R, piv = X.rref()
        return R[:len(piv), :] if len(piv) else self._DM.zeros((0, X.shape[1]), self._QQ)

    def invariant(self):
        """Largest A-invariant subspace inside ker C and ker L (the 'chain that never ends')."""
        if 'inf' not in self._basis:
            k = 1
            while True:
                a, b = self._Bk(k).shape[1], self._Bk(k + 1).shape[1]
                if a == b or b == 0:
                    break
                k += 1
            Bi = self._Bk(k + 1)
            self._basis['inf'] = Bi.to_Matrix() if Bi.shape[1] else sp.zeros(self.A.rows, 0)
        return self._basis['inf']

    def basis(self, k):
        if k not in self._basis:
            Bk = self._Bk(k)
            self._basis[k] = Bk.to_Matrix() if Bk.shape[1] else sp.zeros(self.A.rows, 0)
        return self._basis[k]


_P61 = (1 << 61) - 1


def _rank_modp(M, p=_P61):
    """Rank of a rational matrix modulo the prime p after clearing column denominators.
    For an integer matrix the rank mod p never exceeds the rank over Q, so a result equal to
    the number of columns proves full column rank exactly.  Never forms large fractions."""
    from math import lcm
    from sympy import Rational
    rows, cols = M.shape
    if rows == 0 or cols == 0:
        return 0
    cols_int = []
    for j in range(cols):
        col = [Rational(M[i, j]) for i in range(rows)]
        den = 1
        for x in col:
            den = lcm(den, int(x.q))
        cols_int.append([int(x.p) * (den // int(x.q)) % p for x in col])
    # Gaussian elimination mod p on the transpose (one row per column of M)
    R = cols_int
    rank, ncol = 0, rows
    for c in range(ncol):
        piv = next((i for i in range(rank, len(R)) if R[i][c]), None)
        if piv is None:
            continue
        R[rank], R[piv] = R[piv], R[rank]
        inv = pow(R[rank][c], p - 2, p)
        pr = [(v * inv) % p for v in R[rank]]
        R[rank] = pr
        for i in range(len(R)):
            if i != rank and R[i][c]:
                f = R[i][c]
                R[i] = [(a - f * b) % p for a, b in zip(R[i], pr)]
        rank += 1
        if rank == len(R):
            break
    return rank


def chain_matrix(A, starts, lengths):
    cols = []
    for z, k in zip(starts, lengths):
        v = z
        for _ in range(k):
            cols.append(v)
            v = A * v
    return sp.Matrix.hstack(*cols) if cols else sp.zeros(A.rows, 0)


def search_order(A, C, L, q, *, draws=3, seed=0, time_limit=None, spaces=None, log=None):
    """Try to find an exact chain witness at order q.  Returns (Z, info) or (None, info)."""
    A, C, L = sp.Matrix(A), sp.Matrix(C), sp.Matrix(L)
    n, p = A.rows, C.rows
    d = n - p - q
    info = {'q': q, 'd': d, 'tried': 0, 'partitions': 0}
    if d < 0:
        return None, dict(info, reason='order above n - p')
    if d == 0:
        Z = sp.zeros(n, 0)
        res = independent_witness_check(A, C, L, Z, q)
        return (Z, dict(info, check=res)) if res.get('status') == 'PASS' else (None, dict(info, check=res))
    spaces = spaces or ChainSpaces(A, C, L)
    rng = random.Random(seed * 1000003 + q)
    t0 = time.time()
    Ninf = spaces.invariant()
    variants = [(Ninf, d - Ninf.cols)] if 0 < Ninf.cols <= d else []
    variants.append((sp.zeros(n, 0), d))
    for inv, dchain in variants:
        Z, inf2 = _search_chains(A, C, L, q, d, inv, dchain, spaces, rng, draws, t0, time_limit, info, log)
        if Z is not None or inf2.get('reason') == 'time limit':
            return Z, inf2
    return None, dict(info, reason='no chain witness found')


def _search_chains(A, C, L, q, d, inv, dchain, spaces, rng, draws, t0, time_limit, info, log):
    p = C.rows
    if dchain == 0:
        Z = inv
        if _rank_modp(Z) == d:
            res = independent_witness_check(A, C, L, Z, q)
            if res.get('status') == 'PASS':
                return Z, dict(info, lengths=[], invariant_dim=inv.cols, check=res)
        return None, dict(info, reason='no chain witness found')
    for lengths in partitions(dchain, min(p, dchain)):
        info['partitions'] += 1
        bases = [spaces.basis(k) for k in lengths]
        # dimension pre-check: chains of equal length share one start space
        if any(B.cols == 0 for B in bases):
            continue
        need = {}
        for k, B in zip(lengths, bases):
            need[k] = need.get(k, 0) + 1
            if need[k] > B.cols:
                break
        else:
            for _ in range(draws):
                if time_limit is not None and time.time() - t0 > time_limit:
                    return None, dict(info, reason='time limit')
                info['tried'] += 1
                starts = [B * sp.Matrix([rng.randint(-3, 3) or 1 for _ in range(B.cols)]) for B in bases]
                # cheap exact pre-filter: the chain exits A^k z must have independent C-parts,
                # otherwise a combination of exits lies in ker C outside S and (A) fails
                exits = sp.Matrix.hstack(*[C * (A ** k) * z for z, k in zip(starts, lengths)])
                if _rank_modp(exits) < len(lengths):
                    continue
                Z = sp.Matrix.hstack(inv, chain_matrix(A, starts, lengths))
                if _rank_modp(Z) != d:
                    continue
                res = independent_witness_check(A, C, L, Z, q)
                if res.get('status') == 'PASS':
                    if log:
                        log(f'[CHAIN WITNESS] q={q}: chain lengths {list(lengths)}'
                            + (f' + invariant part {inv.cols}' if inv.cols else '') + ' -> exact witness PASS')
                    return Z, dict(info, lengths=list(lengths), invariant_dim=inv.cols, check=res)
            continue
    return None, dict(info, reason='no chain witness found')


def dimension_estimate(A, C, L, spaces=None):
    """n - p - dim N_inf - sum_j min(p-1, e_j),  e_j = dim N_j - dim N_(j+1).
    Empirical (V5.24 studies): equal to the certified q_min for 310 of 313 systems and never above it."""
    A, C = sp.Matrix(A), sp.Matrix(C)
    spaces = spaces or ChainSpaces(A, C, L)
    n, p = A.rows, C.rows
    dims = [spaces.basis(1).cols]
    k = 1
    while k < n + 1:
        nxt = spaces.basis(k + 1).cols
        dims.append(nxt)
        if nxt == dims[-2] or nxt == 0:
            break
        k += 1
    ninf = spaces.invariant().cols
    e = [dims[j] - dims[j + 1] for j in range(len(dims) - 1)]
    return n - p - ninf - sum(min(p - 1, x) for x in e)


def lowest_witness(A, C, L, q_lo, q_hi, *, time_limit=None, start_at_estimate=True, **kw):
    """Lowest order in [q_lo, q_hi] with a chain witness, searching upward from
    max(q_lo, dimension estimate).  Returns (q, Z, info) or (None, None, None)."""
    spaces = ChainSpaces(A, C, L)
    t0 = time.time()
    start = q_lo
    if start_at_estimate:
        try:
            start = max(q_lo, min(q_hi, dimension_estimate(A, C, L, spaces)))
        except Exception:                               # noqa: BLE001
            start = q_lo
    for q in range(start, q_hi + 1):
        left = None if time_limit is None else time_limit - (time.time() - t0)
        if left is not None and left <= 0:
            break
        Z, info = search_order(A, C, L, q, spaces=spaces, time_limit=left, **kw)
        if Z is not None:
            return q, Z, dict(info, started_at=start)
    return None, None, None
