"""V5.18 research tool: minimum |E| over the FULL fixed-pole admissible variety (exploratory).

Residue coordinates.  Every admissible observer with distinct real poles l_i has
    L = sum_i G_i M_i + E C,   M_i = C (A - l_i I)^{-1},   G_i = c_i j_i^T  (rank <= 1, r x p).
The linear equations define an affine space u = u0 + Nb y (exact rational basis); the variety is
cut out by the 2x2 minors of every G_i.  E is LINEAR in y, so min max|E| is a linear objective
over an intersection of quadrics.

Method: start at an exact rational point (a V5.17/V5.18 rational-curve observer); repeat
  (1) LP step: minimize max|E| to first order in the tangent space, inside a trust region;
  (2) Newton (minimum-norm) projection back onto all minors = 0;
  (3) accept if max|E| decreased, else shrink the trust region.
High precision (mpmath).  Points found are generally IRRATIONAL: this tool measures what the
variety can attain; it does not produce exact observers.
"""
import math, time
import mpmath as mp
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy import QQ


def _mpq(v):
    return mp.mpf(int(v.numerator))/int(v.denominator)


class ResidueVariety:
    def __init__(self, fam, u0_obs, dps=60):
        """fam: TightFamily (exact M_i); u0_obs: exact observer from fam.exact_build (modal, real poles)."""
        mp.mp.dps = dps
        self.fam, self.r, self.p, self.q, self.n = fam, fam.r, fam.p, fam.q, fam.n
        r, p, q, n = self.r, self.p, self.q, self.n
        # exact linear system  [vec G_1 ... vec G_q, vec E]  ->  L
        nv = q*r*p + r*p
        rows = []
        Cd = DomainMatrix.from_Matrix(fam.C).convert_to(QQ).to_list()
        Mx = [M.to_list() for M in fam.Mx]
        for k in range(r):
            for col in range(n):
                row = [QQ(0)]*nv
                for i in range(q):
                    for a in range(p):
                        row[i*r*p + k*p + a] = Mx[i][a][col]
                for a in range(p):
                    row[q*r*p + k*p + a] = Cd[a][col]
                rows.append(row)
        Asys = DomainMatrix(rows, (r*n, nv), QQ)
        Nb = Asys.nullspace()                                  # rows: basis of the kernel
        self.nfree = Nb.shape[0]
        # exact u0 from the observer: G_i = C_z[:, i] J[i, :]  (modal order of the observer rows)
        pole_row = {}
        for row_idx, l in enumerate(u0_obs['poles']):
            pole_row[sp.Rational(l)] = row_idx
        u0 = [QQ(0)]*nv
        for i in range(q):
            ri = pole_row[fam.poles[i]]
            for k in range(r):
                for a in range(p):
                    v = sp.Rational(u0_obs['C_z'][k, ri])*sp.Rational(u0_obs['J'][ri, a])
                    u0[i*r*p + k*p + a] = QQ(int(v.p), int(v.q))
        for k in range(r):
            for a in range(p):
                v = sp.Rational(u0_obs['E'][k, a]); u0[q*r*p + k*p + a] = QQ(int(v.p), int(v.q))
        U0 = DomainMatrix([u0], (1, nv), QQ)
        assert ((U0*Asys.transpose()).to_Matrix() - sp.Matrix([[sp.Rational(fam.L[k, c]) for k in range(r) for c in range(n)]])).is_zero_matrix
        # relative coordinates: each G_i block (and E) scaled by its magnitude at u0, then the
        # kernel basis is orthonormalized in the scaled metric
        self.u0 = mp.matrix([_mpq(v) for v in u0])
        self.nv = nv
        D = [mp.mpf(1)]*nv
        for i in range(q + 1):
            blk = range(i*r*p, (i+1)*r*p)
            sc = max(abs(self.u0[j]) for j in blk) or mp.mpf(1)
            for j in blk: D[j] = sc
        self.D = D
        B = mp.matrix([[_mpq(v) for v in row] for row in Nb.to_list()]).T     # nv x nfree
        for j in range(nv):
            for c in range(self.nfree):
                B[j, c] = B[j, c]/D[j]
        Qm, Rm = mp.qr(B)
        Qm = Qm[:, :self.nfree]
        for j in range(nv):
            for c in range(self.nfree):
                Qm[j, c] = Qm[j, c]*D[j]
        self.Nb = Qm

    # ----- pieces -----
    def u(self, y):
        return self.u0 + self.Nb*y

    def G(self, u, i):
        r, p = self.r, self.p
        return mp.matrix([[u[i*r*p + k*p + a] for a in range(p)] for k in range(r)])

    def E(self, u):
        r, p, q = self.r, self.p, self.q
        return [u[q*r*p + k*p + a] for k in range(r) for a in range(p)]

    def minors(self, u):
        """all 2x2 minors of every G_i, with gradient rows w.r.t. u."""
        r, p, q = self.r, self.p, self.q
        vals, grads = [], []
        for i in range(q):
            base = i*r*p
            for k1 in range(r):
                for k2 in range(k1+1, r):
                    for a1 in range(p):
                        for a2 in range(a1+1, p):
                            g = lambda k, a: u[base + k*p + a]
                            vals.append(g(k1, a1)*g(k2, a2) - g(k1, a2)*g(k2, a1))
                            gr = {base + k1*p + a1: g(k2, a2), base + k2*p + a2: g(k1, a1),
                                  base + k1*p + a2: -g(k2, a1), base + k2*p + a1: -g(k1, a2)}
                            grads.append(gr)
        return vals, grads

    def jac_y(self, u):
        """relative minors (divided by the squared block scale) and their y-Jacobian."""
        vals, grads = self.minors(u)
        r, p = self.r, self.p
        per = (r*(r-1)//2)*(p*(p-1)//2)
        Jy = mp.matrix(len(vals), self.nfree)
        out = []
        for m, gr in enumerate(grads):
            w = 1/self.D[(m//per)*r*p]**2
            out.append(vals[m]*w)
            for idx, gv in gr.items():
                for c in range(self.nfree):
                    Jy[m, c] += gv*self.Nb[idx, c]*w
        return mp.matrix(out), Jy

    def minors_rel(self, u):
        vals, grads = self.minors(u)
        r, p = self.r, self.p
        per = (r*(r-1)//2)*(p*(p-1)//2)
        return [v/self.D[(m//per)*r*p]**2 for m, v in enumerate(vals)]

    def scale(self, u):
        return mp.mpf(1)

    def project(self, y, iters=30):
        tol = mp.mpf(10)**-40
        for _ in range(iters):
            uu = self.u(y)
            vals, Jy = self.jac_y(uu)
            res = max(abs(v) for v in self.minors_rel(uu))
            if res < tol:
                return y, True
            # minimum-norm Newton step: dy = -Jy^T (Jy Jy^T)^+ vals  (via SVD)
            U, S, V = mp.svd_r(Jy)
            dy = mp.matrix(self.nfree, 1)
            Ut = U.T*vals
            for k in range(min(len(S), self.nfree)):
                if S[k] > S[0]*mp.mpf(10)**-45:
                    for c in range(self.nfree):
                        dy[c] -= V[k, c]*Ut[k]/S[k]
            y = y + dy
        uu = self.u(y)
        return y, max(abs(v) for v in self.minors_rel(uu)) < tol


def minimize_E(var, iters=60, delta=None, log=print, budget=1800):
    """Trust-region sequential LP for min max|E| on the variety (float LP for the step)."""
    import numpy as np
    from scipy.optimize import linprog
    y = mp.matrix(var.nfree, 1)
    u = var.u(y)
    Emax = max(abs(e) for e in var.E(u))
    delta = delta or 0.02
    hist = [float(Emax)]
    t0 = time.time()
    log(f'[RESIDUE] free dims {var.nfree}; start max|E| = {float(Emax):.6g}')
    for it in range(iters):
        if time.time() - t0 > budget: break
        vals, Jy = var.jac_y(u)
        # tangent space basis: nullspace of Jy (numerical)
        U, S, V = mp.svd_r(Jy)
        rank = sum(1 for k in range(len(S)) if S[k] > S[0]*mp.mpf(10)**-45)
        Tb = [[float(V[V.rows-1-k, c]) for c in range(var.nfree)] for k in range(var.nfree - rank)]
        if not Tb: log('[RESIDUE] no tangent directions'); break
        Tm = np.array(Tb).T                                      # nfree x dimT
        Ecur = np.array([float(e) for e in var.E(u)])
        # dE/dy rows: E entries are coordinates of u -> rows of Nb
        q, r, p = var.q, var.r, var.p
        gE = np.array([[float(var.Nb[q*r*p + j, c]) for c in range(var.nfree)] for j in range(r*p)])
        A_ = gE @ Tm                                             # (rp) x dimT
        dT = Tm.shape[1]
        # variables [z (dimT), t]: minimize t, -t <= E + A z <= t, |z|_inf <= delta
        c = np.zeros(dT + 1); c[-1] = 1
        Aub = np.vstack([np.hstack([A_, -np.ones((r*p, 1))]), np.hstack([-A_, -np.ones((r*p, 1))])])
        bub = np.concatenate([-Ecur, Ecur])
        res = linprog(c, A_ub=Aub, b_ub=bub, bounds=[(-delta, delta)]*dT + [(0, None)], method='highs')
        if res.status != 0:
            delta *= 0.5; continue
        z = res.x[:dT]
        ytry = y + mp.matrix((Tm @ z).tolist())
        ytry, ok = var.project(ytry)
        if ok:
            utry = var.u(ytry)
            Enew = max(abs(e) for e in var.E(utry))
            if Enew < Emax*(1 - 1e-9):
                y, u, Emax = ytry, utry, Enew
                hist.append(float(Emax)); delta *= 1.25
                log(f'[RESIDUE] it {it}: max|E| = {float(Emax):.6g} (trust {delta:.3g}, {time.time()-t0:.0f}s)')
                continue
        delta *= 0.6
        if delta < 1e-10:
            log('[RESIDUE] trust region collapsed'); break
    return dict(y=y, u=u, Emax=float(Emax), history=hist)
