"""V5.19 exploratory optimization of fixed-pole rank-one modal residues.

Correctness boundary:
  * Exact affine equations L = sum_i G_i M_i + E C use QQ nullspaces from V5.18.
  * On a nonzero-pivot chart, (r-1)(p-1) minors PER residue are equivalent
    to rank(G_i) <= 1. Redundant minors (especially r,p >= 3) are eliminated.
  * SLSQP uses FLOAT64 and cannot prove feasibility, minima, or existence.
    No approximate point is exported as an observer. Exact rational design
    and independently audited minimum order are untouched.
"""
from __future__ import annotations

import json
import math
import time
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize, least_squares

from residue_variety_v5_18 import ResidueVariety


class ResidueChart(ResidueVariety):
    """Choose one nonzero pivot per rank-one residue; never assume a global chart."""

    def __init__(self, fam, u0_obs, dps=60):
        super().__init__(fam, u0_obs, dps=dps)
        self.pivots = []
        uu = self.u0
        for i in range(self.q):
            vals = [(abs(uu[i*self.r*self.p + k*self.p + a]), k, a)
                    for k in range(self.r) for a in range(self.p)]
            mag, k, a = max(vals)
            if mag == 0:
                raise ValueError(f'Zero residue at mode {i}: nonzero-pivot chart is unavailable')
            self.pivots.append((k, a))
        self.chart_count = self.q * (self.r - 1) * (self.p - 1)
        self.full_minor_count = self.q * self.r*(self.r-1)//2 * self.p*(self.p-1)//2

    def charts_valid(self, u, min_pivot_fraction=1e-8):
        for i, (k0, a0) in enumerate(self.pivots):
            block = [abs(u[i*self.r*self.p + k*self.p + a])
                     for k in range(self.r) for a in range(self.p)]
            if abs(u[i*self.r*self.p + k0*self.p + a0]) < min_pivot_fraction * max(block):
                return False
        return True

    def chart_values(self, u):
        vals = []
        for i, (k0, a0) in enumerate(self.pivots):
            g = self.G(u, i)
            for k in range(self.r):
                if k == k0: continue
                for a in range(self.p):
                    if a == a0: continue
                    vals.append((g[k, a]*g[k0, a0] - g[k, a0]*g[k0, a]) /
                                self.D[i*self.r*self.p]**2)
        return vals

    def jac_y(self, u):
        """High-precision chart minors and Jacobian, compatible with V5.18 minimize_E."""
        import mpmath as mp
        vals = []
        jac = mp.matrix(self.chart_count, self.nfree)
        idx = 0
        for i, (k0, a0) in enumerate(self.pivots):
            b = i*self.r*self.p
            sc = self.D[b]**2
            get = lambda k,a: u[b+k*self.p+a]
            for k in range(self.r):
                if k == k0: continue
                for a in range(self.p):
                    if a == a0: continue
                    vals.append((get(k,a)*get(k0,a0)-get(k,a0)*get(k0,a))/sc)
                    for c in range(self.nfree):
                        jac[idx,c] = (
                            self.Nb[b+k*self.p+a,c]*get(k0,a0)
                            +get(k,a)*self.Nb[b+k0*self.p+a0,c]
                            -self.Nb[b+k*self.p+a0,c]*get(k0,a)
                            -get(k,a0)*self.Nb[b+k0*self.p+a,c]
                        )/sc
                    idx += 1
        return mp.matrix(vals), jac

    def minors_rel(self, u):
        # V5.18 projection now uses independent chart minors; the all-minor
        # oracle remains accessible through self.minors(u) for independent audit.
        return self.chart_values(u)


class FloatChartSearch:
    """Fast heuristic search in exact affine coordinates, no certification claims."""

    def __init__(self, chart: ResidueChart):
        self.var = chart
        r,p,q = chart.r, chart.p, chart.q
        if min(r,p) < 2:
            raise ValueError('Chart search requires r>=2 and p>=2')
        self.r,self.p,self.q = r,p,q
        self.shape = (q+1,r,p)
        self.dscale = np.array([float(x) for x in chart.D], dtype=float)
        ubase = np.array([float(x) for x in chart.u0], dtype=float)
        nb = np.array([[float(chart.Nb[i,j]) for j in range(chart.nfree)]
                       for i in range(chart.nv)], dtype=float)
        if not (np.isfinite(ubase).all() and np.isfinite(nb).all() and
                np.isfinite(self.dscale).all() and (self.dscale>0).all()):
            raise ValueError('Affine coordinates are not finite in float64; chart search unavailable')
        self.ubase, self.nb = ubase/self.dscale, nb/self.dscale[:,None]
        self.pivots = chart.pivots
        self.e_base = max(abs(ubase[q*r*p:]))
        if self.e_base <= 0:
            self.e_base = 1.0
        e_weight = self.dscale[q*r*p:]/self.e_base
        self.e0 = self.ubase[q*r*p:]*e_weight
        self.enb = self.nb[q*r*p:]*e_weight[:,None]
        self.nfree=chart.nfree
        self.f_count=chart.chart_count

    def _blocks(self, y):
        return (self.ubase + self.nb@y).reshape(self.shape)

    def constraints(self, y, jac=False):
        block = self._blocks(y)
        vals=np.empty(self.f_count)
        J=np.empty((self.f_count,self.nfree)) if jac else None
        nb=self.nb.reshape(self.shape+(self.nfree,)) if jac else None
        t=0
        for i,(k0,a0) in enumerate(self.pivots):
            g=block[i]
            for k in range(self.r):
                if k==k0: continue
                for a in range(self.p):
                    if a==a0: continue
                    vals[t]=g[k,a]*g[k0,a0]-g[k,a0]*g[k0,a]
                    if jac:
                        ng=nb[i]
                        J[t]=ng[k,a]*g[k0,a0]+g[k,a]*ng[k0,a0]-ng[k,a0]*g[k0,a]-g[k,a0]*ng[k0,a]
                    t+=1
        return J if jac else vals

    def pivot_ratio(self,y):
        block=self._blocks(y)
        return min(abs(block[i,k0,a0])/(max(np.abs(block[i]).flat)+1e-300)
                   for i,(k0,a0) in enumerate(self.pivots))

    def E(self,y):
        return self.e0+self.enb@y

    def optimize(self, *, starts=3, seed=19, maxiter=150, seconds=120, log=print):
        """Multistart local SLSQP; results are APPROXIMATE ONLY.

        Alternate starts perturb the tangent at an exact start and are projected
        numerically to the chart before local optimization. Every result is
        checked for the affine equations (by construction), chart and all-minor
        residuals. There is no conversion to an observer or exact verification.
        """
        rng=np.random.default_rng(seed)
        start=time.monotonic()
        base=np.zeros(self.nfree)
        results=[]
        best_y = None
        z0=max(abs(self.e0))
        jac0=self.constraints(base,jac=True)
        tangent=null_space(jac0, rcond=1e-10)
        def constraints(z):return self.constraints(z[:-1])
        def jac(z):return np.column_stack([self.constraints(z[:-1],jac=True),np.zeros(self.f_count)])
        def upper(z):return z[-1]-self.E(z[:-1])
        def lower(z):return z[-1]+self.E(z[:-1])
        def upper_j(z):return np.column_stack([-self.enb,np.ones(self.r*self.p)])
        def lower_j(z):return np.column_stack([self.enb,np.ones(self.r*self.p)])
        eq={'type':'eq','fun':constraints,'jac':jac}
        up={'type':'ineq','fun':upper,'jac':upper_j}
        dn={'type':'ineq','fun':lower,'jac':lower_j}
        for attempt in range(starts):
            if time.monotonic()-start>=seconds: break
            if attempt==0 or tangent.shape[1]==0:
                y0=base.copy()
            else:
                tvec=tangent @ rng.standard_normal(tangent.shape[1])
                tvec/=max(np.linalg.norm(tvec),1e-15)
                tvec*= (0.05 if attempt%2 else 0.2)
                trial=least_squares(self.constraints,tvec,jac=lambda v:self.constraints(v,jac=True),
                                    max_nfev=30,ftol=1e-12,gtol=1e-12,xtol=1e-12)
                y0=trial.x
            fun=lambda z:z[-1]
            gfun=lambda z:np.r_[np.zeros(self.nfree),1.0]
            result=minimize(fun,np.r_[y0,max(abs(self.E(y0)))],method='SLSQP',jac=gfun,
                            constraints=[eq,up,dn],bounds=[(None,None)]*self.nfree+[(0,None)],
                            options={'maxiter':maxiter,'ftol':1e-11,'disp':False})
            y=result.x[:-1]
            vals=self.constraints(y)
            er=self.E(y)
            chart_res=float(np.max(np.abs(vals))) if len(vals) else 0.
            lim=max(abs(er))
            # The full-minor check is independent of the selected pivot equations.
            blocks=self._blocks(y)
            full=0.
            for i in range(self.q):
                block=blocks[i]
                for k in range(self.r):
                    for l in range(k+1,self.r):
                        for a in range(self.p):
                            for b in range(a+1,self.p):
                                full=max(full,abs(block[k,a]*block[l,b]-block[k,b]*block[l,a]))
            min_pivot=self.pivot_ratio(y)
            accepted=bool(np.isfinite(lim) and np.isfinite(full) and chart_res<1e-7 and
                          full<1e-7 and min_pivot>1e-8)
            rec={'attempt':attempt,'solver_success':bool(result.success),'solver_message':str(result.message),
                 'Emax_approx':float(lim*self.e_base),'Emax_normalized':float(lim),
                 'chart_residual_normalized':chart_res,'full_minor_residual_normalized':float(full),
                 'minimum_pivot_ratio':float(min_pivot),'locally_feasible_approx':accepted,
                 'solver_converged':bool(result.success),
                 'elapsed_s':round(time.monotonic()-start,2)}
            results.append(rec)
            if accepted and (best_y is None or rec['Emax_approx'] < best_y[0]):
                best_y = (rec['Emax_approx'], y.copy())
            log(f"[V5.19 CHART] start {attempt}: |E| ≈ {rec['Emax_approx']:.7g}; "
                f"full minor residual {full:.2e}; feasible (approx)={accepted}")
        usable=[r for r in results if r['locally_feasible_approx']]
        best=min(usable,key=lambda z:z['Emax_approx']) if usable else None
        return {'status':'EXPLORATORY_FLOAT64_NOT_EXACT',
                'prescribed_poles':[str(x) for x in self.var.fam.poles],
                'poles_changed':False,'minimum_order_reused_not_recertified':self.q,
                'seed':seed,'attempts':results,'best_approx':best,
                'best_affine_coordinates_approx':best_y[1].tolist() if best_y is not None else None,
                'exact_observer_produced':False,
                'note':'Feasible within sampled numerical tolerances is NOT an exact rational observer or a global bound.'}


def write_report(filepath, result):
    with open(filepath,'w',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
