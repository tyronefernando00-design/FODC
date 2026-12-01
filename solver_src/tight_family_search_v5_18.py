"""V5.17: search of the TIGHT fixed-pole admissible family (r >= 2) through exact rational curves.

Setting: certified order q and prescribed distinct poles are FIXED.  Every admissible observer is
modal, with P-rows t_i = j_i M_i, M_i = C (A - lambda_i I)^{-1}, and

        L = sum_i c_i t_i + E C ,        c_i in R^r,  j_i in R^p .

For tight cases the earlier (V5.16) sequential stages are all square, so that construction gives
isolated points.  The admissible set itself is a positive-dimensional NONLINEAR variety (an affine
space cut by the rank-one conditions on G_i = c_i j_i), whose points are generally irrational.

Rational sub-family used here.  Replace the functional basis by a flag of combinations
        ell_1 = L_pi(1) + sum_{m>1} g_1m L_pi(m),   ell_2 = L_pi(2) + sum_{m>2} g_2m L_pi(m), ...
Stage k represents ell_k with its own new modes S_k plus every earlier observer row.  For RATIONAL
flag parameters g every stage stays linear, so each (partition S_1..S_r, flag g) is an EXACT rational
observer, and C_z = R^{-1} C_z', E = R^{-1} E' recover L.  For each pole partition this is an
(r(r-1)/2)-parameter rational family of distinct observers (a curve for r = 2).

Search.  Candidates are evaluated in high precision (mpmath, modal formulas: the transfer and impulse
kernel of a diagonal N are sums over modes), with the SAME error definitions as the V5.15 screens:
max |G_ref - G_float64| / max |G_ref| over the 10 V5.15 frequencies, and the modal impulse kernel at
7 times.  The flag parameters are optimized per partition (coarse rational grid, then golden-section
refinement and rationalization) and partitions are improved by single-pole swaps between stages.
Only the final winners are built EXACTLY (rational arithmetic) and passed to the unchanged V5.15
transfer screen and the V5.16 modal impulse screen.  Pole locations are never changed.
"""
from __future__ import annotations
import math, random, time
from fractions import Fraction
import sympy as sp
import mpmath as mp
from sympy.polys.matrices import DomainMatrix
from sympy import QQ
from modular_rank_certificate_v5_20 import full_row_rank_certified

OMEGAS = (0, Fraction(1, 100), Fraction(3, 100), Fraction(1, 10), Fraction(3, 10), 1, 3, 10, 30, 100)
TIMES = (0, Fraction(1, 100), Fraction(1, 10), Fraction(1, 2), 1, 2, 5)


def _dm(M):
    return DomainMatrix.from_Matrix(sp.Matrix(M)).convert_to(QQ)


def _q(x):
    x = sp.Rational(x)
    return QQ(int(x.p), int(x.q))


def _mpq(v):
    return mp.mpf(int(v.numerator))/int(v.denominator)


class TightFamily:
    """Precomputed exact and high-precision data for one system and one (real, distinct) pole list."""

    def __init__(self, A, B, C, L, poles, dps=60):
        self.A, self.B, self.C, self.L = (sp.Matrix(x) for x in (A, B, C, L))
        self.poles = [sp.Rational(x) for x in poles]
        if any(sp.im(x) != 0 for x in poles) or len(set(self.poles)) != len(self.poles):
            raise ValueError('tight-family search implemented for distinct REAL poles')
        self.n, self.p, self.r, self.q = self.A.rows, self.C.rows, self.L.rows, len(self.poles)
        self.dps = dps
        mp.mp.dps = max(mp.mp.dps, dps)      # all later high-precision work uses at least dps digits
        Adm, Cdm = _dm(self.A), _dm(self.C)
        I = DomainMatrix.eye(self.n, QQ)
        self.Mx = [(Adm - I*_q(l)).transpose().lu_solve(Cdm.transpose()).transpose() for l in self.poles]
        with mp.workdps(dps):
            self.Mm = [mp.matrix([[_mpq(v) for v in row] for row in M.to_list()]) for M in self.Mx]
            tomp = lambda S: mp.matrix([[mp.mpf(int(sp.Rational(v).p))/int(sp.Rational(v).q) for v in S.row(i)]
                                        for i in range(S.rows)])
            self.Cm, self.Lm, self.Bm = tomp(self.C), tomp(self.L), tomp(self.B)

    # ---------------- stage sizes of a tight construction ----------------------------
    def tight_sizes(self):
        """Stage sizes m_k with every stage square: p*m_1 + p = n, then
        (sum_{j<k} m_j) + p*m_k + p = n ... Returns None if the counts do not close."""
        n, p, r, q = self.n, self.p, self.r, self.q
        sizes, prev = [], 0
        for k in range(r):
            rem = n - p - prev
            if rem % p:
                return None
            m = rem // p
            if m < 0:
                return None
            sizes.append(m); prev += m
        return sizes if sum(sizes) == q else None

    # ---------------- high-precision evaluation -------------------------------------
    def _flag(self, perm, g):
        """R (r x r) with ell = R L; rows ell_k = L_perm[k] + sum_{m>k} g[k][m-k-1] L_perm[m]."""
        r = self.r
        R = [[Fraction(0)]*r for _ in range(r)]
        for k in range(r):
            R[k][perm[k]] = Fraction(1)
            for m in range(k+1, r):
                R[k][perm[m]] = Fraction(g[k][m-k-1])
        return R

    def evaluate(self, stages, perm, g, limit=2000, screens=True):
        """stages: list of r lists of mode indices; returns dict(score, transfer, impulse, Emax...) or None."""
        with mp.workdps(self.dps):
            n, p = self.n, self.p
            R = self._flag(perm, g)
            Rm = mp.matrix([[_mpq(x) for x in row] for row in R])
            ell = Rm*self.Lm
            T, J, Czp, Ep = [], [], [], []
            for k, S in enumerate(stages):
                rows = [T[i] for i in range(len(T))] + [self.Mm[i][a, :] for i in S for a in range(p)] + \
                       [self.Cm[a, :] for a in range(p)]
                if len(rows) != n:
                    return None
                Sm = mp.matrix(n, n)
                for i, rw in enumerate(rows):
                    for c in range(n):
                        Sm[i, c] = rw[c]
                try:
                    x = mp.lu_solve(Sm.T, ell[k, :].T)
                except ZeroDivisionError:
                    return None
                nprev = len(T)
                coeff_prev = [x[i] for i in range(nprev)]
                for jj, i in enumerate(S):
                    jv = mp.matrix([[x[nprev + jj*p + a] for a in range(p)]])
                    T.append(jv*self.Mm[i]); J.append(jv)
                Czp.append(coeff_prev + [mp.mpf(1)]*len(S))
                Ep.append([x[nprev + len(S)*p + a] for a in range(p)])
            q = len(T)
            order = [i for S in stages for i in S]
            lam = [mp.mpf(int(self.poles[i].p))/int(self.poles[i].q) for i in order]
            Czp_m = mp.matrix(self.r, q)
            for k in range(self.r):
                for i, v in enumerate(Czp[k]):
                    Czp_m[k, i] = v
            Rinv = mp.inverse(Rm)
            Cz = Rinv*Czp_m
            E = Rinv*mp.matrix(Ep)
            H = [T[i]*self.Bm for i in range(q)]
            # power-of-two row scaling (J,H <= limit/2), as in the exact build
            for i in range(q):
                mx = max([abs(v) for v in J[i]] + [abs(v) for v in H[i]])
                if mx == 0:
                    return None
                sc = mp.mpf(2)**int(mp.floor(mp.log(mp.mpf(limit)/2/mx, 2)))
                J[i] = J[i]*sc; H[i] = H[i]*sc
                for k in range(self.r):
                    Cz[k, i] = Cz[k, i]/sc
            Emax = max(abs(v) for v in E)
            if not screens:
                return dict(score=float(Emax), transfer=None, impulse=None, Emax=float(Emax), Czmax=None,
                            meets_limit=float(Emax) < limit)
            tr, im = self._screens(lam, J, H, Cz, E)
            return dict(score=max(tr, im), transfer=tr, impulse=im, Emax=float(Emax),
                        Czmax=float(max(abs(v) for v in Cz)), meets_limit=float(Emax) < limit)

    def _screens(self, lam, J, H, Cz, E):
        import numpy as np
        q, r, p, m = len(lam), self.r, self.p, self.B.cols
        BB = [list(J[i]) + list(H[i]) for i in range(q)]
        Bf = np.array([[float(v) for v in row] for row in BB]); Czf = np.array([[float(Cz[k, i]) for i in range(q)] for k in range(r)])
        Ef = np.array([[float(E[k, a]) for a in range(p)] + [0.0]*m for k in range(r)])
        lf = np.array([float(x) for x in lam]); Nf = np.diag(lf)
        tr = 0.0
        for w in OMEGAS:
            s = mp.mpc(0, _mpq(Fraction(w)))
            ref = [[sum(Cz[k, i]*BB[i][c]/(s - lam[i]) for i in range(q)) + (E[k, c] if c < p else 0)
                    for c in range(p+m)] for k in range(r)]
            sf = complex(0, float(Fraction(w)))
            with np.errstate(all='ignore'):
                Gf = Czf @ np.linalg.solve(sf*np.eye(q) - Nf, Bf) + Ef
            if not np.isfinite(Gf).all():
                return math.inf, math.inf
            scale = max(abs(z) for row in ref for z in row)
            err = max(abs(ref[k][c] - mp.mpc(Gf[k, c].real, Gf[k, c].imag)) for k in range(r) for c in range(p+m))
            tr = max(tr, float(err/scale))
        im = 0.0
        for t in TIMES:
            tt = _mpq(Fraction(t))
            ex = [mp.exp(l*tt) for l in lam]
            ref = [[sum(Cz[k, i]*ex[i]*BB[i][c] for i in range(q)) for c in range(p+m)] for k in range(r)]
            with np.errstate(all='ignore'):
                Kf = (Czf*np.exp(lf*float(Fraction(t)))) @ Bf
            scale = max(abs(z) for row in ref for z in row)
            err = max(abs(ref[k][c] - Kf[k, c]) for k in range(r) for c in range(p+m))
            im = max(im, float(err/scale))
        return tr, im

    # ---------------- exact build ----------------------------------------------------
    def exact_build(self, stages, perm, g, limit=2000):
        """Exact rational observer for rational flag parameters g; verified in exact arithmetic."""
        n, p, r, q = self.n, self.p, self.r, self.q
        R = self._flag(perm, g)
        Rdm = DomainMatrix([[QQ(x.numerator, x.denominator) for x in row] for row in R], (r, r), QQ)
        ell = Rdm*_dm(self.L)
        Cdm = _dm(self.C)
        T, J, Czp, Ep = [], [], [], []
        for k, S in enumerate(stages):
            Srows = T + [self.Mx[i] for i in S] + [Cdm]
            Sm = DomainMatrix.vstack(*Srows)
            if Sm.shape[0] != n:
                raise ValueError('stage not square')
            x = Sm.transpose().lu_solve(ell.extract([k], list(range(n))).transpose()).transpose().to_list()[0]
            nprev = len(T)
            for jj, i in enumerate(S):
                jv = DomainMatrix([x[nprev + jj*p: nprev + (jj+1)*p]], (1, p), QQ)
                T.append(jv*self.Mx[i]); J.append(jv)
            Czp.append(list(x[:nprev]) + [QQ(1)]*len(S))
            Ep.append(list(x[nprev + len(S)*p:]))
        order = [i for S in stages for i in S]
        Tm = DomainMatrix.vstack(*T).to_Matrix(); Jm = DomainMatrix.vstack(*J).to_Matrix()
        Czp_m = sp.zeros(r, q)
        for k in range(r):
            for i, v in enumerate(Czp[k]):
                Czp_m[k, i] = sp.Rational(int(v.numerator), int(v.denominator))
        Ep_m = sp.Matrix([[sp.Rational(int(v.numerator), int(v.denominator)) for v in row] for row in Ep])
        Rinv = sp.Matrix(R).applyfunc(lambda z: sp.Rational(z.numerator, z.denominator)).inv()
        Cz, E = Rinv*Czp_m, Rinv*Ep_m
        N = sp.diag(*[self.poles[i] for i in order])
        H = Tm*self.B
        scale = []
        for i in range(q):
            mx = max([abs(v) for v in Jm.row(i)] + [abs(v) for v in H.row(i)])
            scale.append(sp.Integer(2)**math.floor(math.log2(limit/2/float(mx))))
        D = sp.diag(*scale)
        Tm, Jm, H = D*Tm, D*Jm, D*H
        Cz = Cz*sp.diag(*[1/x for x in scale])
        s = sp.Symbol('s')
        Tdm = _dm(Tm)
        independent_rows, rank_witness = full_row_rank_certified(Tm)
        checks = dict(sylvester=(Tdm*_dm(self.A) - _dm(N)*Tdm - _dm(Jm)*Cdm).to_Matrix().is_zero_matrix,
                      input=(H == Tm*self.B),
                      output=((_dm(Cz)*Tdm + _dm(E)*Cdm).to_Matrix() == self.L),
                      poles=sp.expand(N.charpoly(s).as_expr() - sp.prod([s - l for l in self.poles])) == 0,
                      rank_P_equals_q=independent_rows)
        if not all(checks.values()):
            raise AssertionError(f'exact verification failed: {checks}')
        lg = lambda M: max(math.log10(abs(float(v))) for v in M if v != 0)
        out = dict(form='MODAL_TIGHT_FAMILY_SEARCH', rank_P_witness=rank_witness, N=N, J=Jm, H=H, E=E, C_z=Cz, P=Tm,
                   poles=[self.poles[i] for i in order], checks=checks,
                   stages=[[str(self.poles[i]) for i in S] for S in stages], flag_perm=list(perm),
                   flag_params=[[str(Fraction(x)) for x in row] for row in g],
                   log10={k: lg(v) for k, v in dict(N=N, J=Jm, H=H, E=E, C_z=Cz, P=Tm).items()})
        out['worst_log10'] = max(out['log10'][k] for k in 'NJHE')
        out['meets_limit'] = out['worst_log10'] < math.log10(limit)
        return out


# ---------------- search driver ----------------------------------------------------------
def _rationalize(x, den=64):
    return Fraction(x).limit_denominator(den)


GRID = [Fraction(0)] + [s*Fraction(a, b) for a, b in ((1, 8), (1, 4), (1, 2), (1, 1), (2, 1), (4, 1), (8, 1))
                         for s in (1, -1)]


def search(fam, time_budget=1200, n_random=12, swaps_per_round=40, seed=1, log=print, limit=2000,
           n_refine=3, max_rounds=6, objective='screen'):
    t0 = time.time()
    rng = random.Random(seed)
    sizes = fam.tight_sizes()
    if sizes is None:
        raise ValueError('not a tight case: stage counts do not close exactly')
    r, q = fam.r, fam.q
    nflag = [r - k - 1 for k in range(r)]
    perms = [tuple(range(r))] + ([tuple(reversed(range(r)))] if r > 1 else [])

    def split(order):
        out, i = [], 0
        for m in sizes:
            out.append(sorted(order[i:i+m])); i += m
        return out

    base_orders = {'natural': list(range(q)), 'reversed': list(range(q))[::-1],
                   'interleaved': list(range(0, q, 2)) + list(range(1, q, 2))}
    for k in range(n_random):
        o = list(range(q)); rng.shuffle(o); base_orders[f'random:{k+1}'] = o
    evals = [0]

    def ev(stages, perm, g):
        evals[0] += 1
        res = fam.evaluate(stages, perm, g, limit=limit, screens=(objective != 'E'))
        if res is None:
            return math.inf, None
        if objective == 'E':
            return res['Emax'], res
        pen = 0.0 if res['meets_limit'] else 1.0 + math.log10(res['Emax']/limit)
        return (res['score'] if math.isfinite(res['score']) else math.inf)*(1 + 10*pen) + pen, res

    def best_flag(stages, perm, start=None):
        """coordinate search over flag params on a rational grid, then local refinement."""
        g = [list(start[k]) if start else [Fraction(0)]*nflag[k] for k in range(r)]
        bestv, bestr = ev(stages, perm, g)
        coords = [(k, m) for k in range(r) for m in range(nflag[k])]
        for (k, m) in coords:
            for val in GRID:
                g2 = [row[:] for row in g]; g2[k][m] = val
                v, res = ev(stages, perm, g2)
                if v < bestv: bestv, bestr, g = v, res, g2
        step = Fraction(1, 2)
        while step >= Fraction(1, 64) and coords:
            improved = False
            for (k, m) in coords:
                for d in (step, -step):
                    g2 = [row[:] for row in g]; g2[k][m] = g[k][m] + d*max(1, abs(g[k][m]))
                    g2[k][m] = _rationalize(float(g2[k][m]), 256)
                    v, res = ev(stages, perm, g2)
                    if v < bestv: bestv, bestr, g, improved = v, res, g2, True
            if not improved:
                step /= 2
        return bestv, bestr, g

    results = []
    for name, order in base_orders.items():
        if time.time() - t0 > time_budget: break
        stages = split(order)
        for perm in perms:
            v, res, g = best_flag(stages, perm)
            results.append((v, name, perm, stages, g, res))
            log(f'[TIGHT SEARCH] {name} perm={perm}: score {v:.3e}' + (f" max|E| {res['Emax']:.4g}" if res else ' (infeasible)'))
    results.sort(key=lambda z: z[0])
    # local improvement of the best partitions by single swaps between stages
    for idx in range(min(n_refine, len(results))):
        v, name, perm, stages, g, res = results[idx]
        if res is None: continue
        rounds = 0
        while time.time() - t0 < time_budget and rounds < max_rounds:
            rounds += 1; improved = False
            trials = 0
            while trials < swaps_per_round and time.time() - t0 < time_budget:
                trials += 1
                a, b = rng.sample(range(r), 2)
                if not stages[a] or not stages[b]: continue
                ia, ib = rng.choice(stages[a]), rng.choice(stages[b])
                st2 = [S[:] for S in stages]
                st2[a].remove(ia); st2[a].append(ib); st2[b].remove(ib); st2[b].append(ia)
                st2 = [sorted(S) for S in st2]
                v2, res2 = ev(st2, perm, g)
                if v2 < v:
                    v2, res2, g2 = best_flag(st2, perm, start=g)
                    if v2 < v:
                        v, res, stages, g, improved = v2, res2, st2, g2, True
                        log(f'[TIGHT SEARCH] swap improves {name}: score {v:.3e}, max|E| {res["Emax"]:.4g}')
            if not improved: break
        results[idx] = (v, name + '+swaps', perm, stages, g, res)
    results.sort(key=lambda z: z[0])
    return results, evals[0], time.time() - t0


def tight_family_stage(A, B, C, L, poles, *, limit=2000, max_float_error=1e-6, time_budget=600,
                       n_random=12, n_exact=3, log=print, objective='E'):
    """V5.17 stage for TIGHT r >= 2 cases: rational-curve search, exact build of the best
    candidates, unchanged V5.15 transfer screen + V5.16 modal impulse screen.
    Returns (report, accepted_observer_or_None, best_exact_observer_or_None)."""
    from bounded_realization_v5_15 import transfer_float64_diagnostic
    from fixed_pole_search_v5_16 import modal_impulse_float64_diagnostic
    t0 = time.time()
    report = dict(version='V5.18', stage='TIGHT_FAMILY_SEARCH', objective=objective, prescribed_poles=[str(x) for x in poles],
                  poles_changed=False, limit=limit, max_float64_error=max_float_error, candidates=[],
                  method='rational curves of the tight admissible variety: pole partition x functional flag; '
                         'high-precision modal screening; exact rational build of the winners; '
                         'V5.15 transfer + V5.16 modal impulse screens (fail-closed)')
    try:
        fam = TightFamily(A, B, C, L, poles)
    except ValueError as ex:
        report.update(status='NOT_APPLICABLE', reason=str(ex)); return report, None, None
    if fam.p == 1:
        report.update(status='NOT_APPLICABLE', reason='p = 1: observer unique up to row scaling for these poles'); return report, None, None
    if fam.r < 2 or fam.tight_sizes() is None:
        report.update(status='NOT_APPLICABLE', reason='not a tight r >= 2 case'); return report, None, None
    results, nev, tt = search(fam, time_budget=time_budget, n_random=n_random, log=log, limit=limit,
                              objective=objective)
    report.update(evaluations=nev, search_time_s=round(tt, 1), stage_sizes=fam.tight_sizes())
    accepted = best_any = None
    seen = set()
    for v, name, perm, stages, g, res in results:
        if res is None or len([c for c in report['candidates'] if 'exact_checks' in c]) >= n_exact:
            continue
        key = (tuple(map(tuple, stages)), tuple(perm), tuple(tuple(x) for x in g))
        if key in seen: continue
        seen.add(key)
        try:
            o = fam.exact_build(stages, perm, g, limit=limit)
        except (ValueError, AssertionError, ZeroDivisionError) as ex:
            report['candidates'].append(dict(name=name, status='EXACT_BUILD_FAILED', reason=str(ex)[:200])); continue
        fd = transfer_float64_diagnostic(o['N'], o['J'], o['H'], o['C_z'], o['E'])
        td = modal_impulse_float64_diagnostic(o['N'], o['J'], o['H'], o['C_z'])
        fe, te = fd.get('max_relative_error'), td.get('max_relative_error')
        ok = (o['meets_limit'] and fd['status'] == 'PASS_SCREEN' and td['status'] == 'PASS_SCREEN' and
              fe is not None and te is not None and math.isfinite(fe) and math.isfinite(te) and
              max(fe, te) <= max_float_error and all(o['checks'].values()))
        if not ok and o['meets_limit']:
            # V5.18: the modal (partial-fraction) realization may be the only problem -> balance exactly
            from realization_v5_18 import balanced_realization
            b = balanced_realization(o, A, B, C, L, o['poles'], limit=limit, max_float_error=max_float_error)
            if b['accepted']:
                o, ok = b, True
                fe, te = b['float64_transfer_rel_error'], b['float64_impulse_rel_error']
        rec = dict(name=name, realization=o.get('form'), status='ACCEPTED_SAMPLED' if ok else
                   ('LIMIT_EXCEEDED' if not o['meets_limit'] else 'NUMERIC_REJECTED_OR_INCONCLUSIVE'),
                   stages=o['stages'], flag_perm=o['flag_perm'], flag_params=o['flag_params'],
                   max_abs_log10={k: round(x, 3) for k, x in o['log10'].items() if k in ('N', 'J', 'H', 'E', 'C_z', 'P')},
                   worst_NJHE_log10=round(o['worst_log10'], 3),
                   float64_transfer_rel_error=fe, float64_impulse_rel_error=te, exact_checks=o['checks'])
        report['candidates'].append(rec)
        log(f"[TIGHT SEARCH] exact {name}: {rec['status']}; max|N,J,H,E| 10^{rec['worst_NJHE_log10']}; "
            f"transfer {fe:.2e}, impulse {te:.2e}")
        err = max(x for x in (fe, te) if x is not None) if (fe is not None or te is not None) else math.inf
        if ok and (accepted is None or err < accepted[0]):
            accepted = (err, o, rec)
        sc = (0 if o['meets_limit'] else 1, err)
        if best_any is None or sc < best_any[0]:
            best_any = (sc, o, rec)
    report['time_s'] = round(time.time() - t0, 1)
    if accepted:
        report.update(status='ACCEPTED_SAMPLED', selected=accepted[2])
        return report, accepted[1], accepted[1]
    report.update(status='NO_CANDIDATE_ACCEPTED', best_exact=best_any[2] if best_any else None)
    return report, None, (best_any[1] if best_any else None)
