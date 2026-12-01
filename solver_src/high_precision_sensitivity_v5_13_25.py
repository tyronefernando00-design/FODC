"""V5.13.25: high-precision eigenvector sensitivity at EXACT prescribed poles.

The characteristic polynomial and observer equations must be audited separately.
This computes first-order simple-eigenvalue condition numbers for a real rational
matrix N at exact rational/Gaussian-rational user-chosen poles. Unlike float64
approximate eigendecomposition, it solves at KNOWN eigenvalues in mpmath.
Scores are diagnostics, NOT finite-precision stability or pseudospectrum proofs.
"""
from __future__ import annotations
import math
import mpmath as mp
import numpy as np
import sympy as sp
from scipy.linalg import eigvals
from scipy.optimize import linear_sum_assignment


def _mp_rational(z):
    """Convert SymPy Q(i) to mp numbers without premature float conversion."""
    z = sp.expand_complex(sp.sympify(z))
    re, im = sp.re(z), sp.im(z)
    if not all(v.is_Rational for v in (re, im)):
        raise ValueError('Only exact rational real and imaginary parts supported')
    def rational(v):
        return mp.mpf(int(sp.numer(v)))/mp.mpf(int(sp.denom(v)))
    return mp.mpc(rational(re), rational(im))


def _norm(v):
    return mp.sqrt(mp.fsum(abs(z)**2 for z in v))


def _anchored_nullvec(M):
    """Solve (M-lambda I)v=0 by solving n-1 eqs with one v[j]=1.

    Try several independent minor choices. Return the smallest residual one.
    A small residual alone does not certify uniqueness or simple eigenvalues.
    """
    n=M.rows
    if n == 1:return [mp.mpc(1)],mp.mpf(0)
    indices = list(range(n))
    # Try low- and high-index anchors, not just a fixed first minor.
    anchors=list(dict.fromkeys([0,n//2,n-1]))
    best=None
    for j in anchors:
        ind=[i for i in indices if i != j]
        minor=mp.matrix([[M[i,k] for k in ind] for i in ind])
        rhs=mp.matrix([-M[i,j] for i in ind])
        try:
            x=mp.lu_solve(minor,rhs)
        except (ValueError,ZeroDivisionError,OverflowError):
            continue
        v=[mp.mpc(0) for i in indices]
        v[j]=mp.mpc(1)
        for i,z in zip(ind,x):v[i]=z
        vv=mp.matrix(v)
        residual=M*vv
        err=max(abs(z) for z in residual)/max(1,_norm(v))
        if best is None or err<best[1]:best=(v,err)
    if best is None:raise ArithmeticError('Unable to construct eigenvectors at the specified pole')
    return best


def high_precision_pole_sensitivity(N, poles, *, digits=90, verify_exact_polynomial=True):
    """Return high-precision modal eigenvalue condition numbers.

    Condition for a simple lambda: ||v||_2 ||ell||_2 / |ell^T v|.
    Here ell solves (N^T-lambda I)ell=0; transpose is intentional.
    Residuals and approximate first-order rounding sensitivity are reported.
    Does not certify actual eigenvalue locations of a rounded matrix.
    """
    N=sp.Matrix(N);q=N.rows
    if N.cols!=q or len(poles)!=q:raise ValueError('Expected q x q N and q specified poles')
    if digits < 30 or digits > 1000:raise ValueError('digits must be 30..1000')
    from pole_specification_v5_13_23 import parse_pole_list,real_target_polynomial
    poles=parse_pole_list(poles,q)
    if verify_exact_polynomial:
        s=sp.Symbol('s')
        if not (N.charpoly(s).as_poly() - real_target_polynomial(poles,s)).is_zero:
            raise AssertionError('N does not have the fixed prescribed characteristic polynomial')
    if len({str(sp.expand_complex(z)) for z in poles})!=q:
        raise ValueError('Repeated poles: simple-eigenvalue condition number not generally defined')
    with mp.workdps(digits):
        M=mp.matrix([[_mp_rational(N[i,j]) for j in range(q)] for i in range(q)])
        maxnorm=mp.norm(M, 'inf')
        metrics=[]
        worst=mp.mpf(0);worst_pole=None;max_residual=mp.mpf(0)
        for lam_sym in poles:
            lam=_mp_rational(lam_sym)
            D=M-mp.eye(q)*lam
            v,rv=_anchored_nullvec(D)
            ell,rl=_anchored_nullvec(D.T)
            dot=mp.fsum(a*b for a,b in zip(ell,v))
            condition=mp.inf if not dot else _norm(v)*_norm(ell)/abs(dot)
            worst=max(worst,condition)
            if condition==worst:worst_pole=str(lam_sym)
            res=max(rv,rl)
            max_residual=max(max_residual,res)
            metrics.append({'pole':str(lam_sym),
                            'log10_condition':float(mp.log10(condition)) if mp.isfinite(condition) else None,
                            'right_residual':mp.nstr(rv,8),
                            'left_residual':mp.nstr(rl,8)})
        # first-order forward error estimate for float64 absolute perturbation
        # of order epsilon*||N||_inf, NOT an actual bound for arbitrary matrices.
        first_order=worst*mp.mpf(2)**-52*maxnorm
        return {'status':'HIGH_PRECISION_FIRST_ORDER_DIAGNOSTIC_NOT_CERTIFICATE',
                'precision_decimal_digits':digits,'q':q,
                'pole_locations_optimized':False,
                'max_log10_eigenvalue_condition':float(mp.log10(worst)) if worst>0 and mp.isfinite(worst) else None,
                'worst_pole':worst_pole,
                'max_nullvector_residual':mp.nstr(max_residual,10),
                'max_log10_first_order_float64_error_scale':float(mp.log10(first_order)) if first_order>0 and mp.isfinite(first_order) else None,
                'modal_diagnostics':metrics,
                'note':'At exact assigned poles; independent exact algebraic verification needed. First-order modal sensitivities are not finite-precision pole error bounds.'}


def float64_eigenspectrum_error(N,poles):
    try:
        vals=eigvals(np.asarray(sp.Matrix(N).tolist(),dtype=float))
        tgt=np.asarray([complex(sp.N(x,18)) for x in poles])
        a,b=linear_sum_assignment(abs(vals[:,None]-tgt[None,:]))
        return float(max(abs(vals[a]-tgt[b])))
    except (ValueError,OverflowError):return None
