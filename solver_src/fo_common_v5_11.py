"""Exact symbolic linear algebra used in the functional-observer V5.11 Python port.

Requires SymPy.  All indexing in external pivot sets is ZERO-BASED, unlike MATLAB.
"""
from __future__ import annotations

from itertools import combinations
from math import comb
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy.polys.polyerrors import CoercionFailed


def matrix(x):
    """Convert data to a SymPy Matrix, rationalising floats (MATLAB sym(X,'r'))."""
    if isinstance(x, sp.MatrixBase):
        return sp.Matrix(x)
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            x = x.tolist()
    except ImportError:
        pass
    if not hasattr(x, '__iter__'):
        raise TypeError('Expected a matrix-like input')
    rows = list(x)
    if rows and not isinstance(rows[0], (list, tuple, sp.MatrixBase)):
        rows = [[t] for t in rows]
    return sp.Matrix([[sp.Rational(str(v)).limit_denominator(10**8) if isinstance(v, float)
                       else sp.sympify(v) for v in row] for row in rows])


def vstack(*args):
    parts = [sp.Matrix(t) for t in args]
    if not parts:
        return sp.zeros(0, 0)
    n = parts[0].cols
    if any(p.cols != n for p in parts):
        raise ValueError('Number of columns must agree')
    return sp.Matrix.vstack(*parts)


def hstack(*args):
    parts = [sp.Matrix(t) for t in args]
    if not parts:
        return sp.zeros(0, 0)
    m = parts[0].rows
    if any(p.rows != m for p in parts):
        raise ValueError('Number of rows must agree')
    return sp.Matrix.hstack(*parts)


def _exact_rref(x):
    """Fraction-free/domain exact RREF over QQ; symbolic fallback unchanged."""
    x=sp.Matrix(x)
    if not x.rows or not x.cols:
        return x, ()
    try:
        dm=DomainMatrix.from_Matrix(x).convert_to(sp.QQ)
        reduced,pivots=dm.rref()
        return reduced.to_Matrix(), tuple(pivots)
    except (CoercionFailed, TypeError, ValueError, sp.PolynomialError):
        return x.rref()


def rank(x):
    """Exact rank, optimized for rational matrices (no numeric tolerance)."""
    x=sp.Matrix(x)
    if not x.rows or not x.cols:
        return 0
    try:
        return int(DomainMatrix.from_Matrix(x).convert_to(sp.QQ).rank())
    except (CoercionFailed, TypeError, ValueError, sp.PolynomialError):
        return x.rank()


def null_basis(x):
    """Canonical exact rational nullspace with symbolic fallback."""
    x=sp.Matrix(x)
    if x.cols == 0:
        return sp.zeros(0, 0)
    rr,pivots=_exact_rref(x)
    used=set(pivots)
    free=[j for j in range(x.cols) if j not in used]
    out=sp.zeros(x.cols,len(free))
    for k,j in enumerate(free):
        out[j,k]=1
        for i,pivot in enumerate(pivots):
            out[pivot,k]=-rr[i,j]
    return out


def sub(x, rows=None, cols=None):
    x = sp.Matrix(x)
    return x.extract(list(range(x.rows)) if rows is None else list(rows),
                     list(range(x.cols)) if cols is None else list(cols))


def orbit(g, a, n=None):
    g, a = matrix(g), matrix(a)
    n = n or a.rows
    out = sp.zeros(0, a.rows)
    power = sp.eye(a.rows)
    for _ in range(n):
        out = vstack(out, g * power)
        power = power * a
    return out


def retention(a, c, l):
    """First dependence construction, respecting the original C-then-L row order."""
    a, c, l = matrix(a), matrix(c), matrix(l)
    g = vstack(c, l)
    m, n = g.rows, a.rows
    active = [True] * m
    alpha = [None] * m
    retained = sp.zeros(0, n)
    metadata = []
    power = sp.eye(n)
    for k in range(n + 1):
        for i in range(m):
            if not active[i]:
                continue
            row = g[i, :] * power
            if rank(vstack(retained, row)) > retained.rows:
                retained = vstack(retained, row)
                metadata.append((i, k))
            else:
                alpha[i] = k
                active[i] = False
        if not any(active):
            break
        power *= a
    if any(t is None for t in alpha):
        raise ValueError('Retention procedure did not terminate')
    return {'alpha': alpha, 'eta': alpha[c.rows:], 'retained_rows': retained,
            'metadata': metadata}


def check_functional_observability(a, c, l):
    """Exact strong functional observability of (A,C,L).

    Functional observability means that L*x(0) is determined by the complete
    output trajectory (equivalently by y(0), y'(0), ..., y^(n-1)(0), with the
    known input removed). Define O_L=[L; LA; ...; LA^(n-1)]. Then
    rank([O_C; O_L]) == rank(O_C). Equivalently, rank([O_C; L]) == rank(O_C):
    ker(O_C) is A-invariant, so L kills ker(O_C) if and only if all LA^j do.
    Full state observability is NOT required.

    This is stronger than functional detectability/asymptotic reconstructibility.
    """
    a, c, l = map(matrix, (a, c, l))
    if a.rows != a.cols or c.cols != a.rows or l.cols != a.rows:
        raise ValueError('A must be square and C,L must have the same n columns')
    oc = orbit(c, a, a.rows)
    oc_rank = rank(oc)
    # An n-dimensional row space already contains every row of O_L.
    # Otherwise rank([O_C;L])=rank([O_C;O_L]) by A-invariance of ker(O_C).
    # This avoids a second (r*n)-row orbit on large inputs.
    augmented_rank = oc_rank if oc_rank==a.rows else rank(vstack(oc,l))
    unobservable = null_basis(oc)
    witness = None
    if augmented_rank > oc_rank:
        for k in range(unobservable.cols):
            candidate = unobservable[:, k]
            if l * candidate != sp.zeros(l.rows, 1):
                witness = candidate
                break
        if witness is None:
            raise AssertionError('Rank test says NOT functionally observable, but no witness found')
    return {'functional_observable': bool(oc_rank == augmented_rank),
            'rank_observability': int(oc_rank),
            'rank_augmented': int(augmented_rank),
            'rank_difference': int(augmented_rank - oc_rank),
            'state_observable': bool(oc_rank == a.rows),
            'n': int(a.rows),
            'counterexample_v': witness,
            'criterion': 'rank([O_C; O_L]) == rank(O_C)',
            '_OC': oc}


def prepare(a, c, l, fo=None):
    a, c, l = map(matrix, (a, c, l))
    n, p, r = a.rows, c.rows, l.rows
    if a.rows != a.cols or c.cols != n or l.cols != n:
        raise ValueError('A must be square and C,L must have n columns')
    if rank(c) != p:
        raise ValueError('C must have full row rank')
    if rank(vstack(c, l)) != p + r:
        raise ValueError('[C;L] must have full row rank')
    oc = fo['_OC'] if fo is not None and '_OC' in fo else orbit(c,a)
    n0 = fo['rank_observability'] if fo is not None else rank(oc)
    if (not fo['functional_observable'] if fo is not None
        else rank(vstack(oc,l)) != n0):
        raise ValueError('System must be functionally observable')
    ret = retention(a, c, l)
    q0 = sum(ret['eta'])
    terminal = n0 - p
    if q0 > terminal:
        raise ValueError('q0 exceeds n0-p: retention inconsistency')
    return dict(A=a, C=c, L=l, n=n, p=p, r=r, n0=n0, q0=q0,
                qTerminal=terminal, qAstar=q0-r, eta=ret['eta'],
                retention=ret, OC=oc, KL=null_basis(vstack(c, l)),
                V=null_basis(vstack(c, c*a)))


def z_chart(m, d, pivots):
    """W_I(theta), m x d with W[I,:]=I_d, and symbolic theta chart."""
    pivots = tuple(pivots)
    non = [i for i in range(m) if i not in pivots]
    theta = sp.Matrix(len(non), d, lambda i,j: sp.Symbol(f'th{i*d+j+1}', real=True))
    w = sp.zeros(m, d)
    for j, i in enumerate(pivots):
        w[i, j] = 1
    for i, row in enumerate(non):
        for j in range(d):
            w[row, j] = theta[i, j]
    return w, theta, list(theta), non


def make_lcal(a, c, l, z, kl=None):
    """Construct [L; Ym KL^+] whose kernel jointly with C is im Z."""
    a,c,l,z = map(matrix, (a,c,l,z))
    kl = null_basis(vstack(c,l)) if kl is None else matrix(kl)
    # For full-column-rank KL, left inverse exists; empty KL is handled.
    if kl.cols == 0:
        coords = sp.zeros(0,z.cols)
        kl_plus = sp.zeros(0,a.rows)
    else:
        kl_plus = (kl.T*kl).inv()*kl.T
        coords = kl_plus*z
    ym = null_basis(coords.T).T
    return vstack(l, ym*kl_plus)


def fixed_z_A(a,c,z):
    a,c,z = map(matrix, (a,c,z))
    rz = null_basis(c*a*z)
    return rank(hstack(z, a*z*rz)) == z.cols, rz


def fixed_z_S_pbh(a,c,l,z,v=None,kl=None):
    """Exact lambda-free PBH/observability S check, assuming condition A.

    As in the MATLAB PBH engine: reduces (lambda H-F) to an observable pair.
    """
    a,c,l,z = map(matrix, (a,c,l,z))
    lcal = make_lcal(a,c,l,z,kl)
    v = null_basis(vstack(c,c*a)) if v is None else matrix(v)
    hmat = lcal*v
    fmat = lcal*a*v
    h = rank(hmat)
    if h == 0:
        return rank(fmat) == 0, {'H':hmat,'F':fmat, 'h':h, 'Lcal':lcal}
    if rank(vstack(hmat, fmat)) > h:
        return False, {'H':hmat,'F':fmat,'h':h,'Lcal':lcal,
                       'reason':'row(F) not subset row(H)'}
    _, cols = hmat.rref()
    _, rows = hmat.T.rref()
    ih, jh = list(rows), list(cols)
    hp = sub(hmat, ih, jh)
    if hp.det() == 0:
        raise ArithmeticError('Pivot submatrix unexpectedly singular')
    hp_inv = hp.inv()
    u = sub(hmat, cols=jh)*hp_inv
    vv = sub(fmat, cols=jh)*hp_inv
    ared = sub(vv,rows=ih)
    krows = [i for i in range(hmat.rows) if i not in ih]
    cred = sub(vv,rows=krows) - sub(u,rows=krows)*ared
    obs = orbit(cred,ared,h)
    ok = rank(obs) == h
    return ok, {'H':hmat,'F':fmat,'h':h,'Lcal':lcal,'Ared':ared,
                'Cred':cred,'rankObs':rank(obs)}


def fixed_z_S_minors(a,c,z,v=None, stop_early=True):
    """Independent direct test using the GCD of maximal minors in lambda."""
    a,c,z = map(matrix, (a,c,z))
    v = null_basis(vstack(c,c*a)) if v is None else matrix(v)
    h = rank(hstack(v,z))
    lam = sp.Symbol('lambda')
    pmat = hstack((lam*sp.eye(a.rows)-a)*v, z)
    if h==0:
        return True, dict(gcd=sp.S.One, h=0, computed=0, total=1)
    if h>min(pmat.shape):
        return False, dict(gcd=sp.S.Zero, h=h, computed=0, total=0)
    # ALSO enforce rank(P(lambda)) <= h for every lambda.  Merely requiring
    # the gcd of h-minors to be 1 establishes rank >= h, not equality!
    # Each (h+1)-minor has degree <= V.cols in lambda.  Its vanishing at
    # V.cols+1 distinct integer points proves it is the zero polynomial.
    # This exact interpolation argument avoids huge symbolic (h+1)-minors.
    for scalar in range(v.cols+1):
        if rank(hstack((sp.Integer(scalar)*sp.eye(a.rows)-a)*v,z)) > h:
            return False,dict(gcd=None,h=h,computed=0,total=0,
                              reason='pencil rank exceeds reference rank',
                              failing_lambda=scalar)
    total=comb(pmat.rows,h)*comb(pmat.cols,h)
    gcd = sp.S.Zero
    count=0
    for rr in combinations(range(pmat.rows),h):
        for cc in combinations(range(pmat.cols),h):
            f=sp.expand(sub(pmat,rr,cc).det(method='berkowitz'))
            count+=1
            if f==0: continue
            gcd=f if gcd==0 else sp.gcd(gcd, f)
            if stop_early and not gcd.has(lam):
                return True,dict(gcd=sp.S.One,h=h,computed=count,total=total)
    return bool(gcd!=0 and not gcd.has(lam)),dict(gcd=gcd,h=h,computed=count,total=total)


def test_fixed_z(a,c,l,z, use_pbh=True, verify_direct=False):
    a,c,l,z = map(matrix,(a,c,l,z))
    d=z.cols
    kernel = (c*z).is_zero_matrix and (l*z).is_zero_matrix
    okA, rz=fixed_z_A(a,c,z)
    detail={'rankZ':rank(z),'kernelConstructionOK':bool(kernel),'RZ':rz,
            'CAZ':c*a*z,'rankA':rank(hstack(z,a*z*rz)),
            'conditionA':okA and rank(z)==d,'conditionS':False}
    if not kernel or not detail['conditionA']:
        return False,detail
    if use_pbh:
        okS,pbh = fixed_z_S_pbh(a,c,l,z)
        detail['PBH']=pbh
    else:
        okS,minor = fixed_z_S_minors(a,c,z)
        detail['minors']=minor
    if verify_direct and okS:
        direct,minor=fixed_z_S_minors(a,c,z)
        detail['minors']=minor
        if not direct:
            raise AssertionError('PBH and direct maximal-minor tests disagree')
    detail['conditionS']=okS
    return okS,detail


def paper2_example():
    A=[[0,1,0,1,0,0,0,0],[0,-1,1,0,0,0,0,-1],
       [1,0,-1,1,0,0,1,-1],[-1,-1,0,-2,0,0,0,0],
       [0,0,0,0,-2,0,0,1],[0,0,0,0,0,-2,1,0],
       [0,0,0,0,0,-1,-2,1],[0,0,0,0,0,0,1,-2]]
    C=[[-2,-2,2,-2,-1,0,1,-3],[0,0,1,2,2,3,-1,-2]]
    L=[[-2,-1,-2,-3,-1,3,2,0],[1,-1,-2,1,0,2,0,1]]
    return matrix(A),matrix(C),matrix(L)


def paper1_example():
    A=[[-14,3,-4,5,-1,-1,1,0],[-3,5,3,-2,-6,0,8,0],
       [22,-17,1,-9,8,3,-11,0],[9,-11,-2,-6,7,1,-5,0],
       [21,-2,12,-14,-6,3,2,0],[0,1,-1,0,0,-5,3,0],
       [10,-9,1,-3,5,1,-10,0],[0,0,0,0,0,0,0,-1]]
    C=[[2,-3,0,0,2,0,-4,0],[-1,-10,-3,2,5,0,-10,0]]
    L=[[-2,3,1,0,-2,0,1,0],[-7,8,3,0,-6,0,2,0]]
    return matrix(A),matrix(C),matrix(L)
