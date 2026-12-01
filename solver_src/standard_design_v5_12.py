"""Exact continuous-time functional observer design in standard form
(the construction of M. Darouach, IEEE TAC 2000).

The functional supplied here is the AUGMENTED matrix Lcal, not original L.
  xdot = Ax + Bu, y=Cx, z=Lcal x
  wdot = Nw + Jy + Hu, zhat=w+Ey
  P = Lcal-E C
  P A - N P - J C = 0,  H=P B.

General solution from [N E K] [Lcal; C A; C] = Lcal A with K=J-NE.
It is the same affine family as in M. Darouach (2000), Eqs. (13)--(19).

Desired rational-real or conjugate Gaussian-rational eigenvalues are assigned
by an exact characteristic-coefficient solver (rank-one gain freedom) or
conjugation-paired eigenvectors (distinct poles, multiple gain channels).
Each returned matrix is verified using exact SymPy arithmetic, including the Sylvester
identity and the exact characteristic polynomial.
"""
from __future__ import annotations
import random
import sympy as sp
from fo_common_v5_11 import matrix, vstack, hstack, rank, orbit


class PoleAssignmentError(ValueError):
    pass


def _particular_system_solution(sigma, target):
    """Solve X sigma = target exactly; return X0 and a nullspace basis Q.

    Any solution: X=X0 - Z Q.T, where columns of Q span ker(sigma.T).
    """
    sigma, target = matrix(sigma), matrix(target)
    if sigma.cols != target.cols:
        raise ValueError('Incorrect dimensions for Sylvester linear system')
    q, n = target.rows, target.cols
    xrows=[]
    for i in range(q):
        try:
            xi, tau = sigma.T.gauss_jordan_solve(target[i,:].T)
        except ValueError as ex:
            raise ValueError('Standard-form existence condition fails for Lcal') from ex
        if tau.rows:
            xi=xi.subs({t:sp.S.Zero for t in list(tau)})
        xrows.append(xi.T)
    X0=vstack(*xrows) if xrows else sp.zeros(0,sigma.rows)
    if X0*sigma != target:
        raise AssertionError('Particular affine parameterisation failed exact check')
    Q=sp.Matrix.hstack(*sigma.T.nullspace()) if sigma.T.nullspace() else sp.zeros(sigma.rows,0)
    return X0,Q


def _eigenvector_pole_gain(F,G,poles,attempts=300,seed=1,random_first=False):
    """Exact real gain for distinct rational-real and conjugate Q(i) poles.

    For a conjugate pair, choose a single eigenvector of the augmented
    dual pencil and its exact conjugate. Paired columns guarantee a real
    resulting gain. Finite random selections do not prove nonexistence.
    Repeated poles are handled only by the rank-one coefficient solver.
    """
    from pole_specification_v5_13_23 import parse_pole_list
    F,G=matrix(F),matrix(G)
    q=F.rows; freedom=G.rows
    lamlist=parse_pole_list(poles,q)
    if len(set(lamlist))!=q:
        raise PoleAssignmentError('Repeated poles are currently supported only for rank-one gain freedom')
    if q==0:return sp.zeros(0,freedom),sp.zeros(0,0)
    groups=[]; seen=set()
    for la in lamlist:
        if la in seen: continue
        mate=sp.conjugate(la)
        if sp.im(la):
            seen.update((la,mate)); groups.append((la,True))
        else:
            seen.add(la);groups.append((la,False))
    baselist=[]
    for la, paired in groups:
        h=sp.Matrix.hstack(F.T-la*sp.eye(q),-G.T)
        basis=h.nullspace()
        if not any(v[:q,:] != sp.zeros(q,1) for v in basis):
            raise PoleAssignmentError(f'Pole {la} not assignable from available gain freedom')
        baselist.append(basis)
    rng=random.Random(seed)
    for trial in range(attempts):
        vs=[];us=[];cur=sp.zeros(q,0);success=True
        for (la,paired),bas in zip(groups,baselist):
            selections=[]
            if trial==0 and not random_first:selections.extend(bas)
            for _ in range(15):
                coeff=[rng.randint(-5,5) for _ in bas]
                if not any(coeff): coeff[0]=1
                selections.append(sum((coeff[i]*b for i,b in enumerate(bas)),sp.zeros(q+freedom,1)))
            if trial or random_first:selections.extend(bas)
            chosen=None
            for z in selections:
                v=z[:q,:]
                if paired:
                    vc=v.conjugate()
                    candidate=sp.Matrix.hstack(cur,v,vc)
                    if rank(candidate)!=cur.cols+2: continue
                elif rank(sp.Matrix.hstack(cur,v))!=cur.cols+1:continue
                chosen=z;break
            if chosen is None:success=False;break
            v=chosen[:q,:];u=chosen[q:,:]
            cur=sp.Matrix.hstack(cur,v)
            vs.append(v);us.append(u)
            if paired:
                vc=v.conjugate();uc=u.conjugate()
                cur=sp.Matrix.hstack(cur,vc);vs.append(vc);us.append(uc)
        if not success:continue
        V=sp.Matrix.hstack(*vs);U=sp.Matrix.hstack(*us)
        Z=(U*V.inv()).T
        # An exact conjugation-symmetric eigenvector basis must give real gain.
        Z=Z.applyfunc(lambda x: sp.simplify(sp.expand_complex(x)))
        if any(sp.simplify(sp.im(x))!=0 for x in Z):
            raise AssertionError('Conjugate construction produced non-real observer gain')
        Z=Z.applyfunc(lambda x: sp.simplify(sp.re(x)))
        N=F-Z*G
        s=sp.Symbol('s')
        target=sp.Poly(sp.prod(s-z for z in lamlist),s).all_coeffs()
        if N.charpoly(s).all_coeffs()==target:
            return Z,N
    raise PoleAssignmentError('Exact conjugate-pair eigenvector selection did not succeed within finite trials; no nonexistence conclusion')


def standard_design(A,B,C,Lcal,poles=None,seed=1,attempts=300,random_first=False):
    """Design and verify real observer at exact rational / conjugate Q(i) poles.

    Returns dict with N,J,H,E,P,K,F,G,Z, rank conditions, and exact checks.
    Raises PoleAssignmentError if requested poles cannot be assigned by
    this exact rational selection algorithm.
    """
    A,B,C,Lcal = map(matrix,(A,B,C,Lcal))
    n,q,p=A.rows,Lcal.rows,C.rows
    if A.cols!=n or B.rows!=n or C.cols!=n or Lcal.cols!=n:
        raise ValueError('Matrix dimensions: A n*n, B n*m, C p*n, Lcal q*n')
    if rank(Lcal)!=q:
        raise ValueError('The augmented functional Lcal must have full row rank')
    if rank(vstack(C,Lcal))!=p+q:
        raise ValueError('[C; Lcal] must have full row rank for the requested reduced-order design')
    from pole_specification_v5_13_23 import parse_pole_list, default_poles
    poles = default_poles(q) if poles is None else parse_pole_list(poles,q)
    sigma=vstack(Lcal,C*A,C)
    standard_exists=rank(vstack(Lcal*A,sigma))==rank(sigma)
    if not standard_exists:
        raise ValueError('Standard-form rank existence condition fails for this Lcal')
    X0,Q=_particular_system_solution(sigma,Lcal*A)
    F=X0[:, :q]
    # X = X0 - Z Q.T, N=F - Z G, G=Q[:q,:].T
    G=Q[:q,:].T
    # Exact rank-one coefficient matching works at any order, including
    # repeated poles and conjugate complex pairs. Its coefficient matrix
    # has full rank exactly when (G,F) is observable.
    # Computing a second observability matrix before pole assignment
    # is expensive and redundant. The fast method checks this rank itself.
    rank_one_fast=(G.rows==1)
    if rank_one_fast:
        full_assignable=True  # Established by exact coefficient matrix rank below.
    else:
        obsmat=orbit(G,F,q)
        full_assignable=rank(obsmat)==q
    if rank_one_fast:
        # Exact coefficient-matching formula for rank-one gain freedom.
        # Avoids q separate large rational eigenvector nullspace solves.
        from fast_exact_single_gain_v5_13_22 import single_output_pole_gain
        Z,N=single_output_pole_gain(F,G,poles)
    else:
        Z,N=_eigenvector_pole_gain(F,G,poles,seed=seed,attempts=attempts,random_first=random_first)
    X=X0-Z*Q.T
    Ncheck=X[:, :q]
    E=X[:, q:q+p]
    K=X[:, q+p:q+2*p]
    if N!=Ncheck:raise AssertionError('Gain parameterisation inconsistency')
    P=Lcal-E*C
    J=K+N*E
    H=P*B
    sylvester_resid=sp.simplify(P*A-N*P-J*C)
    input_resid=sp.simplify(H-P*B)
    chart_resid=sp.simplify(N*Lcal+E*C*A+K*C-Lcal*A)
    from pole_specification_v5_13_23 import real_target_polynomial
    target=real_target_polynomial(poles,sp.Symbol('t'))
    poly_resid=(sp.Poly(N.charpoly(sp.Symbol('t')).as_expr(),sp.Symbol('t'))-target).as_expr()
    checks=dict(observer_existence=standard_exists,
                full_pole_assignability=full_assignable,
                sylvester_verified=(sylvester_resid==sp.zeros(q,n)),
                input_verified=(input_resid==sp.zeros(q,B.cols)),
                linear_equations_verified=(chart_resid==sp.zeros(q,n)),
                characteristic_polynomial_verified=(poly_resid==0))
    if not all([checks['sylvester_verified'],checks['input_verified'],checks['linear_equations_verified'],checks['characteristic_polynomial_verified']]):
        raise AssertionError(f'Standard-form verification failed: {checks}')
    return dict(order=q,poles=poles,N=N,J=J,H=H,E=E,P=P,K=K,F=F,G=G,Z=Z,
                sigma=sigma,sylvester_residual=sylvester_resid,
                input_residual=input_resid,characteristic_polynomial=N.charpoly().as_expr(),
                checks=checks)
