"""Exact, conservative continuous-frequency measurement-noise gain certificate.

Given a stable real rational N, solve N.T P + P N = -I exactly,
verify P is positive definite exactly, and use
  ||G||_Hinf <= sqrt(tr(Ez.T Ez)) + 2 sqrt(tr(P.T P)) sqrt(tr(J.T J)).
G(s) = Ez + [I_r 0] (s I - N)^(-1) J.
The bound covers all real frequencies including infinity; it can be loose.
The rational square-norm constituents make the certificate auditable.
"""
import math
import sympy as sp

def exact_lyapunov_noise_bound(observer,r):
    N=sp.Matrix(observer['N']);J=sp.Matrix(observer['J']);E=sp.Matrix(observer['E']);q=N.rows
    if N.cols!=q or J.rows!=q or E.rows<r:
        raise ValueError('Invalid observer dimensions')
    vars={};symbols=[]
    for i in range(q):
        for j in range(i,q):
            x=sp.Symbol(f'P_{i}_{j}')
            vars[i,j]=x;symbols.append(x)
    Pvar=sp.Matrix(q,q,lambda i,j:vars[min(i,j),max(i,j)])
    S=N.T*Pvar+Pvar*N+sp.eye(q)
    equations=[S[i,j] for i in range(q) for j in range(i,q)]
    if q:
        matrix,vec=sp.linear_eq_to_matrix(equations,symbols)
        result=sp.linsolve((matrix,vec),symbols)
        if result is sp.EmptySet or not result:
            raise ValueError('Exact Lyapunov equation has no solution')
        sol=next(iter(result))
        if any(entry.free_symbols for entry in sol):
            raise ValueError('Underdetermined Lyapunov equation: stability not established')
        P=Pvar.subs(dict(zip(symbols,sol)),simultaneous=True)
        P=sp.simplify(P)
        if N.T*P+P*N!=-sp.eye(q):
            raise AssertionError('Exact Lyapunov equation failed')
        for k in range(1,q+1):
            minor=P[:k,:k].det()
            if minor.is_positive is not True:
                raise ValueError('Lyapunov solution is not provably positive definite')
    else:
        P=sp.zeros(0)
    e_sq=sp.trace(E[:r,:].T*E[:r,:]);p_sq=sp.trace(P.T*P);j_sq=sp.trace(J.T*J)
    bound=sp.sqrt(e_sq)+2*sp.sqrt(p_sq*j_sq)
    val=float(sp.N(bound,30))
    if not math.isfinite(val):val=None
    return {'status':'EXACT_LYAPUNOV_UPPER_BOUND',
            'noise_transfer':'G(s) = E[:r,:] + [I_r 0] (sI-N)^(-1) J',
            'covers':'all omega >= 0, including omega -> infinity',
            'E_frobenius_squared_exact':str(e_sq),
            'P_frobenius_squared_exact':str(p_sq),
            'J_frobenius_squared_exact':str(j_sq),
            'upper_bound_exact':str(bound),
            'upper_bound_approx':val,
            'lyapunov_P_exact':[[str(x) for x in row] for row in P.tolist()],
            'derivation':'N.T P + P N = -I and P > 0; ||(i*w I-N)^(-1)||_2 <= 2||P||_2 <= 2||P||_F; triangle/submultiplicativity/Frobenius upper bounds.',
            'limitation':'Valid but potentially very conservative; does not certify optimality of the selected design.'}
