"""Exact observable quotient reduction for strongly functionally observable triples.

For full complex-plane pole assignability, every feasible nullspace Z contains
U=ker O_C, so the original n-state fixed-order problem is equivalent to its
n0-state observable quotient. The reduction is not asserted for detectability.

The map Q (n0 x n) has row space row O_C; T (n x n0) is a right inverse
Q*T=I; U is an exact basis of ker Q. Abar=Q*A*T, Cbar=C*T,
Lbar=L*T. Lift Zbar as [T*Zbar, U].
"""
import sympy as sp
from fo_common_v5_11 import matrix, null_basis, rank, orbit, hstack

def observable_quotient(A,C,L,OC=None):
    A,C,L=map(matrix,(A,C,L))
    n=A.rows
    OC=orbit(C,A,n) if OC is None else matrix(OC)
    n0=rank(OC)
    if n0==n:return None
    # Pick independent original observability rows, avoiding dense RREF rows.
    pivots=list(OC.T.rref()[1])
    Q=OC[pivots,:]
    if Q.rows!=n0 or rank(Q)!=n0:raise ArithmeticError('Bad observability row basis')
    coord=list(Q.rref()[1])
    T=sp.zeros(n,n0)
    inv=Q[:,coord].inv()
    for j,idx in enumerate(coord):
        T[idx,:]=inv[j,:]
    U=null_basis(Q)
    if Q*T!=sp.eye(n0) or Q*U!=sp.zeros(n0,U.cols):
        raise ArithmeticError('Invalid quotient coordinate maps')
    Abar=Q*A*T
    Cbar=C*T
    Lbar=L*T
    if Q*A!=Abar*Q or C!=Cbar*Q or L!=Lbar*Q:
        raise ValueError('Observable quotient inconsistent: functional observability required')
    if rank(hstack(T,U))!=n:raise ArithmeticError('Coordinate split is singular')
    return {'A':Abar,'C':Cbar,'L':Lbar,'Q':Q,'T':T,'U':U,
            'n':n,'n0':n0,'dimU':U.cols,'rowPivots':pivots,
            'coordinatePivots':coord}

def lift_witness(reduction,Zred):
    Zred=matrix(Zred)
    return hstack(reduction['T']*Zred,reduction['U'])
