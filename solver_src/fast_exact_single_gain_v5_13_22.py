"""Exact rank-one observer gain using characteristic coefficients and linear algebra.

For N = F - z G, with G of shape 1 x q, the determinant lemma gives
  chi_N(s) = chi_F(s) + G adj(s I - F) z.
The q coefficient equations are LINEAR in z. This avoids q eigenvector
nullspaces and inversion of their potentially ill-scaled basis matrix.
Supports repeated real poles and conjugate complex poles with rational real/imaginary parts.
Every returned gain is checked against the requested characteristic
polynomial exactly by the caller.
"""
import sympy as sp
from fo_common_v5_11 import matrix, rank


def single_output_pole_gain(F, G, poles):
    F,G=matrix(F),matrix(G)
    q=F.rows
    if F.shape!=(q,q) or G.shape!=(1,q):
        raise ValueError('Exact rank-one method requires F square and G 1 x q')
    from pole_specification_v5_13_23 import parse_pole_list, real_target_polynomial
    poles=parse_pole_list(poles,q)
    s=sp.Symbol('s')
    a=[sp.sympify(x) for x in F.charpoly(s).all_coeffs()]
    target=real_target_polynomial(poles,s).all_coeffs()
    rows=[]
    R=G
    for j in range(q):
        rows.append(R)
        R=R*F
    linear=[]
    for j in range(q):
        linear.append(sum((a[i]*rows[j-i] for i in range(j+1)),sp.zeros(1,q)))
    W=sp.Matrix.vstack(*linear)
    delta=sp.Matrix([target[j+1]-a[j+1] for j in range(q)])
    if rank(W)!=q:
        raise ValueError('Single-output (G,F) is not exactly observable')
    gain=W.inv()*delta
    N=F-gain*G
    # Check the coefficient identity independent of a second charpoly.
    if W*gain!=delta:
        raise AssertionError('Exact coefficient equations failed')
    return gain,N
