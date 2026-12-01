"""Edit A, B, C, L below with your own matrices. This is a 3-state demo.

  xdot = A*x + B*u; y = C*x; z = L*x.
A: n-by-n, B: n-by-m, C: p-by-n, L: r-by-n.
Use SymPy Rational(1,3) or string '1/3' for exact fractions.
"""
from sympy import Matrix

A = Matrix([
    [ 0,  1,  0],
    [ 0,  0,  1],
    [-1, -2, -3],
])
B = Matrix([
    [0],
    [0],
    [1],
])
C = Matrix([[1, 0, 0]])
L = Matrix([[0, 1, 0]])
