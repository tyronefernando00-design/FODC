"""Functional observability fails: x2 is unmeasured and uncoupled."""
from sympy import Matrix
A=Matrix.diag(-1,-2,-3)
B=Matrix([1,0,0])
C=Matrix([[1,0,0]])
L=Matrix([[0,1,0]])
