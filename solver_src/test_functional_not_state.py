"""Functional observability holds though x4 is state-unobservable."""
from sympy import Matrix
A=Matrix.diag(-1,-2,-3,-4)
B=Matrix([1,0,0,0])
C=Matrix([[1,1,1,0]])
L=Matrix([[0,0,1,0]])
