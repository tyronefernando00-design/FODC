"""A guided tour of FODC (Functional Observer Design Calculator) from Python.

The same tour as matlab/FODC_tutorial.m.  Run the whole file (python fodc_tutorial.py),
or section by section in an IDE or a notebook (see fodc_tutorial.ipynb).

System:    xdot = A x + B u,   y = C x,   z = L x   (z: the functionals to estimate)
Observer:  wdot = N w + J y + H u,   zhat = [I_r 0] (w + E y)

FODC certifies the minimum observer order q_min in exact arithmetic, designs an exact
observer of that order and checks it.
"""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # use the fodc package next door
import fodc

# %% 1. The example from arXiv:2609.33615 (https://arxiv.org/abs/2609.33615): n = 8 states, p = 2 outputs, r = 2 functionals
A = np.array([[-14,   3,  -4,   5,  -1,  -1,   1,   0],
              [ -3,   5,   3,  -2,  -6,   0,   8,   0],
              [ 22, -17,   1,  -9,   8,   3, -11,   0],
              [  9, -11,  -2,  -6,   7,   1,  -5,   0],
              [ 21,  -2,  12, -14,  -6,   3,   2,   0],
              [  0,   1,  -1,   0,   0,  -5,   3,   0],
              [ 10,  -9,   1,  -3,   5,   1, -10,   0],
              [  0,   0,   0,   0,   0,   0,   0,  -1]])
B = np.array([[1, 0], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 1]])   # B = [e1, e2 + e8]
C = np.array([[ 2,  -3,  0, 0, 2, 0,  -4, 0],
              [-1, -10, -3, 2, 5, 0, -10, 0]])
L = np.array([[-2, 3, 1, 0, -2, 0, 1, 0],
              [-7, 8, 3, 0, -6, 0, 2, 0]])

R = fodc.design(A, B, C, L, verbose=False)

# FODC prints the certificate and the observer.  The key results:
print(f'Certified minimum order q_min = {R.q_min}  (q0 = {R.q0}, audit {R.audit})')
# Here q_min = q0 = 4 > r = 2: the order-q0 observer of arXiv:2609.33615 is minimal.

# Exact values are kept as fractions; the float matrices are for simulation and use.
print('N[0, 0] exactly:', R.default.exact['N'][0, 0])

# %% 2. Check the observer by simulation
# The estimate zhat should converge to z = L x from any starting values.
t = np.linspace(0, 12, 1201)
sim = R.simulate(t, u=lambda s: [np.sin(s), np.cos(2 * s)])   # plant starts at a random state
print(sim)
try:
    import matplotlib.pyplot as plt
    plt.plot(sim.t, sim.z, '-', sim.t, sim.zhat, '--')
    plt.grid(True); plt.xlabel('t'); plt.legend(['z1', 'z2', 'zhat1', 'zhat2'])
    plt.title(f'Functional observer of order {R.q_min}: zhat converges to z')
    plt.show()
except ImportError:
    print('(install matplotlib to see the plot)')

# %% 3. Choose your own poles
# Poles you give are never changed.  FODC reuses the certificate and designs the
# observer exactly at your poles (complex pairs and exact fractions allowed).
R2 = R.redesign([-2 + 1j, -2 - 1j, -3, Fraction(-7, 2)], verbose=False)
print('Poles of the new observer:', R2.custom.poles)

# %% 4. Single output: q_min = n0 - 1, the reduced-order Luenberger observer
A1 = [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [-1, -2, -3, -2, -1]]
B1 = [[0], [0], [0], [0], [1]]
C1 = [[1, 0, 0, 0, 0]]
L1 = [[0, 0, 1, 0, 0]]
R1 = fodc.design(A1, B1, C1, L1, verbose=False, display=False)
print(f'q_min = {R1.q_min}  (n = 5, p = 1)')
print(R1.luenberger_note)

# %% 5. When no observer exists
# An observer of some order exists exactly when z = L x is functionally observable.
# Here x2 never affects the output, and z = x2, so none exists. FODC reports this as
# its result (not an error):
R0 = fodc.design([[-1, 0], [0, -2]], [[1], [1]], [[1, 0]], [[0, 1]], verbose=False)
print(R0.functionally_observable, R0.status)

# %% 6. Numbers are used exactly
# 0.1 is used as 1/10.  Only floats needing more than 8 significant digits (random
# numbers, long computed values) are rounded to 4 decimal places, and FODC says so.
# Fractions, strings such as '1/3' and SymPy rationals are never rounded;
# round_digits=None keeps every entry exactly as given.
#
# More: python/README.md, USER_GUIDE.md, and the papers listed in README.md.
