"""FODC - Functional Observer Design Calculator, Python interface.

Certified minimum-order functional observers, computed exactly.

    import fodc
    res = fodc.design(A, B, C, L)          # certify q_min, design an exact observer
    res.q_min, res.audit, res.N, res.J, res.H, res.E
    res2 = res.redesign([-2+1j, -2-1j, -3, -4])   # your poles, never changed
    sim = res.simulate(t)                  # check that zhat converges to z = L x

System:    xdot = A x + B u,   y = C x,   z = L x
Observer:  wdot = N w + J y + H u,   zhat = [I_r 0] (w + E y)

The Python interface runs the same FODC Solver as FODC.m (MATLAB), so both give the same
certified results.  Copyright (c) 2026 Tyrone Fernando.  BSD 3-Clause licence.
If you use FODC in published work, please cite arXiv:2609.33615 and arXiv:2609.37992.
"""
from ._batch import find_systems, load_system, parse_matrix, run_batch
from ._core import CITATION, design, redesign, version
from ._inputs import encode_poles, encode_system, significant_digits
from ._results import ExactMatrix, NotObservableResult, Observer, Result
from ._simulate import SimulationResult, simulate
from ._solver import FODCError, NotFunctionallyObservable, SolverNotFound, find_solver, set_solver
from ._version import __version__

__all__ = ['design', 'redesign', 'simulate', 'version', 'Result', 'NotObservableResult', 'Observer', 'ExactMatrix',
           'SimulationResult', 'FODCError', 'NotFunctionallyObservable', 'SolverNotFound',
           'find_solver', 'set_solver', 'encode_system', 'encode_poles', 'significant_digits', 'CITATION',
           'parse_matrix', 'load_system', 'find_systems', 'run_batch',
           '__version__']
