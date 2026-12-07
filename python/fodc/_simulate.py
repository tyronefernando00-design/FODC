"""Simulation of plant and observer, to check that zhat converges to z = L x."""
from __future__ import annotations

import numpy as np

__all__ = ['simulate', 'SimulationResult']


class SimulationResult:
    """Arrays t (k,), x (k, n), w (k, q), y (k, p), z (k, r) and zhat (k, r); ``error`` is
    zhat - z."""

    def __init__(self, t, x, w, y, z, zhat):
        self.t, self.x, self.w, self.y, self.z, self.zhat = t, x, w, y, z, zhat

    @property
    def error(self):
        return self.zhat - self.z

    def __repr__(self):
        e = np.abs(self.error)
        return (f'SimulationResult({len(self.t)} steps, t = {self.t[0]:g}..{self.t[-1]:g}; '
                f'|zhat - z| from {e[0].max():.3g} to {e[-1].max():.3g})')


def simulate(result, t, u=None, x0=None, w0=None, use_custom=None, substeps=4):
    """Simulate xdot = A x + B u and the observer wdot = N w + J y + H u together.

    t: increasing time points (the solution is returned at these points).
    u: None (zero input), a function u(t) returning an m-vector, or an array (len(t), m).
    x0: initial plant state (default: random, seed 0); w0: initial observer state
    (default: zero).  use_custom: True for the observer at your poles, False for the
    default observer (default: the latest).  Integration: classical Runge-Kutta with
    ``substeps`` steps per interval (NumPy only).  Returns a SimulationResult."""
    obs = result.observer if use_custom is None else (result.custom if use_custom else result.default)
    if obs is None:
        raise ValueError('No custom observer: call redesign first')
    if any(getattr(obs, k) is None for k in ('N', 'J', 'H', 'E')):
        raise ValueError('The observer matrices are not representable in float64')
    A, B, C, L = result.A, result.B, result.C, result.L
    N, J, H, E = obs.N, obs.J, obs.H, obs.E
    n, m, q, r = A.shape[0], B.shape[1], N.shape[0], L.shape[0]
    t = np.asarray(t, dtype=float).ravel()
    if t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError('t must contain at least two increasing time points')
    if u is None:
        ufun = lambda s: np.zeros(m)
    elif callable(u):
        ufun = lambda s: np.asarray(u(s), dtype=float).reshape(m)
    else:
        U = np.asarray(u, dtype=float).reshape(len(t), m)
        ufun = lambda s: np.array([np.interp(s, t, U[:, j]) for j in range(m)])
    x = np.random.default_rng(0).standard_normal(n) if x0 is None else np.asarray(x0, float).reshape(n)
    w = np.zeros(q) if w0 is None else np.asarray(w0, float).reshape(q)
    s = np.concatenate([x, w])

    def f(tt, ss):
        xx, ww = ss[:n], ss[n:]
        uu = ufun(tt)
        return np.concatenate([A @ xx + B @ uu, N @ ww + J @ (C @ xx) + H @ uu])

    S = np.zeros((len(t), n + q))
    S[0] = s
    for k in range(len(t) - 1):
        h = (t[k + 1] - t[k]) / substeps
        tt = t[k]
        for _ in range(substeps):
            k1 = f(tt, s)
            k2 = f(tt + h / 2, s + h / 2 * k1)
            k3 = f(tt + h / 2, s + h / 2 * k2)
            k4 = f(tt + h, s + h * k3)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            tt += h
        S[k + 1] = s
    X, W = S[:, :n], S[:, n:]
    Y = X @ C.T
    Z = X @ L.T
    Zhat = (W + Y @ E.T)[:, :r]              # zhat = [I_r 0] (w + E y)
    return SimulationResult(t, X, W, Y, Z, Zhat)
