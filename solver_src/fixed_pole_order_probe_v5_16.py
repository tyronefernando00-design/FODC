"""V5.16 diagnostic: observer orders available at PRESCRIBED poles (does not alter certification).

The certified minimum order of this package is the minimum for ARBITRARY pole assignability
(a single kernel Z satisfying (A) and (S)).  For a FIXED pole set the admissible kernels may
depend on the poles, so a lower order can exist.  This script reports, for the default pole
procedure (-1,...,-q for each q), exact facts:

  r = 1 (exact iff, distinct poles, none an eigenvalue of A):
      an order-q observer with poles -1..-q exists  <=>  L in rowspace[C; C R_1; ...; C R_q],
      R_i = (A + i I)^{-1}.   (Sufficiency: modal construction.  Necessity: left eigenvectors
      v_i of N give v_i P = v_i J C R_i.)
  r >= 2:
      necessary:  every row of L in that rowspace           (lower bound)
      sufficient: the V5.16 sequential modal construction    (upper bound, exact witness)

Usage:  python3 fixed_pole_order_probe_v5_16.py --input my_system.py --qmax 19 [--qmin 1]
All ranks are computed exactly over the rationals.
"""
from __future__ import annotations
import argparse, time
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy import QQ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True)
    ap.add_argument('--qmax', type=int, required=True, help='usually the certified minimum order')
    ap.add_argument('--qmin', type=int, default=1)
    ap.add_argument('--witness', action='store_true', help='r>=2: also try the sequential construction (slower)')
    a = ap.parse_args()
    from run_observer_design_v5_13 import load_system
    A, B, C, L = load_system(a.input)
    from fixed_pole_search_v5_16 import _dm, _pole_blocks, sequential_modal_search
    Adm, Cdm, Ldm = map(_dm, (A, C, L))
    r = Ldm.shape[0]
    n = Adm.shape[0]
    print(f'n={n}, p={Cdm.shape[0]}, r={r}; poles for order q: -1,...,-q')
    first = None
    for q in range(a.qmin, a.qmax+1):
        t0 = time.time()
        try:
            bl = _pole_blocks(Adm, Cdm, [-(i+1) for i in range(q)])
        except Exception as ex:   # a pole equal to an eigenvalue of A: general W_lambda not implemented here
            print(f'q={q}: not tested ({ex})'); continue
        S = DomainMatrix.vstack(*[m for (_, _, ms) in bl for m in ms], Cdm)
        rk = S.rank()
        rows_ok = [DomainMatrix.vstack(S, Ldm.extract([k], list(range(n)))).rank() == rk for k in range(r)]
        nec = all(rows_ok)
        if r == 1:
            msg = 'EXISTS (exact iff)' if nec else 'NONE (exact iff)'
            if nec and first is None: first = q
        else:
            msg = 'necessary condition holds' if nec else 'NONE (necessary condition fails)'
            if nec and a.witness:
                try:
                    sequential_modal_search(A, B, C, L, [-(i+1) for i in range(q)], log=lambda s: None)
                    msg += '; EXISTS (exact sequential witness)'
                    if first is None: first = q
                except ValueError:
                    msg += '; sequential construction not reachable'
        print(f'q={q}: rank[C; C R_1..C R_q] = {rk}; {msg}  ({time.time()-t0:.1f}s)', flush=True)
    if first is not None:
        print(f'Smallest order found with an observer at poles -1..-q: {first}')


if __name__ == '__main__':
    main()
