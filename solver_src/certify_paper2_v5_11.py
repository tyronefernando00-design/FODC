"""Independent, reproducible exact certificate for the uploaded paper-2 example.

The *provided MATLAB test* expects q=4 infeasible and nu_min=5.  Under the
uploaded MATLAB Z conditions (A),(S), the explicitly printed rational Z4
below is a valid q=4 witness.  A full proof of this result combines exact
real infeasibility of all q=3 Grassmann charts with an independent literal
verification of Z4.  The script does not hardcode the lower-order proof.

Run:
    python certify_paper2_v5_11.py           # quick exact witnesses
    python certify_paper2_v5_11.py --prove   # all four q=3 SMT certificates
"""
from __future__ import annotations
import argparse
from collections import Counter
from itertools import combinations
import sympy as sp
from fo_common_v5_11 import (paper2_example,prepare,z_chart,test_fixed_z,rank,
                              null_basis,orbit,hstack,vstack,fixed_z_S_minors)
from all_order_functional_observer_Z_v5_11_core import _certify_chart,_opts


def q4_exact_witness():
    q=sp.Rational
    return sp.Matrix([
        [q(61059,51199), q(193659,102398)],
        [-q(12802,51199),-q(13715,102398)],
        [q(15735,51199), q(188503,102398)],
        [-q(42769,51199),-q(137727,102398)],
        [1,0],
        [0,1],
        [q(31839,51199),q(15117,102398)],
        [q(378,51199),q(102563,102398)],
    ])


def verify_q4(show=True):
    A,C,L=paper2_example()
    Z=q4_exact_witness()
    assert C*Z==sp.zeros(2,2)
    assert L*Z==sp.zeros(2,2)
    assert Z.rank()==2
    ok,details=test_fixed_z(A,C,L,Z,verify_direct=True)
    assert ok and details['conditionA'] and details['conditionS']
    assert details['minors']['gcd']==1
    V=null_basis(vstack(C,C*A))
    h=rank(hstack(V,Z))
    # Every (h+1)-minor of [(lambda I-A)V,Z] has degree <= V.cols.
    # As all those minors vanish at V.cols+1 distinct integer points,
    # they vanish identically; thus the generic pencil rank <= h.
    for k in range(V.cols+1):
        assert rank(hstack((sp.Integer(k)*sp.eye(A.rows)-A)*V,Z))<=h
    if show:
        print('EXACT RATIONAL q=4 WITNESS: PASS')
        print('rank Z = 2, kernel constraints CZ=LZ=0: PASS')
        print('Condition (A): PASS; Condition (S): PASS')
        print('Pencil upper rank for all lambda: PASS (exact polynomial interpolation)')
        print('GCD of h-minors:',details['minors']['gcd'])
        print('Z4 =');sp.pprint(Z)
    return Z


def certify_q3(progress=True):
    A,C,L=paper2_example()
    data=prepare(A,C,L)
    assert data['q0']==3
    statuses=[]
    for piv in combinations(range(data['KL'].cols),data['n']-data['p']-3):
        w,th,vs,_=z_chart(data['KL'].cols,3,piv)
        ans=_certify_chart(data,w,th,vs,piv,_opts(dict(
            Progress=False, DecisionTimeoutMs=None,CertificationMode='exhaustive', MaxDecisionBranches=float('inf'),
            GroebnerPrecheck=False,TryRealSolve=True)))
        statuses.append((piv,ans['status']))
        if progress:
            reasons=Counter(z['reason'] for z in ans['branches'] if z['status']=='PROVED_INFEASIBLE')
            print(f"q=3 pivot {piv}: {ans['status']}, {len(ans['branches'])} exhaustive cases, "+
                  str(dict(reasons)), flush=True)
        assert ans['status']=='PROVED_INFEASIBLE', f'Unresolved q=3 chart: {piv}'
    if progress:print('CERTIFICATE: every q=3 Grassmann chart is REAL-INFEASIBLE')
    return statuses


def run(prove=False):
    A,C,L=paper2_example()
    data=prepare(A,C,L)
    print('Paper-2: q0=',data['q0'],'terminal=',data['qTerminal'])
    z4=verify_q4()
    z5=sp.Matrix([1,1,1,0,-2,1,0,0])
    assert test_fixed_z(A,C,L,z5)[0]
    print('Paper-2 stated Z5: exact feasible witness at q=5: PASS')
    terminal=null_basis(data['OC'])
    assert test_fixed_z(A,C,L,terminal)[0]
    print('Terminal q=6: exact feasible witness: PASS')
    if prove:
        certify_q3()
        print('MINIMUM ORDER = 4, and Sigma_FO = {4,5,6},'
              ' for the uploaded matrices and Z conditions (A),(S).')
    else:
        print('Proving q=3 infeasibility requires --prove; only feasible witnesses verified here.')
    print('NOTICE: MATLAB test_paper2_example_v5_9.m expects q=4 infeasible;'
          ' this script exhibits an exact counter-witness.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prove',action='store_true',help='All four q=3 exact real infeasibility checks')
    run(parser.parse_args().prove)
