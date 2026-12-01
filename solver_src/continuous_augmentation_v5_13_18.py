"""V5.13.18: local scalar continuous-proposal search over feasible Z subspaces.

Z(t) = Z0 + t * k_i e_j^T for k_i in ker[C;L]. This preserves C Z=L Z=0
identically, but NOT (A)/(S), which are rechecked exactly for every proposal.
The real search variable is projected to a bounded-denominator rational number
before exact feasibility and observer design. Consequently this is a quantized
local numerical search, NOT a smooth optimiser or a global certificate.

Only distinct subspaces are retained, not different bases for the same Z.
An unchanged starting observer is always retained by the parent joint search.
"""
from __future__ import annotations
import math
import random
from fractions import Fraction
from scipy.optimize import minimize_scalar
import sympy as sp
from fo_common_v5_11 import prepare,rank,hstack,fixed_z_A,fixed_z_S_pbh
from standard_design_v5_12 import standard_design, PoleAssignmentError
from augmentation_optimization_v5_13_16 import optimise_full_affine_family


def _key(Z):
    return tuple(Z.T.rref()[0]) if Z.cols else ()


def local_refine(A,B,C,L,pool,accept,score,*,objective='balanced',
                 evaluations=0,directions=4,radius=1.0,seed=2026,noise_points=21):
    """Find exactly feasible neighbors, using bounded rational local directions.

    accept(lcal,ob,Z,source) is supplied by the EXACT joint checker; the pool
    is modified there. All metrics are numerical ranking proxies only.
    """
    summary={'enabled':bool(evaluations),'proposal_budget':int(evaluations),
             'proposals_evaluated':0,'feasible_kernels':0,
             'exact_designs_constructed':0,'accepted_new_candidates':0,
             'directions_attempted':0,'best_score_before':None,'best_score_after':None,
             'parameterization':'Z(t)=Z0+t*k_i*e_j.T with k_i in ker([C;L]); rational t',
             'rational_denominator_limit':128,
             'global_optimality_certified':False,
             'interpretation':'A bounded local search over continuous real proposals, rationalized and exactly verified. Not a global optimum or a continuous differentiable optimisation certificate.'}
    if not evaluations or not pool:
        return summary
    if not (math.isfinite(radius) and radius>0):
        raise ValueError('local refinement radius must be finite and positive')
    if directions<1:raise ValueError('directions must be >=1')
    base=min(pool,key=lambda x:score(x['metrics'],objective))
    summary['best_score_before']=list(score(base['metrics'],objective))
    Z0=base['Z'];q=Z0.cols
    if q==0 or rank(Z0)!=q:
        summary['best_score_after']=summary['best_score_before']
        return summary
    I=prepare(A,C,L)
    KL=I['KL'];rng=random.Random(seed)
    available=[(i,j) for i in range(KL.cols) for j in range(q)
               if rank(hstack(Z0,KL[:,i]))>q]
    rng.shuffle(available)
    chosen=available[:min(directions,len(available))]
    tested=set([_key(x['Z']) for x in pool]);failed=0
    from run_observer_design_v5_13 import short_augmented_functional
    from joint_numerical_design_v5_13_17 import numerical_diagnostics
    def test(t,direction):
        nonlocal failed
        if summary['proposals_evaluated']>=evaluations:return math.inf
        if not math.isfinite(t):return math.inf
        number=sp.Rational(Fraction(float(t)).limit_denominator(128))
        if number==0:return math.inf
        i,j=direction
        Z=Z0+number*KL[:,i]*sp.eye(q)[:,j].T
        key=_key(Z)
        if key in tested:return math.inf
        tested.add(key)
        summary['proposals_evaluated']+=1
        if rank(Z)!=q or not fixed_z_A(A,C,Z)[0]:return math.inf
        ok,_=fixed_z_S_pbh(A,C,L,Z,v=I['V'],kl=KL)
        if not ok:return math.inf
        summary['feasible_kernels']+=1
        try:
            Lcal=short_augmented_functional(C,L,Z)
            ob=standard_design(A,B,C,Lcal,poles=base['observer']['poles'],seed=seed,attempts=10)
            improved=optimise_full_affine_family(A,B,C,L,Lcal,ob,shear_steps=0)
            # Evaluate original and balanced representation for each new kernel.
            for LC,OB,mode in ((Lcal,ob,'raw'),(improved['Lcal'],improved['observer'],'scaled')):
                source=f'local rational kernel: direction {i},{j}, t={number}, {mode}'
                before=len(pool)
                accept(LC,OB,Z,source)
                if len(pool)>before:summary['accepted_new_candidates']+=1
            summary['exact_designs_constructed']+=1
            vals=[score(row['metrics'],objective)[0] for row in pool if _key(row['Z'])==key]
            return min(vals) if vals else math.inf
        except (PoleAssignmentError,ValueError,ArithmeticError,OverflowError,sp.PolynomialError,AssertionError) as err:
            failed+=1
            return math.inf

    for i,direction in enumerate(chosen):
        if summary['proposals_evaluated']>=evaluations:break
        summary['directions_attempted']+=1
        # A short deterministic multi-start line search. A baseline is retained.
        # Probing both sides is important: the sampled proxy is generally
        # nonsmooth, partly because each rational Z is given a fresh row basis.
        vals=[-radius, -0.5*radius, 0.5*radius, radius]
        samples=[]
        for t in vals:
            if summary['proposals_evaluated']>=evaluations:break
            samples.append((test(t,direction),t))
        if summary['proposals_evaluated']>=evaluations:break
        # Bounded continuous real proposal: exact acceptance always occurs at
        # a rational projection, never directly at a float-matrix candidate.
        remaining=max(0,evaluations-summary['proposals_evaluated'])
        if remaining>=4:
            try:
                minimize_scalar(lambda t:test(t,direction),bounds=(-radius,radius),
                                method='bounded',options={'maxiter':min(remaining,8),'xatol':0.08})
            except (ValueError,OverflowError):
                failed+=1
    summary['design_failures']=failed
    best=min(pool,key=lambda x:score(x['metrics'],objective))
    summary['best_score_after']=list(score(best['metrics'],objective))
    summary['best_candidate_source']=best['source']
    return summary
