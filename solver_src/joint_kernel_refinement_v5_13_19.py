"""V5.13.19: bounded multi-parameter augmentation-kernel refinement.

For rational parameters t_j, Z(t) = Z0 + sum_j t_j K_j e_{c_j}^T,
K_j in ker([C;L]). Exact (A)/(S), Sylvester, input and pole verification
are mandatory. Screening is a deterministic multivariate heuristic;
no global optimality, smoothness or H-infinity certificate is implied.
"""
from __future__ import annotations
import math, random
from fractions import Fraction
import numpy as np
import sympy as sp
from scipy.optimize import minimize
from scipy.stats import qmc
from fo_common_v5_11 import prepare,rank,hstack,fixed_z_A,fixed_z_S_pbh
from standard_design_v5_12 import standard_design, PoleAssignmentError
from augmentation_optimization_v5_13_16 import optimise_full_affine_family


def key_for(Z):
    return tuple(Z.T.rref()[0]) if Z.cols else ()


def refine_joint_kernel(A,B,C,L,pool,accept,score,*,objective='balanced',
                        evaluations=0,dimensions=2,radius=1.0,seed=2026):
    summary={'enabled':bool(evaluations),'proposal_budget':int(evaluations),
             'proposals_evaluated':0,'feasible_kernels':0,
             'exact_designs_constructed':0,'accepted_new_candidates':0,
             'dimensions_requested':int(dimensions),'dimensions_used':0,
             'trials_with_multiple_nonzero_parameters':0,
             'parameterization':'Z(t)=Z0+sum t_j*K_j*e_cj.T, each t_j rationalized',
             'denominator_limit':128,'optimization':'multidimensional Halton + bounded Powell',
             'global_optimality_certified':False,
             'best_score_before':None,'best_score_after':None}
    if not evaluations or not pool:return summary
    if dimensions<2:raise ValueError('joint refinement requires at least 2 dimensions')
    if radius<=0 or not math.isfinite(radius):raise ValueError('joint radius must be finite positive')
    base=min(pool,key=lambda x:score(x['metrics'],objective));Z0=base['Z'];d=Z0.cols
    summary['best_score_before']=list(score(base['metrics'],objective))
    info=prepare(A,C,L); KL=info['KL']
    if not d or not KL.cols:
        summary['best_score_after']=summary['best_score_before'];return summary
    # Seek independent changes to the SUBSPACE, rather than changes of basis.
    candidates=[(i,j) for i in range(KL.cols) for j in range(d)
                if rank(hstack(Z0,KL[:,i]))>d]
    if not candidates:
        summary['best_score_after']=summary['best_score_before'];return summary
    rng=random.Random(seed);rng.shuffle(candidates)
    chosen=candidates[:min(dimensions,len(candidates))]
    # Need at least 2 nontrivial dimensions for a genuinely joint search.
    summary['dimensions_used']=len(chosen)
    if len(chosen)<2:
        summary['best_score_after']=summary['best_score_before'];return summary
    tested={key_for(x['Z']) for x in pool}
    from run_observer_design_v5_13 import short_augmented_functional
    failure_count=0
    def evaluate(t):
        nonlocal failure_count
        if summary['proposals_evaluated']>=evaluations:return math.inf
        arr=np.asarray(t,dtype=float)
        if len(arr)!=len(chosen) or not np.isfinite(arr).all():return math.inf
        arr=np.clip(arr,-radius,radius)
        rr=[sp.Rational(Fraction(float(x)).limit_denominator(128)) for x in arr]
        if all(x==0 for x in rr):return math.inf
        Z=Z0.copy()
        for (i,j),coeff in zip(chosen,rr):
            if coeff:Z+=coeff*KL[:,i]*sp.eye(d)[:,j].T
        k=key_for(Z)
        if k in tested:return math.inf
        tested.add(k)
        summary['proposals_evaluated']+=1
        if sum(bool(x) for x in rr)>=2:
            summary['trials_with_multiple_nonzero_parameters']+=1
        if rank(Z)!=d or not fixed_z_A(A,C,Z)[0]:return math.inf
        ok,_=fixed_z_S_pbh(A,C,L,Z,v=info['V'],kl=KL)
        if not ok:return math.inf
        summary['feasible_kernels']+=1
        try:
            lc=short_augmented_functional(C,L,Z)
            ob=standard_design(A,B,C,lc,poles=base['observer']['poles'],seed=seed,attempts=10)
            improved=optimise_full_affine_family(A,B,C,L,lc,ob,shear_steps=0)
            before=len(pool)
            source='joint rational kernel t='+','.join(str(x) for x in rr)
            accept(lc,ob,Z,source+' raw')
            accept(improved['Lcal'],improved['observer'],Z,source+' rescaled')
            summary['accepted_new_candidates']+=len(pool)-before
            summary['exact_designs_constructed']+=1
            return min(score(x['metrics'],objective)[0] for x in pool if key_for(x['Z'])==k)
        except (PoleAssignmentError,ValueError,ArithmeticError,OverflowError,sp.PolynomialError,AssertionError):
            failure_count+=1
            return math.inf
    # Multivariate low-discrepancy global proposals first, followed by a
    # bounded Powell refinement around the best successful proposal.
    m=len(chosen)
    engine=qmc.Halton(d=m,scramble=True,seed=seed)
    trials=engine.random(n=max(evaluations,1))
    history=[]
    for j,row in enumerate(trials):
        if summary['proposals_evaluated']>=max(2,evaluations//2):break
        xx=(2*row-1)*radius
        val=evaluate(xx)
        if math.isfinite(val):history.append((val,xx.copy()))
    if summary['proposals_evaluated']<evaluations:
        start=min(history,key=lambda x:x[0])[1] if history else (2*trials[0]-1)*radius
        try:
            minimize(evaluate,start,method='Powell',
                bounds=[(-radius,radius)]*m,
                options={'maxfev':max(2,evaluations-summary['proposals_evaluated']),
                         'maxiter':2,'xtol':0.2,'ftol':0.02})
        except (ValueError,OverflowError):
            failure_count+=1
    # If Powell terminates early, exhaust the exact budget with joint proposals.
    for row in trials:
        if summary['proposals_evaluated']>=evaluations:break
        evaluate((2*row-1)*radius)
    summary['design_failures']=failure_count
    best=min(pool,key=lambda x:score(x['metrics'],objective))
    summary['best_score_after']=list(score(best['metrics'],objective))
    summary['best_candidate_source']=best['source']
    return summary
