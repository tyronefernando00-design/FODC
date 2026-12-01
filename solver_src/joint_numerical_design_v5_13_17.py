"""V5.13.17: heuristic multi-objective search among EXACT minimum-order observers.

Distinct Z kernels, exact rational pole-assignment gains, and admissible
coordinate/measurement-row changes are explored separately.  Selection uses
sampled numerical diagnostics.  No global optimality, H-infinity bound, or
floating-point accuracy claim follows from an exact certificate.
"""
from __future__ import annotations
import math
import numpy as np
import sympy as sp
from scipy.optimize import linear_sum_assignment, minimize_scalar
from standard_design_v5_12 import standard_design, PoleAssignmentError
from fo_common_v5_11 import rank, vstack
from augmentation_optimization_v5_13_16 import estimate_metrics, optimise_full_affine_family

OBJECTIVES=('coefficients','conditioning','noise','balanced','poles','rounded-poles')


def _safe_float(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (OverflowError,ValueError,TypeError):
        return None


def numerical_diagnostics(Lcal,ob,r,*,noise_points=41,decimals=4,noise_method="sampled"):
    """Float64 screening, NOT an exact or worst-case robustness certificate."""
    if noise_method not in ("sampled","adaptive"):
        raise ValueError("noise_method must be sampled or adaptive")
    raw=estimate_metrics(Lcal,ob)
    q=ob['N'].rows
    met=dict(raw)
    lg=met['max_coefficient_log10']
    met['largest_coefficient']=10**lg if lg<300 else None
    met['noise_sampled_peak_gain']=None
    met['noise_peak_frequency_rad_s']=None
    met['rounded_N_max_pole_error']=None
    met['rounding_decimal_places']=decimals
    met['noise_grid_points']=noise_points+1
    met['noise_method']=noise_method
    met['noise_estimated_peak_gain']=None
    met['noise_adaptive_peak_gain']=None
    met['noise_transfer_high_frequency_gain']=None
    met['noise_peak_frequency_estimate_rad_s']=None
    met['noise_adaptive_evaluations']=0
    try:
        N=np.array(ob['N'].tolist(),dtype=float)
        J=np.array(ob['J'].tolist(),dtype=float)
        E=np.array(ob['E'].tolist(),dtype=float)
        if not all(np.isfinite(v).all() for v in (N,J,E)):
            return met
        omegas=np.r_[0.,np.logspace(-3,3,noise_points)]
        def gain_at(omega):
            Y=(np.linalg.solve(1j*omega*np.eye(q)-N,J)+E)[:r,:]
            return float(np.linalg.svd(Y,compute_uv=False)[0]) if Y.size else 0.
        coarse=np.array([gain_at(w) for w in omegas])
        best_idx=int(np.nanargmax(coarse))
        best_gain=float(coarse[best_idx]);best_freq=float(omegas[best_idx])
        met['noise_sampled_peak_gain']=best_gain
        met['noise_peak_frequency_rad_s']=best_freq
        static_gain=float(np.linalg.svd(E[:r,:],compute_uv=False)[0]) if r and E.shape[1] else 0.
        met['noise_transfer_high_frequency_gain']=static_gain
        estimated_gain=max(best_gain,static_gain)
        estimated_freq=None if static_gain>best_gain else best_freq
        if noise_method=='adaptive':
            # Refine every interior local peak of the positive logarithmic
            # frequency grid, including boundary cells. This is an estimate
            # on [1e-3,1e3] plus DC and the high-frequency feedthrough,
            # NOT a globally certified H-infinity norm.
            from scipy.optimize import minimize_scalar
            logs=np.log(omegas[1:]);values=coarse[1:]
            candidates=[0,len(logs)-1]+[i for i in range(1,len(logs)-1)
                  if values[i]>=values[i-1] and values[i]>=values[i+1]]
            checks=set();refinements=0
            for i in candidates:
                if i in checks:continue
                checks.add(i)
                lo=float(logs[max(0,i-1)]);hi=float(logs[min(len(logs)-1,i+1)])
                if lo==hi:continue
                try:
                    res=minimize_scalar(lambda u:-gain_at(float(np.exp(u))),
                         bounds=(lo,hi),method='bounded',options={'xatol':1e-7,'maxiter':40})
                    refinements+=int(res.nfev)
                    val=-float(res.fun)
                    if math.isfinite(val) and val>estimated_gain:
                        estimated_gain=val;estimated_freq=float(np.exp(res.x))
                except (ValueError,OverflowError,np.linalg.LinAlgError):
                    continue
            met['noise_adaptive_peak_gain']=estimated_gain
            met['noise_adaptive_evaluations']=refinements
        met['noise_estimated_peak_gain']=estimated_gain
        met['noise_peak_frequency_estimate_rad_s']=estimated_freq
        rounded=np.round(N,decimals)
        eigenvalues=np.linalg.eigvals(rounded)
        poles=np.array([complex(v) for v in ob['poles']],dtype=complex)
        ii,jj=linear_sum_assignment(np.abs(eigenvalues[:,None]-poles[None,:]))
        met['rounded_N_max_pole_error']=_safe_float(np.max(np.abs(eigenvalues[ii]-poles[jj])))
    except (OverflowError,ValueError,np.linalg.LinAlgError,ZeroDivisionError):
        pass
    for key in ('float64_eigenvector_condition','float64_max_pole_error'):
        met[key]=_safe_float(met.get(key))
    return met


def _metric(m,key):
    v=m.get(key)
    return math.inf if v is None else float(v)


def score(m,objective):
    """Declared heuristic scores, smaller is better. Balanced weights fixed."""
    c=_metric(m,'max_coefficient_log10')
    k=math.log10(1+_metric(m,'float64_eigenvector_condition'))
    n=math.log10(1+_metric(m,'noise_estimated_peak_gain' if m.get('noise_estimated_peak_gain') is not None else 'noise_sampled_peak_gain'))
    rp=math.log10(1+_metric(m,'rounded_N_max_pole_error')/1e-4)
    if objective=='coefficients':return (c,k,n)
    if objective=='conditioning':return (k,c,n)
    if objective=='noise':return (n,k,c)
    if objective=='poles':return (_metric(m,'float64_max_pole_error'),k,c)
    if objective=='rounded-poles':return (rp,k,c)
    return (c+0.55*k+0.85*n+0.70*rp,c,k,n)


def _pareto(records):
    def vector(m):
        return (_metric(m,'max_coefficient_log10'),
                _metric(m,'float64_eigenvector_condition'),
                _metric(m,'noise_estimated_peak_gain' if m.get('noise_estimated_peak_gain') is not None else 'noise_sampled_peak_gain'),
                _metric(m,'rounded_N_max_pole_error'))
    vv=[vector(x['metrics']) for x in records]
    return [i for i,v in enumerate(vv) if not any(
        j!=i and all(a<=b for a,b in zip(u,v)) and any(a<b for a,b in zip(u,v))
        for j,u in enumerate(vv))]


def joint_search(A,B,C,L,candidates,*,pole_trials=0,pole_kernels=3,seed=2026,
                 noise_points=41,selected='balanced',max_pool=100,local_refine_evals=0,
                 local_refine_directions=4,local_refine_radius=1.0,
                 joint_refine_evals=0,joint_refine_dimensions=2,joint_refine_radius=1.0,
                 noise_method="sampled"):
    """Exact candidates (Lcal,ob,Z,source) + exact alternate pole gains.

    The original candidate is included verbatim; the certified order and poles are fixed.
    Each extra gain is independently exact-verified before numerical ranking.
    Return exact objects privately, JSON-compatible diagnostics in `report`.
    """
    if selected not in OBJECTIVES:raise ValueError('Unknown numerical objective')
    candidates=list(candidates[:max_pool]); q=candidates[0][0].rows
    if not all(lc.rows==q for lc,_,_,_ in candidates):
        raise ValueError('All candidate orders must be identical')
    # V5.13.24: ALL search candidates, including new kernels and randomized
    # gain solutions, must realize one fixed characteristic polynomial.
    from fixed_pole_conditioning_v5_13_24 import pole_polynomial
    fixed_spectrum = pole_polynomial(candidates[0][1]['poles'], q)
    pool=[]; seen=set(); failures=[]

    def accept(lc,ob,Z,source):
        # Reject any spectrum drift, even if the candidate is exactly valid
        # for its own different pole list.
        if pole_polynomial(ob['poles'],q) != fixed_spectrum:
            raise AssertionError('An optimization candidate changed user-prescribed poles')
        if not (ob['N'].charpoly(sp.Symbol('s')).as_poly() - fixed_spectrum).is_zero:
            raise AssertionError('An optimization candidate changed the fixed characteristic polynomial')
        # Check the original linear equations rather than trusting a label.
        if (Z.shape!=(A.rows,A.rows-C.rows-q) or rank(Z)!=Z.cols
                or rank(vstack(C,lc))!=C.rows+q
                or lc[:L.rows,:]!=L or lc*Z!=sp.zeros(q,Z.cols)):
            raise AssertionError('Augmentation is inconsistent with its Z kernel')
        P=lc-ob['E']*C
        if P*A-ob['N']*P-ob['J']*C!=sp.zeros(q,A.rows):
            raise AssertionError('Candidate violates exact Sylvester equation')
        if ob['H']!=P*B:raise AssertionError('Candidate violates exact input equation')
        # The exact characteristic polynomial was already checked once
        # against the COMMON prescribed spectrum at the start of accept().
        key=(tuple(lc),tuple(ob['N']),tuple(ob['E']),tuple(ob['J']))
        if key in seen:return
        seen.add(key)
        met=numerical_diagnostics(lc,ob,L.rows,noise_points=noise_points,noise_method=noise_method)
        pool.append({'Lcal':lc,'observer':ob,'Z':Z,'source':source,'metrics':met,'id':len(pool)})

    for lc,ob,Z,source in candidates:accept(lc,ob,Z,source)
    # Choose a diverse subset of Z kernels for alternate exact gain searches.
    by_kernel={}
    for candidate in pool:
        key=tuple(candidate['Z'].T.rref()[0]) if candidate['Z'].cols else ()
        if key not in by_kernel or score(candidate['metrics'],'balanced')<score(by_kernel[key]['metrics'],'balanced'):
            by_kernel[key]=candidate
    unique=list(by_kernel.values())
    focused=[]
    if unique:
        # Include the original kernel plus best per objective, then balanced ranking.
        focused.append(unique[0])
        for objective in ('coefficients','conditioning','noise','balanced'):
            obj=min(unique,key=lambda x:score(x['metrics'],objective))
            if obj not in focused:focused.append(obj)
        for item in sorted(unique,key=lambda x:score(x['metrics'],'balanced')):
            if item not in focused:focused.append(item)
        focused=focused[:pole_kernels]
    attempted=0
    for j,item in enumerate(focused):
        if pole_trials<=0:break
        lc,Z=item['Lcal'],item['Z']
        for k in range(pole_trials):
            attempted+=1
            try:
                ob=standard_design(A,B,C,lc,poles=item['observer']['poles'],
                                   seed=seed+1009*j+37*k+17,attempts=12,random_first=True)
                # Keep improved affine representations; they have exact equations.
                improved=optimise_full_affine_family(A,B,C,L,lc,ob,shear_steps=1)
                accept(lc,ob,Z,f'pole gain: kernel {j}, seed {seed+1009*j+37*k+17}')
                accept(improved['Lcal'],improved['observer'],Z,
                       f'pole gain + exact representation: kernel {j}, attempt {k}')
            except (PoleAssignmentError,ValueError,ArithmeticError,OverflowError,sp.PolynomialError) as ex:
                failures.append(str(ex)[:160])
    from continuous_augmentation_v5_13_18 import local_refine
    refinement=local_refine(A,B,C,L,pool,accept,score,
             objective=selected,evaluations=local_refine_evals,
             directions=local_refine_directions,radius=local_refine_radius,
             seed=seed+303,noise_points=noise_points)
    from joint_kernel_refinement_v5_13_19 import refine_joint_kernel
    multidim=refine_joint_kernel(A,B,C,L,pool,accept,score,
            objective=selected,evaluations=joint_refine_evals,
            dimensions=joint_refine_dimensions,radius=joint_refine_radius,seed=seed+511)
    winners={objective:min(pool,key=lambda x:score(x['metrics'],objective))
             for objective in OBJECTIVES}
    records=[{'id':x['id'],'source':x['source'],'metrics':x['metrics'],
              'balanced_score':_safe_float(score(x['metrics'],'balanced')[0])} for x in pool]
    front=_pareto(pool)
    report={'selected_objective':selected,'local_refinement':refinement,'multidimensional_refinement':multidim,'total_exact_candidates':len(pool),
            'input_candidates':len(candidates),'unique_kernel_count':len(unique),
            'pole_gain_trials_attempted':attempted,
            'all_candidate_poles_locked_to_initial_spectrum':True,
            'prescribed_poles':[str(x) for x in candidates[0][1]['poles']],
            'pole_gain_failures':failures[:12],
            'sampled_noise_grid_points':noise_points+1,
            'noise_method':noise_method,
            'noise_metric_warning':'Adaptive search estimates finite-frequency peaks; no certified full-band H-infinity norm.',
            'balanced_objective':'c + 0.55 log10(1+kappa) + 0.85 log10(1+noise_peak_estimate) + 0.70 log10(1+rounded_pole_error/1e-4); c=log10(max_coeff)',
            'candidates':records,'pareto_frontier_ids':front,
            'best_by_objective':{name:{'id':v['id'],'source':v['source'],'metrics':v['metrics']}
                                 for name,v in winners.items()},
            'selected_candidate_id':winners[selected]['id'],
            'global_optimality_certified':False,
            'limitations':'All observer equations/poles exact. Metrics are finite-grid/float64 diagnostics; the search is finite, heuristic and may miss better designs.'}
    return {'selected':winners[selected],'winners':winners,'pool':pool,'report':report}
