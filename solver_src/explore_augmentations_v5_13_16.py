"""Reproducible exact search over *distinct feasible augmentation kernels* Z.

Usage:
 python explore_augmentations_v5_13_16.py --input case_p3_r2.py --order 5 --trials 60
 python explore_augmentations_v5_13_16.py --input case_p3_r2.py --order 5 --trials 60 --seed 2026

Checks fixed-Z conditions (A) and (S) EXACTLY, constructs and verifies
N,J,H,E and assigned poles EXACTLY, and measures double-precision proxies.
The search is heuristic. Not finding another Z is NOT an infeasibility proof.
"""
from __future__ import annotations
import argparse,csv,json,random,time
from pathlib import Path
import sympy as sp
from run_observer_design_v5_13 import load_system,short_augmented_functional,_json_mat
from fo_common_v5_11 import prepare,rank,vstack,fixed_z_A,fixed_z_S_pbh,make_lcal
from standard_design_v5_12 import standard_design,PoleAssignmentError
from augmentation_optimization_v5_13_16 import optimise_full_affine_family,estimate_metrics


def explore(A,B,C,L,q,*,trials=60,seed=2026,max_feasible=30,shear_steps=2,retain_objects=False):
    I=prepare(A,C,L)
    n,p,r=A.rows,C.rows,L.rows
    d=n-p-q
    if not(I['q0']<=q<=I['qTerminal']):
        raise ValueError(f'Order q must be between q0={I["q0"]} and terminal={I["qTerminal"]}')
    if d<0:raise ValueError('Negative kernel dimension')
    KL=I['KL']; rng=random.Random(seed); records=[];solutions=[];seen=set()
    started=time.monotonic()
    for trial in range(trials):
        if len(solutions)>=max_feasible:break
        if d:
            W=sp.Matrix(KL.cols,d,lambda i,j:rng.randint(-2,2))
            Z=KL*W
        else:
            Z=sp.zeros(n,0)
        if rank(Z)!=d:continue
        key=tuple(Z.T.rref()[0]) if d else ('none',)
        if key in seen:continue
        seen.add(key)
        if not fixed_z_A(A,C,Z)[0]:continue
        ok,details=fixed_z_S_pbh(A,C,L,Z,v=I['V'],kl=KL)
        if not ok:continue
        try:
            lc=short_augmented_functional(C,L,Z)
            obs=standard_design(A,B,C,lc,attempts=25,seed=seed+trial)
            sol=optimise_full_affine_family(A,B,C,L,lc,obs,shear_steps=shear_steps)
            m0=estimate_metrics(lc,obs)
            mb=estimate_metrics(sol['Lcal'],sol['observer'])
        except (PoleAssignmentError,ValueError,AssertionError,sp.PolynomialError) as exc:
            records.append({'trial':trial,'status':'EXACT_DESIGN_NOT_COMPLETED','reason':str(exc)[:140]})
            continue
        assert fixed_z_A(A,C,Z)[0]
        assert fixed_z_S_pbh(A,C,L,Z,v=I['V'],kl=KL)[0]
        assert sol['Lcal'][:r,:]==L
        assert sol['Lcal']*Z==sp.zeros(q,d)
        assert rank(vstack(C,sol['Lcal']))==p+q
        met={ 'trial':trial,'status':'PROVED_FEASIBLE',
             'coefficient_log10_original':round(sol['before_log10'],5),
             'coefficient_log10_optimized':round(sol['after_log10'],5),
             'float64_max_pole_error_original':m0['float64_max_pole_error'],
             'float64_max_pole_error_optimized':mb['float64_max_pole_error'],
             'float64_eigenvector_condition_original':m0['float64_eigenvector_condition'],
             'float64_eigenvector_condition_optimized':mb['float64_eigenvector_condition'],
             'transformation':sol['selected']}
        records.append(met)
        solutions.append((met,sol,Z))
    if not solutions:return dict(n=n,p=p,r=r,q=q,q0=I['q0'],trials=trials,feasible_count=0,
                                  elapsed_seconds=round(time.monotonic()-started,3),records=records,best=None)
    def finite(v):
        try:
            x=float(v);return x if x>=0 and x<float('inf') else float('inf')
        except Exception:return float('inf')
    # Two independent choices: min magnitude and min float64 pole error.
    bestcoef=min(solutions,key=lambda x:(x[0]['coefficient_log10_optimized'],finite(x[0]['float64_max_pole_error_optimized'])))
    bestpole=min(solutions,key=lambda x:(finite(x[0]['float64_max_pole_error_optimized']),x[0]['coefficient_log10_optimized']))
    bestcond=min(solutions,key=lambda x:(finite(x[0]['float64_eigenvector_condition_optimized']),x[0]['coefficient_log10_optimized']))
    def extract(sol):
        met,candidate,Z=sol
        ob=candidate['observer']
        return {'metrics':met,'Z_kernel':_json_mat(Z),'Lcal':_json_mat(candidate['Lcal']),
                'poles':[str(v) for v in ob['poles']],
                'N':_json_mat(ob['N']),'J':_json_mat(ob['J']),'H':_json_mat(ob['H']),'E':_json_mat(ob['E']),
                'exact_verified':bool(ob['checks']['sylvester_verified'] and ob['checks']['input_verified']
                                      and ob['checks']['characteristic_polynomial_verified'])}
    result=dict(n=n,p=p,r=r,q=q,q0=I['q0'],trials=trials,feasible_count=len(solutions),
                elapsed_seconds=round(time.monotonic()-started,3),records=records,
                best_coefficient=extract(bestcoef), best_float64_poles=extract(bestpole),
                best_conditioning=extract(bestcond),
                disclaimer='A finite random search is not a complete augmentation parameterization or a proof of optimal conditioning.')
    if retain_objects:
        result['_exact_objects']={ 'coefficient':bestcoef, 'poles':bestpole, 'conditioning':bestcond, 'pool':solutions}
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True)
    ap.add_argument('--order',type=int,required=True)
    ap.add_argument('--trials',type=int,default=60)
    ap.add_argument('--max-feasible',type=int,default=30)
    ap.add_argument('--shear-steps',type=int,default=2)
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--output-dir',default='augmentation_exploration_v5_13_16')
    args=ap.parse_args()
    A,B,C,L=load_system(args.input)
    result=explore(A,B,C,L,args.order,trials=args.trials,seed=args.seed,max_feasible=args.max_feasible,shear_steps=args.shear_steps)
    target=Path(args.output_dir);target.mkdir(parents=True,exist_ok=True)
    (target/'augmentation_search_exact.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=['trial','status','coefficient_log10_original','coefficient_log10_optimized',
            'float64_max_pole_error_original','float64_max_pole_error_optimized',
            'float64_eigenvector_condition_original','float64_eigenvector_condition_optimized','transformation','reason']
    with (target/'augmentation_candidates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(result['records'])
    print('n,p,r,q,q0:',result['n'],result['p'],result['r'],result['q'],result['q0'])
    print('Distinct exactly feasible kernels:',result['feasible_count'],'in',result['elapsed_seconds'],'seconds')
    if result.get('best_coefficient'):
        for key in ('best_coefficient','best_float64_poles','best_conditioning'):
            print(key,result[key]['metrics'])
    print('Saved:',target)

if __name__=='__main__':main()
