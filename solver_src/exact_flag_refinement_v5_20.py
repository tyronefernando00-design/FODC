"""V5.20: optimize within a *rational* fixed-pole observer flag family.

All numerical optimization is exploratory. A result is accepted only after
constructing an exact QQ observer and checking the original five equations.
Does not change q, poles, or the previously audited minimum-order certificate.
This method stays in the V5.17 rational flag subfamily; it is NOT a solver
for the full rank-one residue variety and does NOT provide global minima.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path

import sympy as sp
from scipy.optimize import minimize_scalar
from tight_family_search_v5_18 import TightFamily


def rational_flag(g):
    return [[Fraction(str(x)) for x in row] for row in g]


def _encode_matrix(M):
    return [[str(x) for x in row] for row in sp.Matrix(M).tolist()]


def _flag_at(g, row, col, value):
    out=[list(a) for a in g]
    out[row][col]=Fraction(value)
    return out


def _exact_value(obs):
    return max((abs(sp.Rational(x)) for x in obs['E']),default=sp.Integer(0))


def _objective(fam, stages, perm, g):
    d=fam.evaluate(stages, perm, g, screens=False)
    if d is None or not math.isfinite(d['Emax']):
        return math.inf
    return d['Emax']


def exact_rational_refinement(fam, candidate, *, row=0, col=0,
                              bounds=(-0.7501,-0.7494), denominator=10000,
                              maxiter=65, save_matrices=True):
    """A scalar rational refinement of a saved V5.17 admissible candidate.

    Returns both EXACT algebraic checks and the unchanged pole specification.
    A suboptimal or numerically singular rationalization cannot be accepted.
    """
    if denominator < 1:
        raise ValueError('denominator must be positive')
    g0=rational_flag(candidate['g'])
    if row<0 or row>=len(g0) or col<0 or col>=len(g0[row]):
        raise ValueError('No such rational flag parameter')
    if not len(bounds)==2 or not math.isfinite(bounds[0]) or not math.isfinite(bounds[1]) or bounds[0]>=bounds[1]:
        raise ValueError('Bounds must be finite with lower < upper')
    stages=candidate['stages']; perm=tuple(candidate['perm'])
    if sorted(i for block in stages for i in block)!=list(range(fam.q)):
        raise ValueError('Stages do not contain exactly the q requested poles')
    # Audit starting and ending candidates independently, using exact rational arithmetic.
    original=fam.exact_build(stages,perm,g0)
    if not all(original['checks'].values()):
        raise AssertionError('Starting witness did not pass exact verification')
    e0=_exact_value(original)
    baseline=_objective(fam,stages,perm,g0)
    def fun(x):
        return _objective(fam,stages,perm,_flag_at(g0,row,col,str(x)))
    result=minimize_scalar(fun, method='bounded',bounds=bounds,
                           options={'maxiter':maxiter,'xatol':1e-13})
    rational_pool={g0[row][col]}
    for x in (result.x,bounds[0],bounds[1],sum(bounds)/2):
        if math.isfinite(x):
            rational_pool.add(Fraction(float(x)).limit_denominator(denominator))
    # Try several denominator budgets: simpler exact matrices may be preferable.
    for cap in (32,100,1000,denominator):
        if cap<=denominator:
            rational_pool.add(Fraction(float(result.x)).limit_denominator(cap))
    screened=[]
    for v in rational_pool:
        gg=_flag_at(g0,row,col,v)
        sc=_objective(fam,stages,perm,gg)
        if math.isfinite(sc):screened.append((sc,v))
    if not screened:
        raise RuntimeError('No finite rational observer candidates found')
    screened.sort(key=lambda a:a[0])
    improved=None
    # Attempt exact constructions in estimated score order. Reject if no exact improvement.
    for approximate, val in screened:
        if approximate>=baseline*(1-1e-10) and val!=g0[row][col]:
            continue
        if val==g0[row][col]:
            trial=original
        else:
            trial=fam.exact_build(stages,perm,_flag_at(g0,row,col,val))
        if not all(trial['checks'].values()):
            raise AssertionError('Rational candidate failed exact checks')
        if sorted(map(str,trial['poles'])) != sorted(map(str,fam.poles)):
            raise AssertionError('Prescribed pole set changed')
        if _exact_value(trial)<e0:
            improved=(val,trial)
            break
    if improved is not None:
        val,best=improved
        improved_status='EXACT_RATIONAL_IMPROVEMENT_VERIFIED'
    else:
        val,best=g0[row][col],original
        improved_status='NO_EXACT_IMPROVEMENT_FOUND'
    e1=_exact_value(best)
    data={
        'status': improved_status,
        'method':'ONE_COORDINATE_RATIONAL_FLAG_REFINEMENT',
        'scope':'rational flag subfamily; not all admissible observers',
        'minimum_order_reused_not_recertified':fam.q,
        'poles_fixed':True,'prescribed_poles':[str(x) for x in fam.poles],
        'original_poles_order':[str(x) for x in original['poles']],
        'result_poles_order':[str(x) for x in best['poles']],
        'start_flag':[[str(x) for x in row_] for row_ in g0],
        'result_flag':[[str(x) for x in row_] for row_ in _flag_at(g0,row,col,val)],
        'selected_flag_coordinate':[row,col],
        'start_Emax_exact':str(e0),
        'result_Emax_exact':str(e1),
        'start_Emax_approx':float(e0),
        'result_Emax_approx':float(e1),
        'relative_Emax_change':float((e0-e1)/e0) if e0 else 0.0,
        'optimizer_success':bool(result.success),
        'optimizer_message':str(result.message),
        'optimizer_x_float64':float(result.x),
        'optimizer_f_float64':float(result.fun),
        'rational_candidates_screened':len(screened),
        'original_exact_checks':original['checks'],
        'result_exact_checks':best['checks'],
        'result_rank_P_certificate':best.get('rank_P_witness'),
        'finite_precision_balanced_status':'NOT_TESTED_ON_NEW_CANDIDATE',
        'global_optimality_proved':False,
        'notes':'Exact improvements are confirmed only within the searched rational flag subfamily. No higher-order balancing or numerical acceptability claimed.'
    }
    if save_matrices:
        data['observer_parameters']={k:_encode_matrix(best[k]) for k in ('N','J','H','E','C_z','P')}
        data['observer_parameters']['form']='Modal Realization'
    return data


def _load_module(path):
    p=Path(path).resolve();spec=importlib.util.spec_from_file_location('fodc_system',str(p))
    if not spec or not spec.loader:raise ValueError(f'Cannot load system {p}')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def main():
    ap=argparse.ArgumentParser(description='V5.20 research: EXACT fixed-pole rational-flag refinement')
    ap.add_argument('--system',required=True)
    ap.add_argument('--candidates',required=True)
    ap.add_argument('--candidate-index',type=int,default=0)
    ap.add_argument('--order',type=int,required=True)
    ap.add_argument('--poles',default=None,help='Comma-separated distinct real rational user-specified poles; default -1..-q')
    ap.add_argument('--flag-row',type=int,default=0)
    ap.add_argument('--flag-column',type=int,default=0)
    ap.add_argument('--lower',type=float,required=True)
    ap.add_argument('--upper',type=float,required=True)
    ap.add_argument('--max-denominator',type=int,default=10000)
    ap.add_argument('--digits',type=int,default=55)
    ap.add_argument('--output',required=True)
    ap.add_argument('--maxiter',type=int,default=65)
    args=ap.parse_args()
    module=_load_module(args.system)
    poles=[sp.Rational(v.strip()) for v in args.poles.split(',')] if args.poles else [-i for i in range(1,args.order+1)]
    if len(poles)!=args.order or len(set(poles))!=len(poles):
        ap.error('Pole list must have exactly q distinct entries')
    if any(sp.im(v)!=0 for v in poles):
        ap.error('This rational-flag research method supports only real poles; main FODC supports complex pairs')
    fam=TightFamily(module.A,module.B,module.C,module.L,poles,dps=args.digits)
    c=json.loads(Path(args.candidates).read_text(encoding='utf-8'))[args.candidate_index]
    out=exact_rational_refinement(fam,c,row=args.flag_row,col=args.flag_column,
                    bounds=(args.lower,args.upper),denominator=args.max_denominator,
                    maxiter=args.maxiter)
    out.update(source_system=str(Path(args.system)),source_candidates=str(Path(args.candidates)),
               candidate_index=args.candidate_index)
    dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    print('[V5.20] Exact status:',out['status'])
    print('[V5.20] Observer order:',out['minimum_order_reused_not_recertified'])
    print('[V5.20] Prescribed poles:',','.join(out['prescribed_poles']))
    print('[V5.20] max|E|:',out['start_Emax_approx'],'→',out['result_Emax_approx'])
    print('[V5.20] Exact equations:',out['result_exact_checks'])
    print('[V5.20] Balanced float64 test: NOT RUN for this new observer')
    print('[V5.20] Saved:',dest)

if __name__=='__main__':main()
