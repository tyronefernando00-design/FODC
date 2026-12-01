"""Numerically refine a V5.19 candidate's chart constraints, NEVER certify it."""
import argparse
import importlib.util
import json
from fractions import Fraction
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import qr
import mpmath as mp
from tight_family_search_v5_18 import TightFamily
from residue_chart_v5_19 import ResidueChart, FloatChartSearch

def main():
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);p.add_argument('--output',required=True)
    p.add_argument('--digits',type=int,default=70);args=p.parse_args()
    src=json.load(open(args.report));meta=src['source']
    spec=importlib.util.spec_from_file_location('m',meta['system']);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    fam=TightFamily(m.A,m.B,m.C,m.L,src['prescribed_poles'],dps=args.digits)
    c=json.load(open(meta['candidates']))[meta['candidate_index']]
    o=fam.exact_build(c['stages'],tuple(c['perm']),[[Fraction(s) for s in row] for row in c['g']])
    assert all(o['checks'].values())
    chart=ResidueChart(fam,o,dps=args.digits);model=FloatChartSearch(chart)
    if src['best_affine_coordinates_approx'] is None: raise ValueError('No candidate saved')
    y0=np.array(src['best_affine_coordinates_approx'],dtype=float)
    before=float(np.max(np.abs(model.constraints(y0))))
    res=least_squares(model.constraints,y0,jac=lambda z:model.constraints(z,jac=True),
                      xtol=1e-14,gtol=1e-14,ftol=1e-14,max_nfev=120)
    y=res.x
    after=float(np.max(np.abs(model.constraints(y))))
    Emax=float(model.e_base*np.max(np.abs(model.E(y))))
    # Independently evaluate with arbitrary precision in the EXACT affine space.
    y_mp=mp.matrix([mp.mpf(float(v)) for v in y]); um=chart.u(y_mp)
    # High-precision Newton on a square pivoted subset of affine coordinates.
    # This is still only a numerical point; it is NOT rationalized or certified.
    newton_status='NOT_ATTEMPTED'
    newton_iterations=0
    try:
        Jfloat=model.constraints(y,jac=True)
        _,R,piv=qr(Jfloat,pivoting=True,mode='economic')
        dim=chart.chart_count
        if len(piv)>=dim and np.linalg.matrix_rank(Jfloat,tol=1e-12)==dim:
            piv=list(piv[:dim])
            for k in range(6):
                vals,Jmp=chart.jac_y(um)
                before_mp=max(abs(v) for v in vals)
                if before_mp<mp.mpf('1e-42'):
                    newton_status='HIGH_PRECISION_RESIDUAL_1E-42';break
                mat=mp.matrix([[Jmp[i,j] for j in piv] for i in range(dim)])
                step=mp.lu_solve(mat,-vals)
                for i,j in enumerate(piv):y_mp[j]+=step[i]
                um=chart.u(y_mp);newton_iterations=k+1
            else:
                newton_status='NEWTON_ITERATION_LIMIT'
        else:
            newton_status='NUMERICALLY_RANK_DEFICIENT'
    except (ValueError,ZeroDivisionError,OverflowError) as exc:
        newton_status='NEWTON_FAILED:'+str(exc)[:100]
    high_rel=max(abs(v) for v in chart.chart_values(um))
    full,grad=chart.minors(um)
    # normalize every full minor by the original exact residue-block scale
    fper=chart.r*(chart.r-1)//2*chart.p*(chart.p-1)//2
    all_rel=max(abs(z)/chart.D[(i//fper)*chart.r*chart.p]**2 for i,z in enumerate(full))
    out={'status':'NUMERICAL_PROJECTION_ONLY_NO_EXACT_OBSERVER',
         'start_report':args.report,'starting_chart_residual':before,
         'refined_chart_residual_float64':after,
         'all_minor_residual_high_precision_normalized':mp.nstr(all_rel,12),
         'chart_residual_high_precision_normalized':mp.nstr(high_rel,12),
         'Emax_approx_after_projection':Emax,
         'newton_status':newton_status,'newton_iterations':newton_iterations,
         'Emax_after_high_precision_newton':mp.nstr(max(abs(e) for e in chart.E(um)),18),
         'original_exact_Emax':src['start_exact_maxE'],
         'pivot_ratio':float(model.pivot_ratio(y)),
         'approx_y':[float(t) for t in y],
         'high_precision_y':[mp.nstr(v,args.digits) for v in y_mp],
         'pole_set_unchanged':True,'exact_observer_produced':False,
         'reason':'Projection is numerical; full residuals are not identically zero.'}
    json.dump(out,open(args.output,'w'),indent=2)
    print('Initial residual',before,'projected',after,'high-precision all-minor norm',mp.nstr(all_rel,8))
    print('Projected |E| approx',Emax,'original exact',src['start_exact_maxE'])
    print('Newton status',newton_status, 'steps',newton_iterations,'high precision E',out['Emax_after_high_precision_newton'])
if __name__=='__main__':main()
