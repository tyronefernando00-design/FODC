"""Experimental V5.19 chart search. Does NOT return an exactly realizable observer.

Example:
 python run_residue_chart_v5_19.py \
    --system stress_n30_v5_14/case08_p3_r3.py \
    --candidates V5_17_VERIFICATION/curve_case08_p3_r3_long.json \
    --candidate-index 0 --order 19 --starts 3 --budget 120
"""
import argparse
from fractions import Fraction
import importlib.util
import json
import os
import time
from tight_family_search_v5_18 import TightFamily
from residue_chart_v5_19 import ResidueChart, FloatChartSearch, write_report


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--system',required=True)
    ap.add_argument('--candidates',required=True)
    ap.add_argument('--candidate-index',type=int,default=0)
    ap.add_argument('--order',type=int,required=True)
    ap.add_argument('--digits',type=int,default=50)
    ap.add_argument('--starts',type=int,default=3)
    ap.add_argument('--maxiter',type=int,default=150)
    ap.add_argument('--budget',type=float,default=120)
    ap.add_argument('--seed',type=int,default=19)
    ap.add_argument('--output',default='v5_19_exploratory_chart.json')
    args=ap.parse_args()
    t=time.monotonic()
    spec=importlib.util.spec_from_file_location('fodc_system',args.system)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    with open(args.candidates,encoding='utf-8') as f: cand=json.load(f)[args.candidate_index]
    poles=[-i for i in range(1,args.order+1)]
    fam=TightFamily(m.A,m.B,m.C,m.L,poles,dps=args.digits)
    observer=fam.exact_build(cand['stages'],tuple(cand['perm']),
                             [[Fraction(x) for x in row] for row in cand['g']])
    if not all(observer['checks'].values()):
        raise RuntimeError('Original exact candidate failed its observer checks')
    print(f'[V5.19] Exact starting observer verified; q={args.order}, max|E|≈{10**observer["log10"]["E"]:.7g}',flush=True)
    chart=ResidueChart(fam,observer,dps=args.digits)
    print(f'[V5.19] Affine degrees {chart.nfree}, old minors {chart.full_minor_count}, independent chart minors {chart.chart_count}',flush=True)
    model=FloatChartSearch(chart)
    result=model.optimize(starts=args.starts,seed=args.seed,maxiter=args.maxiter,
                          seconds=args.budget,log=lambda s:print(s,flush=True))
    result['source']=dict(system=args.system,candidates=args.candidates,candidate_index=args.candidate_index)
    result['start_exact_maxE']=float(10**observer['log10']['E'])
    result['elapsed_wall_s']=round(time.monotonic()-t,2)
    result['independent_minimum_certificate_rechecked']=False
    result['start_exact_observer_verified']=True
    write_report(args.output,result)
    print('[V5.19] Exploratory report:',args.output,flush=True)

if __name__=='__main__':main()
