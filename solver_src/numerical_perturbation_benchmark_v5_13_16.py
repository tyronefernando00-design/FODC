"""Deterministic small-perturbation study of selected q=5 observers.

This is NOT a stability certificate or physical measurement-noise simulation.
It measures spectral sensitivity to perturbing each N entry by at most 0.00005,
representative of four-place absolute quantization.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.optimize import linear_sum_assignment
from run_observer_design_v5_13 import _decimal_4

def matrix(record):
    return sp.Matrix([[sp.Rational(x) for x in row] for row in record['rows']])

def max_pole_error(N,desired):
    ev=np.linalg.eigvals(N)
    if not np.all(np.isfinite(ev)):return float('inf')
    ix,iy=linear_sum_assignment(np.abs(ev[:,None]-desired[None,:]))
    return float(np.max(np.abs(ev[ix]-desired[iy])))

def calculate(jpath,n=400,seed=2026):
    d=json.loads(Path(jpath).read_text())
    N=matrix(d['N']); pole=np.array([float(x) for x in d['poles']]);rng=np.random.default_rng(seed)
    array=np.array([[float(x) for x in N.row(i)] for i in range(N.rows)],dtype=float)
    rounded=np.array([[float(_decimal_4(x)) for x in N.row(i)] for i in range(N.rows)],dtype=float)
    errs=[]
    for _ in range(n):
        delta=rng.uniform(-.00005,.00005,array.shape)
        errs.append(max_pole_error(array+delta,pole))
    E=np.array(errs)
    return {'source':str(jpath),'order':N.rows,'trials':n,
            'unrounded_float64_error':max_pole_error(array,pole),
            'four_place_display_error':max_pole_error(rounded,pole),
            'random_entry_perturbation_median_error':float(np.median(E)),
            'random_entry_perturbation_p95_error':float(np.quantile(E,.95)),
            'random_entry_perturbation_max_error':float(np.max(E))}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='perturbation_results_v5_13_16.csv')
    parser.add_argument('--files',nargs='+',required=True);args=parser.parse_args()
    rows=[calculate(fn) for fn in args.files]
    with Path(args.output).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for row in rows:print(row)
