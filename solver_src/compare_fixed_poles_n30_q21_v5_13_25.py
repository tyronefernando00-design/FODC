"""Re-evaluate 3 independently verified q21 kernels with the SAME poles.
The two alternatives were archived in FODC_n30_q21_Exact_Alternative_Kernels.
No pole locations are varied; coefficients and sensitivity reported separately.
"""
import csv,json,sys,time
from pathlib import Path
import sympy as sp
from high_precision_sensitivity_v5_13_25 import high_precision_pole_sensitivity,float64_eigenspectrum_error
from audit_certificates_v5_13_9 import mat
from observer_coordinate_scaling_v5_13_15 import _log10_abs

ROOT=Path(__file__).resolve().parent
POLES=[-k for k in range(1,22)]
def run(digits=100):
    cases=[('base_t0',ROOT/'VERIFIED_N30_CASES/n30_dense_p2_r2/observer_results.json'),
           ('alternative_t1',ROOT/'ALTERNATIVE_Q21_KERNELS/order21_generator_1_exact.json'),
           ('alternative_t_minus1',ROOT/'ALTERNATIVE_Q21_KERNELS/order21_generator_-1_exact.json')]
    rows=[]
    for label,f in cases:
        t=time.monotonic();d=json.loads(f.read_text())
        if label=='base_t0':
            assert d['minimum']['status']=='PROVED_MINIMUM' and d['minimum']['q']==21
            assert d['poles']==POLES
            N=mat(d['N']); matrices={k:mat(d[k]) for k in ('Lcal','N','J','H','E')}
        else:
            assert d['q']==21 and d['full_exact_equations']=='PASS'
            matrices={k:sp.Matrix([[sp.Rational(z) for z in row] for row in d[k]]) for k in ('Lcal','N','J','H','E')}
            N=matrices['N']
        r=high_precision_pole_sensitivity(N,POLES,digits=digits,verify_exact_polynomial=False)
        score=max(_log10_abs(z) for k in ('Lcal','N','J','H','E') for z in matrices[k])
        row=dict(kernel=label, q=21,pole_set='-1,-2,...,-21',
                 exact_observer_previously_verified=True,
                 log10_max_coefficient=round(score,8),
                 log10_max_pole_condition=round(r['max_log10_eigenvalue_condition'],8),
                 worst_pole=r['worst_pole'],
                 float64_eigenvalue_error=float64_eigenspectrum_error(N,POLES),
                 high_precision_residual=r['max_nullvector_residual'],
                 digits=digits,seconds=round(time.monotonic()-t,2))
        rows.append(row)
        print('RESULT',row,flush=True)
    out=ROOT/'ALTERNATIVE_Q21_KERNELS/fixed_pole_kernel_comparison_v5_13_25.csv'
    with out.open('w',newline='') as o:
        writer=csv.DictWriter(o,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 100)
