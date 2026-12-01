"""Sample measurement-noise-to-target-estimate transfer of verified observers.

Transfer G_y(s) = first_r_rows((s I-N)^(-1)J+E), holding plant input
and state fixed. Grid peak is NOT a certified H-infinity norm.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from audit_certificates_v5_13_9 import mat
from run_observer_design_v5_13 import load_system

def evaluate(path,r,points=201):
    record=json.loads(Path(path).read_text())
    N,J,E=(np.array(mat(record[k]),dtype=float) for k in ('N','J','E'))
    omegas=np.r_[0,np.logspace(-3,3,points)]
    gains=[]
    for omega in omegas:
        try:
            yy=(np.linalg.solve(1j*omega*np.eye(N.shape[0])-N,J)+E)[:r,:]
            gains.append(float(np.linalg.svd(yy,compute_uv=False)[0]))
        except np.linalg.LinAlgError:
            gains.append(float('inf'))
    k=int(np.argmax(gains))
    direct=float(np.linalg.svd(E[:r,:],compute_uv=False)[0])
    return {'observer':str(path),'q':N.shape[0],'sampled_peak_gain':gains[k],
            'frequency_at_sampled_peak_rad_s':float(omegas[k]),
            'dc_gain':gains[0],'direct_high_frequency_gain':direct,
            'grid_count':len(omegas),
            'disclaimer':'Sampled float64 transfer gain, not an exact H-infinity bound.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True)
    parser.add_argument('--files',required=True,nargs='+');parser.add_argument('--output',default='noise_transfer_results.csv')
    args=parser.parse_args();A,B,C,L=load_system(args.input)
    rows=[evaluate(path,L.rows) for path in args.files]
    with Path(args.output).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for x in rows:print(x)
