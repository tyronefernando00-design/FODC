"""Standalone strict full-frequency noise-certificate auditor.

Example:
python audit_noise_hinf_v5_13_20.py \\
  --observer outputs_v5_13/observer_results.json \\
  --certificate outputs_v5_13/noise_hinf_interval_certificate.json
"""
import argparse,json,sys
from pathlib import Path
from audit_certificates_v5_13_9 import mat
from noise_hinf_certificate_v5_13_20 import audit_hinf_interval


def audit_observer_files(observer_file,certificate_file,r):
    source=json.loads(Path(observer_file).read_text(encoding='utf-8'))
    cert=json.loads(Path(certificate_file).read_text(encoding='utf-8'))
    ob={k:mat(source[k]) for k in ('N','J','E')}
    return audit_hinf_interval(ob,r,cert)


def main():
    ap=argparse.ArgumentParser(description='Independently recompute an exact full-band H-infinity interval')
    ap.add_argument('--observer',required=True,help='observer_results.json')
    ap.add_argument('--certificate',required=True,help='noise_hinf_interval_certificate.json')
    ap.add_argument('--target-dimension',type=int,required=True,metavar='R',help='Number of prescribed functionals (rows of L)')
    a=ap.parse_args()
    ok=audit_observer_files(a.observer,a.certificate,a.target_dimension)
    print('PASS: exact frequency-domain certificate independently recomputed' if ok
          else 'FAIL: noise certificate is invalid or not independently verified')
    return 0 if ok else 1

if __name__=='__main__':sys.exit(main())
