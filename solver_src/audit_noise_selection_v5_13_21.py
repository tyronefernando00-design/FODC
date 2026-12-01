"""Recompute every exact V5.13.21 H-infinity comparison and choice."""
import argparse,json
from pathlib import Path
from certified_noise_selection_v5_13_21 import audit_certified_noise_selection

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--selection',required=True,type=Path,
                    help='Path to certified_noise_selection.json')
    ap.add_argument('--target-dimension',type=int,required=True,
                    help='Number r of target-functionals (rows of L)')
    args=ap.parse_args()
    if args.target_dimension<1:ap.error('--target-dimension must be positive')
    result=json.loads(args.selection.read_text())
    passed=audit_certified_noise_selection(result,args.target_dimension)
    print('INDEPENDENT EXACT CERTIFIED-NOISE SELECTION AUDIT:',
          'PASS' if passed else 'FAIL')
    if result.get('certified_count'):
        print('Ranking:',result.get('status'))
        print('Selected candidate:',result.get('selected_candidate_id'))
        print('Exact norm interval: ['+result['selected_lower_exact']+', '+
              result['selected_upper_exact']+')')
    raise SystemExit(0 if passed else 2)

if __name__=='__main__':main()
