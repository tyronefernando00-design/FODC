"""Run benchmark cases through FODC Solver with its DEFAULT options (as FODC.m would, pole selection on).

Usage: python run_default_sample.py <solver_src dir> <cases dir> <out dir> <case ids, comma separated>
Writes <out dir>/case_XXXX.json with the reply summary and stage timings.
"""
import json, os, subprocess, sys, time
from pathlib import Path

src, cases, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
ids = [int(x) for x in sys.argv[4].split(',') if x]
out.mkdir(parents=True, exist_ok=True)
expected = json.loads((cases / 'expected.json').read_text())
rec = lambda x: {'shape': [len(x), len(x[0])], 'rows': [[str(v) for v in r] for r in x]}
for cid in ids:
    case = json.loads((cases / f'case_{cid:04d}.json').read_text())
    work = out / f'work_{cid:04d}'
    work.mkdir(exist_ok=True)
    req = {'protocol': 'FODC-MATLAB-1.0', 'mode': 'initial',
           'system': {k: rec(case[k]) for k in 'ABCL'}, 'work_directory': str(work), 'options': {}}
    (work / 'request.json').write_text(json.dumps(req))
    t0 = time.time()
    marks = {}
    proc = subprocess.Popen([sys.executable, '-u', 'fodc_engine.py', '--request', str(work / 'request.json'),
                             '--response', str(work / 'response.json')], cwd=src, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=dict(os.environ, SYMPY_GROUND_TYPES='gmpy'))
    with open(work / 'console.log', 'w') as log:
        for line in proc.stdout:
            log.write(line)
            t = round(time.time() - t0, 1)
            if '[CHAIN DECISION]' in line and 'certify' not in marks:
                marks['certify'] = t
            if 'Optimizing the observer parameters' in line and 'design_start' not in marks:
                marks['design_start'] = t
            if '[AUDIT] Starting' in line:
                marks['audit_start'] = t
    proc.wait()
    total = round(time.time() - t0, 1)
    r = json.loads((work / 'response.json').read_text()) if (work / 'response.json').exists() else {}
    m = r.get('minimum') or {}
    o = r.get('default_observer') or {}
    e = expected[str(cid)]
    summary = {'case': cid, **e, 'status': r.get('status'), 'code': r.get('code'),
               'message': (r.get('message') or '')[:300],
               'q_min_default': m.get('q'), 'min_status': m.get('status'),
               'q_matches_benchmark': m.get('q') == e['q_min'],
               'audit': (r.get('independent_audit') or {}).get('status'),
               'exact_checks': all((o.get('exact_checks') or {'x': False}).values()),
               'accepted': o.get('accepted'), 'poles_changed': r.get('poles_changed'),
               'run_default_poles': [str(x) for x in (r.get('run_default_poles') or [])][:40],
               'tuning_status': r.get('tuning_status'), 'luenberger_note': r.get('luenberger_note'),
               'max_coefficient': o.get('max_abs_NJHE'), 'float64': {k: o.get(k) for k in o if 'float' in k and 'matrices' not in k},
               'notes': (o.get('notes') or '')[:300],
               'seconds_total': total, 'seconds_to_certified_order': marks.get('certify'),
               'seconds_design_start': marks.get('design_start'), 'seconds_audit_start': marks.get('audit_start'),
               'exit_code': proc.returncode}
    (out / f'case_{cid:04d}.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ('case', 'n', 'p', 'q_min', 'q_min_default', 'status',
                                               'accepted', 'poles_changed', 'tuning_status', 'seconds_total')}),
          flush=True)
