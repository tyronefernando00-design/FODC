"""Matrices typed as text, systems loaded from files, and resumable batch runs.

    parse_matrix('[1 2; -1/3 0.25]')        -> [['1', '2'], ['-1/3', '0.25']]
    load_system('case_0092.json')           -> {'A': ..., 'B': ..., 'C': ..., 'L': ...}
    run_batch('cases/', 'results/')         -> one row per system; results.csv grows as
                                               it goes, and a re-run skips finished systems.
"""
import csv
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from ._core import design
from ._solver import FODCError, NotFunctionallyObservable

__all__ = ['parse_matrix', 'load_system', 'find_systems', 'run_batch', 'BATCH_COLUMNS']

_NUMBER = re.compile(r'^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?(/\d+)?$')


def parse_matrix(text, name='matrix'):
    """Parse a matrix written as in MATLAB: '[1 2; 3 4]', '1, 2; 3, 4' or one row per line.

    Entries may be integers, decimals ('0.25', '1e-3') or fractions ('-1/3'); they are kept
    as strings, so they are used exactly.  Returns a list of rows."""
    if not isinstance(text, str):
        raise TypeError(f'{name}: expected text such as "[1 2; 3 4]".')
    s = text.strip()
    if s.startswith('['):
        if not s.endswith(']'):
            raise ValueError(f'{name}: "[" without a closing "]".')
        s = s[1:-1]
    rows = [r.strip() for r in re.split(r'[;\n]', s)]
    rows = [r for r in rows if r]
    if not rows:
        raise ValueError(f'{name} is empty.')
    out = []
    for i, r in enumerate(rows, 1):
        toks = [t for t in re.split(r'[\s,]+', r) if t]
        for t in toks:
            if not _NUMBER.match(t):
                hint = ' (write "-2", not "- 2")' if t in '+-' else ''
                raise ValueError(f'{name}, row {i}: "{t}" is not a number{hint}.')
        out.append(toks)
    widths = {len(r) for r in out}
    if len(widths) != 1:
        raise ValueError(f'{name}: rows have different lengths ({", ".join(str(len(r)) for r in out)}).')
    return out


def _pick(d, key):
    for k in (key, key.lower()):
        if k in d:
            return d[k]
    raise KeyError(f'no matrix "{key}" in the file (found: {", ".join(sorted(d))}).')


def load_system(path):
    """Load A, B, C, L from a .json file (keys "A", "B", "C", "L"; entries numbers or
    strings such as "1/3") or a MATLAB .mat file (variables A, B, C, L; needs SciPy).
    Matrices in a .json file may also be MATLAB-style text such as "[1 2; 3 4]"."""
    p = Path(path)
    if p.suffix.lower() == '.json':
        d = json.loads(p.read_text())
        sys_ = {}
        for k in 'ABCL':
            v = _pick(d, k)
            sys_[k] = parse_matrix(v, k) if isinstance(v, str) else v
        return sys_
    if p.suffix.lower() == '.mat':
        try:
            from scipy.io import loadmat
        except ImportError as e:  # pragma: no cover
            raise ImportError('Reading .mat files needs SciPy (pip install scipy).') from e
        d = loadmat(str(p))
        sys_ = {}
        for k in 'ABCL':
            v = _pick(d, k)
            if v.dtype == object:
                raise ValueError(f'{k} in {p.name} is not a numeric matrix (save sym matrices '
                                 'as double, or use a .json file with strings such as "1/3").')
            sys_[k] = v.astype(float).tolist() if v.dtype.kind in 'fiub' else v.tolist()
        return sys_
    raise ValueError(f'{p.name}: use a .json or .mat file.')


def find_systems(source, workdir=None):
    """List the system files in a folder (sorted), a .zip file (extracted to workdir), a
    single file, or a list of files."""
    if isinstance(source, (list, tuple)):
        return [Path(s) for s in source]
    p = Path(source)
    if p.is_file() and p.suffix.lower() == '.zip':
        dest = Path(workdir or tempfile.mkdtemp(prefix='fodc_inputs_'))
        with zipfile.ZipFile(p) as z:
            z.extractall(dest)
        p = dest
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f'{source} not found.')
    files = [f for f in p.rglob('*') if f.suffix.lower() in ('.json', '.mat')
             and not f.name.startswith(('.', '_')) and '__MACOSX' not in f.parts]
    return sorted(files, key=lambda f: (f.parent.as_posix(), f.name))


BATCH_COLUMNS = ['system', 'n', 'p', 'm', 'r', 'q0', 'q_min', 'q_LB', 'status', 'audit',
                 'proved_minimum', 'checks_pass', 'rounded_entries', 'seconds', 'message', 'file']


_INT_COLUMNS = ('n', 'p', 'm', 'r', 'q0', 'q_min', 'q_LB', 'rounded_entries')


def _typed(row):
    """A results.csv row with numbers as numbers (missing values stay '')."""
    out = dict(row)
    for k in _INT_COLUMNS:
        if out.get(k) not in ('', None):
            out[k] = int(out[k])
    if out.get('seconds') not in ('', None):
        out['seconds'] = float(out['seconds'])
    return out


def _shape(M):
    return (len(M), len(M[0]) if len(M) else 0)


def run_batch(source, output_dir, *, resume=True, display=True, keep_work=False, **options):
    """Run fodc.design on every system in `source` and record the results in `output_dir`.

    source      a folder of .json/.mat files, a .zip of them, one file, or a list of files
    output_dir  receives results.csv (one row per system, written as soon as it finishes)
                and observers/<system>.json (the solver's full reply, with the exact
                observer and certificate)
    resume      skip systems already in results.csv, so an interrupted run continues
    options     passed to fodc.design (e.g. hard_timeout=600, round_digits=None)

    Returns the rows of results.csv as a list of dicts (earlier rows included)."""
    out = Path(output_dir)
    (out / 'observers').mkdir(parents=True, exist_ok=True)
    csv_path = out / 'results.csv'
    files = find_systems(source, workdir=out / '_inputs')
    names = [f.stem if [g.stem for g in files].count(f.stem) == 1 else
             f'{f.parent.name}_{f.stem}' for f in files]

    rows = []
    has_header = False
    if resume and csv_path.exists():
        with open(csv_path, newline='') as fh:
            reader = csv.DictReader(fh)
            has_header = reader.fieldnames == BATCH_COLUMNS
            if has_header:
                rows = [_typed(r) for r in reader if r.get('system')]
    done = {r['system'] for r in rows}
    new_file = not has_header
    fh = open(csv_path, 'w' if new_file else 'a', newline='')
    writer = csv.DictWriter(fh, fieldnames=BATCH_COLUMNS)
    if new_file:
        writer.writeheader()
        fh.flush()
        rows = []

    todo = [(n, f) for n, f in zip(names, files) if n not in done]
    if display:
        skipped = len(files) - len(todo)
        print(f'FODC batch: {len(files)} systems' + (f', {skipped} already done' if skipped else '')
              + f'. Results: {csv_path}', flush=True)
    options.setdefault('verbose', False)
    options['display'] = False
    t_all = time.time()
    try:
        for k, (name, f) in enumerate(todo, 1):
            row = dict.fromkeys(BATCH_COLUMNS, '')
            row.update(system=name, file=str(f))
            t0 = time.time()
            res = None
            if display:
                print(f'[{k}/{len(todo)}] {name}', end='', flush=True)
            try:
                S = load_system(f)
                (n, m), (p, _), (r, _) = _shape(S['B']), _shape(S['C']), _shape(S['L'])
                row.update(n=n, p=p, m=m, r=r)
                if display:
                    print(f' (n = {n}) ...', end='', flush=True)
                res = design(S['A'], S['B'], S['C'], S['L'], **{'interactive': False, **options})
                if not res.functionally_observable:
                    row.update(status='NOT_FUNCTIONALLY_OBSERVABLE', message=res.message)
                else:
                    lb = res.lower_bound or {}
                    row.update(q0=res.q0, q_min=res.q_min, q_LB=lb.get('q_LB', ''), status=res.status,
                               audit=res.audit, proved_minimum='YES' if res.proved_minimum else 'NO',
                               checks_pass='YES' if res.observer and res.observer.checks_pass else 'NO',
                               rounded_entries=res.rounding['entries_changed'])
                    (out / 'observers' / f'{name}.json').write_text(json.dumps(res.reply, indent=1))
            except NotFunctionallyObservable as e:
                row.update(status='NOT_FUNCTIONALLY_OBSERVABLE', message=e.message)
            except FODCError as e:
                row.update(status=e.code, message=e.message)
            except (ValueError, KeyError, TypeError, OSError) as e:
                row.update(status='BAD_FILE', message=str(e))
            finally:
                if res is not None and not keep_work:
                    shutil.rmtree(res.work_directory, ignore_errors=True)
            row['seconds'] = round(time.time() - t0, 1)
            row['message'] = ' '.join(str(row['message']).split())[:300]
            writer.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())
            rows.append(_typed(row))
            if display:
                what = (f"q_min = {row['q_min']}  ({row['status']}, audit {row['audit']})"
                        if row['q_min'] != '' else row['status'])
                print(f' {what}  {row["seconds"]} s', flush=True)
    except KeyboardInterrupt:
        if display:
            print('\nStopped. Run again with the same output folder to continue.', flush=True)
    finally:
        fh.close()
    if display:
        print(_summary(rows, time.time() - t_all), flush=True)
    return rows


def _summary(rows, seconds):
    from collections import Counter
    c = Counter(r['status'] for r in rows)
    tight = sum(1 for r in rows if r['q_min'] not in ('', None) and str(r['q_min']) == str(r['q_LB']))
    certified = sum(1 for r in rows if r.get('proved_minimum') == 'YES')
    parts = ', '.join(f'{k} {v}' for k, v in sorted(c.items()))
    return (f'Done: {len(rows)} systems ({parts}); {certified} certified minimum, '
            f'q_min = q_LB in {tight}. This session: {seconds:.0f} s.')
