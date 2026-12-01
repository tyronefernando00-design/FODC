"""FODC V1.0 sensor-selection benchmark: 300 reproducible systems in which every sensor
measures exactly one state, i.e. every row of C is a unit vector e_j^T (distinct j).

Three families of A (100 cases each, n = 5..30):
  SENSOR_DENSE    dense small-integer A (generic coupling)
  SENSOR_SPARSE   sparse integer A, density 0.15-0.35 (typical engineering models)
  SENSOR_NETWORK  very sparse A: self-dynamics plus 1-3 couplings per state (interconnected
                  networks, where a few sensors may leave parts of the state unobservable)

Functionals: in half the cases every row of L is a unit vector picking an UNMEASURED state
(estimate selected states); otherwise L has small-integer rows (estimate combinations).
L_type is recorded in case_index.csv.

Observability and functional observability are NOT forced; n0, observable and
functionally_observable are recorded from exact rank computations. Every case satisfies
rank C = p, rank L = r, rank [C; L] = p + r.

Usage:  python3 generate_sensor.py <output_dir>
"""
import csv, hashlib, json, random, sys
from pathlib import Path

from sympy import Matrix, QQ
from sympy.polys.matrices import DomainMatrix

SEED = 20261129
CLASSES = ['SENSOR_DENSE', 'SENSOR_SPARSE', 'SENSOR_NETWORK']
PER_CLASS = 100
rng = random.Random(SEED)


def rank(M):
    return DomainMatrix.from_Matrix(M).convert_to(QQ).rank()


def obs_matrix(A, C):
    O, M = C, C
    for _ in range(A.rows - 1):
        M = M * A
        O = O.col_join(M)
    return O


def ri(lo=-2, hi=2, nonzero=False):
    while True:
        v = rng.randint(lo, hi)
        if v or not nonzero:
            return v


def make_A(cls, n):
    if cls == 'SENSOR_DENSE':
        return Matrix(n, n, lambda i, j: ri())
    if cls == 'SENSOR_SPARSE':
        d = rng.uniform(0.15, 0.35)
        return Matrix(n, n, lambda i, j: ri(nonzero=True) if rng.random() < d else 0)
    A = Matrix.zeros(n, n)                      # SENSOR_NETWORK
    for i in range(n):
        if rng.random() < 0.8:
            A[i, i] = ri(-3, 1, nonzero=True)
        for j in rng.sample([k for k in range(n) if k != i], rng.randint(1, 3)):
            A[i, j] = ri(nonzero=True)
    return A


def make_case(cls, n):
    A = make_A(cls, n)
    p = rng.randint(1, min(5, n - 1))
    r = rng.randint(1, min(5, n - p))
    m = rng.randint(1, 3)
    B = Matrix(n, m, lambda i, j: ri() if rng.random() < 0.5 else 0)
    sensed = sorted(rng.sample(range(n), p))
    C = Matrix(p, n, lambda i, j: 1 if j == sensed[i] else 0)
    unit_L = rng.random() < 0.5
    if unit_L:
        targets = sorted(rng.sample([j for j in range(n) if j not in sensed], r))
        L = Matrix(r, n, lambda i, j: 1 if j == targets[i] else 0)
    else:
        L = Matrix(r, n, lambda i, j: ri())
    return A, B, C, L, ('UNIT' if unit_L else 'GENERAL'), sensed


def valid(A, B, C, L):
    p, r = C.rows, L.rows
    return rank(L) == r and rank(C.col_join(L)) == p + r and any(B)


def to_json(M):
    return [[int(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]


def m_text(name, M):
    return f'{name} = [\n' + ';\n'.join(' '.join(str(x) for x in row) for row in to_json(M)) + '\n];\n'


def main(outdir):
    out = Path(outdir)
    (out / 'cases').mkdir(parents=True, exist_ok=True)
    index = []
    cid = 0
    for cls in CLASSES:
        for k in range(PER_CLASS):
            n = 5 + (k % 26)
            for _ in range(500):
                A, B, C, L, ltype, sensed = make_case(cls, n)
                if valid(A, B, C, L):
                    break
            else:
                raise SystemExit(f'could not generate {cls} n={n}')
            cid += 1
            O = obs_matrix(A, C)
            n0 = rank(O)
            fo = rank(O.col_join(L)) == n0
            rec = {'case_id': cid, 'class': cls, 'n': n, 'p': C.rows, 'm': B.cols, 'r': L.rows,
                   'A': to_json(A), 'B': to_json(B), 'C': to_json(C), 'L': to_json(L)}
            txt = json.dumps(rec, separators=(',', ':'))
            (out / 'cases' / f'case_{cid:04d}.json').write_text(txt + '\n')
            (out / 'cases' / f'case_{cid:04d}.m').write_text(
                f'% FODC sensor-selection benchmark case {cid:04d} ({cls}), seed {SEED}\n'
                f'% sensors measure states {[j + 1 for j in sensed]} (1-based); L type {ltype}\n'
                + ''.join(m_text(nm, M) for nm, M in (('A', A), ('B', B), ('C', C), ('L', L))))
            index.append({'case_id': cid, 'class': cls, 'n': n, 'p': C.rows, 'm': B.cols, 'r': L.rows,
                          'L_type': ltype, 'sensed_states': ' '.join(str(j + 1) for j in sensed),
                          'n0': n0, 'observable': n0 == n, 'functionally_observable': fo,
                          'sha256': hashlib.sha256(txt.encode()).hexdigest()})
            print(f'{cid:4d} {cls:14s} n={n:2d} p={C.rows} r={L.rows} L={ltype:7s} n0={n0:2d} FO={fo}',
                  flush=True)
    with open(out / 'case_index.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    json.dump({'seed': SEED, 'classes': CLASSES, 'per_class': PER_CLASS, 'total': cid,
               'generator': 'generate_sensor.py'}, open(out / 'generation_info.json', 'w'), indent=2)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'FODC_V1_Sensor_Benchmark')
