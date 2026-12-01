"""FODC V1.0 large-system benchmark: 100 reproducible random systems with
n = 20..30, p = 1..4, r = 1..4, m = 1..3 (each drawn uniformly), seed 20261129 + 1.

A, B, C, L have small integer entries in [-3, 3] (A dense; B, C, L dense, nonzero).
Functional observability is not forced; n0, observable and functionally_observable are
recorded from exact rank computations. Every case satisfies rank C = p, rank L = r and
rank [C; L] = p + r.

Usage:  python3 generate_large.py <output_dir>
"""
import csv, hashlib, json, random, sys
from pathlib import Path

from sympy import Matrix, QQ
from sympy.polys.matrices import DomainMatrix

SEED = 20261130
N_CASES = 100
rng = random.Random(SEED)


def rank(M):
    return DomainMatrix.from_Matrix(M).convert_to(QQ).rank()


def obs_matrix(A, C):
    O, M = C, C
    for _ in range(A.rows - 1):
        M = M * A
        O = O.col_join(M)
    return O


def rmat(r, c):
    return Matrix(r, c, lambda i, j: rng.randint(-3, 3))


def to_json(M):
    return [[int(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]


def m_text(name, M):
    return f'{name} = [\n' + ';\n'.join(' '.join(str(x) for x in row) for row in to_json(M)) + '\n];\n'


def main(outdir):
    out = Path(outdir)
    (out / 'cases').mkdir(parents=True, exist_ok=True)
    index = []
    for cid in range(1, N_CASES + 1):
        n = rng.randint(20, 30); p = rng.randint(1, 4); r = rng.randint(1, 4); m = rng.randint(1, 3)
        while True:
            A, B, C, L = rmat(n, n), rmat(n, m), rmat(p, n), rmat(r, n)
            if any(B) and rank(C) == p and rank(L) == r and rank(C.col_join(L)) == p + r:
                break
        O = obs_matrix(A, C)
        n0 = rank(O)
        fo = rank(O.col_join(L)) == n0
        rec = {'case_id': cid, 'class': 'LARGE_RANDOM', 'n': n, 'p': p, 'm': m, 'r': r,
               'A': to_json(A), 'B': to_json(B), 'C': to_json(C), 'L': to_json(L)}
        txt = json.dumps(rec, separators=(',', ':'))
        (out / 'cases' / f'case_{cid:04d}.json').write_text(txt + '\n')
        (out / 'cases' / f'case_{cid:04d}.m').write_text(
            f'% FODC large-system benchmark case {cid:04d}, seed {SEED}\n'
            + ''.join(m_text(nm, M) for nm, M in (('A', A), ('B', B), ('C', C), ('L', L))))
        index.append({'case_id': cid, 'class': 'LARGE_RANDOM', 'n': n, 'p': p, 'm': m, 'r': r,
                      'n0': n0, 'observable': n0 == n, 'functionally_observable': fo,
                      'sha256': hashlib.sha256(txt.encode()).hexdigest()})
        print(f'{cid:4d} n={n:2d} p={p} m={m} r={r} n0={n0:2d} FO={fo}', flush=True)
    with open(out / 'case_index.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    json.dump({'seed': SEED, 'total': N_CASES, 'ranges': {'n': [20, 30], 'p': [1, 4], 'r': [1, 4], 'm': [1, 3]},
               'entries': [-3, 3], 'generator': 'generate_large.py'},
              open(out / 'generation_info.json', 'w'), indent=2)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'FODC_V1_Large_Benchmark')
