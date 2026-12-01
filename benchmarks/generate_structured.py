"""FODC V1.0 structured benchmark: 600 reproducible systems in 8 classes.

Complements the 1,000 dense random integer systems (which are all observable and generic)
with decimal, sparse, physical, decoupled, repeated-eigenvalue, unobservable-but-functionally-
observable and low-order-functional systems.

Every case satisfies rank C = p, rank L = r and rank [C; L] = p + r (the standing assumptions).
Functional observability is NOT forced except in class UNOBS (constructed to hold) - a genuine
NOT_FUNCTIONALLY_OBSERVABLE result is a valid outcome, and n0 / functional observability are
recorded in case_index.csv from exact rank computations.

Usage:  python3 generate_structured.py <output_dir>
"""
import csv, hashlib, json, random, sys
from fractions import Fraction
from pathlib import Path

from sympy import Matrix, QQ, Rational, eye, zeros
from sympy.polys.matrices import DomainMatrix

SEED = 20261128
CLASSES = ['DECIMAL', 'SPARSE_INT', 'SPARSE_DEC', 'MASS_SPRING', 'BLOCK', 'REPEATED_EIG',
           'UNOBS_FO', 'LOWORDER_L']
PER_CLASS = 75
rng = random.Random(SEED)
INTENT = {'fo': False}   # set by a maker when the case must be functionally observable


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


def rdec():
    """Decimal with 1-3 places; magnitude 0.01-100 (log-uniform), random sign."""
    dp = rng.choice([1, 2, 3])
    mag = 10 ** rng.uniform(-2, 2)
    v = round(rng.choice([-1, 1]) * mag, dp)
    if v == 0:
        v = rng.choice([-1, 1]) * 10 ** (-dp)
    return Rational(str(v))


def dense(rows, cols, gen):
    return Matrix(rows, cols, lambda i, j: gen())


def sparse(rows, cols, gen, density):
    M = Matrix(rows, cols, lambda i, j: gen() if rng.random() < density else 0)
    for i in range(rows):                       # no zero rows (outputs / functionals must be real)
        if all(M[i, j] == 0 for j in range(cols)):
            M[i, rng.randrange(cols)] = gen()
    return M


def unimodular(n, ops=None):
    """Integer matrix with det = +-1 (integer inverse): product of few elementary operations."""
    T = eye(n)
    for _ in range(ops or n):
        i, j = rng.sample(range(n), 2)
        T[i, :] = T[i, :] + rng.choice([-1, 1]) * T[j, :]
    return T


def transform(A, B, C, L, T):
    Ti = T.inv()
    return T * A * Ti, T * B, C * Ti, L * Ti


def dims(n):
    p = rng.randint(1, 5)
    r = rng.randint(1, 5)
    while p + r > n:
        p, r = rng.randint(1, 5), rng.randint(1, 5)
    return p, rng.randint(1, 3), r


# ---------------- classes ----------------
def make_decimal(n):
    p, m, r = dims(n)
    return dense(n, n, rdec), dense(n, m, rdec), dense(p, n, rdec), dense(r, n, rdec)


def make_sparse_int(n):
    p, m, r = dims(n)
    d = rng.uniform(0.15, 0.35)
    g = lambda: ri(nonzero=True)
    return sparse(n, n, g, d), sparse(n, m, g, 0.4), sparse(p, n, g, 0.3), sparse(r, n, g, 0.3)


def make_sparse_dec(n):
    p, m, r = dims(n)
    d = rng.uniform(0.15, 0.35)
    return sparse(n, n, rdec, d), sparse(n, m, rdec, 0.4), sparse(p, n, rdec, 0.3), sparse(r, n, rdec, 0.3)


def make_mass_spring(n):
    """k masses in a chain (n = 2k): states [positions; velocities]; integer or decimal parameters."""
    if n % 2:
        n += 1 if n < 30 else -1
    k = n // 2
    use_dec = rng.random() < 0.5
    par = (lambda lo, hi: Rational(str(round(rng.uniform(lo, hi), 2)))) if use_dec else \
          (lambda lo, hi: Rational(rng.randint(max(1, int(lo)), int(hi))))
    mass = [par(1, 5) for _ in range(k)]
    spring = [par(1, 10) for _ in range(k + 1)]        # wall-m1, m1-m2, ..., mk-wall (last may be 0)
    damp = [par(0, 2) if use_dec else Rational(rng.randint(0, 2)) for _ in range(k + 1)]
    if rng.random() < 0.5:
        spring[-1] = 0
        damp[-1] = 0                                   # free end
    K = zeros(k, k)
    D = zeros(k, k)
    for i in range(k):
        K[i, i] = spring[i] + spring[i + 1]
        D[i, i] = damp[i] + damp[i + 1]
        if i + 1 < k:
            K[i, i + 1] = K[i + 1, i] = -spring[i + 1]
            D[i, i + 1] = D[i + 1, i] = -damp[i + 1]
    Mi = Matrix.diag(*[1 / x for x in mass])
    A = Matrix.vstack(Matrix.hstack(zeros(k, k), eye(k)), Matrix.hstack(-Mi * K, -Mi * D))
    p = rng.randint(1, min(5, k))
    m = rng.randint(1, min(3, k))
    r = rng.randint(1, min(5, n - p))
    pos_meas = sorted(rng.sample(range(k), p))
    C = Matrix(p, n, lambda i, j: 1 if j == pos_meas[i] else 0)
    if rng.random() < 0.3:                             # some relative-position sensors
        for i in range(p):
            j = pos_meas[i]
            if j + 1 < k:
                C[i, j + 1] = -1
    forced = rng.sample(range(k), m)
    B = Matrix(n, m, lambda i, j: (1 / mass[forced[j]]) if i == k + forced[j] else 0)
    # functionals: velocities, relative positions, momenta - avoid rows equal to measured ones
    L = zeros(r, n)
    i = 0
    tries = 0
    while i < r and tries < 200:
        tries += 1
        kind = rng.choice(['vel', 'relpos', 'mom', 'pos'])
        row = zeros(1, n)
        a = rng.randrange(k)
        if kind == 'vel':
            row[0, k + a] = 1
        elif kind == 'pos':
            row[0, a] = 1
        elif kind == 'relpos' and a + 1 < k:
            row[0, a], row[0, a + 1] = 1, -1
        elif kind == 'mom':
            for j in range(k):
                row[0, k + j] = mass[j]
        else:
            continue
        if rank(C.col_join(L[:i, :]).col_join(row)) == p + i + 1:
            L[i, :] = row
            i += 1
    if i < r:
        L = L[:i, :]
    return A, B, C, L


def make_block(n):
    p, m, r = dims(n)
    nb = rng.randint(2, min(4, n // 2))
    cuts = sorted(rng.sample(range(2, n - 1), nb - 1)) if n > 4 else [n // 2]
    sizes = [b - a for a, b in zip([0] + cuts, cuts + [n])]
    A = zeros(n, n)
    off = 0
    starts = []
    for s in sizes:
        starts.append(off)
        A[off:off + s, off:off + s] = dense(s, s, ri)
        off += s
    if rng.random() < 0.5:                              # weak one-way coupling between neighbours
        for b in range(len(sizes) - 1):
            i = starts[b + 1] + rng.randrange(sizes[b + 1])
            j = starts[b] + rng.randrange(sizes[b])
            A[i, j] = ri(nonzero=True)
    B = sparse(n, m, ri, 0.5)
    # outputs from a subset of blocks; functionals possibly spanning blocks
    blocks = list(range(len(sizes)))
    seen = set(rng.sample(blocks, max(1, len(blocks) - 1)))
    C = zeros(p, n)
    for i in range(p):
        b = rng.choice(sorted(seen))
        for j in range(starts[b], starts[b] + sizes[b]):
            C[i, j] = ri()
        if all(C[i, j] == 0 for j in range(n)):
            C[i, starts[b]] = 1
    L = dense(r, n, ri)
    INTENT['fo'] = rng.random() < 0.85                  # usually functionally observable
    if INTENT['fo']:                                    # functionals only on seen blocks
        for b in blocks:
            if b not in seen:
                L[:, starts[b]:starts[b] + sizes[b]] = zeros(r, sizes[b])
    return A, B, C, L


def make_repeated(n):
    """Jordan structure with repeated eigenvalues, hidden by an integer unimodular similarity."""
    p, m, r = dims(n)
    J = zeros(n, n)
    i = 0
    limit_blocks = rng.random() < 0.85                  # usually: at most p Jordan blocks per eigenvalue
    INTENT['fo'] = limit_blocks
    used = set()
    while i < n:
        lam = rng.choice([v for v in (-3, -2, -1, 0, 1, 2) if v not in used] or [rng.randint(-6, 3)])
        used.add(lam)
        mult = min(n - i, rng.randint(1, 4))
        # split the multiplicity into Jordan blocks
        rem = mult
        nblk = 0
        while rem:
            nblk += 1
            b = rem if (limit_blocks and nblk >= p) else rng.randint(1, rem)
            for t in range(b):
                J[i + t, i + t] = lam
                if t + 1 < b:
                    J[i + t, i + t + 1] = 1
            i += b
            rem -= b
    T = unimodular(n, ops=n + rng.randint(0, n))
    A = T * J * T.inv()
    return A, dense(n, m, ri), dense(p, n, ri), dense(r, n, ri)


def make_unobs_fo(n):
    """x = [x1 (observable, dim n0); x2 (unobservable)]; L depends on x1 only (plus a hidden basis)."""
    p, m, r = dims(n)
    while p + r > n - 1:                                # leave room for an unobservable part
        p, m, r = dims(n)
    n0 = rng.randint(max(p + r, 2), n - 1)
    nu = n - n0
    A11 = dense(n0, n0, ri)
    A21 = dense(nu, n0, ri)
    A22 = dense(nu, nu, ri)
    A = Matrix.vstack(Matrix.hstack(A11, zeros(n0, nu)), Matrix.hstack(A21, A22))
    C = Matrix.hstack(dense(p, n0, ri), zeros(p, nu))
    L = Matrix.hstack(dense(r, n0, ri), zeros(r, nu))
    B = dense(n, m, ri)
    T = unimodular(n, ops=n)
    return transform(A, B, C, L, T)


def make_loworder(n):
    """Rows of L in the row space of [C; CA; CA^2] (small integer combinations): low q_min expected."""
    p, m, r = dims(n)
    A = dense(n, n, ri)
    C = dense(p, n, ri)
    K = C.col_join(C * A).col_join(C * A * A)
    L = Matrix(r, K.rows, lambda i, j: ri() if rng.random() < 0.6 else 0) * K
    return A, dense(n, m, ri), C, L


MAKERS = dict(zip(CLASSES, [make_decimal, make_sparse_int, make_sparse_dec, make_mass_spring,
                            make_block, make_repeated, make_unobs_fo, make_loworder]))


def valid(A, B, C, L):
    p, r = C.rows, L.rows
    if p < 1 or r < 1 or p + r > A.rows:
        return False
    return rank(C) == p and rank(L) == r and rank(C.col_join(L)) == p + r


def to_json(M):
    out = []
    for i in range(M.rows):
        row = []
        for j in range(M.cols):
            v = Rational(M[i, j])
            if v.q == 1:
                row.append(int(v.p))
            else:
                # exact decimal if possible, else exact fraction string
                f = Fraction(int(v.p), int(v.q))
                d = f.denominator
                while d % 2 == 0: d //= 2
                while d % 5 == 0: d //= 5
                if d == 1:
                    s = format(float(f), '.15g')
                    row.append(s if Fraction(s) == f else f'{f.numerator}/{f.denominator}')
                else:
                    row.append(f'{f.numerator}/{f.denominator}')
        out.append(row)
    return out


def m_text(name, M):
    rows = [' '.join(str(x) for x in row) for row in to_json(M)]
    return f'{name} = [\n' + ';\n'.join(rows) + '\n];\n'


def main(outdir):
    out = Path(outdir)
    (out / 'cases').mkdir(parents=True, exist_ok=True)
    index = []
    cid = 0
    for cls in CLASSES:
        for k in range(PER_CLASS):
            n = 5 + (k % 26)                          # n = 5..30 within each class
            for attempt in range(500):
                INTENT['fo'] = cls == 'UNOBS_FO'
                A, B, C, L = MAKERS[cls](n)
                if not valid(A, B, C, L):
                    continue
                if INTENT['fo']:
                    O_ = obs_matrix(A, C)
                    if rank(O_.col_join(L)) != rank(O_):
                        continue
                break
            else:
                raise SystemExit(f'could not generate a valid {cls} case at n={n}')
            cid += 1
            n_ = A.rows
            O = obs_matrix(A, C)
            n0 = rank(O)
            fo = rank(O.col_join(L)) == n0
            rec = {'case_id': cid, 'class': cls, 'n': n_, 'p': C.rows, 'm': B.cols, 'r': L.rows,
                   'A': to_json(A), 'B': to_json(B), 'C': to_json(C), 'L': to_json(L)}
            txt = json.dumps(rec, separators=(',', ':'))
            (out / 'cases' / f'case_{cid:04d}.json').write_text(txt + '\n')
            (out / 'cases' / f'case_{cid:04d}.m').write_text(
                f'% FODC structured benchmark case {cid:04d} ({cls}), seed {SEED}\n'
                + ''.join(m_text(nm, M) for nm, M in (('A', A), ('B', B), ('C', C), ('L', L))))
            index.append({'case_id': cid, 'class': cls, 'n': n_, 'p': C.rows, 'm': B.cols, 'r': L.rows,
                          'n0': n0, 'observable': n0 == n_, 'functionally_observable': fo,
                          'sha256': hashlib.sha256(txt.encode()).hexdigest()})
            print(f'{cid:4d} {cls:12s} n={n_:2d} p={C.rows} m={B.cols} r={L.rows} n0={n0:2d} FO={fo}',
                  flush=True)
    with open(out / 'case_index.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    json.dump({'seed': SEED, 'classes': CLASSES, 'per_class': PER_CLASS, 'total': cid,
               'generator': 'generate_structured.py'}, open(out / 'generation_info.json', 'w'), indent=2)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'FODC_V1_Structured_Benchmark')
