"""Chain decision procedure for the minimum functional-observer order (V5.25 research).

Every witness subspace S (dim d = n-p-q) of an observable pair (A,C) is a direct
sum of at most p chains  z, Az, ..., A^(k-1)z  lying in ker C ∩ ker L whose exit
vectors C A^k z are linearly independent (Kronecker-structure lemma).  Hence an
order q is feasible iff, for some partition (k_1..k_m) of d with m <= p, some
choice of start vectors z_i in N_{k_i} = ker[M; MA; ...; MA^(k_i-1)], M=[C;L],
gives a subspace passing condition (S).

Per partition the parameter set U (exits independent, chains independent) is a
Zariski-open subset of a vector space, so it is irreducible, the rank of the
reduced pencil is constant on U, and the number of finite eigenvalues of the
projected pencil is upper-semicontinuous.  A partition is infeasible on all of U
when it fails at a generic point.  We test generic behaviour with start vectors
drawn uniformly from [-2^bits, 2^bits]; by the Schwartz-Zippel lemma a failure
caused by an unlucky draw has probability at most D/2^bits per draw (D = degree
of the relevant minor, far below 2^20 for the sizes handled here), and draws are
independent.  Outcomes are labelled 'exact' when no randomness is involved.
"""
import collections, random, time
import sympy as sp
from chain_witness_search_v5_24 import ChainSpaces, partitions, chain_matrix
from audit_certificates_v5_13_9 import independent_witness_check


def decide_order(A, C, L, q, spaces=None, bits=64, draws=2, rng=None):
    """Return (feasible, witness Z or None, list of partition records)."""
    n, p = A.rows, C.rows
    d = n - p - q
    spaces = spaces or ChainSpaces(A, C, L)
    rng = rng or random.Random(0x5eed)
    records = []
    if d <= 0:
        return (d == 0), None, [{'partition': [], 'outcome': 'empty witness', 'kind': 'exact'}]
    for lengths in partitions(d, min(p, d)):
        cnt = collections.Counter(lengths)
        dims = {k: spaces.basis(k).cols for k in cnt}
        if any(dims[k] == 0 for k in cnt):
            records.append({'partition': list(lengths), 'outcome': 'start space empty', 'kind': 'exact'}); continue
        if any(cnt[k] > dims[k] for k in cnt):
            records.append({'partition': list(lengths), 'outcome': 'more chains than start-space dimension', 'kind': 'exact'}); continue
        Bs = [spaces.basis(k) for k in lengths]
        outs = []
        for _ in range(draws):
            starts = [B * sp.Matrix([rng.randint(-2**bits, 2**bits) for _ in range(B.cols)]) for B in Bs]
            ex = sp.Matrix.hstack(*[C * (A**k) * z for z, k in zip(starts, lengths)])
            if ex.rank() < len(lengths):
                outs.append('exits dependent'); continue
            Z = chain_matrix(A, starts, lengths)
            if Z.rank() != d:
                outs.append('chains dependent'); continue
            r = independent_witness_check(A, C, L, Z, q)
            if r.get('status') == 'PASS':
                records.append({'partition': list(lengths), 'outcome': 'PASS', 'kind': 'exact'})
                return True, Z, records
            if r.get('condition_A') == 'PASS' and 'rank_Lcal_V' in r:
                outs.append('(S) fails: %d finite eigenvalue(s)' % (r['rank_Lcal_V'] - r['staircase_observability_rank']))
            else:
                outs.append('(A)/(S) fails: ' + str(r.get('reason')))
        records.append({'partition': list(lengths), 'outcome': ' / '.join(sorted(set(outs))),
                        'kind': 'randomized', 'draws': draws, 'bits': bits})
    return False, None, records


def decide_qmin(A, C, L, q_lo=0, q_hi=None, bits=64, draws=2, time_limit=None, log=None):
    """Scan q = q_lo, q_lo+1, ... ; return dict with q_min (or None) and per-order records."""
    A, C, L = sp.Matrix(A), sp.Matrix(C), sp.Matrix(L)
    n, p = A.rows, C.rows
    obs = sp.Matrix.vstack(*[C * A**k for k in range(n)]).rank()
    if obs != n:
        return {'status': 'NOT_APPLICABLE', 'reason': 'pair (A,C) not observable'}
    q_hi = n - p if q_hi is None else q_hi
    spaces = ChainSpaces(A, C, L)
    rng = random.Random(0x5eed)
    t0 = time.time(); orders = {}
    for q in range(q_lo, q_hi + 1):
        if time_limit and time.time() - t0 > time_limit:
            return {'status': 'TIME_LIMIT', 'orders': orders, 'reached': q}
        feas, Z, rec = decide_order(A, C, L, q, spaces, bits, draws, rng)
        orders[q] = {'feasible': feas, 'partitions': rec}
        if log: log(f'q={q}: ' + ('FEASIBLE' if feas else 'infeasible'))
        if feas:
            return {'status': 'DECIDED', 'q_min': q, 'witness': Z, 'orders': orders,
                    'seconds': round(time.time() - t0, 2)}
    return {'status': 'NO_ORDER_FOUND', 'orders': orders}
