"""Exact full-row-rank witness via reduction modulo a prime.

If an integer/rational matrix reduces to full row rank modulo a prime p
that divides NONE of its denominators, it necessarily has full row rank
in characteristic zero. A failed modular trial is inconclusive, never a
proof of rank deficiency; the caller must fall back to exact rank.
"""
import sympy as sp


def _rank_mod_p(rows, prime):
    if not rows:
        return 0
    n=len(rows); m=len(rows[0]); pivot_row=0
    for col in range(m):
        pivot=next((j for j in range(pivot_row,n) if rows[j][col]%prime),None)
        if pivot is None:
            continue
        rows[pivot_row],rows[pivot]=rows[pivot],rows[pivot_row]
        a=rows[pivot_row]
        inv=pow(a[col],-1,prime)
        a[col:]=[(v*inv)%prime for v in a[col:]]
        for j in range(pivot_row+1,n):
            t=rows[j][col]
            if t:
                rows[j][col:]=[(rows[j][k]-t*a[k])%prime for k in range(col,m)]
        pivot_row+=1
        if pivot_row==n:break
    return pivot_row


def full_row_rank_modular_witness(M, primes=(1000003,1000033,1000037)):
    """Return proven full row rank, or None when inconclusive.

    Only works on rational matrices and requires rows<=cols.
    Denominator conflicts and rank deficiencies are inconclusive.
    """
    mat=sp.Matrix(M)
    if mat.rows>mat.cols:
        return None
    vals=[]
    for x in mat:
        v=sp.Rational(x)
        vals.append((int(v.p),int(v.q)))
    for prime in primes:
        if not sp.isprime(prime):
            raise ValueError(f"Modulus must be prime: {prime}")
        if any(den %prime==0 for _,den in vals):
            continue
        flat=[(num%prime)*pow(den%prime,-1,prime)%prime for num,den in vals]
        rows=[flat[i*mat.cols:(i+1)*mat.cols] for i in range(mat.rows)]
        if _rank_mod_p(rows,prime)==mat.rows:
            return {'full_row_rank':True,'method':'exact_modular_minor_witness',
                    'prime':prime,'rows':mat.rows,'cols':mat.cols}
    return None


def full_row_rank_certified(M):
    """Use a modular witness, or an exact rational rank calculation."""
    witness=full_row_rank_modular_witness(M)
    if witness is not None:
        return True,witness
    rank=sp.Matrix(M).rank()
    return rank==M.rows,{'full_row_rank':rank==M.rows,'method':'exact_rational_rank',
                         'rank':rank,'rows':M.rows,'cols':M.cols}
