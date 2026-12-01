"""Exactly parsed real/complex poles for V5.13.23.

Only rational real and imaginary parts are accepted. All complex numbers
must occur in conjugate pairs, and the full list must be in the open LHP.
This is intentionally NOT a general symbolic-expression parser.
"""
from __future__ import annotations
from collections import Counter
import re
import sympy as sp


class PoleSpecificationError(ValueError):
    pass


def parse_pole_list(spec, q):
    if q < 0:
        raise PoleSpecificationError('Observer order must be nonnegative')
    items = spec.split(',') if isinstance(spec, str) else list(spec)
    if len(items) != q:
        raise PoleSpecificationError(f'Observer order q={q} requires exactly {q} poles; received {len(items)}')
    poles = []
    for raw in items:
        if isinstance(raw, str):
            item = raw.strip()
            if not item or len(item) > 90 or not re.fullmatch(r'[0-9+\-*/().\sijIJ]+', item):
                raise PoleSpecificationError(f'Unsupported pole expression {raw!r}; use e.g. -1/2 or -1+2j')
            item = re.sub(r'(?<=\d)\s*([ijIJ])\b', '*I', item).replace('j', 'I').replace('i', 'I')
            try:
                lam = sp.sympify(item, locals={'I': sp.I}, evaluate=True)
            except Exception as exc:
                raise PoleSpecificationError(f'Cannot parse pole {raw!r}') from exc
        else:
            lam = sp.sympify(raw)
        real, imag = sp.simplify(sp.re(lam)), sp.simplify(sp.im(lam))
        # Convert finite decimal literals to their exact base-ten rational values.
        if real.is_Float: real = sp.Rational(str(real))
        if imag.is_Float: imag = sp.Rational(str(imag))
        if real.is_Rational is not True or imag.is_Rational is not True:
            raise PoleSpecificationError(f'Pole {raw!r}: real and imaginary parts must be rational numbers')
        if real >= 0:
            raise PoleSpecificationError(f'Pole {raw!r} must have strictly negative real part')
        poles.append(real + sp.I*imag)
    tally = Counter(poles)
    for pole, multiplicity in tally.items():
        if sp.im(pole) != 0 and tally[sp.conjugate(pole)] != multiplicity:
            raise PoleSpecificationError(f'Complex pole {pole} is missing its conjugate with equal multiplicity')
    return poles


def default_poles(q):
    return [sp.Integer(-i) for i in range(1, q + 1)]


def exact_pole_report(poles):
    return [str(z) for z in poles]


def real_target_polynomial(poles, s=None):
    """Build a real exact target polynomial without expanding complex factors.

    The spectral list may include conjugate pairs and repeated poles.
    Real Gaussian-rational poles contribute linear factors; pairs contribute
    rational quadratic factors (s-a)**2+b**2.
    """
    poles=parse_pole_list(poles,len(poles))
    if s is None:s=sp.Symbol('s')
    counts=Counter(poles)
    result=sp.Poly(1,s,domain=sp.QQ)
    while counts:
        la, multiplicity=next(iter(counts.items()))
        a,b=sp.re(la),sp.im(la)
        if b:
            mate=sp.conjugate(la)
            if counts.pop(mate,0)!=multiplicity:
                raise PoleSpecificationError('Unpaired complex poles in target')
            factor=sp.Poly(s**2-2*a*s+a*a+b*b,s,domain=sp.QQ)
        else:
            factor=sp.Poly(s-a,s,domain=sp.QQ)
        counts.pop(la,None)
        result=result*factor**multiplicity
    return result
