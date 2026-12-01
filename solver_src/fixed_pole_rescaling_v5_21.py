"""V5.21 exact uniform coordinate-rescaling helper for modal observer realizations.

Its sole purpose is to evaluate prescribed coefficient bounds without moving
user-selected poles or changing the observer transfer function. It MUST NOT be
advertised as a way of improving intrinsic numerical conditioning.

Given modal exact observer:
    wdot = N w + J y + H u; zhat = C_z w + E y,
set w' = 2**(-k) w. Then
    N'=N, J'=2**(-k)J, H'=2**(-k)H, C_z'=2**k C_z,
    P'=2**(-k)P, E'=E.
The exact observer is algebraically equivalent.  E and the transfer function
are invariant. Floating point acceptance MUST be rechecked separately.
"""
from __future__ import annotations
import sympy as sp


def _exact_matrix(M):
    M=sp.Matrix(M)
    if any(not isinstance(sp.sympify(v),sp.Rational) for v in M):
        raise ValueError('Only rational exact observer matrices are supported')
    return M


def rescale_modal_exact(modal, limit=2000, max_exponent=2):
    """Find the smallest allowed dyadic scaling meeting strict N,J,H,E limit.

    Return {'status':'SCALED'|'ALREADY_BELOW_LIMIT'|'E_FLOOR'|'N_FLOOR'|
                       'SCALE_CAP' , 'realization': ... (on success)}.
    Any accepted candidate requires independent numerical screening; k <= 2
    by default avoids an arbitrarily tiny state scale and huge extra C_z.
    """
    if sp.Rational(limit)<=0 or int(max_exponent)!=max_exponent or max_exponent<0:
        raise ValueError('positive limit and nonnegative integral max_exponent required')
    M={name:_exact_matrix(modal[name]) for name in ('N','J','H','C_z','E','P')}
    q=M['N'].rows
    if M['N'].cols!=q or M['J'].rows!=q or M['H'].rows!=q or M['P'].rows!=q or M['C_z'].cols!=q:
        raise ValueError('inconsistent observer-state dimensions')
    if M['C_z'].rows!=M['E'].rows or M['E'].cols!=M['J'].cols:
        raise ValueError('inconsistent output dimensions')
    if any(abs(v)>=limit for v in M['E']):
        return {'status':'E_FLOOR','exponent':None,'realization':None}
    if any(abs(v)>=limit for v in M['N']):
        return {'status':'N_FLOOR','exponent':None,'realization':None}
    for k in range(int(max_exponent)+1):
        sc=sp.Rational(1,2**k)
        if all(abs(sc*v)<limit for name in ('J','H') for v in M[name]):
            out={**modal,**M}
            out['J']=sc*M['J'];out['H']=sc*M['H']
            out['P']=sc*M['P'];out['C_z']=M['C_z']/sc
            out['T_similarity']=sc*sp.eye(q)
            return {'status':'ALREADY_BELOW_LIMIT' if k==0 else 'SCALED',
                    'exponent':k,'realization':out,
                    'note':'Exact observer equivalence; numerical conditioning NOT certified'}
    return {'status':'SCALE_CAP','exponent':None,'realization':None}
