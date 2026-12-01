"""Exact, output-preserving coordinate scaling of an already verified observer.

This does NOT change observer existence, minimum order, or the characteristic
polynomial.  It only changes coordinates of the *additional* augmented
functionals (not the original L rows).  It is an optional implementation
representation; smaller coefficients do not guarantee numerical robustness.
"""
from __future__ import annotations
import math
import sympy as sp


def _log10_abs(x):
    x=sp.sympify(x)
    if x == 0:
        return -math.inf
    if not x.is_Rational:
        try:
            return math.log10(abs(float(x)))
        except (ValueError,OverflowError):
            return -math.inf
    a,b=abs(int(x.p)),int(x.q)
    def l10(n):
        t=str(n)
        m=min(15,len(t))
        return len(t)-m+math.log10(int(t[:m]))
    return l10(a)-l10(b)


def max_log10_coefficient(Lcal,observer):
    maxima=[_log10_abs(v) for m in (Lcal,*(observer[k] for k in ('N','J','H','E'))) for v in m]
    return max(maxima,default=-math.inf)


def recommend_scale_exponent(Lcal,observer,r, max_abs_exponent=160):
    """Exact design, approximate search for a shared power-of-ten scaling.

    T=diag(I_r,10**e I_{q-r}). Select the exponent which minimises the
    MAXIMUM log10 magnitude over Lcal,N,J,H,E. This also accounts for the
    amplified top-right block N[:r,r:]; no blind scaling is allowed.
    """
    q=Lcal.rows
    if not (0 <= r <= q):
        raise ValueError('r must be in [0,q]')
    if q==r:
        return 0
    # Values of log(abs(coeff)) plus the slope in e under T M T^-1
    entries=[]
    for key in ('J','H','E'):
        M=observer[key]
        for i in range(M.rows):
            for v in M.row(i):
                lv=_log10_abs(v)
                if lv != -math.inf:
                    entries.append((lv, int(i>=r)))
    for i in range(q):
        for v in Lcal.row(i):
            lv=_log10_abs(v)
            if lv != -math.inf:
                entries.append((lv,int(i>=r)))
    N=observer['N']
    for i in range(q):
        for j in range(q):
            lv=_log10_abs(N[i,j])
            if lv != -math.inf:
                entries.append((lv,int(i>=r)-int(j>=r)))
    if not entries:
        return 0
    scores=[]
    for e in range(-max_abs_exponent,max_abs_exponent+1):
        largest=max(v+s*e for v,s in entries)
        # Choose modest exponent if several exponents give the same max.
        scores.append((round(largest,8),abs(e),e))
    exponent=min(scores)[2]
    if min(scores)[0] >= max(v for v,_ in entries)-1e-8:
        return 0
    return exponent


def transform_observer(A,B,C,L,Lcal,observer,exponent):
    """Return consistently transformed matrices and exact verification.

    wbar=T w, Lbar=T Lcal, Nbar=T N T^-1, Jbar=T J,
    Hbar=T H, Ebar=T E. The first r output components remain Lx.
    """
    Lcal=sp.Matrix(Lcal)
    A,B,C,L=map(sp.Matrix,(A,B,C,L))
    q=Lcal.rows
    r=L.rows
    if r>q or Lcal[:r,:]!=L:
        raise ValueError('Conditioning requires first r rows of Lcal to equal L')
    if not isinstance(exponent,int):
        raise ValueError('Exponent must be integer')
    t=sp.Rational(10)**exponent
    diag=[sp.S.One]*r+[t]*(q-r)
    T=sp.diag(*diag)
    Ti=sp.diag(*[1/x for x in diag])
    d=dict(observer)
    d['N']=T*observer['N']*Ti
    for key in ('J','H','E','P','K','Z'):
        d[key]=T*observer[key]
    d['F']=T*observer['F']*Ti
    d['G']=observer['G']*Ti
    d['sigma']=sp.diag(*diag,*([sp.S.One]*(2*C.rows)))*observer['sigma']
    Lnew=T*Lcal
    assert Lnew[:r,:]==L
    assert d['F']-d['Z']*d['G']==d['N']
    assert d['P']==Lnew-d['E']*C
    assert d['J']==d['K']+d['N']*d['E']
    assert d['H']==d['P']*B
    res=d['P']*A-d['N']*d['P']-d['J']*C
    assert res==sp.zeros(q,A.rows)
    assert d['N']==T*observer['N']*Ti
    assert d['N']*Lnew+d['E']*C*A+d['K']*C==Lnew*A
    assert d['Z']*d['G']==d['F']-d['N']
    d['sylvester_residual']=res
    d['input_residual']=d['H']-d['P']*B
    d['checks']=dict(observer['checks'])
    return Lnew,d,T


def scale_verified_observer(A,B,C,L,Lcal,observer,max_abs_exponent=160):
    old=max_log10_coefficient(Lcal,observer)
    exponent=recommend_scale_exponent(Lcal,observer,L.rows,max_abs_exponent)
    if exponent==0:
        return dict(applied=False, exponent=0,before_log10=old,after_log10=old, T=sp.eye(Lcal.rows), Lcal=Lcal, observer=observer,
                    note='No common decimal coordinate scaling reduced the maximum coefficient.')
    Lnew,d,T=transform_observer(A,B,C,L,Lcal,observer,exponent)
    new=max_log10_coefficient(Lnew,d)
    if new>old+1e-7:
        raise AssertionError('Scaling unexpectedly worsened the computed max coefficient')
    return dict(applied=True,exponent=exponent,before_log10=old,after_log10=new,T=T,Lcal=Lnew,observer=d,
                note='Exact similarity/row scaling, not a guarantee of numerical stability or good condition numbers.')


def rounded_implementation_diagnostics(A,B,C,Lcal,observer,formatter):
    """Quantify equations violated if DISPLAYED four-digit matrices are used.

    Purely diagnostic.  The exact matrices remain the only verified observer.
    A small residual does NOT certify small pole or estimation errors.
    """
    A,B,C,Lcal=map(sp.Matrix,(A,B,C,Lcal))
    rounded={key:sp.Matrix(observer[key].rows,observer[key].cols,
                    lambda i,j:sp.Rational(formatter(observer[key][i,j])))
             for key in ('N','J','H','E')}
    P=Lcal-rounded['E']*C
    resid=P*A-rounded['N']*P-rounded['J']*C
    input_resid=rounded['H']-P*B
    biggest=_log10_abs(max([abs(v) for v in resid] or [sp.S.Zero]))
    largest_input=_log10_abs(max([abs(v) for v in input_resid] or [sp.S.Zero]))
    maxerr=max(_log10_abs(observer[k][i,j]-rounded[k][i,j])
               for k in rounded for i in range(rounded[k].rows) for j in range(rounded[k].cols))
    return {'max_sylvester_residual_log10':biggest,
            'max_input_residual_log10':largest_input,
            'max_entry_rounding_error_log10':maxerr,
            'exact_equations_preserved_by_display_rounding':(resid==sp.zeros(resid.rows,resid.cols) and input_resid==sp.zeros(input_resid.rows,input_resid.cols)),
            'disclaimer':'Four-place display is not a verified implementation; pole and sensitivity errors can be much larger.'}
