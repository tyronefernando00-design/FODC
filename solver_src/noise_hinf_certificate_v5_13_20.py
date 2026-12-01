"""V5.13.20: exact full-frequency H-infinity interval certificates.

For stable rational (N,J,Cz,D), G(s)=D+Cz(sI-N)^(-1)J.
For rational gamma>0 with R=gamma^2 I-D.T D>0, define the real Hamiltonian
  H=[ N+J R^-1 D.T Cz,          J R^-1 J.T;
      -Cz.T(I+D R^-1 D.T)Cz,  -(N+J R^-1 D.T Cz).T ].

A standard singular-value/Hamiltonian identity implies that gamma is a
singular value of G(i*omega) iff i*omega is an eigenvalue of H.  The
characteristic polynomial det(sI-H) is even.  Substituting s=i*sqrt(x)
produces a rational polynomial f(x).  An exact Sturm count of roots of
f(x) in [0,infinity), plus R>0, verifies ||G||_infty < gamma: no
singular-value crossing is possible as frequency varies, and the
high-frequency limit satisfies D.T D < gamma^2 I.

Tests use EXACT rational arithmetic. A numerical initial estimate only
sets the first trial; it is not part of either mathematical certificate.
A failed strict threshold establishes ||G||_infty >= gamma when
N is Hurwitz.  Thus rational upper/lower endpoints enclose the norm.

The method is appropriate for small/moderate q.  Larger q can fall back
to the exact conservative Lyapunov certificate.
"""
from __future__ import annotations
import math
import sympy as sp


def _leading_positive(M):
    M=sp.Matrix(M)
    if M.rows!=M.cols or M!=M.T:return False
    for j in range(1,M.rows+1):
        v=M[:j,:j].det(method='domain-ge')
        if v.is_positive is not True:return False
    return True


def _exact_hurwitz(N):
    """Routh-Hurwitz principal-minor test for an exact rational N."""
    N=sp.Matrix(N);q=N.rows
    if q!=N.cols or any(v.is_Rational is not True for v in N):
        raise ValueError('N must be a real rational square matrix')
    if q==0:return True
    t=sp.Symbol('t')
    cf=N.charpoly(t).all_coeffs()  # leading monic a_0 through a_q
    # Hurwitz: H_ij=a_{2j-i}, using 1-based indexing.
    H=sp.Matrix(q,q,lambda i,j: cf[2*(j+1)-(i+1)]
         if 0<=2*(j+1)-(i+1)<=q else sp.S.Zero)
    for k in range(1,q+1):
        if H[:k,:k].det(method='domain-ge').is_positive is not True:return False
    return True


def _construct(observer,r):
    N,J,E=(sp.Matrix(observer[key]) for key in ('N','J','E'))
    q=N.rows
    if N.cols!=q or J.rows!=q or E.rows<r or E.cols!=J.cols or r>q:
        raise ValueError('Invalid observer N,J,E dimensions')
    for M in (N,J,E):
        if any(v.is_Rational is not True for v in M):
            raise ValueError('H-infinity certification requires exact rational N,J,E')
    if not _exact_hurwitz(N):
        raise ValueError('Observer N is not certifiably Hurwitz')
    return N,J,sp.eye(q)[:r,:],E[:r,:]


def exact_hamiltonian_threshold(observer,r,gamma,*,prepared=None,record_polynomial=False):
    """Decide strict Hinf < rational gamma, with exact Sturm root counting.

    Returns (ok, info).  A false result means Hinf >= gamma for the
    validated stable observer.  No floating-point decisions are involved.
    """
    N,J,Cz,D=prepared if prepared is not None else _construct(observer,r)
    gamma=sp.Rational(gamma)
    if gamma<=0:raise ValueError('Threshold must be strictly positive')
    inputs=J.cols;q=N.rows
    R=gamma**2*sp.eye(inputs)-D.T*D
    if not _leading_positive(R):
        return False,{'decision':'DIRECT_FEEDTHROUGH_NOT_BELOW_THRESHOLD',
                      'gamma_exact':str(gamma),'stable_verified':True}
    if q==0:
        return True,{'decision':'EXACT_DIRECT_GAIN_BELOW_THRESHOLD','gamma_exact':str(gamma),
                     'imaginary_axis_root_count':0,'stable_verified':True}
    Ri=R.inv()
    At=N+J*Ri*D.T*Cz
    H=(At.row_join(J*Ri*J.T)).col_join(
        (-Cz.T*(sp.eye(r)+D*Ri*D.T)*Cz).row_join(-At.T))
    s=sp.Symbol('s'); x=sp.Symbol('x')
    cfs=H.charpoly(s).all_coeffs()
    degree=len(cfs)-1
    if any(v!=0 for i,v in enumerate(cfs) if (degree-i)%2):
        raise AssertionError('Hamiltonian characteristic polynomial is not even')
    root_poly=sp.Poly(sum(v*(-x)**((degree-i)//2) for i,v in enumerate(cfs)
                          if (degree-i)%2==0),x,domain=sp.QQ)
    if root_poly.is_zero:
        raise AssertionError('Unexpected zero Hamiltonian polynomial')
    at_zero=root_poly.eval(0)
    if at_zero==0:
        count='ZERO_FREQUENCY_ROOT'
        passes=False
    else:
        count=int(root_poly.count_roots(0,sp.oo))
        passes=(count==0)
    info={'gamma_exact':str(gamma),'stable_verified':True,
          'decision':'CERTIFIED_FULL_FREQUENCY_STRICT_BOUND' if passes
                     else 'SINGULAR_VALUE_THRESHOLD_CROSSED',
          'imaginary_axis_root_count':count,
          'polynomial_degree_in_omega_squared':root_poly.degree(),
          'polynomial_at_zero_sign':sp.sign(at_zero).__str__(),
          'direct_feedthrough_PSD':True}
    if record_polynomial:
        # Primitive integer coefficients (positive leading coefficient) save
        # a compact reproducible Sturm certificate.
        _,primitive=root_poly.clear_denoms(convert=True)
        _,primitive=primitive.primitive()
        if primitive.LC()<0:primitive=-primitive
        info['primitive_integer_polynomial_coefficients']=[str(v) for v in primitive.all_coeffs()]
    return passes,info


def certify_hinf_interval(observer,r,*,initial_estimate=None,decimal_places=4,
                          max_bisections=22,keep_endpoint_polynomials=True):
    """Exact decimal-rational bracketing of Hinf, with strict upper bound.

    Numerical initial_estimate affects only search order.  Returns
    rational lower <= Hinf < upper; the upper is a proven full-band bound.
    """
    if not isinstance(decimal_places,int) or not 1<=decimal_places<=8:
        raise ValueError('decimal_places must be 1..8')
    if not 1<=max_bisections<=32:raise ValueError('Invalid bisection limit')
    data=_construct(observer,r)
    scale=10**decimal_places
    estimate=None
    try:
        estimate=float(initial_estimate)
        if not math.isfinite(estimate) or estimate<=0:estimate=None
    except (TypeError,ValueError,OverflowError):pass
    if estimate is None:
        # Initial guesses are not certificates, so cheap float64 norms are fine.
        try:
            import numpy as np
            N,J,Cz,D=data
            tmp=np.array(D,dtype=float)+np.array(Cz,dtype=float)@np.linalg.solve(-np.array(N,dtype=float),np.array(J,dtype=float))
            estimate=max(1.0,float(np.linalg.norm(tmp,2)),float(np.linalg.norm(np.array(D,dtype=float),2)))
        except (ValueError,OverflowError,ArithmeticError):estimate=1.0
    hi=max(1,math.ceil(estimate*1.03*scale))
    trials=0
    while True:
        trials+=1
        passes,_=exact_hamiltonian_threshold(observer,r,sp.Rational(hi,scale),prepared=data)
        if passes:break
        hi*=2
        if trials>18:raise ValueError('Unable to bracket a certified upper threshold')
    lo=0
    # Choose dyadic-range integer bisection; lower endpoint has always failed
    # strict certification, so it is a certified Hinf lower bound.
    for _ in range(max_bisections):
        if hi-lo<=1:break
        mid=(hi+lo)//2
        passes,_=exact_hamiltonian_threshold(observer,r,sp.Rational(mid,scale),prepared=data)
        trials+=1
        if passes:hi=mid
        else:lo=mid
    upper=sp.Rational(hi,scale)
    lower=sp.Rational(lo,scale)
    up_ok,up_info=exact_hamiltonian_threshold(observer,r,upper,prepared=data,
                         record_polynomial=keep_endpoint_polynomials)
    if not up_ok:raise AssertionError('Final upper endpoint did not pass')
    lo_info=None
    if lo>0:
        lo_ok,lo_info=exact_hamiltonian_threshold(observer,r,lower,prepared=data,
                         record_polynomial=keep_endpoint_polynomials)
        if lo_ok:raise AssertionError('Final lower endpoint unexpectedly passed')
    return {'status':'CERTIFIED_HINFINITY_INTERVAL',
            'noise_transfer':'G(s) = E[:r,:] + [I_r 0] (sI-N)^(-1) J',
            'observer_order':data[0].rows,
            'covers':'all real omega, including omega=0 and infinity',
            'certification_method':'exact rational Hamiltonian characteristic polynomial + Sturm root count',
            'precision_decimal_places':decimal_places,
            'lower_bound_exact':str(lower),
            'upper_bound_exact':str(upper),
            'lower_bound_approx':float(lower),
            'upper_bound_approx':float(upper),
            'bound_gap_approx':float(upper-lower),
            'number_of_exact_threshold_checks':trials+1+(1 if lo>0 else 0),
            'upper_threshold_certificate':up_info,
            'lower_threshold_certificate':lo_info,
            'status_note':'Strict upper bound: lower <= ||G||_Hinf < upper. Applies to the verified exact realization, not four-decimal rounded matrices. Not global optimization.'}


def audit_hinf_interval(observer,r,certificate):
    """Recompute exact Hamiltonian/Sturm checks; reject altered interval claims."""
    try:
        if certificate.get('status')!='CERTIFIED_HINFINITY_INTERVAL':return False
        lo=sp.Rational(certificate['lower_bound_exact'])
        hi=sp.Rational(certificate['upper_bound_exact'])
        if not (0<=lo<hi):return False
        data=_construct(observer,r)
        valid_hi,details_hi=exact_hamiltonian_threshold(observer,r,hi,
                    prepared=data,record_polynomial=True)
        if not valid_hi or details_hi!=certificate.get('upper_threshold_certificate'):return False
        if lo>0:
            valid_lo,details_lo=exact_hamiltonian_threshold(observer,r,lo,
                    prepared=data,record_polynomial=True)
            if valid_lo or details_lo!=certificate.get('lower_threshold_certificate'):return False
        return True
    except (ValueError,ArithmeticError,AssertionError,KeyError,TypeError,sp.PolynomialError):
        return False
