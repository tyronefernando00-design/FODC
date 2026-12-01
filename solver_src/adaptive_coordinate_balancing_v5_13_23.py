"""V5.13.23: scale-aware, exactly verified diagonal coordinate balancing.

For T=diag(I_r,10**e_r,...,10**e_{q-1}), preserve original L exactly.
The LP MINIMAX score uses floating logarithms ONLY to choose integer exponents.
The candidate is applied in rational arithmetic and the original Sylvester,
input and output identities are checked exactly.

Crucial: small coefficients do NOT certify good numerical conditioning.
log10(cond_2(T))=max(e)-min(e), which is reported for every candidate.
"""
from __future__ import annotations
import math
import numpy as np
import sympy as sp
from scipy.optimize import linprog
from observer_coordinate_scaling_v5_13_15 import _log10_abs,max_log10_coefficient


def _rows_and_logs(Lcal,ob,r):
    q=Lcal.rows; m=q-r
    logs=[]; vecs=[]
    for M in (Lcal,ob['J'],ob['H'],ob['E']):
        for i in range(M.rows):
            for v in M.row(i):
                z=_log10_abs(v)
                if math.isfinite(z):
                    vec=np.zeros(m)
                    if i>=r:vec[i-r]=1
                    logs.append(z);vecs.append(vec)
    N=ob['N']
    for i in range(q):
        for j in range(q):
            z=_log10_abs(N[i,j])
            if math.isfinite(z):
                vec=np.zeros(m)
                if i>=r:vec[i-r]+=1
                if j>=r:vec[j-r]-=1
                logs.append(z);vecs.append(vec)
    return np.asarray(logs,dtype=float), np.asarray(vecs,dtype=float).reshape((-1,m))


def suggest_exponents(Lcal,ob,r,*,max_spread=6,max_absolute_exponent=None,radix=2):
    """Choose integer exponents by LP and bounded integer coordinate search.

    max_spread is an upper bound for log10(kappa_2(T)).  Zero is always
    feasible. This is a *representation* objective, not a robustness bound.
    """
    q=Lcal.rows;m=q-r
    if m<=0:return [0]*q
    if not isinstance(max_spread,int) or max_spread<0:
        raise ValueError('max_spread must be a nonnegative integer')
    if radix not in (2,10):raise ValueError('radix must be 2 or 10')
    step=math.log10(radix)
    logs,vecs=_rows_and_logs(Lcal,ob,r)
    if len(logs)==0 or max_spread==0:return [0]*q
    if max_absolute_exponent is None:
        max_absolute_exponent=min(2000,max(30,int(math.ceil(max(logs)))+10))
    # Variables e[0:m], lower bound ell, upper bound u, and maximum log score t.
    # Include original r coordinates (exponent zero) in [ell,u].
    A=[];b=[]
    for z,v in zip(logs,vecs):
        rr=np.zeros(m+3);rr[:m]=v;rr[-1]=-1
        A.append(rr);b.append(-z)
    for i in range(m):
        v=np.zeros(m+3);v[i]=1;v[-2]=-1; A.append(v);b.append(0) # e_i <= u
        v=np.zeros(m+3);v[i]=-1;v[-3]=1; A.append(v);b.append(0) # ell <= e_i
    rr=np.zeros(m+3);rr[-2]=1;rr[-3]=-1;A.append(rr);b.append(max_spread) # u-ell <= bound
    bounds=[(-max_absolute_exponent,max_absolute_exponent)]*m + [(-max_absolute_exponent,0),(0,max_absolute_exponent),(None,None)]
    c=np.zeros(m+3);c[-1]=1
    try:res=linprog(c,A_ub=np.asarray(A),b_ub=np.asarray(b),bounds=bounds,method='highs')
    except (ValueError,OverflowError):return [0]*q
    if not res.success:return [0]*q
    exps=np.rint(res.x[:m]/step).astype(int)
    def eligible(t):
        return (int(t.max(initial=0))-int(t.min(initial=0)))*step<=max_spread+1e-9 and np.max(np.abs(t))*step<=max_absolute_exponent+1e-9
    def cost(t):
        if not eligible(t):return math.inf
        return float(np.max(logs+vecs@(t*step)))
    # Repair any 1-unit spread error caused by rounding the real LP solution.
    if not eligible(exps):
        options=[np.zeros(m,dtype=int)]
        spread_count=int(max_spread/step+1e-9)
        for lower in range(-spread_count,1):
            upper=lower+spread_count
            options.append(np.clip(exps,lower,upper))
        exps=min(options,key=lambda x:(cost(x),int(np.max(np.abs(x)))))
    if cost(exps)>=cost(np.zeros(m,dtype=int))-1e-7:exps=np.zeros(m,dtype=int)
    # Integer local polishing, maintaining the promised scale-spread limit.
    for _ in range(12):
        moved=False
        for i in range(m):
            old=cost(exps)
            best=old;best_vec=None
            for jump in (-5,-3,-2,-1,1,2,3,5):
                candidate=exps.copy();candidate[i]+=jump
                z=cost(candidate)
                if z<best-1e-8:
                    best=z;best_vec=candidate
            if best_vec is not None:
                exps=best_vec;moved=True
        if not moved:break
    return [0]*r+[int(x) for x in exps]


def change_exact(A,B,C,L,Lcal,ob,exponents,*,radix=2):
    """Exact diagonal output-preserving similarity; verify original equations."""
    A,B,C,L,Lcal=map(sp.Matrix,(A,B,C,L,Lcal))
    q=Lcal.rows;r=L.rows
    if len(exponents)!=q or any(int(e)!=e for e in exponents) or any(exponents[i] for i in range(r)):
        raise ValueError('Invalid output-preserving exponent vector')
    if Lcal[:r,:]!=L:raise ValueError('First r augmented rows must be L')
    if radix not in (2,10):raise ValueError('radix must be 2 or 10')
    scales=[sp.Rational(radix)**int(e) for e in exponents]
    inv=[1/z for z in scales]
    T=sp.diag(*scales);Ti=sp.diag(*inv)
    result=dict(ob)
    result['N']=sp.Matrix(q,q,lambda i,j:scales[i]*ob['N'][i,j]*inv[j])
    for key in ('J','H','E','P','K','Z'):
        mat=ob[key]
        result[key]=sp.Matrix(mat.rows,mat.cols,lambda i,j:scales[i]*mat[i,j])
    result['F']=sp.Matrix(q,q,lambda i,j:scales[i]*ob['F'][i,j]*inv[j])
    gg=ob['G'];result['G']=sp.Matrix(gg.rows,gg.cols,lambda i,j:gg[i,j]*inv[j])
    transformed=sp.Matrix(q,Lcal.cols,lambda i,j:scales[i]*Lcal[i,j])
    result['sigma']=sp.Matrix.vstack(transformed,C*A,C)
    if result['P']!=transformed-result['E']*C:raise AssertionError('P identity failed')
    if result['H']!=result['P']*B:raise AssertionError('H input identity failed')
    if result['P']*A-result['N']*result['P']-result['J']*C!=sp.zeros(q,A.rows):
        raise AssertionError('Sylvester identity failed')
    if result['J']!=result['K']+result['N']*result['E']:
        raise AssertionError('J identity failed')
    if result['F']-result['Z']*result['G']!=result['N']:
        raise AssertionError('N=F-ZG failed')
    if transformed[:r,:]!=L:raise AssertionError('Target functional changed')
    result['sylvester_residual']=sp.zeros(q,A.cols)
    result['input_residual']=sp.zeros(q,B.cols)
    result['checks']=dict(ob['checks'])
    return transformed,result


def invariant_target_row_floor(Lcal,ob,r):
    """Invariance lower bound for ANY output-preserving (T,D) row change.

    Top r rows of Lcal, J, H and E remain unchanged when
    T[:r,:]=[I_r 0] and D[:r,:]=0. Therefore the largest absolute
    coefficient over all design matrices cannot fall below this number.
    This result is about a FIXED observer representation family, not
    about all different feasible Z or pole-placement solutions.
    """
    values=[]
    for name,mat in (('Lcal',Lcal),('J',ob['J']),('H',ob['H']),('E',ob['E'])):
        for i in range(r):
            for v in mat.row(i):
                z=_log10_abs(v)
                if math.isfinite(z):values.append((z,name))
    if not values:return {'log10':-math.inf,'source':'zero'}
    best=max(values)
    return {'log10':best[0], 'source':best[1]+' first r rows'}


def float64_pole_diagnostic(ob):
    """Descriptive diagnostics, NOT an exact pole or stability certificate."""
    try:
        from scipy.optimize import linear_sum_assignment
        mat=ob['N']
        ar=np.array([[float(v) for v in mat.row(i)] for i in range(mat.rows)])
        eig,vecs=np.linalg.eig(ar)
        target=np.asarray([float(v) for v in ob['poles']])
        ii,jj=linear_sum_assignment(np.abs(eig[:,None]-target[None,:]))
        err=float(np.max(np.abs(eig[ii]-target[jj])))
        cond=float(np.linalg.cond(vecs))
        if not (math.isfinite(err) and math.isfinite(cond)):
            raise ArithmeticError('Nonfinite eigensystem diagnostics')
        return {'status':'COMPUTED_FLOAT64_NOT_CERTIFIED',
                'max_pole_error':err,'eigenvector_condition':cond}
    except (ArithmeticError,ValueError,OverflowError,np.linalg.LinAlgError) as exc:
        return {'status':'NOT_RELIABLE','reason':str(exc)}


def balance_verified_observer(A,B,C,L,Lcal,ob,*,max_spread=6,radix=2):
    before=max_log10_coefficient(Lcal,ob)
    floor=invariant_target_row_floor(Lcal,ob,L.rows)
    exps=suggest_exponents(Lcal,ob,L.rows,max_spread=max_spread,radix=radix)
    new_l,new_o=change_exact(A,B,C,L,Lcal,ob,exps,radix=radix) if any(exps) else (Lcal,ob)
    after=max_log10_coefficient(new_l,new_o)
    if after>before+1e-7:raise AssertionError('Minimax balancing worsened coefficient score')
    scale_spread=(max(exps)-min(exps))*math.log10(radix)
    assert scale_spread<=max_spread+1e-8
    return {'applied':bool(any(exps)),'exponents':exps,'radix':radix,
            'before_log10':before,'after_log10':after,
            'scale_spread_log10':scale_spread,'maximum_spread_allowed':max_spread,
            'target_row_lower_bound_log10':floor['log10'],
            'target_row_lower_bound_source':floor['source'],
            'Lcal':new_l,'observer':new_o,
            'note':'Exact similarity and preserved original target; coefficient reduction is NOT a conditioning or round-off certificate.'}
