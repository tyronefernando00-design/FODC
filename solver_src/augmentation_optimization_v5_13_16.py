"""Output-preserving exact augmentation-family transformations and numerical screening.

For a verified observer for Lcal=[L;R], all matrices
    Lcal' = T Lcal + D C,
    T = [[I_r, 0],[M,S]], det(S) != 0, D[:r,:]=0,
represent the same [C;Lcal] rowspace and ker([C;Lcal]).  Transform
    N'=T N T^-1; J'=T J; H'=T H; E'=T E + D;
    P'=T P; K'=T K - N' D.
The first r estimates remain exactly the original Lx. These are
representations of ONE kernel; exploring other Z kernels is separate.

All accepted transformations are checked with exact SymPy arithmetic.
Floating-point LP/greedy scores are candidate-selection heuristics only.
"""
from __future__ import annotations
import itertools
import math
import numpy as np
import sympy as sp
from scipy.optimize import linprog
from observer_coordinate_scaling_v5_13_15 import max_log10_coefficient, _log10_abs


def _float_mat(M):
    return np.array([[float(v) for v in M.row(i)] for i in range(M.rows)],dtype=float)


def _scalar_float(x):
    try: return float(x)
    except (OverflowError, ValueError): return math.copysign(math.inf,float(sp.sign(x)))


def estimate_metrics(Lcal, ob):
    """Heuristic double precision diagnostics; never claims stability guarantees."""
    q=ob['N'].rows
    values=[_log10_abs(t) for M in (Lcal,ob['N'],ob['J'],ob['H'],ob['E']) for t in M]
    score=max(values,default=-math.inf)
    result={'max_coefficient_log10':round(score,6)}
    try:
        nf=_float_mat(ob['N'])
        eigs=np.linalg.eigvals(nf)
        desired=np.array([float(v) for v in ob['poles']])
        if len(eigs)==len(desired) and np.all(np.isfinite(eigs)):
            # Assignment by minimum-distance bijection; q<=15 normally.
            from scipy.optimize import linear_sum_assignment
            I,J=linear_sum_assignment(np.abs(eigs[:,None]-desired[None,:]))
            result['float64_max_pole_error']=float(np.max(np.abs(eigs[I]-desired[J])))
            _,vecs=np.linalg.eig(nf)
            result['float64_eigenvector_condition']=float(np.linalg.cond(vecs))
        else:
            result['float64_max_pole_error']=math.inf
            result['float64_eigenvector_condition']=math.inf
    except (ValueError,OverflowError,np.linalg.LinAlgError):
        result['float64_max_pole_error']=math.inf
        result['float64_eigenvector_condition']=math.inf
    return result


def _exact_change(A,B,C,L,Lcal,ob,T,D=None):
    """Apply and verify an exact output-preserving row-affine transformation."""
    A,B,C,L,Lcal=map(sp.Matrix,(A,B,C,L,Lcal))
    T=sp.Matrix(T)
    q,p,r=Lcal.rows,C.rows,L.rows
    D=sp.zeros(q,p) if D is None else sp.Matrix(D)
    if T.shape!=(q,q) or D.shape!=(q,p):raise ValueError('T or D shape mismatch')
    if T[:r,:]!=sp.Matrix.hstack(sp.eye(r),sp.zeros(r,q-r)):
        raise ValueError('First r rows of T must preserve original L')
    if D[:r,:]!=sp.zeros(r,p):raise ValueError('First r rows of D must be zero')
    if T.det()==0:raise ValueError('T must be invertible')
    Ti=T.inv()
    Lnew=T*Lcal+D*C
    if Lnew[:r,:]!=L:raise AssertionError('Original functional changed')
    new=dict(ob)
    new['N']=T*ob['N']*Ti
    new['J']=T*ob['J']
    new['H']=T*ob['H']
    new['E']=T*ob['E']+D
    new['P']=T*ob['P']
    new['K']=T*ob['K']-new['N']*D
    # Preserve an identity N=F-ZG, but these F/G are NOT a newly solved
    # affine standard parameterisation relative to sigma' when D!=0.
    new['F']=T*ob['F']*Ti
    new['G']=ob['G']*Ti
    new['Z']=T*ob['Z']
    new['sigma']=sp.Matrix.vstack(Lnew,C*A,C)
    assert new['N']==new['F']-new['Z']*new['G']
    assert new['N']*Lnew+new['E']*C*A+new['K']*C==Lnew*A
    assert new['P']==Lnew-new['E']*C
    assert new['P']*A-new['N']*new['P']-new['J']*C==sp.zeros(q,A.rows)
    assert new['H']==new['P']*B
    assert new['J']==new['K']+new['N']*new['E']
    # Similarity N' = T N T^-1 exactly preserves the characteristic polynomial.
    new['sylvester_residual']=sp.zeros(q,A.rows)
    new['input_residual']=sp.zeros(q,B.cols)
    new['checks']=dict(ob['checks'])
    return Lnew,new


def diagonal_balancing(Lcal,ob,r,max_exponent=120):
    """LP minimize max log10 magnitude over Lcal,N,J,H,E, free aux scales.

    All accepted scales are integer decimal powers; zero is always a candidate.
    LP uses logs for *ranking only*; verification is exact elsewhere.
    """
    q=Lcal.rows
    if q==r:return [0]*q
    m=q-r
    entries=[]
    for M in (Lcal,ob['J'],ob['H'],ob['E']):
        for i in range(M.rows):
            for v in M.row(i):
                s=_log10_abs(v)
                if math.isfinite(s):
                    vec=np.zeros(m);vec[i-r]=1 if i>=r else 0
                    entries.append((s,vec))
    for i in range(q):
        for j in range(q):
            s=_log10_abs(ob['N'][i,j])
            if math.isfinite(s):
                vec=np.zeros(m)
                if i>=r:vec[i-r]+=1
                if j>=r:vec[j-r]-=1
                entries.append((s,vec))
    if not entries:return [0]*q
    # x[0:m] is rowwise exponent; x[-1] is minimax objective.
    mat=np.array([np.r_[v,-1.] for _,v in entries])
    b=-np.array([v for v,_ in entries])
    res=linprog([0.]*m+[1.],A_ub=mat,b_ub=b,bounds=[(-max_exponent,max_exponent)]*m+[(None,None)],method='highs')
    if not res.success:return [0]*q
    exp=np.rint(res.x[:m]).astype(int)
    # Exact log magnitude scored from original entries, no exponent rounding loss.
    def cost(z):return max(s+float(np.dot(v,z)) for s,v in entries)
    if cost(np.zeros(m))<=cost(exp):exp=np.zeros(m,dtype=int)
    for _ in range(6):
        changed=False
        for j in range(m):
            best=cost(exp); choice=exp[j]
            for delta in (-2,-1,1,2):
                test=exp.copy();test[j]=int(max(-max_exponent,min(max_exponent,test[j]+delta)))
                s=cost(test)
                if s<best-1e-8:best=s;choice=int(test[j])
            if choice!=exp[j]:exp[j]=choice;changed=True
        if not changed:break
    return [0]*r+[int(v) for v in exp]


def measured_row_offsets(A,C,Lcal,E,r):
    """LP row-by-row shift D of aux rows, balancing E' and Lcal'.

    Rounding to bounded-denominator rationals makes the final change exact.
    The minimax problem only concerns E and Lcal, not an overall condition
    number. The transformation is reversible and never changes Z.
    """
    from fractions import Fraction
    q,p=Lcal.rows,C.rows
    Cnp=_float_mat(C)
    D=sp.zeros(q,p)
    for i in range(r,q):
        l=np.array([_scalar_float(v) for v in Lcal.row(i)])
        e=np.array([_scalar_float(v) for v in E.row(i)])
        if not np.all(np.isfinite(l)) or not np.all(np.isfinite(e)):
            continue
        # min t s.t. -t <= l + d C <=t; -t <= e+d <=t
        R=np.vstack([Cnp.T,-Cnp.T,np.eye(p),-np.eye(p)])
        rhs=np.r_[-l,l,-e,e]
        Aub=np.column_stack([R,-np.ones(R.shape[0])])
        try:
            res=linprog(np.r_[np.zeros(p),1.],A_ub=Aub,b_ub=rhs,bounds=[(None,None)]*p+[(0,None)],method='highs')
        except (ValueError,OverflowError):continue
        if not res.success:continue
        row=[sp.Rational(Fraction(float(x)).limit_denominator(10000)) for x in res.x[:p]]
        for j in range(p):D[i,j]=row[j]
    return D


def optimize_representation(A,B,C,L,Lcal,ob,*,balance=True,measured_offsets=True):
    """Choose between original, per-aux scaling, and C-row shifts.

    Improvement criterion: max log10 absolute coefficient over Lcal,N,J,H,E.
    Always returns an exactly verified observer; heuristic does not certify
    floating-point sensitivity.
    """
    q=Lcal.rows;r=L.rows
    original=max_log10_coefficient(Lcal,ob)
    best=(Lcal,ob,'original',original)
    if q<=r:
        return {'Lcal':Lcal,'observer':ob,'before_log10':original,'after_log10':original,
                'selected':'original','exponents':[0]*q,'measured_offsets_applied':False}
    exponent=diagonal_balancing(Lcal,ob,r) if balance else [0]*q
    scales=[sp.Rational(10)**e for e in exponent]
    T=sp.diag(*scales)
    if any(e!=0 for e in exponent):
        L1,O1=_exact_change(A,B,C,L,Lcal,ob,T)
        val=max_log10_coefficient(L1,O1)
        if val<best[3]-1e-8:best=(L1,O1,'individual scaling',val)
    if measured_offsets:
        # For both candidates, optimally shift added directions using C.
        for lcur,ocur,mode,_ in [best,(Lcal,ob,'original',original)]:
            D=measured_row_offsets(A,C,lcur,ocur['E'],r)
            if D==sp.zeros(q,C.rows):continue
            try:
                lnew,onew=_exact_change(A,B,C,L,lcur,ocur,sp.eye(q),D)
                v=max_log10_coefficient(lnew,onew)
                if v<best[3]-1e-8:best=(lnew,onew,mode+' and measured-row offsets',v)
            except (AssertionError,ValueError,OverflowError):pass
    return {'Lcal':best[0],'observer':best[1], 'before_log10':original,
            'after_log10':best[3],'selected':best[2], 'exponents':exponent,
            'measured_offsets_applied':'offsets' in best[2]}


def shear_refinement(A,B,C,L,Lcal,ob,*,max_steps=4):
    """Greedy EXACT row-shear changes with floating-point candidate screening.

    T = I + k e_i e_j^T, i>=r, i!=j. This always preserves first r
    functional rows and is unimodular as a row operation. Candidate scoring
    is approximate, each accepted change is verified exactly.
    """
    from fractions import Fraction
    r,q=L.rows,Lcal.rows
    if q<=r:return Lcal,ob,[]
    Lcur,ocur=Lcal,ob
    accepted=[]
    for _ in range(max_steps):
        N=_float_mat(ocur['N']); J=_float_mat(ocur['J']);
        H=_float_mat(ocur['H']);E=_float_mat(ocur['E']);LL=_float_mat(Lcur)
        current=max(max(float(np.max(np.abs(X))) if X.size else 0 for X in (N,J,H,E,LL)),1e-300)
        best=(current,None)
        for i in range(r,q):
            for j in range(q):
                if i==j:continue
                options={-3.,-2.,-1.,-.5,.5,1.,2.,3.}
                dot=float(np.dot(N[j,:],N[j,:]))
                if dot>1e-30:
                    c=-float(np.dot(N[i,:],N[j,:]))/dot
                    if math.isfinite(c):
                        f=Fraction(c).limit_denominator(100)
                        if f and abs(float(f))<100:options.add(float(f))
                for k in options:
                    if k==0:continue
                    TT=np.eye(q);TT[i,j]=k
                    Ti=np.eye(q);Ti[i,j]=-k
                    NN=TT@N@Ti
                    mats=[NN,TT@J,TT@H,TT@E,TT@LL]
                    cost=max(float(np.max(np.abs(x))) for x in mats if x.size)
                    if np.isfinite(cost) and cost<best[0]*(1.-1e-5):
                        best=(cost,(i,j,k))
        if best[1] is None:break
        i,j,k=best[1]
        kk=sp.Rational(str(k))
        T=sp.eye(q);T[i,j]=kk
        Lnew,Onew=_exact_change(A,B,C,L,Lcur,ocur,T)
        newcost=max_log10_coefficient(Lnew,Onew)
        previous=max_log10_coefficient(Lcur,ocur)
        if newcost>=previous-1e-6:break
        Lcur,ocur=Lnew,Onew
        accepted.append({'target_auxiliary_row':i,'source_row':j,'factor':str(kk),
                         'max_log10_after':round(newcost,6)})
    return Lcur,ocur,accepted


def optimise_full_affine_family(A,B,C,L,Lcal,ob,*,shear_steps=4):
    """Best verified candidate among original, balancing, affine shifts, shears."""
    original=max_log10_coefficient(Lcal,ob)
    initial=optimize_representation(A,B,C,L,Lcal,ob)
    best=(initial['Lcal'],initial['observer'],initial['selected'],initial['after_log10'])
    history=[]
    if shear_steps:
        for lc,oo,origin,_ in (best,(Lcal,ob,'original',original)):
            sh,obs,ops=shear_refinement(A,B,C,L,lc,oo,max_steps=shear_steps)
            if ops:
                met=max_log10_coefficient(sh,obs)
                history.append({'start':origin,'steps':ops,'final_log10':round(met,6)})
                if met<best[3]-1e-8:best=(sh,obs,origin+' and shears',met)
    return {'Lcal':best[0],'observer':best[1],
            'selected':best[2],'before_log10':original,'after_log10':best[3],
            'elementary_shear_search':history,'balancing':initial}
