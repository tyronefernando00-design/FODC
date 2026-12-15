"""Exact certificates for chain-length partitions (V5.26 research).

Notation (all on the quotient by N_inf): V = ker[C; CA], t = rank[C; CA] - p,
partition (k_1..k_m) of d = n0 - p - q, h = dim V - d + m, nu = number of finite
eigenvalues of the projected pencil (condition (S) holds iff nu = 0).

  E1  start space N_k empty, or more chains of length k than dim N_k
  E2  m >= t: exits cannot be independent (m > t) or the pencil has no
      output rows, so nu = h = q > 0 (m = t)
  E3  Rado: some set I of chains has dim(sum of exit spaces C A^k N_k) < |I|
  E4  A V ⊆ V + S for every admissible S (span rules), so nu = h > 0
  E5  exact generic nu over QQ(theta) is positive; nu is upper semicontinuous
  E6  monotonicity: S contains the witness S_sub of the partition with some
      chains removed, and nu(S) >= nu_generic(sub) - (d - d_sub) > 0
  E7  fixed invariant part (V1.0): a constant subspace F of V with A F in F + S(theta)
      identically, proved by exact ranks on a unisolvent lattice, so nu_generic >= dim F > 0;
      also through a sub-partition as in E6.  See chain_fixed_invariant_e7.
"""
import sys, random
sys.path.insert(0,'/home/claude/v521u/functional_observer_python_v5_21'); sys.set_int_max_str_digits(0)
import itertools, signal, collections
import sympy as sp
from sympy.polys.matrices import DomainMatrix

def _V(Ab,Cb):
    return sp.Matrix.hstack(*sp.Matrix.vstack(Cb,Cb*Ab).nullspace())

def span_cert(Ab,Cb,lengths,spc):
    """Sigma-epsilon=0 certificate: A V ⊆ V + S for every admissible S, so nu = h > 0.
    Holds when G=P A V lies in sum_j Y_j and dim sum_j Y_j = m (or each Y_j ⊆ col G and rank G = m),
    where P annihilates V and Y_j = col(P A^(k_j-1) N_(k_j))."""
    d=sum(lengths); m=len(lengths); V=_V(Ab,Cb); h=V.cols-d+m
    if h<=0: return None
    P=sp.Matrix.vstack(*[v.T for v in V.T.nullspace()])
    G=P*Ab*V; g=G.rank()
    Ys=[P*Ab**(k-1)*spc.basis(k) for k in sorted(set(lengths))]
    SY=sp.Matrix.hstack(*Ys); sy=SY.rank()
    if g==m and all(sp.Matrix.hstack(G,Y).rank()==g for Y in Ys):
        return {'rule':'SPAN_EQUAL','h':h,'rankG':g,'m':m}
    if sy==m and sp.Matrix.hstack(SY,G).rank()==sy:
        return {'rule':'SUM_OF_EXIT_SPACES','h':h,'rankG':g,'m':m,'dimSumY':sy}
    return None

def generic_nu(Ab,Cb,Lb,q,lengths,spc,seed=1):
    """Exact number of finite eigenvalues at the generic point of the partition, computed over
    K = QQ(theta) with the symmetry reduction z_j -> z_j + span{A^i z_l : l<j, i<=k_l-k_j}."""
    n,p=Ab.rows,Cb.rows; R=random.Random(seed)
    order=sorted(range(len(lengths)),key=lambda j:-lengths[j]); ls=[lengths[j] for j in order]
    syms=[]; starts=[]; pts=[]   # pts: random numeric version for pivot choices
    for j,k in enumerate(ls):
        B=spc.basis(k)
        # removable vectors (numeric at a random point) in B-coordinates
        rem=[]
        for l in range(j):
            for i in range(ls[l]-k+1):
                rem.append((Ab**i)*pts[l])
        I=[]
        if rem:
            Rm=sp.Matrix.hstack(*rem); coef=B.solve_least_squares(Rm) if B.cols>0 else None
            # choose rows I where coef is invertible (exact pivot rows of coef)
            I=list(coef.T.rref()[1])
            if len(I)<coef.cols: raise ValueError('removable vectors dependent')
        free=[i for i in range(B.cols) if i not in I]
        if not free: raise ValueError('no free coordinate')
        cs=[sp.Integer(0)]*B.cols; cs[free[0]]=sp.Integer(1)
        for i in free[1:]:
            s=sp.Symbol(f't{j}_{i}'); syms.append(s); cs[i]=s
        starts.append(B*sp.Matrix(cs))
        pts.append(B*sp.Matrix([0 if i in I else (1 if i==free[0] else R.randint(-9,9)) for i in range(B.cols)]))
    K=sp.QQ.frac_field(*syms) if syms else sp.QQ
    conv=lambda X: DomainMatrix.from_Matrix(sp.Matrix(X)).convert_to(K)
    cols=[]
    for z,k in zip(starts,ls):
        v=z
        for _ in range(k): cols.append(v); v=Ab*v
    Z=conv(sp.Matrix.hstack(*cols)); d=Z.shape[1]
    Ad,Cd,Ld=conv(Ab),conv(Cb),conv(Lb)
    if Z.rank()!=d: raise ValueError('generic chains dependent')
    E=DomainMatrix.hstack(*[Cd*(Ad**k)*conv(z) for z,k in zip(starts,ls)])
    if E.rank()!=len(ls): raise ValueError('generic exits dependent')
    # finite-eigenvalue part via the invariant-subspace recursion (no inverses of symbolic pivots):
    # R_0 = V, R_{i+1} = V ∩ A^{-1}(R_i + S);  nu = dim R_inf - (d - m)
    V=conv(_V(Ab,Cb)); m=len(ls)
    Rb=V
    for _ in range(n+1):
        # x = V a with A V a ∈ span(Rb, Z):  solve [A V, -Rb, -Z][a;b;c]=0
        Mx=DomainMatrix.hstack(Ad*V, -Rb, -Z)
        N=Mx.nullspace()                       # rows
        if N.shape[0]==0:                      # R_{i+1} = {0}: the recursion has reached the zero space
            Rb=DomainMatrix.zeros((V.shape[0],0),K); break
        a=N[:, :V.shape[1]].transpose()
        newR=V*a
        r_new=newR.rank()
        if r_new==Rb.rank(): break
        # keep a basis
        _,piv=newR.rref(); newR=newR.extract(list(range(newR.shape[0])),list(piv))
        Rb=newR
    dimR=Rb.rank()
    return dimR-(d-m), len(syms)


def _t(Ab,Cb):
    return sp.Matrix.vstack(Cb,Cb*Ab).rank()-Cb.rows


def rado_fails(Ab,Cb,lengths,spc,cache=None):
    cache=cache if cache is not None else {}
    m=len(lengths)
    for k in set(lengths):
        if k not in cache: cache[k]=Cb*Ab**k*spc.basis(k)
    for r in range(1,m+1):
        for I in itertools.combinations(range(m),r):
            Ms=[cache[lengths[i]] for i in I if cache[lengths[i]].cols]
            if (sp.Matrix.hstack(*Ms).rank() if Ms else 0)<r:
                return {'rule':'E3_RADO','subset':[lengths[i] for i in I]}
    return None


def cheap_rules(Ab,Cb,lengths,spc,t=None,cache=None):
    """E1-E4 (constant-matrix ranks only). Returns certificate dict or None."""
    cnt=collections.Counter(lengths); dims={k:spc.basis(k).cols for k in cnt}
    if any(dims[k]==0 for k in cnt): return {'rule':'E1_START_SPACE_EMPTY'}
    if any(cnt[k]>dims[k] for k in cnt): return {'rule':'E1_TOO_MANY_CHAINS'}
    t=_t(Ab,Cb) if t is None else t
    m=len(lengths)
    if m>t: return {'rule':'E2_M_GT_T','m':m,'t':t}
    if m==t:
        h=_V(Ab,Cb).cols-sum(lengths)+m          # equals q when m == t
        if h>0: return {'rule':'E2_M_EQ_T','m':m,'t':t,'h':h}
    r=rado_fails(Ab,Cb,lengths,spc,cache)
    if r: return r
    c=span_cert(Ab,Cb,lengths,spc)
    if c: c['rule']='E4_'+c['rule']; return c
    return None


class _TO(Exception): pass


def _with_alarm(seconds,fn,*a):
    if not seconds or not hasattr(signal,'SIGALRM'):
        return fn(*a)
    def h(*_): raise _TO()
    old=signal.signal(signal.SIGALRM,h); signal.alarm(int(max(1,seconds)))
    try: return fn(*a)
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM,old)


def generic_nu_value(Ab,Cb,Lb,q,lengths,spc,seconds=60,memo=None):
    """Exact generic nu (int) or None if not computable in time / not applicable."""
    key=(q,tuple(sorted(lengths,reverse=True)))
    if memo is not None and key in memo: return memo[key]
    val=None
    c=span_cert(Ab,Cb,list(key[1]),spc)
    if c: val=c['h']
    else:
        try:
            val=_with_alarm(seconds,lambda: generic_nu(Ab,Cb,Lb,q,list(key[1]),spc)[0])
        except Exception:
            val=None
    if memo is not None: memo[key]=val
    return val


E7_MAX_POINTS=50000


def expensive_rules(Ab,Cb,Lb,q,lengths,spc,seconds=60,memo=None):
    """E7 (fixed invariant part; exact lattice ranks), then E6 (monotonicity, using exact
    sub-partition values) and E5 (symbolic)."""
    n0,p=Ab.rows,Cb.rows; d=sum(lengths); m=len(lengths)
    try:
        import chain_fixed_invariant_e7 as E7
        e7memo=memo.setdefault('_e7',{}) if memo is not None else None
        c=E7.e7_certificate(Ab,Cb,Lb,q,list(lengths),spc,seconds=max(5,seconds/2),
                            max_points=E7_MAX_POINTS,memo=e7memo)
        if c is not None:
            return c
    except Exception:
        pass
    for r in range(m-1,0,-1):
        for keep in itertools.combinations(range(m),r):
            sub=[lengths[i] for i in keep]; dsub=sum(sub); qsub=n0-p-dsub
            nus=generic_nu_value(Ab,Cb,Lb,qsub,sub,spc,seconds/4,memo)
            if nus is not None and nus-(d-dsub)>0:
                return {'rule':'E6_MONOTONICITY','sub':sorted(sub,reverse=True),'q_sub':qsub,
                        'nu_sub':nus,'bound':nus-(d-dsub)}
    nu=generic_nu_value(Ab,Cb,Lb,q,lengths,spc,seconds,memo)
    if nu is not None and nu>0:
        return {'rule':'E5_GENERIC_NU','nu_generic':nu}
    return None
