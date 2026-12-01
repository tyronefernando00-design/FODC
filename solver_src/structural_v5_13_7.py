"""V5.13.7: higher-order exact obstructions and Krylov witnesses.

All negative conclusions are algebraic consequences of (A)+(S) with
Omega_S=C. Candidate search is strictly *positive-only*: every suggested Z
must pass the existing exact independent condition-(A) and PBH condition-(S)
tests before it can be labelled PROVED_FEASIBLE.

Let Z subset ker[C;L], d=dim Z, V=ker[C;CA], W=Z intersect V,
s=rank(CAZ), t=rank([C;CA])-p, and K=ker[C;L;CA;LA].
For any valid (A)+(S) candidate of positive order, s<t, W subset K,
A W subset Z, dim W=d-s. This gives dim W<=dim K and
rank(W+AW)<=d. Define

    kappa = dim{v in K : Av in K}
          = 2 dim K - rank([K,AK]).

For every w-dimensional subspace W subset K,
    rank(W+AW) >= w + max(0,w-kappa),
because the quotient map W -> (K+AK)/K induced by A has kernel of
dimension at most kappa. Consequently, if this bound exceeds d, the
corresponding rank(CAZ)=s branch is impossible. This *strictly* improves
the old test that only considered W=K.

For positive certificates, first test one-generator Krylov chains from
finite-horizon nullspaces, then test coordinate subspaces of ker[C;L]
when d<t, then lift subspaces W of K to span(W,AW), optionally
completing within ker[C;L]. In particular, the A-preimage of K inside K
can give short exact Krylov witnesses [w,Aw,A^2w]. A bounded finite
sample that finds no witness does NOT prove nonexistence.
"""
from __future__ import annotations
import itertools
import sympy as sp
from fo_common_v5_11 import hstack, vstack, null_basis, rank, test_fixed_z


def _column_basis(x):
    """Return a basis for the exact column space, retaining original columns."""
    _, piv = x.rref()
    return x[:, list(piv)] if piv else sp.zeros(x.rows, 0)


def _candidate_directions(k):
    """Deterministic low-height rational directions (no failure certificates)."""
    for i in range(k.cols):
        yield k[:, i], f'K[{i}]'
    if k.cols <= 6:
        for i, j in itertools.combinations(range(k.cols), 2):
            yield k[:, i]+k[:, j], f'K[{i}]+K[{j}]'
            yield k[:, i]-k[:, j], f'K[{i}]-K[{j}]'


def _horizon_nullity(data, power):
    """Compute only needed exact finite-horizon nullities, caching increments.

    The previous implementation eagerly computed all n horizons for each
    system, including large rational matrix powers unnecessary for the
    decisive inequalities. This version evaluates only the prefix requested
    by the actual structural rank branch.
    """
    if '_horizon_nullities' not in data:
        data['_horizon_nullities']=[]
        data['_horizon_stack']=sp.zeros(0,data['n'])
        data['_horizon_row']=vstack(data['C'],data['L'])
    cache=data['_horizon_nullities']
    while len(cache)<=power:
        stacked=vstack(data['_horizon_stack'],data['_horizon_row'])
        nullity=data['n']-rank(stacked)
        cache.append(int(nullity))
        data['_horizon_stack']=stacked
        data['_horizon_row']=data['_horizon_row']*data['A']
        if nullity==0:
            # Rank cannot decrease as rows are added; all future nullities 0.
            cache.extend([0]*(data['n']-len(cache)))
            break
    return cache[power]


def _higher_order_obstruction(data, d, s):
    """Exact finite-horizon necessary-condition failure certificate."""
    w=d-s
    for j in range(data['n']-1):
        needed=w-j*s
        if needed<=0:
            break
        available=_horizon_nullity(data,j+1)
        if needed>available:
            return {'j':j,'horizonPower':j+1,'requiredNullity':needed,
                    'actualNullity':available,
                    'reason':(f'higher-order Krylov obstruction: dim ker([M;...;MA^{j+1}])='
                              f'{available} < dim W - {j}*rank(CAZ)={needed}')}
    return None


def _short_krylov_witnesses(data, d):
    """Generate only exact eligible one-generator A-chain subspaces.

    If w is in ker[M; MA; ...; MA^(d-1)], then
       Z=[w,Aw,...,A^(d-1)w] subset ker M.
    The construction guarantees only CZ=LZ=0. Every candidate must
    independently pass the original exact conditions (A) and (S).
    """
    a = data['A']; m = vstack(data['C'],data['L'])
    stacked = sp.zeros(0, data['n'])
    power = sp.eye(data['n'])
    for _ in range(d):
        stacked = vstack(stacked, m*power)
        power = power*a
    basis = null_basis(stacked)
    if basis.cols == 0:
        return
    for w, name in _candidate_directions(basis):
        parts=[]
        current=w
        for _ in range(d):
            parts.append(current)
            current=a*current
        yield hstack(*parts), f'EXACT_KRYLOV_CHAIN_{name}'



def _multi_krylov_witnesses(data, d, t, max_generated=96, max_chains=8, random_per_shape=6, seed=2026):
    """Exact bounded search with several short Krylov chains.

    For chain lengths ell_1,...,ell_k summing to d, select vectors
    u_i in ker([M;MA;...;MA^(ell_i-1)]), M=[C;L], and form
       Z = [u_1,Au_1,...,A^(ell_1-1)u_1, ...].
    By construction MZ=0. NO feasibility conclusion follows unless
    the original (A) and (S) checks separately accept the candidate.
    Bounded exploration is positive-only; exhaustion is inconclusive.
    """
    a = data['A']
    m = vstack(data['C'],data['L'])
    seed_cache = {}

    def seeds(length):
        if length not in seed_cache:
            block = sp.zeros(0, data['n'])
            power_row = m
            for _ in range(length):
                block = vstack(block, power_row)
                power_row = power_row*a
            seed_cache[length] = null_basis(block)
        return seed_cache[length]

    def shapes(total, count):
        # Non-increasing positive partitions; try balanced chains first.
        def rec(remaining, nleft, hi):
            if nleft == 0:
                if remaining == 0:
                    yield ()
                return
            for first in range(min(hi,remaining-nleft+1),0,-1):
                for tail in rec(remaining-first,nleft-1,first):
                    yield (first,)+tail
        all_shapes=list(rec(total,count,total))
        all_shapes.sort(key=lambda x:(max(x)-min(x),max(x)))
        return all_shapes[:6]

    yielded=0
    # A k-chain construction can generally have CAZ rank at most k.
    # Under (S) we require rank(CAZ)<t, hence k<=t-1.
    # Up to four chains is essential for fully observable systems with
    # five measured outputs: a 14-column kernel may require four
    # length-(4,4,3,3) chains. Higher chain counts are not
    # exhaustively searched; failure remains inconclusive.
    # V5.14: the number of chains is bounded only by the full-pole
    # restriction rank(CAZ) <= t-1 (and a practical cap), not by four.
    # A dense n=30, p=6 system needed five length-3 chains (q=9).
    import random as _random
    rng=_random.Random(seed)
    for k in range(min(t-1,max_chains,d),1,-1):
        for lengths in shapes(d,k):
            bs=[seeds(ell) for ell in lengths]
            if any(b.cols==0 for b in bs):
                continue
            # Same-length chains must come from linearly independent seeds.
            from collections import Counter
            if any(cnt>bs[lengths.index(ell)].cols for ell,cnt in Counter(lengths).items()):
                continue
            # Coordinate basis vectors provide a reproducible exact search;
            # unequal chain lengths may draw from different seed spaces.
            possibilities=[range(min(b.cols,6)) for b in bs]
            for pivots in itertools.product(*possibilities):
                if any(lengths[i]==lengths[j] and pivots[i]>=pivots[j]
                       for i in range(k) for j in range(i+1,k)):
                    continue
                vectors=[]
                for length,b,index in zip(lengths,bs,pivots):
                    u=b[:,index]
                    v=u
                    for _ in range(length):
                        vectors.append(v)
                        v=a*v
                yield hstack(*vectors), (f'MULTI_KRYLOV_CHAINS_{lengths}_'
                                            f'SEEDS_{pivots}')
                yielded+=1
                if yielded>=max_generated:
                    return
            # V5.14: deterministic small-integer seed combinations, useful
            # when coordinate seeds are nongeneric. Positive-only search.
            for trial in range(random_per_shape):
                vectors=[]
                for length,b in zip(lengths,bs):
                    coeff=sp.Matrix([rng.randint(-3,3) for _ in range(b.cols)])
                    if coeff==sp.zeros(b.cols,1): coeff[0]=1
                    v=b*coeff
                    for _ in range(length):
                        vectors.append(v)
                        v=a*v
                yield hstack(*vectors), (f'MULTI_KRYLOV_CHAINS_{lengths}_RANDOM_{trial}')
                yielded+=1
                if yielded>=max_generated:
                    return

def _mixed_lifted_witnesses(data, d, k, t, max_generated=240):
    """Bounded positive-only mixed completion of W+AW inside ker[C;L].

    Handles nongeneric cases where all coordinate completions violate (S)
    but an elementary sum/difference does not. No infeasibility statement
    follows from exhaustion of this list. Every Z is checked by the
    original exact (A)/(S) before acceptance.
    """
    a,c=data['A'],data['C']
    kl=data['KL']
    if not k.cols or d<=0:return
    kappa=2*k.cols-rank(hstack(k,a*k))
    generated=0
    seen=set()
    for s in range(min(d,t-1),-1,-1):
        wdim=d-s
        if wdim<=0 or wdim>k.cols:continue
        # Most feasible Jordan-chain lifts have a small nontrivial W.
        ws=[]
        for I in itertools.islice(itertools.combinations(range(k.cols),wdim),160):
            w=k[:,list(I)]
            zw=_column_basis(hstack(w,a*w))
            if zw.cols>d:continue
            spare=d-zw.cols
            if spare>1:continue  # use old Krylov/general solver for these
            ca_rank=rank(c*a*zw)
            if ca_rank+spare<s:continue
            ws.append((spare,-ca_rank,zw.cols,I,zw))
        # Prioritise the smaller completions, then larger CA image rank.
        ws.sort(key=lambda v:(v[0],v[1],v[2],v[3]))
        for spare,_,_,I,zw in ws:
            if spare==0:
                z=zw
                tag=f'MIXED_LIFT_W_{I}'
                key=tuple(_column_basis(z))
                if key not in seen:
                    seen.add(key)
                    yield z,tag
                    generated+=1
            else:
                # Singles and pairwise low-height combinations in K_L.
                # Mixed directions are crucial for the p>=2 Jordan tests.
                dirs=[(kl[:,i],f'KL[{i}]') for i in range(kl.cols)]
                for i,j in itertools.combinations(range(min(kl.cols,12)),2):
                    dirs.append((kl[:,i]+kl[:,j],f'KL[{i}]+KL[{j}]'))
                    dirs.append((kl[:,i]-kl[:,j],f'KL[{i}]-KL[{j}]'))
                for v,tag in dirs:
                    z=hstack(zw,v)
                    if rank(z)!=d:continue
                    if rank(c*a*z)!=s:continue
                    key=tuple(_column_basis(z))
                    if key in seen:continue
                    seen.add(key)
                    yield z,f'MIXED_LIFT_W_{I}_{tag}'
                    generated+=1
                    if generated>=max_generated:return
            if generated>=max_generated:return


def _witness_search(data, q, k, t, kappa, max_candidates=160):
    """Bounded exact witness search. Return None when no candidate succeeds."""
    a, c, l = data['A'], data['C'], data['L']
    kl=data['KL']; d=data['n']-data['p']-q
    tried=0
    seen=set()

    def exact_candidate(z, source):
        nonlocal tried
        if tried >= max_candidates:
            return None
        z=_column_basis(z)
        if z.cols!=d:
            return None
        # Constant rank of CAZ at the top level is a necessary S condition.
        if rank(c*a*z)>=t:
            return None
        tag=tuple(z)
        if tag in seen:
            return None
        seen.add(tag)
        tried+=1
        valid, detail=test_fixed_z(a,c,l,z,verify_direct=False)
        if valid:
            return {'status':'PROVED_FEASIBLE', 'Z':z,'details':detail,
                    'source':source,
                    'certificate':{'type':'EXACT_RATIONAL_WITNESS',
                       'method':source, 'candidateCount':tried,
                       'conditionA':True,'conditionS':True,
                       'verification':'Exact SymPy rank and PBH computations'}}
        return None

    # With rank(CA on ker C)<=2, full pole assignability permits at most
    # one nontrivial chain exit. A single exact Krylov chain can therefore
    # be decisive, and should be tried BEFORE expensive mixed-completion
    # enumeration. The generic proof still rests on independent (A)/(S).
    if t<=2:
        for zz, source in _short_krylov_witnesses(data, d):
            ans=exact_candidate(zz, source)
            if ans:return ans
            if tried>=max_candidates:return None

    # V5.14: try multi-chain Krylov candidates FIRST when t>=3, with their own
    # budget, so that mixed completions cannot exhaust the candidate count.
    if d>=4 and t>=3:
        before=tried
        for zz, source in _multi_krylov_witnesses(data, d, t):
            ans=exact_candidate(zz, source)
            if ans:return ans
            if tried-before>=96 or tried>=max_candidates:break

    # Mixed completions are particularly useful for Jordan/repeated-root
    # systems where one kernel-basis direction alone is not pole-assignable.
    for zz, source in _mixed_lifted_witnesses(data, d, k, t):
        ans=exact_candidate(zz,source)
        if ans:return ans
        if tried>=max_candidates:return None

    # Multiple short Krylov chains are often decisive when no single
    # length-d chain can lie in ker([C;L]); their exact admissibility and
    # pole assignability are NEVER assumed but verified below.
    if d>=4 and t>=3:
        for zz, source in _multi_krylov_witnesses(data, d, t):
            ans=exact_candidate(zz, source)
            if ans:return ans
            if tried>=max_candidates:return None

    # Higher-output-dimensional cases can still admit a short exact
    # Krylov chain. Test these before the general Grassmann-chart search.
    if t>2:
        for zz, source in _short_krylov_witnesses(data, d):
            ans=exact_candidate(zz, source)
            if ans: return ans
            if tried>=max_candidates: return None

    # Fast generic case: CA restricted to Z is injective, so condition (A)
    # holds automatically. Rank(S) still must be checked exactly.
    if d<=t-1:
        for piv in itertools.combinations(range(kl.cols),d):
            ans=exact_candidate(kl[:,list(piv)],f'DIRECT_KERNEL_COLUMNS_{piv}')
            if ans: return ans
            if tried>=max_candidates:return None

    # T={w in K : Aw in K}. Can create short A-chain subspaces which fit
    # the required d and satisfy the algebraic inclusion automatically.
    if k.cols:
        k_ann=null_basis(k.T).T
        t_basis=k*null_basis(k_ann*a*k)
    else:
        t_basis=sp.zeros(a.rows,0)
    if t_basis.cols != kappa:
        raise AssertionError('Preimage/K dimension mismatch in structural screen')

    for s in range(min(d,t-1),-1,-1):
        wdim=d-s
        if wdim<=0 or wdim>k.cols:
            continue
        if wdim+max(0,wdim-kappa)>d:
            continue
        wcandidates=[]
        if wdim==k.cols:
            wcandidates.append((k, 'FULL_K'))
        if t_basis.cols:
            w0=_column_basis(hstack(t_basis,a*t_basis))
            if w0.cols==wdim and rank(hstack(k,w0))==k.cols:
                wcandidates.append((w0, 'K_PREIMAGE_AND_AK'))
            if t_basis.cols==wdim:
                wcandidates.append((t_basis, 'K_PREIMAGE'))
        for piv in itertools.islice(itertools.combinations(range(k.cols),wdim),24):
            wcandidates.append((k[:,list(piv)],f'K_COLUMNS_{piv}'))
        # Add low-height projective points when wdim==1.
        if wdim==1:
            wcandidates.extend((w,tag) for w,tag in _candidate_directions(k))

        for w,wname in wcandidates:
            w=_column_basis(w)
            if w.cols!=wdim:continue
            if rank(hstack(k,w))!=k.cols:continue
            z0=_column_basis(hstack(w,a*w))
            if z0.cols>d:continue
            if z0.cols==d:
                ans=exact_candidate(z0,f'K_LIFT_{wname}_SPAN_W_AW')
                if ans:return ans
            else:
                extra=d-z0.cols
                for piv in itertools.islice(itertools.combinations(range(kl.cols),extra),24):
                    zz=hstack(z0,kl[:,list(piv)])
                    ans=exact_candidate(zz,f'K_LIFT_{wname}_PLUS_KL_{piv}')
                    if ans:return ans
                    if tried>=max_candidates:return None
            if tried>=max_candidates:return None
    return None


def investigate(data,q,*,max_candidates=160):
    """Return proved infeasible, an exact feasible witness, or None.

    This does not prove every feasible/infeasible order. In unresolved cases
    the existing complete-chart real-algebraic backend is still required.
    """
    a,c,l=data['A'],data['C'],data['L']; n,p=data['n'],data['p']
    d=n-p-q
    if q<=0 or d<=0:return None
    # Reduction for strong functional observability, full pole assignability.
    # Try the lower-dimensional structural decision first; original-space
    # rank/PBH verification is mandatory for lifted positive witnesses.
    if data.get('n0',n)<n and not data.get('_quotient_disabled'):
        from observable_quotient_v5_13_13 import observable_quotient, lift_witness
        from fo_common_v5_11 import prepare
        reduction=data.get('_observable_quotient')
        if reduction is None:
            reduction=observable_quotient(a,c,l,data.get('OC'))
            data['_observable_quotient']=reduction
        reddata=data.get('_observable_quotient_prepared')
        if reddata is None:
            reddata=prepare(reduction['A'],reduction['C'],reduction['L'])
            reddata['_quotient_disabled']=True
            if reddata['q0']!=data['q0'] or reddata['qTerminal']!=data['qTerminal']:
                raise AssertionError('Exact observable quotient changed observer order endpoints')
            data['_observable_quotient_prepared']=reddata
        ans=investigate(reddata,q,max_candidates=max_candidates)
        if ans is not None:
            if ans['status']=='PROVED_INFEASIBLE':
                return {'status':'PROVED_INFEASIBLE','certificate':{
                    'type':'OBSERVABLE_QUOTIENT_STRUCTURAL',
                    'n':n,'n0':reduction['n0'],'dimU':reduction['dimU'],
                    'q':q,'reducedCertificate':ans['certificate'],
                    'requiresFullPoleAssignability':True,
                    'proof':('All feasible original-space Z contain ker(O_C); '
                             'the full-pole fixed-order problem is equivalent '
                             'to its n0-dimensional observable quotient. '
                             'The reduced certificate excludes this order.')}}
            if ans['status']=='PROVED_FEASIBLE':
                z=lift_witness(reduction,ans['Z'])
                ok,detail=test_fixed_z(a,c,l,z,verify_direct=False)
                if not ok:raise AssertionError('Observable quotient lifted witness failed original A/S')
                return {'status':'PROVED_FEASIBLE','Z':z,'details':detail,
                        'source':'OBSERVABLE_QUOTIENT_'+ans['source'],
                        'certificate':{'type':'EXACT_RATIONAL_WITNESS',
                                       'method':'OBSERVABLE_QUOTIENT_LIFT',
                                       'conditionA':True,'conditionS':True}}
    t=rank(vstack(c,c*a))-p
    if '_structural_core' not in data:
        k=null_basis(vstack(c,l,c*a,l*a))
        kdim=k.cols
        span_k_ak=rank(hstack(k,a*k))
        data['_structural_core']=(k,kdim,span_k_ak,2*kdim-span_k_ak,t)
    k,kdim,span_k_ak,kappa,t=data['_structural_core']
    if '_structural_ca2k_rank' not in data:
        data['_structural_ca2k_rank']=rank(c*a*a*k)
    cases=[];possible=[]
    for s in range(min(d,t-1)+1):
        wdim=d-s
        min_span=wdim+max(0,wdim-kappa)
        if wdim>kdim:
            reason=f'dim(W)={wdim} > dim(K)={kdim}'
        elif min_span>d:
            reason=(f'min rank([W,AW]) >= {min_span} > d={d}; '
                    f'dim(K intersection A^(-1)K)={kappa}')
        else:
            reason=None
        # Saturation inequality: Z contains W+AW. Since CA W=0,
        # rank(CA(W+AW))=rank(CA^2 W)<=rank(CA^2 K), and adding
        # d-rank(W+AW) vectors raises its CA-image rank by at most that
        # amount. Because rank(W+AW)>=min_span, any viable s must satisfy
        #   s <= rank(C A^2 K) + d - min_span.
        # This is an EXACT necessary condition, not a heuristic.
        if reason is None and s > (ca2k_rank := data['_structural_ca2k_rank']) + d - min_span:
            reason=(f'CA^2-K saturation: rank(CAZ)={s} exceeds '
                    f'rank(CA^2 K)+d-minRank(W+AW)='
                    f'{ca2k_rank}+{d}-{min_span}={ca2k_rank+d-min_span}')
        horizon = _higher_order_obstruction(data, d, s) if reason is None else None
        if horizon is not None:
            reason = horizon['reason']
        cases.append({'rankCAZ':s,'dimW':wdim,
                      'minRank_W_AW':min_span,'horizonObstruction':horizon,
                      'obstruction':reason})
        if reason is None:possible.append(s)
    cert={'type':'HIGHER_ORDER_KRYLOV_AND_PREIMAGE_OBSTRUCTION',
          'd':d,'p':p,'rankCCA':p+t,'rankCA_on_kerC':t,
          'dimK':kdim,'rank_K_AK':span_k_ak,
          'kappa':kappa, 'rank_CA2K':data['_structural_ca2k_rank'],
          'allowed_rankCAZ':possible,
          'finiteHorizonNullitiesComputed':list(data.get('_horizon_nullities', [])),
          'eliminated_cases':cases,
          'proof':(
              'Let V=ker[C;CA], W=Z intersect V, s=rank(CAZ), '
              'w=dim W=d-s, and K=ker[C;L;CA;LA]. (A) implies AW subset Z, '
              'so W subset K and rank([W,AW])<=d. (S) for full pole '
              'assignability at positive q implies s<t=rank([C;CA])-p. '
              'The map K to R^n/K given by v to Av mod K has kernel '
              'dimension kappa=2dim K-rank([K,AK]); consequently '
              'rank([W,AW]) >= w+max(0,w-kappa). As CAW=0 and AW subset Z, '
              'rank(CAZ)<=rank(CA^2 K)+d-rank([W,AW]); this gives a '
              'further necessary saturation inequality. Additionally set M=[C;L] '
              'and split Z=W+T, dim T=s. Writing AW=W F+T G shows '
              'dim {v in W: A^i v in W for i<=j} >= w-j*s. Every such '
              'v lies in ker[M;MA;...;MA^(j+1)]. If the required dimension '
              'exceeds the exact finite-horizon nullity, this rank(CAZ) '
              'branch is impossible. When all s branches fail these '
              'necessary conditions, no Z satisfies both (A) and (S).'),
          'requiresFullPoleAssignability':True}
    if not possible:
        return {'status':'PROVED_INFEASIBLE','certificate':cert}
    answer=_witness_search(data,q,k,t,kappa,max_candidates=max_candidates)
    if answer:
        answer['certificate']['structural_precheck']=cert
    return answer
