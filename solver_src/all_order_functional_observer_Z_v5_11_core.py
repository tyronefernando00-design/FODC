"""Python port of the MATLAB V5.11 all-order Z/Grassmann-chart core.

SymPy supplies exact rational matrix operations and polynomial certificates.
This is a constructive research implementation, not a line-for-line translation of
MATLAB's proprietary Symbolic Toolbox solver.  Negative claims are issued ONLY
when every chart has a complete algebraic infeasibility certificate.  A Groebner
calculation that fails, times out externally, or merely lacks a real solution
found by search is labelled NOT_CERTIFIED or RESOURCE_LIMIT.

Important: 'detectability' is witness-only and is not certified here; use
'pole_assignability' for exact decisions.  Large cases may be computationally
intractable, as in MATLAB.  Pivot sets I and J use Python ZERO-BASED indices.
"""
from __future__ import annotations

from itertools import combinations, product
from math import inf
import random
import sympy as sp
from fo_common_v5_11 import (matrix,prepare,sub,rank,null_basis,orbit,
                              vstack,hstack,z_chart, test_fixed_z)
from real_feasibility_v5_11 import real_feasibility

DEFAULTS = dict(Mode='exact', SpectralType='pole_assignability', SpectralEngine='pbh',
                IntegerGridRadius=2,MaxGridPoints=50000,SearchTrials=100,
                SearchScale=3,Seed=1,StartOrder=None,StopAtFirstFeasible=True,
                StopAtFirstWitnessPerOrder=True,TryRealSolve=True,
                ExactDecision=True,MaxDecisionBranches=inf,
                MaxMinorCount=inf,Progress=True,ProgressFixedZ=False,
                ProgressEverySearchPoints=25,DecisionTimeoutMs=None,
                GroebnerPrecheck=False,VerifyCandidateWithMinors=False,
                UseUnivariateCAD=True,CertificationMode="exhaustive",
                DecisionTactics=("default","qfnra-nlsat"),KnownWitnesses=None)


def _opts(opts):
    z=DEFAULTS.copy()
    if opts: z.update(opts)
    if z['CertificationMode'] not in ('exhaustive','bounded'):
        raise ValueError("CertificationMode must be 'exhaustive' or 'bounded'")
    if z['CertificationMode']=='exhaustive':
        # Exhaustive means no *arbitrary* search caps or solver wall clock.
        # Resource exhaustion can still occur at the OS/hardware level.
        z['MaxDecisionBranches']=float('inf')
        z['DecisionTimeoutMs']=None
    return z


def _log(opts, msg):
    if opts['Progress']: print(msg, flush=True)


def _witness(i, piv, theta, w, z, detail, source):
    return dict(chart=i, I=tuple(piv),Theta=theta,W=w,Z=z,details=detail,
                conditionA=detail['conditionA'],conditionS=detail['conditionS'],source=source)


def _screen_chart(data,w,theta,vars_,chart_num,pivots,options):
    a,c,l,kl = data['A'],data['C'],data['L'],data['KL']
    ranges=range(-options['IntegerGridRadius'],options['IntegerGridRadius']+1)
    total=len(ranges)**len(vars_)
    grid_count=min(options['MaxGridPoints'],total)
    values=[]
    # MATLAB's first variable cycles fastest.
    rng=list(ranges)
    for k in range(grid_count):
        x=k
        val=[]
        for _ in vars_:
            val.append(rng[x%len(rng)])
            x//=len(rng)
        values.append(tuple(val))
    ran=random.Random(options['Seed']+sum(pivots)+w.cols)
    for _ in range(options['SearchTrials']):
        values.append(tuple(ran.randint(-options['SearchScale'], options['SearchScale']) for _ in vars_))
    for k, val in enumerate(values,1):
        substitutions=dict(zip(vars_,map(sp.Integer,val)))
        wk=w.xreplace(substitutions)
        zk=kl*wk
        ok,detail=test_fixed_z(a,c,l,zk,use_pbh=True)
        if k%options['ProgressEverySearchPoints']==0:
            _log(options,f'      chart {chart_num}: screened {k} exact parameter points')
        if ok:
            th=theta.xreplace(substitutions)
            # Independently verify with the literal maximal-minor GCD if requested
            if options.get('VerifyCandidateWithMinors',False):
                ok,direct=test_fixed_z(a,c,l,zk,use_pbh=False)
                if not ok: raise AssertionError('GCD verifier disagreed with PBH')
                detail['direct']=direct
            return _witness(chart_num,pivots,th,wk,zk,detail,'EXACT_GRID_OR_RANDOM'),k
    return None,len(values)


def _zero(x):
    x=sp.cancel(x)
    return bool(x==0 or sp.simplify(x)==0)


def _numer(expr):
    return sp.expand(sp.together(expr).as_numer_denom()[0])


def _minors(a,k):
    """Nonzero symbolic k-minors; missing sizes give no constraints."""
    if k<=0 or k>min(a.rows,a.cols):
        return []
    out=[]
    for rr in combinations(range(a.rows),k):
        for cc in combinations(range(a.cols),k):
            x=_numer(sub(a,rr,cc).det(method='berkowitz'))
            if not _zero(x):out.append(x)
    return out


def _rank_pivots(a,k):
    if k==0:
        return [((),(),sp.Integer(1))]
    if k>min(a.rows,a.cols):return []
    p=[]
    for rows in combinations(range(a.rows),k):
        for cols in combinations(range(a.cols),k):
            v=sp.expand(sub(a,rows,cols).det(method='berkowitz'))
            if not _zero(v):p.append((rows,cols,v))
    return p


def _kernel_pivot(m,k,rows,cols):
    """Polynomial nullspace basis, scaled by det of chosen pivot minor.

    On det(P)!=0, the columns span ker(m) without rational functions.
    """
    d=m.cols
    if k==0:return sp.eye(d)
    free=[j for j in range(d) if j not in cols]
    result=sp.zeros(d,len(free))
    if not free:return result
    pivot=sub(m,rows,cols)
    delta=pivot.det(method='berkowitz')
    coeff=-pivot.adjugate()*sub(m,rows,free)
    for j,i in enumerate(free):result[i,j]=delta
    for j,i in enumerate(cols):
        for f in range(len(free)):result[i,f]=coeff[j,f]
    return result


def _pbh_observability_minor_numerators(hmat,fmat,h,ih,jh):
    """Polynomial, denominator-free reduced-PBH observability minors.

    With Delta=det(P) nonzero, U=H[:,J]adj(P)/Delta,
    V=F[:,J]adj(P)/Delta, and Ared=V[I,:].  The reduced C is
    V[nonI,:]-U[nonI,:] Ared. Multiplying every block row of the
    observability matrix by Delta**(i+2) preserves rank and produces
    polynomial blocks Q*T**i, where Q=Delta*G[nonI]-N[nonI]*T,
    T=G[I], G=F[:,J]adj(P), N=H[:,J]adj(P).
    """
    if h==0:return [sp.Integer(1)]
    nonI=[i for i in range(hmat.rows) if i not in ih]
    if not nonI:return []
    pivot=sub(hmat,ih,jh)
    delta=pivot.det(method='berkowitz')
    adj=pivot.adjugate()
    g=sub(fmat,cols=jh)*adj
    u=sub(hmat,cols=jh)*adj
    t=sub(g,rows=ih)
    q=delta*sub(g,rows=nonI)-sub(u,rows=nonI)*t
    observability=sp.zeros(0,h)
    power=sp.eye(h)
    for _ in range(h):
        observability=vstack(observability,q*power)
        power=power*t
    return _minors(observability,h)


def _saturate(eqs,nonzero,tag):
    prod=sp.expand(sp.prod(nonzero))
    if _zero(prod):return [sp.Integer(1)],[],False
    if prod.is_number:
        return eqs,[],True
    t=sp.Symbol(f'rb_{tag}')
    return eqs+[sp.expand(t*prod-1)],[t],True


def _groebner_empty(eqs,vars_):
    eqs=[sp.expand(x) for x in eqs if not _zero(x)]
    if any(x.is_number and x!=0 for x in eqs):
        return True,'nonzero constant constraint'
    if not eqs:
        return False,'no equations'
    if not vars_:
        return False,'no variables'
    try:
        gb=sp.groebner(eqs,*vars_,order='grevlex',domain=sp.QQ)
        return bool(gb.is_one), ('Groebner ideal is unit' if gb.is_one else 'complex branch not disproved')
    except Exception as exc:
        return False,'Groebner failed: '+str(exc)[:200]


def _try_real_point(eqs, vars_, theta_vars, options):
    """Attempt to extract exact real points; never assert exhaustiveness."""
    if not options['TryRealSolve'] or not theta_vars:
        return None
    # SymPy solves small zero-dimensional polynomial systems reliably.
    if len(vars_)>4 or len(eqs)>12:
        return None
    try:
        sols=sp.solve_poly_system(eqs,*vars_)
    except (Exception,):
        return None
    if sols is None:
        return None
    for sol in sols:
        vals=dict(zip(vars_,sol))
        chosen=[sp.simplify(vals.get(t,sp.Symbol('_free'))) for t in theta_vars]
        if not all(val.is_real is True and not val.free_symbols for val in chosen):
            continue
        return dict(zip(theta_vars,chosen))
    return None


def _certify_chart(data,w,theta,theta_vars,piv,options):
    """Exact semi-algebraic chart decision (A) AND full complex-plane (S).

    Each algebraic case is a conjunction of rational-polynomial equalities and
    disequalities, decided over R by the QF_NRA backend.  We enumerate ranks
    of CAZ and H and the nonzero PBH observability minors.  In addition to
    reduced observability, row(F) subset row(H) is essential and imposed here.
    An order is certified infeasible only when EVERY case is UNSAT.
    """
    a,c,l,kl,v=data['A'],data['C'],data['L'],data['KL'],data['V']
    z=kl*w
    d=w.cols
    m=c*a*z
    non=[i for i in range(kl.cols) if i not in piv]
    ym=sp.zeros(len(non),kl.cols)
    for j,i in enumerate(non):
        ym[j,i]=1
        for b,pi in enumerate(piv):ym[j,pi]=-w[i,b]
    kl_plus=(kl.T*kl).inv()*kl.T
    lcal=vstack(l,ym*kl_plus)
    hmat=lcal*v
    fmat=lcal*a*v
    maxm=min(m.shape)
    maxh=min(hmat.shape)
    branches=[]
    count=0
    capped=False
    resource_limited=False
    extraction_failed=False
    maxbranches=options['MaxDecisionBranches']
    timeout_ms=options.get('DecisionTimeoutMs')
    precheck=options.get('GroebnerPrecheck',False)

    def decide(eqs,nonzero, model=True):
        return real_feasibility(eqs,nonzero,theta_vars,timeout_ms=timeout_ms,
                                use_groebner=precheck,get_model=model,
                                use_univariate_cad=options['UseUnivariateCAD'],
                                decision_tactics=options['DecisionTactics'])

    def find_witness(ans,tag):
        values=ans.get('values',{})
        if any(t not in values for t in theta_vars):return None,'Z3 real model not decoded'
        if any(values[t].is_real is not True for t in theta_vars):return None,'Model contains non-real or undecidable expressions'
        try:
            wz=w.xreplace(values)
            zfixed=kl*wz
            ok,detail=test_fixed_z(a,c,l,zfixed,verify_direct=options['VerifyCandidateWithMinors'])
        except Exception as exc:
            return None,'Literal witness check failed: '+str(exc)[:150]
        if not ok:
            return None,'Z3 branch witness disagrees with literal fixed-Z tests'
        return _witness(None,piv,theta.xreplace(values),wz,zfixed,detail,tag),''

    _log(options, f'      [CERT] entering real-algebraic rank cases (max {maxbranches} branches)')
    for sr in range(maxm+1):
        if capped:break
        _log(options, f'      [CERT] rank(CAZ)={sr}/{maxm}: constructing exact minors')
        meqs=_minors(m,sr+1)
        for mi,mj,mpivot in _rank_pivots(m,sr):
            if capped:break
            rz=_kernel_pivot(m,sr,mi,mj)
            # On rank(CAZ)=sr, im(RZ)=ker(CAZ).  Since im(Z)=ker([C;Lcal]),
            # (A) is equivalent to Lcal*A*Z*RZ=0.
            aeqs=[_numer(entry) for entry in lcal*a*z*rz]
            base=meqs+[f for f in aeqs if not _zero(f)]
            _log(options, f'      [CERT] rank(CAZ)={sr}: checking Condition-(A) constraints')
            a_dec=decide(base,[mpivot],model=False)
            if a_dec['status']=='UNSAT':
                branches.append(dict(s=sr,status='PROVED_INFEASIBLE',
                                     reason='Condition (A) real-infeasible',method=a_dec['method']))
                continue
            for hr in range(maxh+1):
                if capped:break
                if hr==hmat.rows and hr>0:
                    # No nonpivot output rows: reduced pair cannot be observable.
                    continue
                heqs=_minors(hmat,hr+1)
                for hi,hj,hpivot in _rank_pivots(hmat,hr):
                    if capped:break
                    # NECESSARY: F factors through H.  Without these equations,
                    # the PBH/observability test could produce false positives.
                    if hr==0:
                        feqs=[_numer(x) for x in fmat]
                    else:
                        rest=[j for j in range(hmat.cols) if j not in hj]
                        pmat=sub(hmat,hi,hj)
                        delta=pmat.det(method='berkowitz')
                        finc=delta*sub(fmat,cols=rest)-sub(fmat,cols=hj)*pmat.adjugate()*sub(hmat,hi,rest)
                        feqs=[sp.expand(x) for x in finc]
                    common=base+heqs+feqs
                    common_ne=[mpivot,hpivot]
                    _log(options, f'      [CERT] rank(CAZ)={sr}, rank(H)={hr}: checking rank constraints')
                    common_dec=decide(common,common_ne,model=False)
                    if common_dec['status']=='UNSAT':
                        branches.append(dict(s=sr,h=hr,status='PROVED_INFEASIBLE',
                                             reason='A/H/F rank constraints real-infeasible',
                                             method=common_dec['method']))
                        continue
                    obs_certs=_pbh_observability_minor_numerators(hmat,fmat,hr,hi,hj)
                    if not obs_certs:
                        branches.append(dict(s=sr,h=hr,status='PROVED_INFEASIBLE',
                                             reason='PBH observability structurally impossible'))
                        continue
                    for cert in obs_certs:
                        if count>=maxbranches:
                            capped=True;resource_limited=True;break
                        count+=1
                        cert=_numer(cert)
                        if _zero(cert):
                            branches.append(dict(s=sr,h=hr,status='PROVED_INFEASIBLE',
                                                 reason='Identically-zero observability certificate'))
                            continue
                        if count <= 5 or count % 5 == 0:
                            _log(options, f'      [CERT] exact real-feasibility branch {count} / {maxbranches}')
                        ans=decide(common,common_ne+[cert])
                        stat=ans['status']
                        branch=dict(s=sr,h=hr,status=stat,method=ans['method'])
                        if stat=='SAT':
                            witness,why=find_witness(ans,'Z3_EXACT_REAL_QF_NRA')
                            if witness is not None:
                                branch['status']='PROVED_FEASIBLE'
                                branches.append(branch)
                                return dict(status='PROVED_FEASIBLE',witness=witness,
                                            branches=branches,branchCount=count,capped=False)
                            branch['status']='MODEL_EXTRACTION_FAILED'
                            branch['reason']=why
                            extraction_failed=True
                            _log(options,f'      SAT rank branch, but witness not decoded/verified: {why}')
                        elif stat=='UNSAT':
                            branch['status']='PROVED_INFEASIBLE'
                        else:
                            resource_limited=True
                            branch['status']='RESOURCE_LIMIT'
                            branch['reason']=ans.get('reason','unknown QF_NRA response')
                            _log(options,f'      rank branch unresolved: {branch["reason"]}')
                        branches.append(branch)
    status=('RESOURCE_LIMIT' if capped or resource_limited else
            'MODEL_EXTRACTION_FAILED' if extraction_failed else 'PROVED_INFEASIBLE')
    return dict(status=status,branches=branches,branchCount=count,capped=capped,
                completed=not(capped or resource_limited or extraction_failed))


def all_order_functional_observer_Z_v5_11_core(A=None,C=None,L=None,opts=None):
    """Search the exact admissible order interval, optionally from StartOrder.

    All matrices and every accepted witness are exact SymPy rationals.  Returns a
    dict with MATLAB-compatible keys 'orders', 'minimum', 'SigmaFO', etc.
    """
    if A is None:
        from fo_common_v5_11 import paper2_example
        A,C,L=paper2_example()
    options=_opts(opts)
    if options['SpectralType'] != 'pole_assignability':
        raise NotImplementedError('This Python port currently certifies only pole assignability, not detectability')
    data=prepare(A,C,L)
    q0,end=data['q0'],data['qTerminal']
    start=max(q0,options['StartOrder']) if options['StartOrder'] is not None else q0
    requested=list(range(start,end+1))
    _log(options,f"Z-core: q0={q0}, n0-p={end}, eta={data['eta']}, orders={requested}")
    orders=[]
    for q in requested:
        d=data['n']-data['p']-q
        _log(options,f'Order q={q}, d={d}')
        order=dict(q=q,d=d,charts=[],witness=None,feasibility='NOT_CERTIFIED',engine='Z_GRASSMANN')
        # Optional independently supplied witness at the requested order.
        # It is never trusted without the exact literal tests, and it cannot
        # prove the nonexistence of any smaller observer.
        known=(options.get('KnownWitnesses') or {}).get(q)
        if known is not None:
            zz=matrix(known)
            if zz.rows!=data['n'] or zz.cols!=d:
                raise ValueError(f'KnownWitnesses[{q}] has wrong dimensions')
            ok,detail=test_fixed_z(data['A'],data['C'],data['L'],zz,
                                   verify_direct=True)
            if not ok:
                raise ValueError(f'KnownWitnesses[{q}] failed independent exact (A)/(S) checks')
            order['witness']=_witness(0,(),sp.zeros(0,0),None,zz,detail,
                                      'USER_SUPPLIED_VERIFIED_EXACT_WITNESS')
            order['feasibility']='PROVED_FEASIBLE'
            order['charts']=[dict(status='PROVED_FEASIBLE',source='KNOWN_WITNESS',Z=zz)]
            order['chartCount']=1
            orders.append(order)
            _log(options,f'  -> PROVED_FEASIBLE (exact supplied witness verified)')
            if options['StopAtFirstFeasible'] and all(o['feasibility']=='PROVED_INFEASIBLE'
                                                      for o in orders[:-1]):
                break
            continue
        if q==end:
            z=null_basis(data['OC'])
            ok,detail=test_fixed_z(data['A'],data['C'],data['L'],z)
            if not ok or z.cols!=d:raise ArithmeticError('Terminal observer theorem check failed')
            order['witness']=_witness(0,(),sp.zeros(0,0),None,z,detail,'TERMINAL_KER_OC')
            order['feasibility']='PROVED_FEASIBLE'
            order['charts']=[dict(status='PROVED_FEASIBLE',I=(),Z=z)]
        else:
            kl=data['KL'];m=kl.cols
            pivots=[()] if d==0 else list(combinations(range(m),d))
            for ci,piv in enumerate(pivots,1):
                w,theta,theta_vars,_=z_chart(m,d,piv)
                ch=dict(I=piv,Theta=theta,W=w,parameterCount=len(theta_vars))
                _log(options,f'   chart {ci}/{len(pivots)} I={piv}')
                if not theta_vars:
                    z=kl*w
                    ok,detail=test_fixed_z(data['A'],data['C'],data['L'],z)
                    if ok:
                        order['witness']=_witness(ci,piv,theta,w,z,detail,'EXACT_SINGLETON')
                        ch['status']='PROVED_FEASIBLE'
                    else:
                        ch['status']='PROVED_INFEASIBLE'
                else:
                    wit,count=_screen_chart(data,w,theta,theta_vars,ci,piv,options)
                    ch['screened']=count
                    if wit is not None:
                        order['witness']=wit
                        ch['status']='PROVED_FEASIBLE'
                    elif options['ExactDecision'] and options['Mode']=='exact' and options['SpectralType']=='pole_assignability':
                        ch['status']='DEFERRED_EXACT_CERTIFICATION'
                    else:
                        ch['status']='NOT_CERTIFIED'
                order['charts'].append(ch)
                if order['witness'] is not None and options['StopAtFirstWitnessPerOrder']:
                    break
            if order['witness'] is None:
                for ci,ch in enumerate(order['charts'],1):
                    if ch['status']!='DEFERRED_EXACT_CERTIFICATION':continue
                    piv=ch['I']
                    w,theta,theta_vars,_=z_chart(data['KL'].cols,d,piv)
                    decision=_certify_chart(data,w,theta,theta_vars,piv,options)
                    ch['decision']=decision
                    ch['status']=decision['status']
                    if decision['status']=='PROVED_FEASIBLE':
                        order['witness']=decision['witness'];order['witness']['chart']=ci
                        break
            if order['witness'] is not None:
                order['feasibility']='PROVED_FEASIBLE'
            elif len(order['charts'])==len(pivots) and all(ch['status']=='PROVED_INFEASIBLE' for ch in order['charts']):
                order['feasibility']='PROVED_INFEASIBLE'
            elif any(ch['status']=='RESOURCE_LIMIT' for ch in order['charts']):
                order['feasibility']='RESOURCE_LIMIT'
            elif any(ch['status']=='MODEL_EXTRACTION_FAILED' for ch in order['charts']):
                order['feasibility']='MODEL_EXTRACTION_FAILED'
        order['chartCount']=len(order['charts'])
        orders.append(order)
        _log(options,f"  -> {order['feasibility']}")
        if options['StopAtFirstFeasible'] and order['feasibility']=='PROVED_FEASIBLE':
            if all(o['feasibility']=='PROVED_INFEASIBLE' for o in orders[:-1]):break
    feasible=[o['q'] for o in orders if o['feasibility']=='PROVED_FEASIBLE']
    complete=(start==q0 and [o['q'] for o in orders]==list(range(q0,end+1)) and
              all(o['feasibility'] in ('PROVED_FEASIBLE','PROVED_INFEASIBLE') for o in orders))
    minimum=dict(status='NOT_CERTIFIED',q=None)
    for i,o in enumerate(orders):
        if o['feasibility']=='PROVED_FEASIBLE':
            if (i==0 and start==q0) or (start==q0 and all(t['feasibility']=='PROVED_INFEASIBLE' for t in orders[:i])):
                minimum=dict(status='PROVED_MINIMUM',q=o['q'])
            else:
                minimum=dict(status='FEASIBLE_UPPER_BOUND',q=o['q'])
            break
    if not feasible and any(o['feasibility']=='RESOURCE_LIMIT' for o in orders):
        minimum=dict(status='RESOURCE_LIMIT',q=None)
    if not feasible and any(o['feasibility']=='MODEL_EXTRACTION_FAILED' for o in orders):
        minimum=dict(status='MODEL_EXTRACTION_FAILED',q=None)
    return dict(version='V5.11-PYTHON-Z-CORE',n=data['n'],p=data['p'],r=data['r'],
                n0=data['n0'],q0=q0,qTerminal=end,indices=dict(eta=data['eta']),
                KL=data['KL'],V=data['V'],admissibleOrders=list(range(q0,end+1)),
                requestedOrders=requested,orders=orders,feasibleOrdersFound=feasible,
                SigmaFOComplete=complete,SigmaFO=feasible if complete else [],
                minimum=minimum,options=options)


if __name__=='__main__':
    r=all_order_functional_observer_Z_v5_11_core(opts={'ExactDecision':False,'IntegerGridRadius':0,
                                                       'SearchTrials':0,'Progress':True})
    print([(o['q'],o['feasibility']) for o in r['orders']]);print(r['minimum'])
