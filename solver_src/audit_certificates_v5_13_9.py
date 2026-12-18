"""Independent, exact audit of V5.13.9 order certificates.

This module does NOT call the observer search, test_fixed_z, the existing PBH
routine, or the structural investigator. It checks the original (A) condition
and tests (S) via a Smith normal form over QQ[lambda]. Structural obstruction
claims are rederived from A,C,L. A chart solver's unsat *summary* is not a
standalone proof, and is deliberately reported as UNVERIFIED rather than PASS.
V1.0: a randomized chain-decision proof is re-run independently (different prime, fresh
randomness) and, if confirmed, reported as PASS_PROBABILISTIC - never as PASS.

The verifier is intentionally independent in implementation, not a machine-
checked formal proof of the theorems justifying the structural inequalities.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

CERT_SCHEMA='FO_ORDER_CERTIFICATES_V1'


def mat(rows, shape=None):
    if isinstance(rows, dict):
        shape=rows.get('shape',shape)
        rows=rows['rows']
    if shape is not None and (shape[0]==0 or shape[1]==0):
        return sp.zeros(*shape)
    return sp.Matrix([[sp.Rational(x) for x in row] for row in rows])


def encode(m):
    return {'shape':[int(m.rows),int(m.cols)],
            'rows':[[str(v) for v in row] for row in m.tolist()]}


def source_digest(A,B,C,L):
    # Includes the input matrix B for provenance even though it does not
    # affect the order existence problem.
    payload={key:encode(x) for key,x in [('A',A),('B',B),('C',C),('L',L)]}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def rank(m):
    # Separate implementation from fo_common_v5_11.rank.
    from sympy.polys.matrices import DomainMatrix
    m=sp.Matrix(m)
    if m.rows==0 or m.cols==0:return 0
    return int(DomainMatrix.from_Matrix(m).convert_to(sp.QQ).rank())


def vs(*ms):
    return sp.Matrix.vstack(*ms)


def hs(*ms):
    return sp.Matrix.hstack(*ms)


def observability(A,C):
    blocks=[]; current=C
    for _ in range(A.rows):
        blocks.append(current)
        current=current*A
    return vs(*blocks)


def independent_lcal(C,L,Z,q):
    """Build row completion from ker(Z.T) without calling design code."""
    n=C.cols
    if Z.shape!=(n,n-C.rows-q) or rank(Z)!=Z.cols:
        raise ValueError('Z has incorrect dimension or rank')
    if C*Z!=sp.zeros(C.rows,Z.cols) or L*Z!=sp.zeros(L.rows,Z.cols):
        raise ValueError('Z does not annihilate C and L')
    basis_rows=[C.row(i) for i in range(C.rows)]+[L.row(i) for i in range(L.rows)]
    count=len(basis_rows)
    if rank(vs(*basis_rows))!=count:
        raise ValueError('C and L are not jointly full row rank')
    for v in Z.T.nullspace():
        if len(basis_rows)==C.rows+q:break
        row=v.T
        if rank(vs(*basis_rows,row))>len(basis_rows):
            basis_rows.append(row)
    if len(basis_rows)!=C.rows+q:
        raise ValueError('Unable to construct a full reduced row completion')
    Lcal=vs(*basis_rows[C.rows:])
    if rank(vs(C,Lcal))!=C.rows+q:
        raise ValueError('Reducedness check failed')
    return Lcal


def independent_witness_check(A,C,L,Z,q,*,spectral_method="staircase"):
    """Check original rank conditions via independent augmentation construction.

    The spectral check directly reduces the original pencil to a finite
    observability rank test, using a separately implemented staircase. The
    optional Smith test computes Smith normal form over QQ[lambda].
    No floating approximations or finite sampling of lambda are used.
    """
    try:
        p=C.rows; d=A.rows-p-q
        try:
            Lcal=independent_lcal(C,L,Z,q)
        except ValueError as ex:
            return {'status':'FAIL','reason':f'Invalid exact witness: {ex}'}
        base=vs(C,C*A,Lcal)
        advanced=vs(base,Lcal*A)
        ra,rb=rank(base),rank(advanced)
        if ra!=rb:
            return {'status':'FAIL','reason':'Original condition (A) fails',
                    'rankA_base':ra,'rankA_extended':rb}

        V=hs(*vs(C,C*A).nullspace()) if vs(C,C*A).nullspace() else sp.zeros(A.rows,0)
        H=Lcal*V
        F=Lcal*A*V
        h=rank(H)
        if rank(vs(H,F))!=h:
            return {'status':'FAIL','condition_A':'PASS','condition_S':'FAIL',
                    'reason':'Projected pencil coefficient rows are inconsistent with condition (A)'}
        if spectral_method=='staircase':
            # Reduce lambda*H-F without computing maximal minors. H has
            # rank h; under condition A the rows of F lie in row(H).
            # Independent H-columns give an equivalent pencil lambda*H0-F0.
            # Select h pivot rows and eliminate the lambda part of the
            # remaining rows, obtaining [lambda*I-Ared; Cred]. The pencil
            # has full column rank at every complex lambda iff
            # (Ared,Cred) is observable.
            if h==0:
                degrees=[]
                observable_rank=0
            else:
                piv_cols=list(H.rref()[1]); H0=H[:,piv_cols]; F0=F[:,piv_cols]
                piv_rows=list(H0.T.rref()[1])
                nonrows=[i for i in range(H0.rows) if i not in piv_rows]
                H1=H0.extract(piv_rows, list(range(h)))
                F1=F0.extract(piv_rows, list(range(h)))
                H2=H0.extract(nonrows, list(range(h)))
                F2=F0.extract(nonrows, list(range(h)))
                H1inv=H1.inv()
                Ared=F1*H1inv
                Cred=F2*H1inv-(H2*H1inv)*Ared
                stacked=sp.zeros(0,h)
                nextrow=Cred
                for _ in range(h):
                    stacked=vs(stacked,nextrow)
                    nextrow=nextrow*Ared
                observable_rank=rank(stacked)
            good=observable_rank==h
            return {'status':'PASS' if good else 'FAIL',
                    'condition_A':'PASS','condition_S':'PASS' if good else 'FAIL',
                    'rankA_base':ra,'rankA_extended':rb,
                    'rank_Lcal_V':h,'staircase_observability_rank':observable_rank,
                    'spectral_method':'INDEPENDENT_PENCIL_STAIRCASE_QQ',
                    'reason':None if good else 'Projected pencil has a finite complex eigenvalue'}
        if spectral_method=='smith':
            lam=sp.Symbol('lambda'); pencil=lam*H-F
            if pencil.rows==0 or pencil.cols==0:
                good=(h==0); degrees=[]
            else:
                snf=smith_normal_form(pencil,domain=sp.QQ.poly_ring(lam))
                nonzero=[sp.factor(snf[i,i]) for i in range(min(snf.shape)) if snf[i,i]!=0]
                degrees=[int(sp.Poly(v,lam).degree()) for v in nonzero]
                good=(len(nonzero)==h and all(x==0 for x in degrees))
            return {'status':'PASS' if good else 'FAIL',
                    'condition_A':'PASS','condition_S':'PASS' if good else 'FAIL',
                    'rankA_base':ra,'rankA_extended':rb,
                    'rank_Lcal_V':h,'smith_invariant_degrees':degrees,
                    'spectral_method':'SMITH_NORMAL_FORM_QQ_POLYNOMIAL',
                    'reason':None if good else 'Nonconstant spectral invariant factors'}
        raise ValueError('Unknown spectral verification method')
    except (Exception,) as ex:
        return {'status':'INCONCLUSIVE','reason':f'Independent witness audit raised {type(ex).__name__}: {ex}'}


def chain_exact_recheck(A,C,L,q):
    """Re-derive a chain-decision infeasibility proof from A,C,L alone: every chain-length
    partition of d (quotient by N_inf) must be excluded by one of the exact rules E1-E7.
    Uses the rules module chain_exact_rules_v5_26 (not an independent implementation of
    the rules) and the chain characterisation of witnesses (see the V5.26 notes)."""
    try:
        from chain_decision_modp_v5_25 import n_inf_quotient
        from chain_witness_search_v5_24 import ChainSpaces, partitions
        import chain_exact_rules_v5_26 as XR
        Ab,Cb,Lb,ninf=n_inf_quotient(A,C,L)
        n0,p=Ab.rows,Cb.rows; d=n0-p-q
        if d<=0:
            return {'status':'FAIL','type':'CHAIN_DECISION_EXACT','reason':'d <= 0 on the quotient'}
        spc=ChainSpaces(Ab,Cb,Lb); t=XR._t(Ab,Cb); memo={}; cache={}; rules=[]
        for lengths in partitions(d,min(p,d)):
            c=XR.cheap_rules(Ab,Cb,list(lengths),spc,t,cache) or \
              XR.expensive_rules(Ab,Cb,Lb,q,list(lengths),spc,120,memo)
            if c is None:
                return {'status':'FAIL','type':'CHAIN_DECISION_EXACT',
                        'reason':f'partition {list(lengths)} not excluded by an exact rule'}
            rules.append([list(lengths),c['rule']])
        return {'status':'PASS','type':'CHAIN_DECISION_EXACT','n_inf':ninf,'partitions':rules,
                'reason':'Every chain-length partition re-derived as excluded by exact rules E1-E7'}
    except Exception as err:
        return {'status':'UNVERIFIED','type':'CHAIN_DECISION_EXACT','reason':'recheck failed: '+str(err)[:150]}


AUDIT_PRIME=(1<<89)-1          # Mersenne prime, different from the solver's 2^61-1
AUDIT_DRAWS=3
AUDIT_SEED=0xA0D17


class _AuditPrime:
    """Temporarily switch the modular chain-decision module to AUDIT_PRIME (its functions read
    the global P at call time) and restore the solver's prime afterwards.  V1.0: replaces a
    second module instance loaded from the .py file, which does not exist inside the packaged
    (PyInstaller) solver - there the re-check failed and the audit fell back to UNVERIFIED."""
    def __enter__(self):
        import chain_decision_modp_v5_25 as mod
        self.mod, self.old = mod, mod.P
        mod.P = AUDIT_PRIME
        return mod
    def __exit__(self, *exc):
        self.mod.P = self.old
        return False


def chain_randomized_recheck(A,C,L,q):
    """V1.0: independent re-run of a randomized chain-decision infeasibility proof.

    Every chain-length partition of d (quotient by N_inf) is re-examined: partitions excluded
    by the cheap exact rules E1-E4 are recorded as exact; every other partition is re-tested
    at AUDIT_DRAWS fresh random points over GF(2^89-1), with randomness independent of the
    solver's (different prime, different seed).  An order passes only if every such
    partition fails condition (A) or (S) at every draw.  If some partition admitted an
    observer generically, each draw would detect it except with probability <= D/P, D < 2^20
    (Schwartz-Zippel), so the chance that the re-run wrongly confirms an order is at most
    (2^20/2^89)^3 = 2^-207 per partition.  Reported as PASS_PROBABILISTIC, never as PASS."""
    import random as _random
    try:
      with _AuditPrime() as M2:
          assert M2.P==AUDIT_PRIME
          from chain_witness_search_v5_24 import ChainSpaces, partitions
          import chain_exact_rules_v5_26 as XR
          Ab,Cb,Lb,ninf=M2.n_inf_quotient(A,C,L)
          n0,p=Ab.rows,Cb.rows; d=n0-p-q
          if d<=0:
              return {'status':'FAIL','type':'CHAIN_DECISION_RANDOMIZED','reason':'d <= 0 on the quotient'}
          spc=ChainSpaces(Ab,Cb,Lb); t=XR._t(Ab,Cb); cache={}
          Am,Cm,Lm=M2.tomod(Ab),M2.tomod(Cb),M2.tomod(Lb)
          CApows=[Cm]
          for _ in range(n0):
              CApows.append(M2.mul(CApows[-1],Am))
          rng=_random.Random(AUDIT_SEED+1009*q)
          n_exact=sum(1 for lengths in partitions(d,min(p,d))
                      if XR.cheap_rules(Ab,Cb,list(lengths),spc,t,cache) is not None)
          # one pass over every partition: E1 exclusions are exact, all others are tested at
          # AUDIT_DRAWS fresh random points over GF(2^89-1)
          feas,_,recs=M2.decide_order(Ab,Cb,Lb,q,spc,Am,Cm,Lm,CApows,draws=AUDIT_DRAWS,rng=rng,
                                      exact_confirm=False,exact=False)
          if feas:
              bad=next((r['partition'] for r in recs if 'PASS' in str(r.get('outcome',''))),None)
              return {'status':'FAIL','type':'CHAIN_DECISION_RANDOMIZED',
                      'reason':f'partition {bad} passed at a random point over GF(2^89-1): '
                               'an observer of this order exists'}
          tested=[[r['partition'],r['outcome']] for r in recs if r.get('kind')!='exact']
          return {'status':'PASS_PROBABILISTIC','type':'CHAIN_DECISION_RANDOMIZED','n_inf':ninf,
                  'field':'GF(2^89-1)','draws_per_partition':AUDIT_DRAWS,
                  'partitions_exact':n_exact,'partitions_randomized':tested,
                  'error_bound_per_partition':'2^-207',
                  'reason':'Randomized infeasibility independently re-run with a different prime and '
                           'fresh randomness; not an exact proof'}
    except Exception as err:
        return {'status':'UNVERIFIED','type':'CHAIN_DECISION_RANDOMIZED','reason':'recheck failed: '+str(err)[:150]}


_FORMULA_RECHECK={}


def formula_recheck(A,C,L,q,certificate):
    """V2.0: independent recheck of a minimum-order formula certificate from A,C,L: the chain
    data are recomputed, every rejection the greedy recursion must have made is re-verified
    exactly from its recorded evidence (exits, spectral rank at a stated number-field point,
    or a nonproportional pair of coefficient vectors), and q < q_min = n0 - p - sum(b)."""
    try:
        from min_order_formula_v2 import recheck_certificate
        key=(str(A),str(C),str(L),str(certificate.get('profile')),str(certificate.get('q_min')))
        if key not in _FORMULA_RECHECK:
            _FORMULA_RECHECK[key]=recheck_certificate(A,C,L,certificate)
        ok,why=_FORMULA_RECHECK[key]
        if ok and not q<certificate['q_min']:
            ok,why=False,f'order {q} is not below q_min={certificate["q_min"]}'
        return {'status':'PASS' if ok else 'FAIL','type':'MINIMUM_ORDER_FORMULA_EXACT',
                'q_min':certificate.get('q_min'),'profile':certificate.get('profile'),'reason':why}
    except Exception as err:
        return {'status':'UNVERIFIED','type':'MINIMUM_ORDER_FORMULA_EXACT','reason':'recheck failed: '+str(err)[:150]}


def structural_infeasibility_check(A,C,L,q,certificate):
    n,p=A.rows,C.rows
    d=n-p-q
    typ=certificate.get('type','')
    if typ=='MINIMUM_ORDER_FORMULA_EXACT':
        return formula_recheck(A,C,L,q,certificate)
    if typ=='CHAIN_DECISION_EXACT':
        return chain_exact_recheck(A,C,L,q)
    if typ=='CHAIN_DECISION_RANDOMIZED':
        return chain_randomized_recheck(A,C,L,q)
    if typ in ('SINGLE_OUTPUT_FULL_OBSERVABLE',
               'SINGLE_OUTPUT_FUNCTIONALLY_OBSERVABLE'):
        oc=observability(A,C)
        n0=rank(oc)
        # Recheck strong functional observability directly from input.
        fo=(rank(vs(oc,L))==n0)
        terminal=n0-1
        a=certificate.get('applicability',{})
        if typ=='SINGLE_OUTPUT_FULL_OBSERVABLE':
            conditions=(p==1 and n0==n and rank(vs(C,C*A))==2
                        and 0<q<n-1 and d>0)
        else:
            conditions=(p==1 and fo and n0>1
                        and rank(vs(C,C*A))==2 and 0<q<terminal
                        and d>n-n0 and a.get('p')==1 and a.get('n')==n
                        and a.get('rankObservability')==n0
                        and a.get('rankCCA')==2 and a.get('order')==q
                        and a.get('dimZ')==d
                        and a.get('dimUnobservable')==n-n0)
        conditions = conditions and certificate.get('requiresFullPoleAssignability') is True
        return {'status':'PASS' if conditions else 'FAIL','type':typ,
                'reason':('Single-output pencil obstruction independently '
                          'rechecked, including the unobservable state dimension')}
    if typ=='OBSERVABLE_QUOTIENT_STRUCTURAL':
        # Independently reconstruct the observable quotient from the
        # provided A,C,L. No stored quotient coordinates are trusted.
        if certificate.get('requiresFullPoleAssignability') is not True:
            return {'status':'FAIL','type':typ,'reason':'Pole assignability hypothesis missing'}
        try:
            from observable_quotient_v5_13_13 import observable_quotient
            quotient=observable_quotient(A,C,L,observability(A,C))
            if quotient is None:
                raise ValueError('Full state observable; quotient not applicable')
            shape_ok=(certificate.get('n')==n and
                      certificate.get('n0')==quotient['n0'] and
                      certificate.get('dimU')==quotient['dimU'] and
                      certificate.get('q')==q)
            subcert=certificate.get('reducedCertificate')
            if not isinstance(subcert,dict):
                raise ValueError('Missing reduced structural certificate')
            sub=structural_infeasibility_check(quotient['A'],quotient['C'],
                                               quotient['L'],q,subcert)
            good=shape_ok and sub.get('status')=='PASS'
            return {'status':'PASS' if good else 'FAIL','type':typ,
                    'n0':quotient['n0'],'reducedAudit':sub,
                    'reason':'Exact quotient and reduced structural certificate audited' if good
                             else 'Quotient applicability or reduced certificate mismatch'}
        except Exception as ex:
            return {'status':'FAIL','type':typ,'reason':str(ex)}
    if typ=='HIGHER_ORDER_KRYLOV_AND_PREIMAGE_OBSTRUCTION':
        K0=vs(C,L,C*A,L*A)
        K=hs(*K0.nullspace()) if K0.nullspace() else sp.zeros(n,0)
        kdim=K.cols
        kspan=rank(hs(K,A*K))
        kappa=2*kdim-kspan
        ca2k_rank=rank(C*A*A*K)
        t=rank(vs(C,C*A))-p
        if d<=0 or q<=0:
            return {'status':'FAIL','type':typ,'reason':'Incorrect dimensional applicability'}
        cases=[]
        for s in range(max(0,min(d,t-1)+1)):
            w=d-s
            spanlower=w+max(0,w-kappa)
            if w>kdim:
                reason='DIM_K'
            elif spanlower>d:
                reason='K_PREIMAGE'
            elif s>ca2k_rank+d-spanlower:
                reason='CA2K_SATURATION'
            else:
                reason=None
                # Independent horizon nullities are recomputed from scratch,
                # not taken from the program's cached values.
                M=vs(C,L)
                rows=M; power=M
                for j in range(n-1):
                    need=w-j*s
                    if need<=0:break
                    power=power*A
                    rows=vs(rows,power)
                    available=n-rank(rows)
                    if need>available:
                        reason='FINITE_HORIZON'
                        break
            cases.append({'rankCAZ':s,'obstruction':reason})
        all_excluded=bool(cases) and all(x['obstruction'] is not None for x in cases)
        # Validate claimed raw rank values and branch coverage, rather than
        # just reproducing what the saved certificate says.
        data_agree=(certificate.get('d')==d and certificate.get('dimK')==kdim
                    and certificate.get('kappa')==kappa
                    and certificate.get('rank_K_AK')==kspan
                    and certificate.get('rank_CA2K')==ca2k_rank
                    and certificate.get('rankCA_on_kerC')==t
                    and certificate.get('allowed_rankCAZ')==[]
                    and len(certificate.get('eliminated_cases',[]))==len(cases)
                    and all(int(x.get('rankCAZ',-1))==y['rankCAZ']
                            and bool(x.get('obstruction'))
                            for x,y in zip(certificate.get('eliminated_cases',[]),cases)))
        return {'status':'PASS' if all_excluded and data_agree else 'FAIL',
                'type':typ,'d':d,'dimK':kdim,'kappa':kappa,
                'rank_CA2K':ca2k_rank,
                'rankCA_on_kerC':t,'recomputed_branches':cases,
                'reason':('Every possible rank(CAZ) branch is excluded by '
                          'an independently recomputed necessary condition' if all_excluded and data_agree
                          else 'Incomplete or inconsistent structural infeasibility certificate')}
    if typ=='FUNCTIONAL_OBSERVABILITY_TERMINAL_THEOREM':
        return {'status':'FAIL','reason':'Terminal theorem cannot certify infeasibility'}
    return {'status':'UNVERIFIED','type':typ,
            'reason':'No standalone structural proof object provided. Chart-Z3 unsat summaries are not independently checkable proofs.'}


def independent_functional_indices(A,C,L):
    """Recompute generator retention indices from scratch using direct ranks."""
    G=vs(C,L)
    active=[True]*G.rows
    first_dependent=[None]*G.rows
    retained=sp.zeros(0,A.rows)
    power=sp.eye(A.rows)
    for k in range(A.rows+1):
        for idx in range(G.rows):
            if not active[idx]:continue
            row=G.row(idx)*power
            if rank(vs(retained,row))>retained.rows:
                retained=vs(retained,row)
            else:
                first_dependent[idx]=k
                active[idx]=False
        if not any(active):break
        power=power*A
    if any(v is None for v in first_dependent):
        raise ValueError('Independent functional index calculation did not terminate')
    return [int(v) for v in first_dependent[C.rows:]]


def audit(A,B,C,L,manifest, *,spectral_method="staircase"):
    diag={'schema':CERT_SCHEMA,'input_digest_matches':False,
          'functional_observability':'NOT_CHECKED','orders':[],
          'minimum':{'status':'UNVERIFIED'}}
    digest=source_digest(A,B,C,L)
    if manifest.get('schema')!=CERT_SCHEMA or manifest.get('input_sha256')!=digest:
        diag['error']='Input mismatch or unknown certificate manifest schema'
        return diag
    diag['input_digest_matches']=True
    OC=observability(A,C)
    observed=rank(OC)
    functional=(rank(vs(OC,L))==observed)
    diag['functional_observability']='YES' if functional else 'NO'
    if not functional:
        diag['minimum']={'status':'NOT_APPLICABLE','reason':'Functional observability failed'}
        return diag
    p=C.rows
    terminal=observed-p
    q0=int(manifest['q0'])
    independent_eta=independent_functional_indices(A,C,L)
    diag['independent_eta']=independent_eta
    diag['independent_q0']=sum(independent_eta)
    if q0!=sum(independent_eta) or manifest.get('eta')!=independent_eta:
        diag['error']='Algebraic minimum/functional-index mismatch in manifest'
        return diag
    if not (L.rows<=q0<=terminal and q0==manifest.get('q0')
            and terminal==manifest.get('qTerminal')):
        diag['error']='Order endpoint checks failed'
        return diag
    byq={}
    for entry in manifest.get('orders',[]):
        q=int(entry['q'])
        reported=entry['feasibility']
        if not q0<=q<=terminal:
            ans={'q':q,'reported':reported,'status':'FAIL','reason':'Order out of admissible range'}
        elif reported=='PROVED_FEASIBLE':
            zspec=entry.get('Z')
            if zspec is None:
                ans={'q':q,'reported':reported,'status':'UNVERIFIED','reason':'No portable exact witness in manifest'}
            else:
                Z=mat(zspec)
                res=independent_witness_check(A,C,L,Z,q,spectral_method=spectral_method)
                ans={'q':q,'reported':reported,**res}
        elif reported=='PROVED_INFEASIBLE':
            # chart-search (Z3) infeasibility proofs carry certificate=None: no structural record
            res=structural_infeasibility_check(A,C,L,q,entry.get('certificate') or {})
            ans={'q':q,'reported':reported,**res}
        else:
            ans={'q':q,'reported':reported,'status':'UNRESOLVED',
                 'reason':'The main program did not certify this observer order'}
        diag['orders'].append(ans)
        byq[q]=ans['status']
    min_report=manifest.get('minimum',{})
    qmin=min_report.get('q')
    if min_report.get('status')=='PROVED_MINIMUM' and qmin is not None:
        sts=[byq.get(q) for q in range(q0,int(qmin)+1)]
        if all(x=='PASS' for x in sts):
            diag['minimum']={'status':'PASS','q':qmin,
                'reason':'All lower infeasibility and the feasible minimum were independently checked'}
        elif all(x in ('PASS','PASS_PROBABILISTIC') for x in sts):
            # V1.0: exact except for orders whose randomized proof was independently re-run
            diag['minimum']={'status':'PASS_PROBABILISTIC','q':qmin,
                'orders_probabilistic':[q for q in range(q0,int(qmin)+1) if byq.get(q)=='PASS_PROBABILISTIC'],
                'reason':'Independently checked; some lower orders rest on an independently re-run randomized '
                         'test (GF(2^89-1), error <= 2^-207 per partition) rather than an exact proof'}
        else:
            diag['minimum']={'status':'UNVERIFIED','q':qmin,
                'reason':'At least one required order lacks a passing independent audit'}
    else:
        diag['minimum']={'status':'UNVERIFIED','q':qmin,
                         'reason':'Main program did not establish a minimum'}
    return diag


def make_manifest(A,B,C,L,R):
    items=[]
    for o in R['analysis']['orders']:
        item={'q':o['q'],'d':o['d'],'feasibility':o['feasibility'],
              'certificate':o.get('certificate'),
              'chart_results':[{'I':list(ch.get('I',())),
                                'status':ch['status'],
                                'decision':ch.get('decision')}
                               for ch in o.get('charts',[])]}
        if o.get('witness') is not None:
            item['Z']=encode(o['witness']['Z'])
            item['witness_source']=o['witness'].get('source')
        items.append(item)
    return {'schema':CERT_SCHEMA,'software':'V5.13.14',
            'input_sha256':source_digest(A,B,C,L),
            'dimensions':{'n':A.rows,'m':B.cols,'p':C.rows,'r':L.rows},
            'q0':R['q0'],'qTerminal':R['qTerminal'],
            'eta':R['eta'],'minimum':R['minimum'], 'orders':items,
            'caveat':('This is a portable decision/witness record, NOT by itself '
                      'a machine-checkable proof for general chart-Z3 UNSAT conclusions. '
                      'The independent auditor checks structural rank inequalities '
                      'and exact witnesses, and labels unsupported proof summaries UNVERIFIED.')}


def main():
    parser=argparse.ArgumentParser(description='Independent exact certificate audit (A, S via Smith normal form).')
    parser.add_argument('--input',required=True,help='Python A,B,C,L input')
    parser.add_argument('--manifest',default='outputs_v5_13/certification_manifest.json')
    parser.add_argument('--output',default='outputs_v5_13/independent_audit.json')
    parser.add_argument('--spectral-method',choices=['staircase','smith'],default='staircase',
                        help='Exact spectral audit: fast independent pencil staircase or slower Smith normal form (default staircase)')
    args=parser.parse_args()
    from run_observer_design_v5_13 import load_system
    A,B,C,L=load_system(args.input)
    manifest=json.loads(Path(args.manifest).read_text())
    res=audit(A,B,C,L,manifest,spectral_method=args.spectral_method)
    dest=Path(args.output);dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(res,indent=2)+'\n')
    print('Independent FO certification audit:',flush=True)
    for x in res['orders']:
        print(f"  q={x['q']}: main={x['reported']}; auditor={x['status']}"
              +(f"; {x['reason']}" if x.get('reason') else ''),flush=True)
    print('  Minimum:',res['minimum']['status'],flush=True)
    print('Audit saved:',dest,flush=True)
    return 1 if any(x['status']=='FAIL' for x in res['orders']) or res.get('error') else 0


if __name__=='__main__':sys.exit(main())
