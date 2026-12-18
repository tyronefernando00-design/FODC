"""V5.13 hard-limited, resumable, exact real-feasibility chart driver.

A chart is analysed in its own process, so symbolic polynomial expansion and
native Z3 calls cannot freeze the entire run. Completed PROVED_INFEASIBLE
charts and exact PROVED_FEASIBLE witnesses are retained in a per-input,
per-settings JSON checkpoint and reused on later runs after fingerprint checks.
The checkpoint records solver conclusions, not a standalone proof object.
"""
from __future__ import annotations
import collections
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
import traceback

import sympy as sp
from fo_common_v5_11 import prepare, matrix, null_basis, z_chart, test_fixed_z, rank, vstack
from all_order_functional_observer_Z_v5_11_core import _certify_chart, _screen_chart, _opts
from structural_v5_13_7 import investigate as structural_investigate

# Retain the V5.13.22 checkpoint schema fingerprint: order-certification code
# has not changed in the V5.13.23 pole-placement extension.
ENGINE_VERSION='V5.13.22'


def log(message):
    print(message, flush=True)


def _pack(m):
    m=matrix(m)
    return [[str(x) for x in row] for row in m.tolist()]


def _unpack(data):
    return sp.Matrix([[sp.sympify(v) for v in row] for row in data])


def _fingerprint(data,config):
    payload={'version':ENGINE_VERSION, 'A':_pack(data['A']), 'C':_pack(data['C']),
             'L':_pack(data['L']), 'settings':config}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def _save_checkpoint(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(record,indent=2),encoding='utf-8')
    os.replace(str(tmp),str(path))


def _summarise_decision(dec):
    raw=dec.get('branches',[])
    methods=collections.Counter(str(b.get('method','structural')) for b in raw)
    statuses=collections.Counter(str(b.get('status','unknown')) for b in raw)
    return {'branchCount':dec.get('branchCount',0), 'capped':dec.get('capped',False),
            'completed':dec.get('completed',False), 'methods':dict(methods),
            'branchStatuses':dict(statuses)}


def _chart_worker(out,a,c,l,q,piv,index,opts):
    """Dedicated cancellable process; only a compact summary crosses the pipe."""
    try:
        data=prepare(a,c,l)
        d=data['n']-data['p']-q
        w,theta,vars_,_=z_chart(data['KL'].cols,d,piv)
        if vars_:
            if opts['MaxGridPoints'] or opts['SearchTrials']:
                log(f'      [SEARCH] screening up to {opts["MaxGridPoints"]} grid + '
                    f'{opts["SearchTrials"]} random points')
            wit,screened=_screen_chart(data,w,theta,vars_,index,piv,opts)
        else:
            z=data['KL']*w
            valid,detail=test_fixed_z(a,c,l,z)
            wit={'Z':z,'source':'EXACT_SINGLETON','details':detail} if valid else None
            screened=1
        if wit is not None:
            out.put({'status':'PROVED_FEASIBLE','source':wit.get('source','EXACT_WITNESS'),
                     'screened':screened,'Z':_pack(wit['Z'])})
            return
        if not opts['ExactDecision']:
            out.put({'status':'NOT_CERTIFIED','screened':screened,
                     'reason':'Only finite exact candidate search requested'})
            return
        log('      [CERT] candidate search completed; starting exact real-feasibility certification')
        dec=_certify_chart(data,w,theta,vars_,piv,opts)
        result={'status':dec['status'],'screened':screened,
                'decision':_summarise_decision(dec)}
        if dec['status']=='PROVED_FEASIBLE':
            result['Z']=_pack(dec['witness']['Z'])
            result['source']=dec['witness'].get('source','Z3_EXACT_REAL_QF_NRA')
        out.put(result)
    except BaseException as ex:
        out.put({'status':'RESOURCE_LIMIT','reason':f'Worker {type(ex).__name__}: {ex}',
                 'traceback':traceback.format_exc(limit=5)})


def _terminate(proc):
    if proc.is_alive():
        proc.terminate()
        proc.join(2)
    if proc.is_alive():
        proc.kill()
        proc.join(2)


def _one_chart(data,q,piv,index,opts,chart_seconds,heartbeat_seconds,deadline):
    ctx=mp.get_context('spawn')
    result=ctx.Queue(maxsize=1)
    proc=ctx.Process(target=_chart_worker,
                     args=(result,data['A'],data['C'],data['L'],q,piv,index,opts))
    began=time.monotonic()
    proc.start()
    try:
        while True:
            spent=time.monotonic()-began
            remaining=min(chart_seconds-spent, deadline-time.monotonic())
            if remaining<=0:
                which='per-chart' if spent>=chart_seconds else 'total-run'
                _terminate(proc)
                return {'status':'RESOURCE_LIMIT',
                        'reason':f'{which} time limit reached at {spent:.1f}s; chart not proved',
                        'elapsedSeconds':round(spent,2)}
            try:
                ans=result.get(timeout=min(heartbeat_seconds,remaining))
                proc.join(2)
                if proc.is_alive():_terminate(proc)
                ans['elapsedSeconds']=round(time.monotonic()-began,2)
                return ans
            except queue.Empty:
                spent=time.monotonic()-began
                if not proc.is_alive():
                    return {'status':'RESOURCE_LIMIT',
                            'reason':f'Worker exited with code {proc.exitcode} without a result',
                            'elapsedSeconds':round(spent,2)}
                log(f'      [HEARTBEAT] q={q} chart={index}: {spent:.1f}s elapsed; '
                    f'limit {chart_seconds:g}s; exact computation still running')
    except KeyboardInterrupt:
        _terminate(proc)
        raise
    finally:
        _terminate(proc)
        result.close()
        result.join_thread()


def _validate_cached(entry,data):
    if entry.get('status')=='PROVED_INFEASIBLE':
        return entry.get('decision',{}).get('completed') is True
    if entry.get('status')=='PROVED_FEASIBLE' and 'Z' in entry:
        try:
            z=_unpack(entry['Z'])
            ok,_=test_fixed_z(data['A'],data['C'],data['L'],z)
            return ok
        except (Exception,):
            return False
    return False


def analyse_orders(A,C,L, *,quick=False, known_witnesses=None, full_spectrum=False, quotient_enabled=True,
                   checkpoint_dir='checkpoints_v5_13',fresh=False,chart_seconds=40.,
                   run_seconds=300.,heartbeat_seconds=10.,branch_timeout_ms=5000,
                   maxbranches=50,grid_points=0,search_trials=0,orders_requested=None,chain_infeasible=None,
                   prepared=None):
    data=prepared if prepared is not None else prepare(A,C,L)
    data['_quotient_disabled']=not quotient_enabled
    q0,end=data['q0'],data['qTerminal']
    requested=list(range(q0,end+1)) if orders_requested is None else sorted(set(orders_requested))
    if any(q not in range(q0,end+1) for q in requested):
        raise ValueError(f'Requested orders must belong to {q0}..{end}')
    settings={'quotient_enabled':bool(quotient_enabled),'quick':bool(quick),'branch_timeout_ms':branch_timeout_ms,
              'maxbranches':maxbranches,'grid_points':grid_points,
              'search_trials':search_trials,'decision_tactics':['default']}
    digest=_fingerprint(data,settings)
    ckpath=Path(checkpoint_dir).expanduser()/f'checkpoint_{digest[:20]}.json'
    state={'engine':ENGINE_VERSION,'digest':digest,'settings':settings,
           'chartResults':{},'created':time.strftime('%Y-%m-%d %H:%M:%S')}
    if ckpath.exists() and not fresh:
        try:
            old=json.loads(ckpath.read_text(encoding='utf-8'))
            if old.get('digest')==digest and old.get('engine')==ENGINE_VERSION:
                state=old
                log(f'[RESUME] Found matching checkpoint: {ckpath}')
        except (ValueError,OSError):
            log('[RESUME] Existing checkpoint unreadable: starting fresh')
    log(f'[ORDERS] eta={data["eta"]}, q0={q0}, n0-p={end}; requested orders={requested}')
    log(f'[ORDERS] mode={"quick witness search" if quick else "bounded exact certification"}; '
        f'chart limit={chart_seconds:g}s; total limit={run_seconds:g}s; '
        f'Z3 per-query limit={branch_timeout_ms}ms; max branches/chart={maxbranches}')
    log(f"[QUOTIENT] {'enabled' if quotient_enabled else 'disabled for comparison'}; "
        f"n={data['n']}, n0={data['n0']}, hidden={data['n'] - data['n0']}")
    log(f'[CHECKPOINT] {ckpath}')
    opts=_opts({'Mode':'exact','ExactDecision':not quick,'Progress':True,
                'CertificationMode':'bounded','DecisionTimeoutMs':branch_timeout_ms,
                'MaxDecisionBranches':maxbranches,'MaxGridPoints':grid_points,
                'SearchTrials':search_trials,'DecisionTactics':('default',),
                'UseUnivariateCAD':True,'TryRealSolve':False})
    deadlines=time.monotonic()+run_seconds
    orders=[]
    stopped=False
    try:
        for q in requested:
            d=data['n']-data['p']-q
            order=dict(q=q,d=d,charts=[],witness=None,feasibility='NOT_CERTIFIED',engine=ENGINE_VERSION)
            if time.monotonic() >= deadlines:
                stopped=True
                order['feasibility']='RESOURCE_LIMIT'
                order['chartCount']=0
                orders.append(order)
                log(f'[RUN RESOURCE LIMIT] Analysis budget exhausted before q={q}; '
                    'remaining orders were not attempted.')
                break
            log(f'\n[ORDER] q={q}, d={d}')
            known=(known_witnesses or {}).get(q)
            # Single-output theorem, including *partially observable* triples.
            # Let n0=rank(O_C). Under strong functional observability, the
            # observable-state quotient has a terminal pole-assignable observer
            # at q=n0-1. For q<n0-1, d=n-1-q exceeds dim ker(O_C)=n-n0.
            # If rank(CAZ)=0, (A) makes im(Z) A-invariant in ker(C), hence
            # im(Z) subset ker(O_C), contradicting this dimension inequality.
            # If rank(CAZ)=1, the pencil from V/(V intersect Z) to
            # ker(C)/Z is square, has invertible leading coefficient and
            # nonconstant determinant of degree q, contradicting full (S).
            # The claim does NOT extend to detectability-only observers.
            single_output_obstruction = (
                data['p']==1 and data['n0']>1
                and 0<q<data['qTerminal']
                and rank(vstack(data['C'],data['C']*data['A']))==2
                and not quick
            )
            if single_output_obstruction:
                if known is not None:
                    raise ValueError('Known witness contradicts exact single-output pole-assignability obstruction')
                n0=data['n0']
                reason=('Single-output functional-observability theorem: for '
                        f'n0={n0} and full complex-plane pole assignability, '
                        f'no observer can exist at positive q<{n0-1}. '
                        'The result is not a detectability-only claim.')
                log(f'  [STRUCTURAL CERTIFICATE] {reason}')
                order['feasibility']='PROVED_INFEASIBLE'
                order['certificate']={'type':'SINGLE_OUTPUT_FUNCTIONALLY_OBSERVABLE',
                    'proof':'For d=n-1-q>n-n0=dim ker(O_C), the case rank(CAZ)=0 '
                            'makes im(Z) an A-invariant subspace of ker(C) under (A), '
                            'forcing im(Z) subset ker(O_C), impossible. '
                            'When rank(CAZ)=1, V+im(Z)=ker(C), and (A) induces '
                            'a square q-dimensional polynomial pencil on '
                            'V/(V intersect Z) -> ker(C)/im(Z). Its leading '
                            'coefficient is invertible, so its degree-q '
                            'determinant vanishes at a complex lambda and '
                            'violates full spectral condition (S).',
                    'requiresFullPoleAssignability':True,
                    'applicability':{'p':data['p'],'n':data['n'],
                        'rankObservability':n0,'rankCCA':2,'order':q,
                        'dimZ':d,'dimUnobservable':data['n']-n0}}
                order['charts'].append({'I':(), 'status':'PROVED_INFEASIBLE',
                                       'source':'STRUCTURAL_CERTIFICATE', 'reason':reason})
            elif (known is None and q != end
                  # V2.0: an order already excluded by an exact certificate (formula or exact chain
                  # rules) needs no structural search
                  and not (chain_infeasible and q in chain_infeasible and (chain_infeasible[q] or {}).get('type')
                           in ('MINIMUM_ORDER_FORMULA_EXACT', 'CHAIN_DECISION_EXACT'))
                  and (structural_result := structural_investigate(data, q)) is not None):
                st=structural_result['status']
                cert=structural_result['certificate']
                order['feasibility']=st
                order['certificate']=cert
                order['charts'].append({'status':st,'I':(),
                    'source':cert['type']})
                if st=='PROVED_FEASIBLE':
                    z=structural_result['Z']
                    ok,detail=test_fixed_z(A,C,L,z,verify_direct=False)
                    if not ok:
                        raise AssertionError('Exact structural witness failed independent verification')
                    order['witness']={'Z':z,'details':detail,
                        'source':structural_result['source']}
                    log(f'  [EXACT STRUCTURAL WITNESS] {structural_result["source"]}; '
                        'Condition (A) PASS, Condition (S) PASS')
                else:
                    if cert.get('type')=='OBSERVABLE_QUOTIENT_STRUCTURAL':
                        log(f'  [OBSERVABLE QUOTIENT CERTIFICATE] n={cert["n"]}, '
                            f'n0={cert["n0"]}, dim unobservable={cert["dimU"]}; '
                            'reduced fixed-order infeasibility proved')
                    else:
                        log(f'  [STRUCTURAL CERTIFICATE] d={cert["d"]}, '
                            f't={cert["rankCA_on_kerC"]}, dim(K)={cert["dimK"]}, '
                            f'rank([K,AK])={cert["rank_K_AK"]}, kappa={cert["kappa"]}; '
                            'all possible rank(CAZ) cases ruled out')
                        for item in cert['eliminated_cases']:
                            log(f'      rank(CAZ)={item["rankCAZ"]}: {item["obstruction"]}')
            elif chain_infeasible and q in chain_infeasible and known is None:
                # V5.25: exact structural certificates above are preferred; otherwise the order is
                # excluded by the chain decision procedure (chain_decision_modp_v5_25)
                order['feasibility']='PROVED_INFEASIBLE'
                order['certificate']=chain_infeasible[q]
                order['charts'].append({'status':'PROVED_INFEASIBLE','I':(),'source':chain_infeasible[q].get('type')})
                if chain_infeasible[q].get('type')=='MINIMUM_ORDER_FORMULA_EXACT':
                    log(f'  [MINIMUM-ORDER FORMULA] q < q_min = {chain_infeasible[q]["q_min"]} '
                        f'(greatest feasible profile b = {chain_infeasible[q]["profile"]})')
                else:
                    log(f'  [CHAIN DECISION] no chain witness exists: all '
                        f'{len(chain_infeasible[q].get("partitions",[]))} chain-length partitions fail')
            elif known is not None:
                z=matrix(known)
                if z.shape!=(data['n'],d):
                    raise ValueError(f'Known witness at q={q} has incorrect shape')
                ok,detail=test_fixed_z(A,C,L,z,verify_direct=False)   # exact PBH test; audit re-checks
                if not ok:raise ValueError(f'Supplied witness at q={q} failed exact verification')
                order['witness']={'Z':z,'details':detail,'source':'KNOWN_EXACT_WITNESS'}
                order['feasibility']='PROVED_FEASIBLE'
                order['charts'].append({'status':'PROVED_FEASIBLE','I':()})
            elif q==end:
                z=null_basis(data['OC'])
                ok,detail=test_fixed_z(A,C,L,z)
                if not ok or z.cols!=d:raise ArithmeticError('Terminal observer proof failed')
                order['witness']={'Z':z,'details':detail,'source':'TERMINAL_KER_OC'}
                order['feasibility']='PROVED_FEASIBLE'
                order['charts'].append({'status':'PROVED_FEASIBLE','I':()})
                log('  [PROVED_FEASIBLE] exact terminal observer witness verified')
            else:
                m=data['KL'].cols
                total_charts=math.comb(m,d)
                charts_completed=False
                for i,piv in enumerate(itertools.combinations(range(m),d),1):
                    if time.monotonic() >= deadlines:
                        stopped=True
                        order['feasibility']='RESOURCE_LIMIT'
                        log(f'  [RUN RESOURCE LIMIT] q={q}: stopped at chart '
                            f'{i}/{total_charts}; untested charts are NOT infeasible.')
                        break
                    key=f'q{q}_I{",".join(map(str,piv))}'
                    cached=state['chartResults'].get(key)
                    if cached is not None and _validate_cached(cached,data):
                        ch=dict(cached,I=piv,fromCheckpoint=True)
                        log(f'  [CHART] {i}/{total_charts} I={piv}: '
                            f'{ch["status"]} (verified matching checkpoint)')
                    else:
                        log(f'  [CHART] {i}/{total_charts} I={piv}: starting isolated worker')
                        ch=_one_chart(data,q,piv,i,opts,chart_seconds,heartbeat_seconds,deadlines)
                        ch['I']=piv
                        log(f'  [CHART RESULT] q={q} chart={i}: {ch["status"]}; '
                            f'{ch.get("reason", "") or str(ch.get("decision", {}))[:150]}')
                        state['chartResults'][key]=ch
                        _save_checkpoint(ckpath,state)
                        log('  [CHECKPOINT] chart result saved')
                    order['charts'].append(ch)
                    if ch['status']=='PROVED_FEASIBLE':
                        z=_unpack(ch['Z'])
                        ok,detail=test_fixed_z(A,C,L,z,verify_direct=False)
                        if not ok:raise AssertionError('Worker/cached Z failed independent exact tests')
                        order['witness']={'Z':z,'details':detail,'source':ch.get('source','VERIFIED_WITNESS')}
                        break
                if order['witness'] is not None:
                    order['feasibility']='PROVED_FEASIBLE'
                elif len(order['charts'])==total_charts and all(ch['status']=='PROVED_INFEASIBLE' for ch in order['charts']):
                    order['feasibility']='PROVED_INFEASIBLE'
                elif any(ch['status']=='RESOURCE_LIMIT' for ch in order['charts']):
                    order['feasibility']='RESOURCE_LIMIT'
                elif any(ch['status']=='MODEL_EXTRACTION_FAILED' for ch in order['charts']):
                    order['feasibility']='MODEL_EXTRACTION_FAILED'
            order['chartCount']=len(order['charts'])
            orders.append(order)
            log(f'[ORDER RESULT] q={q}: {order["feasibility"]}')
            if stopped:
                break
            if not full_spectrum and order['feasibility']=='PROVED_FEASIBLE' and all(
                    o['feasibility']=='PROVED_INFEASIBLE' for o in orders[:-1]) and requested[0]==q0:
                break
    except KeyboardInterrupt:
        log('\n[INTERRUPTED] Previous completed charts are saved; rerun the same command to resume.')
        raise
    if stopped and end in requested and not any(o['q']==end for o in orders):
        z=null_basis(data['OC'])
        if z.cols!=data['n']-data['p']-end or data['C']*z!=sp.zeros(data['p'],z.cols) or data['L']*z!=sp.zeros(data['r'],z.cols):
            raise AssertionError('Terminal functional-observability theorem basis check failed')
        orders.append({'q':end,'d':z.cols,'charts':[],
            'witness':{'Z':z,'details':{'source':'FUNCTIONAL_OBSERVABILITY_TERMINAL_THEOREM'},
                       'source':'EXACT_TERMINAL_THEOREM'},
            'feasibility':'PROVED_FEASIBLE','engine':ENGINE_VERSION,
            'certificate':{'type':'FUNCTIONAL_OBSERVABILITY_TERMINAL_THEOREM',
                           'requiresFullPoleAssignability':True,
                           'proof':'Under strong functional observability, the observable-state quotient '
                                   'admits the full pole-assignable observer at n0-p; '
                                   'ker(O_C) is A-invariant and annihilated by C and L.'},
            'chartCount':0})
        log(f'[TERMINAL THEOREM] q={end} feasible by functional observability; '
            'lower orders remain unresolved after the run limit.')
    if stopped and known_witnesses:
        # V5.24: supplied exact witnesses at orders the time budget did not reach are still
        # verified (cheap) so that the best proved upper bound is reported.
        for qk in sorted(known_witnesses):
            if qk in requested and qk < end and not any(o['q']==qk for o in orders):
                z=matrix(known_witnesses[qk])
                if z.shape!=(data['n'],data['n']-data['p']-qk):
                    continue
                # exact PBH test (as for chart-search witnesses); the independent audit
                # re-checks every witness with its own staircase method
                ok,detail=test_fixed_z(A,C,L,z,verify_direct=False)
                if not ok:
                    log(f'[KNOWN WITNESS] q={qk}: supplied witness FAILED exact verification; ignored')
                    continue
                orders.append({'q':qk,'d':z.cols,'charts':[{'status':'PROVED_FEASIBLE','I':()}],
                               'witness':{'Z':z,'details':detail,'source':'KNOWN_EXACT_WITNESS'},
                               'feasibility':'PROVED_FEASIBLE','engine':ENGINE_VERSION,'chartCount':1})
                log(f'[KNOWN WITNESS] q={qk}: exact witness verified after the run limit (upper bound)')
        orders.sort(key=lambda o:o['q'])
    feasible=[o for o in orders if o['feasibility']=='PROVED_FEASIBLE']
    minimum={'status':'NOT_CERTIFIED','q':None,'message':'No proved feasible order yet'}
    if feasible:
        first=feasible[0]
        lower=all(any(o['q']==q and o['feasibility']=='PROVED_INFEASIBLE' for o in orders)
                  for q in range(q0,first['q']))
        minimum={'status':'PROVED_MINIMUM' if lower else 'FEASIBLE_UPPER_BOUND',
                 'q':first['q'],'message':(('Algebraic lower bound attained' if first['q']==q0 else
                             'All smaller admissible orders proved infeasible') if lower
                                         else 'Some smaller orders remain unresolved or unexamined')}
    elif any(o['feasibility']=='RESOURCE_LIMIT' for o in orders):
        minimum={'status':'RESOURCE_LIMIT','q':None,
                 'message':'Time or branch limits reached before establishing an observer'}
    log('\n--- ORDER RESULTS ---')
    for o in orders:log(f'q={o["q"]}: {o["feasibility"]}')
    log(f'Minimum: {minimum}')
    return {'version':ENGINE_VERSION, 'orders':orders,'minimum':minimum,'q0':q0,
            'qTerminal':end,'eta':data['eta'],'checkpointPath':str(ckpath),
            'requestedOrders':requested,'stoppedByTimeLimit':stopped}
