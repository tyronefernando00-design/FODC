"""Functional Observer V5.13: bounded, checkpointed exact certification and observer design.

Usage:
  python run_observer_design_v5_13.py --input my_system.py
  python run_observer_design_v5_13.py --example paper1
  python run_observer_design_v5_13.py --example paper2 --known-paper2-witness
  python run_observer_design_v5_13.py --input my_system.py --quick

`my_system.py` supplies A,B,C,L. Only trusted local input scripts should be used.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import math
os.environ.setdefault('SYMPY_GROUND_TYPES','gmpy')   # GMP rational arithmetic (gmpy2), ~2.5x faster
from pathlib import Path
import sympy as sp
try:
    import flint_accel as _flint_accel   # V2.0.0: exact rref with python-flint when installed
    _flint_accel.enable()
except Exception:
    pass
from fo_common_v5_11 import matrix,prepare,rank,null_basis,vstack,paper1_example,paper2_example,make_lcal,check_functional_observability
from v5_13_engine import analyse_orders
from standard_design_v5_12 import standard_design, PoleAssignmentError
from pole_specification_v5_13_23 import parse_pole_list, default_poles, PoleSpecificationError
from observer_coordinate_scaling_v5_13_15 import scale_verified_observer,rounded_implementation_diagnostics
from certify_paper2_v5_11 import q4_exact_witness


def short_augmented_functional(C,L,Z):
    """Find an integer row basis of the Z annihilator, preserving L as first rows.

    This changes only the representation of the added rows, not the selected
    kernel, and hence does not change the observer order or feasibility.
    """
    C,L,Z=map(matrix,(C,L,Z))
    p,r=C.rows,L.rows; n=C.cols
    required=n-Z.cols-p-r
    if required<0:raise ValueError('Kernel dimension incompatible with [C;L]')
    if required==0:return L
    from functools import reduce
    raw=null_basis(Z.T).T
    rows=[]
    for row in raw.tolist():
        denom=math.lcm(*(int(sp.denom(z)) for z in row))
        ints=[int(sp.expand(z*denom)) for z in row]
        common=math.gcd(*ints)
        rows.append([x//common for x in ints])
    # LLL is an optional representation-shortening step, not a requirement
    # for observer existence or construction. Older SymPy versions do not
    # expose Matrix.lll() (for example, some pre-1.12 installations).
    candidates=sp.Matrix(rows)
    lll_method=getattr(candidates, 'lll', None)
    if callable(lll_method):
        try:
            candidates=lll_method()
        except Exception:
            # V1.0: LLL is only a cosmetic shortening step. SymPy's LLL can also fail its own
            # final consistency assertion (seen on sparse systems with some SymPy ground types:
            # structured benchmark cases 92, 94, 115, 118, 164). Keep the exact integer
            # annihilator basis; the independent-row selection below is exact and remains valid.
            candidates=sp.Matrix(rows)
    cand=sorted([candidates[i,:] for i in range(candidates.rows)],
                key=lambda row: sum(x*x for x in row))
    combined=vstack(C,L); extras=[]
    for vec in cand:
        if rank(vstack(combined,vec))>rank(combined):
            combined=vstack(combined,vec)
            extras.append(vec)
            if len(extras)==required:break
    if len(extras)!=required:
        raise AssertionError('Failed to obtain enough independent augmentation rows')
    Lcal=vstack(L,*extras)
    if Lcal*Z!=sp.zeros(Lcal.rows,Z.cols) or rank(vstack(C,Lcal))!=p+Lcal.rows:
        raise AssertionError('Integer augmentation changed the desired kernel')
    return Lcal




def compact_augmented_functional(C,L,Z):
    """V5.13.23: small-rational exact augmentation basis for a fixed Z.

    The earlier DomainMatrix nullspace basis can be enormously scaled even
    when short rational directions exist. SymPy's exact nullspace gives a
    different basis; selecting shortest independent directions keeps L
    unchanged and preserves im(Z)=ker[C;Lcal]. No numerical thresholds.
    """
    from observer_coordinate_scaling_v5_13_15 import _log10_abs
    C,L,Z=map(matrix,(C,L,Z));p,r=C.rows,L.rows;n=C.cols
    q=n-p-Z.cols;needed=q-r
    if needed<0 or rank(Z)!=Z.cols or C*Z!=sp.zeros(p,Z.cols) or L*Z!=sp.zeros(r,Z.cols):
        raise ValueError('Invalid fixed-order kernel for compact completion')
    if rank(vstack(C,L))!=p+r:
        raise ValueError('Dependent measured and target rows')
    if needed==0:return L
    directions=Z.T.nullspace()
    directions.sort(key=lambda vec: (max(_log10_abs(t) for t in vec),
                                     sum(1 for t in vec if t!=0)))
    current=vstack(C,L); extras=[]
    for col in directions:
        row=col.T
        if rank(vstack(current,row))==current.rows+1:
            current=vstack(current,row);extras.append(row)
            if len(extras)==needed:break
    if len(extras)!=needed or rank(current)!=p+q:
        raise AssertionError('Compact augmentation row completion failed')
    Lcal=vstack(L,*extras)
    if Lcal*Z!=sp.zeros(q,Z.cols) or Lcal[:r,:]!=L:
        raise AssertionError('Compact augmentation fails exact kernel or L check')
    return Lcal


def fast_augmented_functional(C,L,Z):
    """Exact row completion for large certified kernels, without expensive LLL.

    Keep the original functional rows L first. Complete [C;L] to the
    annihilator of Z by adding independent rows of ker(Z.T). This is
    algebraically equivalent to the slower reduced augmentation and is
    verified independently before the observer is constructed.
    """
    C,L,Z=map(matrix,(C,L,Z))
    p,r=C.rows,L.rows
    q=C.cols-p-Z.cols
    if q<r or rank(Z)!=Z.cols or C*Z!=sp.zeros(p,Z.cols) or L*Z!=sp.zeros(r,Z.cols):
        raise ValueError('Invalid exact fixed-order Z for row completion')
    current=vstack(C,L)
    if rank(current)!=p+r:
        raise ValueError('[C; L] must be full row rank')
    extras=[]
    kernel_rows=null_basis(Z.T)
    for j in range(kernel_rows.cols):
        row=kernel_rows[:,j].T
        if rank(vstack(current,row))==current.rows+1:
            current=vstack(current,row)
            extras.append(row)
            if len(extras)==q-r:
                break
    if len(extras)!=q-r or rank(current)!=p+q:
        raise AssertionError('Fast exact augmentation row completion failed')
    result=vstack(L,*extras) if extras else L
    if result*Z!=sp.zeros(q,Z.cols):
        raise AssertionError('Row completion does not annihilate Z')
    return result

def load_system(path):
    path=Path(path).expanduser().resolve()
    if not path.is_file():raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location('user_functional_observer_input',str(path))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for key in ('A','B','C','L'):
        if not hasattr(mod,key):raise ValueError(f'{path} must define {key}')
    return tuple(matrix(getattr(mod,x)) for x in ('A','B','C','L'))


def _matrix_table(m):
    m=matrix(m)
    return '\n'.join('  ['+'  '.join(str(x) for x in row)+']' for row in m.tolist()) if m.rows else '  (empty)'


def _decimal_4(value):
    """Print four decimal places, using scientific notation for extremes.

    This affects display only; computations and JSON remain fully exact.
    """
    v=sp.sympify(value)
    if not (v.is_number and v.is_real):
        raise ValueError(f'Cannot display non-real/non-numeric entry: {v}')
    if v==0:
        return '0.0000'
    from observer_coordinate_scaling_v5_13_15 import _log10_abs
    logv=_log10_abs(v)
    if logv >= 18 or logv < -8:
        import decimal
        with decimal.localcontext() as ctx:
            ctx.prec=28
            if v.is_Rational:
                x=decimal.Decimal(int(v.p))/decimal.Decimal(int(v.q))
            else:
                x=decimal.Decimal(str(sp.N(v,28)))
            return f'{x:.4E}'
    if v.is_Rational:
        numerator,denominator=int(v.p),int(v.q)
        scaled,remainder=divmod(abs(numerator)*10000,denominator)
        if 2*remainder>=denominator:scaled+=1
        sign='-' if numerator<0 and scaled else ''
        return f'{sign}{scaled//10000}.{scaled%10000:04d}'
    return f'{float(sp.N(v,25)):.4f}'


def _decimal_matrix_table(m):
    m=matrix(m)
    return ('\n'.join('  ['+'  '.join(_decimal_4(x) for x in row)+']'
                     for row in m.tolist()) if m.rows else '  (empty)')


if hasattr(sys,'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)   # exact rationals from decimal data can exceed 4300 digits


def _json_mat(m):
    m=matrix(m)
    return {'shape':[m.rows,m.cols],'rows':[[str(x) for x in row] for row in m.tolist()]}


def _form_label(form):
    """Display name only: the STANDARD realization is the standard form zhat=[I_r 0](w+E y)."""
    return str(form).replace('STANDARD','Standard').replace('standard','standard')


def _lcal_for_witness(A,C,L,Z,q,short_rows,legacy_augmentation_completion):
    """The augmented functional Lcal = [L; R] for witness Z, by the same rule as the design."""
    if A.rows>=25 and short_rows and not legacy_augmentation_completion and q>L.rows:
        return compact_augmented_functional(C,L,Z)
    if q>=15 and short_rows:
        return fast_augmented_functional(C,L,Z)
    if short_rows:
        try:
            return short_augmented_functional(C,L,Z)
        except (ValueError,TypeError,sp.PolynomialError,ArithmeticError):
            return make_lcal(A,C,L,Z)
    return make_lcal(A,C,L,Z)


WITNESS_PICK_ALTERNATIVES=16   # V2.0.0: was 4; on structured/0184 the best of 20 had a 9x lower floor
WITNESS_PICK_SCREEN_SETS=5     # alternatives are first scored on this many pole sets
WITNESS_PICK_FINALISTS=3       # the best few are then scored on all pole sets


def _pick_witness_by_floor(A,B,C,L,Z0,q,short_rows,legacy,attempts,n_alt=WITNESS_PICK_ALTERNATIVES,limit=None):
    """V2.0.0: the witness fixes the added functionals R and so the observer's Markov
    parameters, which set a realization-invariant floor on max|N,J,H,E| at each pole set.  Compare
    the witness Z0 with a few alternative exact witnesses by their lowest floor over the candidate
    pole sets of the pole search (plus the nominal poles), and return the one with the lowest."""
    from chain_witness_search_v5_24 import lowest_witness
    from fo_common_v5_11 import test_fixed_z
    from pole_optimization_v5_22 import candidate_pole_sets
    from standard_form_v5_23 import design_floor_log10
    t0=time.time()
    base=default_poles(q)
    sets=[base]+[c['poles'] for c in candidate_pole_sets(base,sp.nsimplify(sp.sympify(POLE_OPTS.get('min_decay','1/8'))))
                 if c['label']!='scaled x1']
    def score(Z,which=None):
        Lc=_lcal_for_witness(A,C,L,Z,q,short_rows,legacy)
        best=None
        for P in (sets if which is None else which):
            try:
                f=design_floor_log10(A,B,C,sp.Matrix(Lc),L.rows,P,attempts=attempts)
            except Exception:
                f=None
            if f is not None and (best is None or f<best):
                best=f
        return best
    s0=score(Z0)
    # only when the default witness's lowest floor is at or above the coefficient limit are other
    # witnesses searched for (otherwise the limit can already be met and nothing is changed)
    if limit and s0 is not None and s0<math.log10(limit):
        print(f'[WITNESS PICK] default witness kept (lowest floor 10^{s0:.2f}, {time.time()-t0:.1f} s)',flush=True)
        return Z0
    cands=[(Z0,'default')]
    for seed in range(1,n_alt+1):
        try:
            _,Zs,ci=lowest_witness(A,C,L,q,q,draws=6,seed=seed,time_limit=30,start_at_estimate=False)
        except Exception:
            continue
        if Zs is None or Zs.shape!=Z0.shape:
            continue
        if any(rank(sp.Matrix.hstack(Zt,Zs))==Zt.cols for Zt,_ in cands):
            continue
        if not test_fixed_z(A,C,L,Zs,verify_direct=False)[0]:
            continue
        cands.append((Zs,f'search seed {seed}'))
    scored=[(s0 if s0 is not None else float('inf'),'default',Z0)]
    # V2.0.0: two stages, limited by counts (not time): every alternative on a few pole sets, then
    # the best few on all of them
    pre=[]
    for Z,lab in cands[1:]:
        sc=score(Z,sets[:WITNESS_PICK_SCREEN_SETS])
        pre.append((sc if sc is not None else float('inf'),lab,Z))
    pre.sort(key=lambda t:t[0])
    for _,lab,Z in pre[:WITNESS_PICK_FINALISTS]:
        sc=score(Z)
        scored.append((sc if sc is not None else float('inf'),lab,Z))
    s0=scored[0][0]
    bestsc,lab,Zb=min(scored,key=lambda t:t[0])
    if bestsc<s0-0.1:
        print(f'[WITNESS PICK] {len(scored)} witnesses compared in {time.time()-t0:.1f} s; using {lab} '
              f'(lowest floor 10^{bestsc:.2f} instead of 10^{s0:.2f})',flush=True)
        return Zb
    print(f'[WITNESS PICK] {len(scored)} witnesses compared in {time.time()-t0:.1f} s; keeping the default witness',flush=True)
    return Z0


def analyse_and_design(A,B,C,L,*,quick=False,known_witnesses=None,full_spectrum=False,
                       progress=True,short_rows=True,attempts=400,
                       checkpoint_dir='checkpoints_v5_13',fresh=False,chart_seconds=40.,
                       run_seconds=300.,heartbeat_seconds=10.,branch_timeout_ms=5000,
                       maxbranches=50,grid_points=0,search_trials=0,orders_requested=None,
                       no_design=False,quotient_enabled=True,coordinate_scaling=True,coordinate_balance_spread=None,fixed_pole_conditioning_spread=None,legacy_augmentation_completion=False,
                       augmentation_trials=0,augmentation_objective='coefficients',
                       augmentation_seed=2026,pole_trials=0,pole_kernels=3,noise_grid=41,
                       local_refine_evals=0,local_refine_directions=4,local_refine_radius=1.0,
                       joint_refine_evals=0,joint_refine_dimensions=2,joint_refine_radius=1.0,
                       noise_method="sampled",certified_noise_selection=0,
                       certified_noise_refine_decimals=0,noise_bound_decimals=4,
                       coefficient_limit=2000,auto_poles=False,max_float64_error=1e-6,auto_poles_budget=300,
                       fixed_pole_search=True,fixed_pole_search_random=0,fixed_pole_search_budget=900):
    A,B,C,L=map(matrix,(A,B,C,L))
    if B.rows!=A.rows:raise ValueError('B must have the same number of rows as A')
    for name, mat in (('A',A),('B',B),('C',C),('L',L)):
        if any(isinstance(x,sp.Float) for x in mat):
            raise ValueError(f'{name} has floats: use integers or SymPy Rational for exact checks')
    # Check this before calling prepare() or launching any order-search workers.
    # An unobservable state component is acceptable provided it does not affect Lx.
    print('[PRECHECK] Computing exact functional observability...',flush=True)
    fo=check_functional_observability(A,C,L)
    verdict='YES' if fo['functional_observable'] else 'NO'
    print(f"[FUNCTIONAL OBSERVABILITY] {verdict}: "
          f"rank(O_C)={fo['rank_observability']}, "
          f"rank([O_C;O_L])={fo['rank_augmented']} (n={fo['n']})",flush=True)
    if not fo['functional_observable']:
        print('[STOP] (A,C,L) is NOT functionally observable. '
              'Observer-order search and construction have been skipped.',flush=True)
        return dict(version='V5.23', functional_observable=False,
                    functional_observability=fo,
                    eta=None,q0=None,q0_feasibility='NOT_ATTEMPTED',
                    qTerminal=None,minimum={'status':'NOT_ATTEMPTED','q':None,
                    'message':'Stopped: (A,C,L) is not functionally observable'},
                    order_statuses=[],Lcal=None,standard=None,
                    observer_status='NOT_ATTEMPTED_FUNCTIONAL_UNOBSERVABILITY',
                    analysis={'orders':[], 'checkpointPath':None},
                    design_skipped=True,quotient_enabled=quotient_enabled)
    print('[PREPARE] Computing exact functional observability indices and bases...',flush=True)
    info=prepare(A,C,L,fo=fo)
    known_witnesses=dict(known_witnesses or {})
    chain_info=None
    chain_infeasible={}
    chain_decision=None
    q_chain=None
    formula=None
    if CHAIN_OPTS.get('decision',True) and not orders_requested:
        # V5.25 (research): chain decision procedure.  Every witness is a sum of at most p
        # Krylov chains inside ker C ∩ ker L with independent exits; each chain-length
        # partition is tested at random points over GF(2^61-1).  A feasible answer is exact;
        # an infeasible answer holds except with a negligible (Schwartz-Zippel) probability.
        try:
            from chain_decision_modp_v5_25 import decide_qmin
            from stage_deadline import deadline as _deadline, StageTimeout as _StageTimeout
            t_dec=time.time()
            # V1.0 (case s248): the decision is the certificate, so it may use up to half of the
            # time left before the run deadline (never less than the base limit).  decide_qmin
            # checks its limit only between orders; an interrupting deadline at 1.25x bounds
            # the overshoot of a single long order.
            _dlim=CHAIN_OPTS.get('decision_time_limit',300)
            if DESIGN_OPTS.get('deadline_at') is not None:
                _dlim=max(_dlim,0.5*(DESIGN_OPTS['deadline_at']-time.time()))
            print(f'[CHAIN DECISION] time limit {_dlim:.0f} s',flush=True)
            try:
                with _deadline(1.25*_dlim) as _own:
                    # V2.0: when the exact formula is available, the exact rules get a short budget
                    # per partition (5 s); a system they cannot settle goes to the formula
                    _es=5 if CHAIN_OPTS.get('formula',True) else 60
                    dres=decide_qmin(A,C,L,q_lo=info['q0'],q_hi=info['qTerminal'],time_limit=_dlim,exact_seconds=_es)
            except _StageTimeout:
                if not _own.fired:
                    raise
                dres={'status':'TIME_LIMIT'}
            chain_decision={'status':dres['status'],'q_min':dres.get('q_min'),
                            'n_inf':dres.get('n_inf'),'seconds':round(time.time()-t_dec,1)}
            if dres['status']=='DECIDED':
                q_chain=dres['q_min']
                # V1.0 (case s352): for unobservable systems hand an exact witness at q_chain to the
                # order analysis, lifted from the observable quotient and verified exactly.  Built
                # separately under its own short deadline: building it inside the decision made
                # structured cases 549-600 take ~1,930 s instead of seconds.
                if dres.get('n_inf') and q_chain not in known_witnesses:
                    _wl=120.0
                    if DESIGN_OPTS.get('deadline_at') is not None:
                        _wl=min(_wl,max(10.0,0.1*(DESIGN_OPTS['deadline_at']-time.time())))
                    try:
                        from chain_decision_modp_v5_25 import lift_quotient_witness, exact_witness_for_order
                        from fo_common_v5_11 import test_fixed_z
                        with _deadline(_wl) as _ownw:
                            Zq=exact_witness_for_order(A,C,L,q_chain)
                            Zl=lift_quotient_witness(A,C,L,Zq) if Zq is not None else None
                            ok=(Zl is not None and Zl.shape==(A.rows,A.rows-C.rows-q_chain)
                                and test_fixed_z(A,C,L,Zl,verify_direct=False)[0])
                        if ok:
                            known_witnesses[q_chain]=Zl
                            print(f'[CHAIN DECISION] exact witness at q={q_chain} verified (lifted from the observable quotient); passed to the order analysis',flush=True)
                    except _StageTimeout:
                        if not _ownw.fired:
                            raise
                        print(f'[CHAIN DECISION] exact witness not built within {_wl:.0f} s; the order analysis establishes q={q_chain}',flush=True)
                    except Exception as err:
                        print('[CHAIN DECISION] witness not passed: '+str(err)[:120],flush=True)
                for qq,od in dres['orders'].items():
                    if not od['feasible']:
                        chain_infeasible[qq]={'type':'CHAIN_DECISION_EXACT' if od.get('exact') else 'CHAIN_DECISION_RANDOMIZED',
                            'partitions':od['partitions'],
                            'field':'GF(2^61-1)','drawsPerPartition':2,
                            'rules':'E1-E7 exact (see chain_exact_rules_v5_26); partitions not covered '
                                    'by an exact rule are tested at random points over GF(P)',
                            'proof':'Every witness subspace is a direct sum of at most p Krylov chains '
                                    'in ker C ∩ ker L with independent exit vectors (Kronecker-structure '
                                    'lemma). For each chain-length partition the parameter set is '
                                    'irreducible; failure at independent uniformly random points over '
                                    'GF(P) implies failure everywhere except with probability <= D/P '
                                    'per draw (Schwartz-Zippel).',
                            'requiresFullPoleAssignability':True}
                print(f'[CHAIN DECISION] minimum order q={q_chain}; orders '
                      f'{info["q0"]}..{q_chain-1} have no chain witness '
                      f'({chain_decision["seconds"]} s)' if q_chain>info['q0'] else
                      f'[CHAIN DECISION] minimum order q={q_chain} (= algebraic lower bound q0) '
                      f'({chain_decision["seconds"]} s)',flush=True)
            else:
                print(f'[CHAIN DECISION] not completed: {dres["status"]}',flush=True)
        except Exception as err:
            chain_decision={'status':'NOT_COMPLETED','reason':str(err)[:200]}
            print('[CHAIN DECISION] not completed: '+str(err)[:120],flush=True)
    # V2.0: the V1.0 chain decision above is kept when it decides q_min with exact certificates
    # only (it is fast).  Otherwise (some lower order excluded only by the randomized test, time
    # limit, or failure) the exact minimum-order formula decides q_min.
    _v1_exact=(chain_decision is not None and chain_decision.get('status')=='DECIDED'
               and all((c or {}).get('type')=='CHAIN_DECISION_EXACT' for c in chain_infeasible.values()))
    if _v1_exact:
        print('[MINIMUM-ORDER FORMULA] not needed: the chain decision certified q_min with exact rules only',flush=True)
    if CHAIN_OPTS.get('formula',True) and not orders_requested and not _v1_exact:
        # V2.0: exact minimum order by the greatest feasible chain-length profile (paper 2,
        # Section VIII): q_min = n0 - p - sum(b_j).  Every decision is exact; the witness Z* at
        # q_min is passed to the order analysis (re-verified there by test_fixed_z), and orders
        # q0..q_min-1 receive the formula certificate (rechecked independently by the audit).
        # If the formula does not complete, the V1.0 chain decision result (if any) is kept.
        try:
            from min_order_formula_v2 import minimum_order as _formula
            _flim=CHAIN_OPTS.get('formula_time_limit',300)
            if DESIGN_OPTS.get('deadline_at') is not None:
                _flim=max(_flim,0.5*(DESIGN_OPTS['deadline_at']-time.time()))
            print(f'[MINIMUM-ORDER FORMULA] time limit {_flim:.0f} s',flush=True)
            fres=_formula(A,C,L,time_limit=_flim)
            if fres['q_min']<info['q0']:
                raise AssertionError(f'formula q_min={fres["q_min"]} below the proved lower bound q0={info["q0"]}')
            if q_chain is not None and q_chain!=fres['q_min']:
                print(f'[MINIMUM-ORDER FORMULA] note: the randomized chain decision gave q={q_chain}; '
                      f'the exact formula gives q={fres["q_min"]}',flush=True)
            q_chain=fres['q_min']
            chain_infeasible.clear()
            formula={k:fres[k] for k in ('q_min','profile','n0','p','rho0','rho','q0','q_LB','rV','v','seconds')}
            known_witnesses[q_chain]=fres['Z']
            cert={'type':'MINIMUM_ORDER_FORMULA_EXACT','q_min':fres['q_min'],'profile':fres['profile'],
                  'n0':fres['n0'],'p':fres['p'],'rho0':fres['rho0'],'rho':fres['rho'],
                  'decisions':fres['decisions'],
                  'proof':'Greatest feasible chain-length profile b (prefix criterion, exact); '
                          'q_min = n0 - p - sum(b). Every order below q_min would require a '
                          'feasible profile exceeding b at its first differing position, which '
                          'contradicts one of the recorded exact rejections.',
                  'requiresFullPoleAssignability':True}
            for qq in range(info['q0'],q_chain):
                chain_infeasible[qq]=cert
            chain_decision={'status':'DECIDED','q_min':q_chain,'method':'MINIMUM_ORDER_FORMULA_EXACT',
                            'seconds':fres['seconds']}
            print(f'[MINIMUM-ORDER FORMULA] q_min = n0 - p - sum(b) = {fres["n0"]} - {fres["p"]} - '
                  f'{sum(fres["profile"])} = {q_chain}; profile b = {fres["profile"]}; '
                  f'rho0 = {fres["rho0"]}, q0 = {fres["q0"]}, q_LB = {fres["q_LB"]} '
                  f'({fres["seconds"]} s)',flush=True)
        except Exception as err:
            formula={'status':'NOT_COMPLETED','reason':str(err)[:200]}
            print('[MINIMUM-ORDER FORMULA] not completed ('+str(err)[:120]+'); the chain decision result is kept',flush=True)
    if (_v1_exact and CHAIN_OPTS.get('witness_from_partition',False) and q_chain is not None
            and q_chain not in known_witnesses and dres.get('orders',{}).get(q_chain)):
        # V2.0 (experimental, off by default: on 82 test systems the witnesses it gives led to
        # better-conditioned observers in 12 cases and worse in 11, so the search is kept): build the
        # witness at q_min directly from the chain-length partition
        # that the chain decision found feasible, with exact verification (random chain starts,
        # exits independent, full column rank at every complex frequency), instead of a second
        # search.  The order analysis re-verifies it (test_fixed_z).
        try:
            from min_order_formula_v2 import MinOrderFormula as _MOF
            t_w=time.time()
            _feas=[pp for pp in dres['orders'][q_chain]['partitions'] if str(pp.get('outcome','')).startswith('PASS')]
            for pp in _feas[:2]:
                _M=_MOF(A,C,L)
                _ks=tuple(sorted(pp['partition'],reverse=True))
                _st=_M.witness(_ks,tries=4,height=20) if _ks else []
                if _st is None:
                    continue
                _ch=[]
                for _k,_z in zip(_ks,_st):
                    _w=_z
                    for _ in range(_k):
                        _ch.append(_w); _w=A*_w
                _Z=sp.Matrix.hstack(_M.U,*_ch) if (_M.U.cols or _ch) else sp.zeros(A.rows,0)
                if _Z.shape==(A.rows,A.rows-C.rows-q_chain):
                    known_witnesses[q_chain]=_Z
                    chain_info={'q':q_chain,'seconds':round(time.time()-t_w,1),'lengths':list(_ks),'source':'chain decision partition'}
                    print(f'[CHAIN WITNESS] exact witness at q={q_chain} built from the feasible partition {list(_ks)} '
                          f'({chain_info["seconds"]} s); passed to the order analysis',flush=True)
                    break
        except Exception as err:
            print('[CHAIN WITNESS] witness from the partition not built: '+str(err)[:120],flush=True)
    if (formula is None or 'status' in formula) and q_chain not in known_witnesses and CHAIN_OPTS.get('enabled',True) and fo.get('rank_observability')==A.rows:
        # (skipped when n0 < n: the engine's observable-quotient reduction is faster there, and
        #  a supplied full-dimensional witness would be verified on the unreduced system)
        # V5.24 (experimental): exact Krylov-chain witness search before the order analysis.
        # A witness found here is re-verified exactly by the engine (test_fixed_z) before use;
        # it only provides feasibility (an upper bound), never an infeasibility conclusion.
        try:
            from chain_witness_search_v5_24 import lowest_witness
            t_chain=time.time()
            qlo_c=q_chain if q_chain is not None else info['q0']
            qhi_c=q_chain if q_chain is not None else info['qTerminal']
            qc,Zc,ci=lowest_witness(A,C,L,qlo_c,qhi_c,draws=6,seed=int(os.environ.get('FODC_EXP_WITNESS_SEED','0')),
                                    time_limit=CHAIN_OPTS.get('time_limit',120),
                                    start_at_estimate=(q_chain is None))
            chain_info={'q':qc,'seconds':round(time.time()-t_chain,1),
                        'lengths':(ci or {}).get('lengths'),'invariant_dim':(ci or {}).get('invariant_dim')}
            if qc is not None and qc not in known_witnesses:
                known_witnesses[qc]=Zc
                print(f'[CHAIN WITNESS] exact Krylov-chain witness at q={qc} '
                      f'({chain_info["seconds"]} s); passed to the order analysis',flush=True)
            elif qc is None:
                print(f'[CHAIN WITNESS] no chain witness found ({chain_info["seconds"]} s)',flush=True)
        except Exception as err:
            chain_info={'status':'NOT_COMPLETED','reason':str(err)[:200]}
            print('[CHAIN WITNESS] search not completed: '+str(err)[:120],flush=True)
    # V1.0 (case s352): like the chain decision, the order analysis may use up to half of the
    # time left before the run deadline (never less than run_seconds)
    if DESIGN_OPTS.get('deadline_at') is not None:
        run_seconds=max(run_seconds,0.5*(DESIGN_OPTS['deadline_at']-time.time()))
    r=analyse_orders(A,C,L,quick=quick,known_witnesses=known_witnesses,
          full_spectrum=full_spectrum,checkpoint_dir=checkpoint_dir,fresh=fresh,
          chart_seconds=chart_seconds,run_seconds=run_seconds,
          heartbeat_seconds=heartbeat_seconds,branch_timeout_ms=branch_timeout_ms,
          maxbranches=maxbranches,grid_points=grid_points,search_trials=search_trials,
          orders_requested=orders_requested,prepared=info,quotient_enabled=quotient_enabled,
          chain_infeasible=chain_infeasible)
    q0entry=next((o for o in r['orders'] if o['q']==r['q0']),None)
    q0status=q0entry['feasibility'] if q0entry is not None else 'NOT_EXAMINED'
    chosen=next((o for o in r['orders'] if o['feasibility']=='PROVED_FEASIBLE'
                 and o.get('witness')),None)
    result=dict(version='V2.0',functional_observable=True,functional_observability=fo,eta=info['eta'],q0=info['q0'],q0_feasibility=q0status,
                qTerminal=info['qTerminal'],minimum=r['minimum'],
                order_statuses=[(o['q'],o['feasibility']) for o in r['orders']],
                Lcal=None,standard=None,observer_status='NOT_DESIGNED',analysis=r,
                design_skipped=bool(no_design),quotient_enabled=quotient_enabled,
                chain_witness=chain_info,chain_decision=chain_decision,minimum_order_formula=formula)
    try:
        if formula is not None and 'status' not in formula:
            # V2.0: paper 2, Theorem 10: q_LB = n0 - p - sum_k min(rho0 - 1, rho_k)
            result['lower_bound']={'status':'COMPUTED','n0':formula['n0'],'q0':formula['q0'],'q_LB':formula['q_LB'],
                                   'rho0':formula['rho0'],'rho':formula['rho'],
                                   'profile':formula['profile'],'q_min':formula['q_min']}
        else:
            from chain_decision_modp_v5_25 import chain_lower_bound
            result['lower_bound']=chain_lower_bound(A,C,L,info['q0'])
    except Exception as err:
        result['lower_bound']={'status':'NOT_COMPUTED','reason':str(err)[:200]}
    if chosen is None or no_design:return result
    import copy as _copy
    def _design(result,Z):
        result=_copy.copy(result)
        if C*Z!=sp.zeros(C.rows,Z.cols) or L*Z!=sp.zeros(L.rows,Z.cols):
            raise AssertionError('Returned Z fails C*Z=L*Z=0')
        if A.rows>=25 and short_rows and not legacy_augmentation_completion and chosen['q']>L.rows:
            # V5.13.23: small rational row completion gives a substantially
            # better-behaved exact design on the challenging n=30 cases.
            print('[DESIGN] Compact exact rational augmentation row completion (n>=25)',flush=True)
            Lcal=compact_augmented_functional(C,L,Z)
        elif chosen['q']>=15 and short_rows:
            print('[DESIGN] Fast exact nullspace row completion (legacy large q)',flush=True)
            Lcal=fast_augmented_functional(C,L,Z)
        elif short_rows:
            try:
                Lcal=short_augmented_functional(C,L,Z)
            except (ValueError,TypeError,sp.PolynomialError,ArithmeticError):
                Lcal=make_lcal(A,C,L,Z)
        else:
            Lcal=make_lcal(A,C,L,Z)
        if Lcal.rows!=chosen['q']:
            raise AssertionError(f'Augmentation order {Lcal.rows} != {chosen["q"]}')
        result.update(Lcal=Lcal,Z_kernel=Z,selected_order=chosen['q'],
                      selected_status=chosen['feasibility'])
        try:
            print('[DESIGN] Constructing functional observer; exact verification follows',flush=True)
            ob=standard_design(A,B,C,Lcal,attempts=attempts)
            result['standard']=ob
            result['observer_status']='EXACTLY_VERIFIED'
            if augmentation_trials or pole_trials or local_refine_evals or joint_refine_evals or certified_noise_selection:
                from augmentation_optimization_v5_13_16 import optimise_full_affine_family
                from joint_numerical_design_v5_13_17 import joint_search, numerical_diagnostics
                from explore_augmentations_v5_13_16 import explore
                print(f'[JOINT OPTIMIZATION] Up to {augmentation_trials} new kernel trials, '
                      f'{pole_trials} randomized gains on each of {pole_kernels} kernels; '
                      f'objective={augmentation_objective}',flush=True)
                original_metrics=numerical_diagnostics(Lcal,ob,L.rows,noise_points=noise_grid)
                candidates=[(Lcal,ob,Z,'first exact observer')]
                base=optimise_full_affine_family(A,B,C,L,Lcal,ob,shear_steps=2)
                candidates.append((base['Lcal'],base['observer'],Z,'original Z, optimized representation'))
                feasible_count=0
                if augmentation_trials:
                    campaign=explore(A,B,C,L,chosen['q'],trials=augmentation_trials,
                                     max_feasible=min(30,augmentation_trials),seed=augmentation_seed,
                                     shear_steps=1,retain_objects=True)
                    feasible_count=campaign['feasible_count']
                    for met,solution,znew in campaign.get('_exact_objects',{}).get('pool',[]):
                        candidates.append((solution['Lcal'],solution['observer'],znew,
                                           f'distinct exact Z kernel trial {met["trial"]}'))
                optimized=joint_search(A,B,C,L,candidates,
                            pole_trials=pole_trials,pole_kernels=pole_kernels,
                            seed=augmentation_seed,noise_points=noise_grid,
                            selected=augmentation_objective,
                            local_refine_evals=local_refine_evals,
                            local_refine_directions=local_refine_directions,
                            local_refine_radius=local_refine_radius,
                            joint_refine_evals=joint_refine_evals,
                            joint_refine_dimensions=joint_refine_dimensions,
                            joint_refine_radius=joint_refine_radius,noise_method=noise_method)
                winner=optimized['selected']
                if certified_noise_selection:
                    if winner['observer']['N'].rows>10:
                        result['certified_noise_selection']={
                          'status':'NOT_ATTEMPTED_ORDER_TOO_HIGH',
                          'reason':'Exact Hamiltonian shortlist selection is bounded to q <= 10 by default.',
                          'global_optimality_certified':False}
                        print('[CERTIFIED NOISE SELECTION] q>10; retaining heuristic winner',flush=True)
                    else:
                        from certified_noise_selection_v5_13_21 import (
                            select_certified_noise,audit_certified_noise_selection)
                        print(f'[CERTIFIED NOISE SELECTION] Auditing up to {certified_noise_selection} exact observers at {noise_bound_decimals} decimal places...',flush=True)
                        selected,cert_report=select_certified_noise(
                            optimized['pool'],L.rows,
                            shortlist_size=certified_noise_selection,
                            decimal_places=noise_bound_decimals,
                            original_choice=winner,
                            refine_overlap_decimals=certified_noise_refine_decimals)
                        if cert_report.get('certified_count',0)>0 and not audit_certified_noise_selection(cert_report,L.rows):
                            raise AssertionError('Independent certified-selection audit failed')
                        result['certified_noise_selection']=cert_report
                        if selected is not None:winner=selected
                        optimized['report']['selected_candidate_id']=winner['id']
                        optimized['report']['selected_objective']=(
                            'certified_noise_upper_bound' if cert_report.get('certified_count',0)
                            else augmentation_objective)
                        if cert_report.get('certified_count',0):
                            print('[CERTIFIED NOISE SELECTION] '+cert_report['status']+
                                  ', chosen candidate '+str(winner['id'])+
                                  ', ||G||_Hinf in ['+cert_report['selected_lower_exact']+
                                  ', '+cert_report['selected_upper_exact']+')',flush=True)
                        else:
                            print('[CERTIFIED NOISE SELECTION] None certified; retaining heuristic winner.',flush=True)
                Lbest,obbest,Zbest=winner['Lcal'],winner['observer'],winner['Z']
                if C*Zbest!=sp.zeros(C.rows,Zbest.cols) or L*Zbest!=sp.zeros(L.rows,Zbest.cols):
                    raise AssertionError('Chosen augmented kernel is not admissible')
                assert obbest['P']*A-obbest['N']*obbest['P']-obbest['J']*C==sp.zeros(obbest['N'].rows,A.rows)
                assert obbest['H']==obbest['P']*B
                if Zbest!=Z:
                    chosen['witness']={**chosen['witness'],'Z':Zbest,
                                       'source':'V5.13.21_JOINT_EXACT_Z'}
                result['Lcal'],result['standard'],result['Z_kernel']=Lbest,obbest,Zbest
                joint_report=optimized['report']
                result['joint_optimization']=joint_report
                result['joint_alternatives']={
                    objective:{'id':item['id'],'source':item['source'],
                               'metrics':item['metrics'],
                               'Z_kernel':_json_mat(item['Z']),
                               'Lcal':_json_mat(item['Lcal']),
                               'N':_json_mat(item['observer']['N']),
                               'J':_json_mat(item['observer']['J']),
                               'H':_json_mat(item['observer']['H']),
                               'E':_json_mat(item['observer']['E']),
                               'poles':[str(x) for x in item['observer']['poles']],
                               'exact_equations_verified':True}
                    for objective,item in optimized['winners'].items()}
                if result.get('certified_noise_selection',{}).get('certified_count',0)>0:
                    result['joint_alternatives']['certified-noise']={
                        'id':winner['id'],'source':winner['source'],
                        'metrics':winner['metrics'],'Z_kernel':_json_mat(winner['Z']),
                        'Lcal':_json_mat(winner['Lcal']),
                        'N':_json_mat(winner['observer']['N']),
                        'J':_json_mat(winner['observer']['J']),
                        'H':_json_mat(winner['observer']['H']),
                        'E':_json_mat(winner['observer']['E']),
                        'poles':[str(x) for x in winner['observer']['poles']],
                        'exact_equations_verified':True}
                result['augmentation_optimization']={
                    'enabled':True,'objective':augmentation_objective,
                    'random_kernel_trials':augmentation_trials,
                    'distinct_feasible_kernels_found':feasible_count,
                    'selected_source':winner['source'],
                    'original_metrics':original_metrics,
                    'selected_metrics':winner['metrics'],
                    'is_global_optimum':False,
                    'caution':'Finite joint exact-design search; float64 conditioning, noise and rounding diagnostics are not mathematical robustness guarantees.'}
                Lcal,ob=Lbest,obbest
                print('[JOINT OPTIMIZATION] '+winner['source']+', '
                      +str(len(optimized['pool']))+' exact candidates, '
                      +str(len(joint_report['pareto_frontier_ids']))+' nondominated, '
                      +'max coefficient log10 '+str(round(original_metrics['max_coefficient_log10'],2))
                      +' -> '+str(round(winner['metrics']['max_coefficient_log10'],2)),flush=True)
            result['coordinate_scaling']={'enabled':coordinate_scaling,'applied':False}
            if coordinate_scaling and fixed_pole_conditioning_spread is not None and Lcal.rows>L.rows:
                from fixed_pole_conditioning_v5_13_24 import optimise_fixed_pole_coordinates
                print(f'[FIXED POLES] Searching bounded auxiliary-coordinate similarities; prescribed poles unchanged; max spread {fixed_pole_conditioning_spread} decades...',flush=True)
                search=optimise_fixed_pole_coordinates(A,B,C,L,Lcal,ob,
                           poles=ob['poles'],max_spread=fixed_pole_conditioning_spread)
                result['fixed_pole_conditioning']=search['report']
                result['Lcal'],result['standard']=search['Lcal'],search['observer']
                Lcal,ob=search['Lcal'],search['observer']
                print('[FIXED POLES] '+search['report']['status']+'; poles exactly preserved.',flush=True)
            elif coordinate_scaling and coordinate_balance_spread is not None and Lcal.rows>L.rows:
                # V5.13.23: exact output-preserving per-auxiliary scaling with a
                # user-controlled limit on log10(cond_2(T)); no gain is promised.
                from adaptive_coordinate_balancing_v5_13_23 import balance_verified_observer
                print(f'[BALANCE] Exact bounded auxiliary-coordinate scaling, maximum scale spread {coordinate_balance_spread} decades...',flush=True)
                balanced=balance_verified_observer(A,B,C,L,Lcal,ob,max_spread=coordinate_balance_spread)
                result['coordinate_scaling']={key:balanced[key] for key in
                      ('applied','exponents','radix','before_log10','after_log10',
                       'scale_spread_log10','maximum_spread_allowed',
                       'target_row_lower_bound_log10','target_row_lower_bound_source','note')}
                result['coordinate_scaling']['enabled']=True
                if balanced['applied']:
                    result['Lcal'],result['standard']=balanced['Lcal'],balanced['observer']
                    Lcal,ob=balanced['Lcal'],balanced['observer']
                print(f"[BALANCE] max coefficient log10: {balanced['before_log10']:.3f} -> {balanced['after_log10']:.3f}; "
                      f"coordinate log10 condition: {balanced['scale_spread_log10']}",flush=True)
            elif coordinate_scaling and not (augmentation_trials or pole_trials or local_refine_evals or joint_refine_evals or certified_noise_selection) and Lcal.rows>L.rows:
                print('[SCALING] Finding a power-of-ten scaling for auxiliary observer coordinates...',flush=True)
                try:
                    scaling=scale_verified_observer(A,B,C,L,Lcal,ob)
                    result['coordinate_scaling']={key:scaling[key] for key in ('applied','exponent','before_log10','after_log10','note')}
                    result['coordinate_scaling']['enabled']=True
                    if scaling['applied']:
                        result['Lcal']=scaling['Lcal']
                        result['standard']=scaling['observer']
                        print(f"[SCALING] auxiliary row factor=10^({scaling['exponent']}); "
                              f"max coefficient log10: {scaling['before_log10']:.2f} -> "
                              f"{scaling['after_log10']:.2f}",flush=True)
                    else:
                        print('[SCALING] No beneficial diagonal scaling; retained original observer.',flush=True)
                except (ValueError,ArithmeticError,TypeError) as scale_error:
                    # Never discard an exactly verified observer due to optional formatting/scaling.
                    result['coordinate_scaling']={'enabled':True,'applied':False,
                                                  'reason':str(scale_error)}
                    print('[SCALING] Optional scaling unavailable; original exact observer retained.',flush=True)
            # Evaluate the published 4-decimal representation separately from exact verification.
            try:
                result['display_rounding_diagnostics']=rounded_implementation_diagnostics(
                    A,B,C,result['Lcal'],result['standard'],_decimal_4)
            except (ArithmeticError,ValueError,TypeError) as err:
                result['display_rounding_diagnostics']={'status':'NOT_COMPLETED','reason':str(err)}
            # V1.0: all optional tuning runs under one deadline derived from the run time limit;
            # when it expires the certified, exactly verified observer above is kept (case 156).
            from stage_deadline import deadline as _deadline, StageTimeout as _StageTimeout
            _left=None if DESIGN_OPTS.get('deadline_at') is None else max(1.0,DESIGN_OPTS['deadline_at']-time.time())
            try:
              with _deadline(_left):
                  if coefficient_limit:
                      # V5.15: fixed-pole exact realizations; sampled double-precision acceptance is fail-closed.
                      from bounded_realization_v5_15 import bounded_stage
                      try:
                          rep,sel=bounded_stage(A,B,C,L,result['Lcal'],result['standard'],
                                                limit=coefficient_limit,auto_poles=auto_poles,attempts=attempts,
                                                max_float_error=max_float64_error,time_budget=auto_poles_budget,
                                                log=lambda m: print(m,flush=True))
                      except Exception as err:   # optional stage never discards the verified design
                          rep,sel={'status':'NOT_COMPLETED','reason':str(err)},None
                      result['bounded_coefficients']=rep
                      result['bounded_selection']=sel
                      print('[COEFFICIENTS] '+rep.get('status','?')+
                            (f" ({_form_label(rep['selected_form'])} form"+(', POLES SCALED by '+rep['selected_pole_scale'] if rep.get('poles_changed') else '')+')' if rep.get('status')=='LIMIT_MET' else ''),flush=True)
                  if coefficient_limit:
                      # V5.23.1: the certified design in standard form first; the expensive modal-row and
                      # tight-family searches run only if it misses the target
                      pre=None; skip_nominal=False
                      fl=_design_floor_log10(result['standard'],L)
                      if POLE_OPTS.get('enabled',True) and fl is not None and fl>=math.log10(coefficient_limit):
                          # the certified design's invariant rows already exceed the target at the nominal poles,
                          # so the expensive builds and searches there are skipped and FODC selects the poles
                          print(f'[STANDARD FORM] nominal poles: exact-design floor {10**fl:.3g} above the target; '
                                'going directly to pole selection',flush=True)
                          pre=(None,[{'source':'certified standard design','status':'SKIPPED_FLOOR','floor_log10':round(fl,3)}])
                          skip_nominal=True
                          if fixed_pole_search:
                              result['fixed_pole_search']={'status':'NOT_NEEDED',
                                  'reason':'nominal-pole floor far above the target; poles selected by the program'}
                      else:
                          pre=_design_standard_first(A,B,C,L,result['standard'],coefficient_limit,max_float64_error)
                      if skip_nominal:
                          pass
                      elif fixed_pole_search and not _pre_accepted(pre):
                          _run_fixed_pole_search(result,A,B,C,L,result['standard']['poles'],coefficient_limit,
                                                 max_float64_error,fixed_pole_search_random,fixed_pole_search_budget)
                      elif fixed_pole_search:
                          result['fixed_pole_search']={'status':'NOT_NEEDED',
                              'reason':'certified design already meets the target in standard form'}
                      _run_standard_stage(result,A,B,C,L,result['Lcal'],result['standard'],coefficient_limit,
                                          max_float64_error,attempts,allow_pole_selection=POLE_OPTS.get('enabled',True),pre=pre)
            except _StageTimeout:
                print('[DESIGN] Time limit for parameter tuning reached; keeping the certified exact observer',flush=True)
                result['tuning_status']='NOT_COMPLETED_TIME_LIMIT'
                for _k in ('standard_observer','standard_stage','recommended_realization'):
                    result.pop(_k,None)
        except (PoleAssignmentError,ValueError) as exc:
            result['observer_status']='DESIGN_NOT_COMPLETED'
            result['observer_error']=str(exc)
        return result
    Z0=matrix(chosen['witness']['Z'])
    if DESIGN_OPTS.get('witness_pick') and fo.get('rank_observability')==A.rows and chosen.get('feasibility')=='PROVED_FEASIBLE':
        try:
            Z0=_pick_witness_by_floor(A,B,C,L,Z0,chosen['q'],short_rows,legacy_augmentation_completion,attempts,
                                      limit=coefficient_limit)
        except Exception as err:
            print('[WITNESS PICK] not completed: '+str(err)[:120],flush=True)
    _t_design=time.time()
    best=_design(result,Z0)
    _t_first=time.time()-_t_design
    # V2.0.0 (experimental): the witness at q_min fixes the observer that the design stages can reach;
    # when the coefficient target is missed, try further exact witnesses (other seeds of the chain
    # witness search) and keep the best observer.  Every candidate is designed and verified exactly
    # in the same way; the certified minimum order is unchanged.
    def _key(res):
        so=res.get('standard_observer') or {}
        return (not bool(so.get('accepted')), so.get('worst_log10', float('inf')))
    retries=DESIGN_OPTS.get('witness_retries',0)   # opt-in (option witness_retries)
    if (retries and coefficient_limit and _key(best)[0] and fo.get('rank_observability')==A.rows
            and chosen.get('feasibility')=='PROVED_FEASIBLE'):
        best['witness_retries']=[]
        tried_Z=[]
        for seed in range(1,retries+1):
            if DESIGN_OPTS.get('deadline_at') is not None and time.time()>DESIGN_OPTS['deadline_at']-30:
                break
            # retries may use at most as much time as the first design took (and at least 30 s)
            if time.time()-_t_design-_t_first>max(30.0,_t_first):
                break
            try:
                from chain_witness_search_v5_24 import lowest_witness
                from fo_common_v5_11 import test_fixed_z
                q_=chosen['q']
                qc_,Zs,ci_=lowest_witness(A,C,L,q_,q_,draws=6,seed=seed,time_limit=60,start_at_estimate=False)
                if Zs is None or Zs.shape!=Z0.shape:
                    continue
                tried=[Z0]+[w for w in tried_Z]
                if any(rank(sp.Matrix.hstack(Zt,Zs))==Zt.cols for Zt in tried) and ci_ and ci_.get('lengths'):
                    # the search returned a subspace already tried: take random exact chain starts
                    # for the same chain lengths instead (exact witness check in min_order_formula_v2)
                    from min_order_formula_v2 import MinOrderFormula as _MOF
                    _M=_MOF(A,C,L,seed=1000+seed)
                    _ks=tuple(sorted(ci_['lengths'],reverse=True))
                    _st=_M.witness(_ks,tries=3,height=20)
                    if _st is not None:
                        _ch=[]
                        for _k,_z in zip(_ks,_st):
                            _w=_z
                            for _ in range(_k):
                                _ch.append(_w); _w=A*_w
                        Zs=sp.Matrix.hstack(_M.U,*_ch) if (_M.U.cols or _ch) else Zs
                        print(f'[WITNESS RETRY] seed {seed}: search gave a subspace already tried; using random exact chain starts',flush=True)
                if Zs.shape!=Z0.shape or any(rank(sp.Matrix.hstack(Zt,Zs))==Zt.cols for Zt in tried):
                    print(f'[WITNESS RETRY] seed {seed} gives no new witness subspace; skipped',flush=True)
                    continue
                okw,_=test_fixed_z(A,C,L,Zs,verify_direct=False)
                if not okw:
                    continue
                tried_Z.append(Zs)
                print(f'[WITNESS RETRY] coefficient target missed; designing with witness seed {seed} '
                      f'(chain lengths {ci_.get("lengths") if ci_ else None})',flush=True)
                cand=_design(result,Zs)
                info_={'seed':seed,'accepted':not _key(cand)[0],'worst_log10':_key(cand)[1]}
                print(f'[WITNESS RETRY] seed {seed}: '+('target met' if info_['accepted'] else 'target missed')
                      +f', log10 max|N,J,H,E| = {info_["worst_log10"]:.2f}',flush=True)
                log_=best.get('witness_retries',[])+[info_]
                if _key(cand)<_key(best):
                    cand['witness_source']=f'chain witness search, seed {seed}'
                    best=cand
                best['witness_retries']=log_
                if not _key(best)[0]:
                    break
                if abs(info_['worst_log10']-_key(best)[1])<0.05:
                    # a different witness gave the same coefficients: the obstruction does not depend
                    # on the witness, so further retries are not tried
                    break
            except Exception as err:
                print('[WITNESS RETRY] not completed: '+str(err)[:120],flush=True)
    return best



def _fe(x, d=2):
    """V2.0.0: format a double-precision error for the log; a missing value prints as n/a."""
    return 'n/a' if x is None else f'{x:.{d}e}'

TIGHT_OPTS={'budget':600,'random':12}
DESIGN_OPTS={'deadline_at':None,'witness_retries':0,
             # V2.0.0: choose the witness (the added functionals R) by its coefficient floor when the
             # default witness's floor is at or above the coefficient limit
             'witness_pick':True}   # deadline_at: absolute time.time() at which optional tuning must stop
CHAIN_OPTS={'enabled':True,'time_limit':120,'decision':True,'decision_time_limit':300}
POLE_OPTS={'enabled':True,'objective':'least-change','min_decay':'1/8','budget':1800,
           # V2.0.0: on 346 test systems changing the poles never fixed a double-precision failure of an
           # observer whose parameters were already small, so the pole search is skipped in that case
           'skip_when_numeric_only':True}


def _design_standard_first(A,B,C,L,ob,limit,max_err):
    """Standard form of the certified design alone (cheap); returns (best, recs) or None."""
    from standard_form_v5_23 import best_standard, _modal_of_design
    try:
        cands=[('certified standard design',_modal_of_design(A,B,C,L,ob,limit))]
    except Exception as err:
        print('[STANDARD FORM] modal form of the default design unavailable: '+str(err)[:120],flush=True)
        return None
    try:
        return best_standard(cands,A,B,C,L,limit=limit,max_float_error=max_err,log=lambda m: print(m,flush=True))
    except Exception as err:
        print('[STANDARD FORM] certified design not converted: '+str(err)[:120],flush=True)
        return None


def _design_floor_log10(ob,L):
    """log10 max|.| over the first r rows of J, H, E of the certified design (already in standard
    form, so these rows are its realization-invariant floor)."""
    try:
        r=sp.Matrix(L).rows
        vals=[abs(x) for k in ('J','H','E') for x in sp.Matrix(ob[k])[:r,:] if x!=0]
        return math.log10(float(max(vals))) if vals else -math.inf
    except Exception:
        return None


def _design_log10_max(ob):
    """V2.0.0: log10 of max|N,J,H,E| of the certified exact design (exact rationals), or None."""
    import math as _m
    best=None
    try:
        for k in ('N','J','H','E'):
            M=ob.get(k) if isinstance(ob,dict) else None
            if M is None:
                continue
            for v in sp.Matrix(M):
                v=abs(sp.Rational(v))
                if v==0:
                    continue
                lg=_m.log10(v.p)-_m.log10(v.q) if v.p.bit_length()<1000 and v.q.bit_length()<1000 else \
                    (v.p.bit_length()-v.q.bit_length())*_m.log10(2)
                best=lg if best is None else max(best,lg)
    except Exception:
        return None
    return best


def _pre_accepted(pre):
    return bool(pre and pre[0] is not None and pre[0].get('accepted'))


def _run_standard_stage(result,A,B,C,L,Lcal,ob,limit,max_err,attempts,allow_pole_selection=True,pre=None):
    """V5.23: deliver the STANDARD observer form (zhat = [I_r 0] (w + E y)) with optimized parameters.

    1. every exact observer found at the requested poles is converted to standard form
       (balanced and modal coordinates, exact power-of-two minimax on the auxiliary rows);
    2. if none meets max|N,J,H,E| < limit with both float64 screens, and pole selection is allowed,
       the poles are re-selected (least change) on the same standard-form criterion.
    The certified minimum order is unchanged (certified for arbitrary pole assignment)."""
    from standard_form_v5_23 import best_standard, _modal_of_design, optimize_poles_standard
    poles=list(ob['poles'])
    print(f'[STANDARD FORM] Target: standard observer form, max|N|,|J|,|H|,|E| < {limit} over ALL rows',flush=True)
    from standard_form_v5_23 import candidate_key
    cands=list(result.get('_modal_candidates') or [])
    stage={'version':'V5.23.1','requested_poles':[str(x) for x in poles],'limit':limit}
    if pre is None:
        try: cands.append(('certified standard design',_modal_of_design(A,B,C,L,ob,limit)))
        except Exception as err: print('[STANDARD FORM] modal form of the default design unavailable: '+str(err)[:120],flush=True)
        best,recs=None,[]
    else:
        best,recs=pre if pre else (None,[])
        recs=list(recs)
    if cands:
        try:
            b2,r2=best_standard(cands,A,B,C,L,limit=limit,max_float_error=max_err,log=lambda m: print(m,flush=True))
        except Exception as err:
            b2,r2=None,[{'status':'NOT_COMPLETED','reason':str(err)[:300]}]
        recs+=r2
        if b2 is not None and (best is None or candidate_key(b2)<candidate_key(best)):
            best=b2
    stage['at_requested_poles']=[{k:v for k,v in r_.items() if k!='trace'} for r_ in recs]
    sel=None
    # V2.0.0: say what stands in the way when the coefficients already meet the target but the
    # double-precision check fails (changing the poles rarely changes that)
    numeric_only=(best is not None and not best.get('accepted') and best.get('worst_log10') is not None
                  and best['worst_log10']<math.log10(limit) and not best.get('numerically_ok'))
    if numeric_only:
        errs=[(name,best.get(key)) for name,key in (('transfer','float64_transfer_rel_error'),('impulse','float64_impulse_rel_error'))]
        bad=[f'{name} error {v:.2e}' for name,v in errs if v is not None and v>max_err]
        detail=(', '.join(bad)+f' > {max_err:.0e}') if bad else 'the double-precision screen was inconclusive'
        stage['obstacle']=('the double-precision check fails ('+detail+'); the observer parameters are small (max|N,J,H,E| = '
                           +f"{10**best['worst_log10']:.4g})")
        print('[STANDARD FORM] '+stage['obstacle'],flush=True)
    if best is not None and best.get('accepted'):
        sel=dict(best,poles=poles); stage.update(status='ACCEPTED_SAMPLED',poles_changed=False)
    elif numeric_only and POLE_OPTS.get('skip_when_numeric_only',False):
        sel=dict(best,poles=poles); stage.update(status='BEST_AVAILABLE',poles_changed=False,
                                                 pole_selection_skipped='obstacle is the double-precision check, not the coefficients')
        print('[POLE SELECTION] skipped: the obstacle is the double-precision check, not the coefficient size',flush=True)
    elif allow_pole_selection:
        print(f"[POLE SELECTION] requested poles give no acceptable standard form; selecting poles "
              f"(least change, slowest pole |Re| >= {POLE_OPTS['min_decay']}); order q={len(poles)} unchanged",flush=True)
        try:
            prep,psel=optimize_poles_standard(A,B,C,L,Lcal,poles,limit=limit,max_err=max_err,
                                              min_decay=POLE_OPTS['min_decay'],budget=POLE_OPTS['budget'],
                                              attempts=min(attempts,200),log=lambda m: print(m,flush=True))
        except Exception as err:
            prep,psel={'status':'NOT_COMPLETED','reason':str(err)[:300]},None
        stage['pole_selection']=prep
        # the coefficient limit is a target: deliver the best observer found (requested poles or selected)
        options=[]
        if psel is not None: options.append((candidate_key(psel),'selected',psel))
        if best is not None: options.append((candidate_key(best),'requested',dict(best,poles=poles)))
        if options:
            options.sort(key=lambda t:t[0])
            _,which,sel=options[0]
            changed=(which=='selected')
            stage.update(status='ACCEPTED_SAMPLED' if sel.get('accepted') else 'BEST_AVAILABLE',
                         poles_changed=changed,**({'selected_pole_label':sel.get('pole_label')} if changed else {}))
        else:
            stage.update(status='NO_STANDARD_FORM_ACCEPTED',poles_changed=False)
    elif best is not None:
        # user-specified poles: never changed; deliver the best standard form at those poles
        sel=dict(best,poles=poles); stage.update(status='BEST_AVAILABLE',poles_changed=False)
    else:
        stage.update(status='NO_STANDARD_FORM_ACCEPTED',poles_changed=False)
    # V2.0.0: an unaccepted standard form larger than the certified exact design is not an improvement
    # (on set1/structured/0596 the pole search's best was 1e167, the certified design 4e10)
    if sel is not None and not sel.get('accepted'):
        dl=_design_log10_max(ob)
        if dl is not None and sel.get('worst_log10') is not None and dl < sel['worst_log10']:
            stage.update(status='CERTIFIED_DESIGN_KEPT',poles_changed=False,
                         rejected_standard_form=dict(max_abs_NJHE_log10=round(float(sel['worst_log10']),3),
                                                     certified_design_log10=round(dl,3)))
            stage.pop('selected_pole_label',None)
            print(f"[STANDARD FORM] best standard form found (10^{sel['worst_log10']:.1f}) is larger than the "
                  f"certified exact design (10^{dl:.1f}); keeping the certified design",flush=True)
            sel=None
    if best is not None and not best.get('accepted'):
        stage['best_not_accepted']=dict(source=best.get('source'),construction=best.get('construction'),
                                        max_abs_NJHE=float(10**best['worst_log10']))
    if sel is not None: sel['r']=sp.Matrix(L).rows
    result['standard_stage']=stage
    result['standard_observer']=sel
    if sel is not None:
        result['recommended_realization']=('STANDARD FORM'+(' at POLES SELECTED BY THE PROGRAM ('+str(stage.get('selected_pole_label'))+')'
                                           if stage.get('poles_changed') else ' at the requested poles')+
                                           f" - max|N,J,H,E| = {10**sel['worst_log10']:.4g}")
    else:
        result['recommended_realization']='NONE ACCEPTED in standard form (see standard_stage)'
    print('[STANDARD FORM] '+stage['status']+'; '+result['recommended_realization'],flush=True)


def format_standard_observer(R):
    st=R.get('standard_stage') or {}; o=R.get('standard_observer')
    out=['FODC V2.0 — STANDARD OBSERVER FORM','='*70,
         'Equations:  wdot = N w + J y + H u ;  zhat = [I_r 0] (w + E y)   (w + E y estimates Lcal x; first r rows estimate L x)',
         '            P = Lcal - E C,  P A - N P - J C = 0,  H = P B,  first r rows of Lcal = L',
         'Status: '+str(st.get('status')),
         'Requested poles: '+', '.join(st.get('requested_poles',[]))]
    if o:
        out.append(('DEFAULT POLES SELECTED BY THE PROGRAM FOR THIS RUN ('+str(st.get('selected_pole_label'))+'): '
                    if st.get('poles_changed') else 'Poles (unchanged): ')+', '.join(str(x) for x in o['poles']))
        lg=o['log10']
        out += ['Largest entries (decimal): '+', '.join(f'max|{k}| = {10**lg[k]:.4g}' for k in ('N','J','H','E','Lcal') if lg[k]>-1e9),
                f"Coefficient size max|N,J,H,E| = {10**o['worst_log10']:.4g}; invariant floor (rows 1..r of J, H, E) = {10**o['output_row_floor_log10']:.4g}",
                f"Float64 checks: transfer {_fe(o['float64_transfer_rel_error'],2)}, impulse {_fe(o['float64_impulse_rel_error'],2)}",
                'Built from: '+str(o.get('source'))+' via '+str(o.get('construction'))]
        for k in ('N','J','H'):
            out += [f'\n{k} =',_decimal_matrix_table(sp.Matrix(o[k]))]
        out += ['\nE (q x p; rows r+1..q are zero) =',_decimal_matrix_table(sp.Matrix(o['E']))]
        out.append('\nExact checks: '+', '.join(f"{k}={'PASS' if v else 'FAIL'}" for k,v in o['checks'].items()))
    else:
        b=st.get('best_not_accepted')
        if b: out.append(f"Best standard form found (NOT accepted): max|N,J,H,E| = {b['max_abs_NJHE']:.4g} ({b['source']})")
    ps=st.get('pole_selection')
    if ps:
        out.append('\nPole sets tried (least change):')
        for e in ps.get('evaluated',[]):
            w=e.get('worst_NJHE_log10'); f=e.get('floor_log10')
            out.append(f"  {e['label']:<32} {e.get('status')}; "+(f'max|N,J,H,E| = {10**w:.4g}' if w is not None else '-')
                       +(f'; floor {10**f:.4g}' if f is not None else ''))
    out.append('\nSampled float64 checks are diagnostics, not certificates of robustness between samples.')
    return '\n'.join(out)+'\n'



def _default_pole_accepted(result):
    f=result.get('fixed_pole_search') or {}; b=result.get('bounded_coefficients') or {}
    return f.get('status')=='ACCEPTED_SAMPLED' or (b.get('status')=='LIMIT_MET' and
                                                   str(b.get('numerical_status','')).startswith('PASS'))


def _run_pole_optimization(result,A,B,C,L,limit,max_err,attempts):
    """V5.22 opt-in: change the poles (certified order unchanged) to bound max|N,J,H,E|."""
    from pole_optimization_v5_22 import optimize_poles
    base=result['standard']['poles']
    already=_default_pole_accepted(result)
    if POLE_OPTS['objective']=='least-change' and already:
        result['pole_optimization']={'status':'NOT_NEEDED','objective':'least-change',
            'note':'The design at the requested poles already meets the limit and the screens; poles kept.'}
        print('[POLE OPT] not needed: the requested poles already give an accepted design',flush=True)
        return
    print(f"[POLE OPT] ENABLED by user: objective {POLE_OPTS['objective']}, slowest pole |Re| >= {POLE_OPTS['min_decay']}, "
          f"order q={len(base)} unchanged (certified for arbitrary poles)",flush=True)
    try:
        rep,sel=optimize_poles(A,B,C,L,result['Lcal'],base,limit=limit,max_err=max_err,
                               objective=POLE_OPTS['objective'],min_decay=POLE_OPTS['min_decay'],
                               budget=POLE_OPTS['budget'],attempts=attempts,
                               log=lambda m: print(m,flush=True),skip_unscaled=not already)
    except Exception as err:
        rep,sel={'status':'NOT_COMPLETED','reason':str(err)[:300]},None
    result['pole_optimization']=rep; result['pole_optimized_selection']=sel
    if sel is not None:
        result['recommended_realization']=(f"V5.22 POLE-OPTIMIZED ({sel['label']}; {sel['source']}) - POLES CHANGED "
                                           f"from the requested set" if rep.get('poles_changed') else
                                           f"V5.22 ({sel['source']}) at the requested poles")
    print('[POLE OPT] '+rep.get('status','?')+('; recommended: '+result['recommended_realization'] if sel else ''),flush=True)


def format_pole_optimization(R):
    rep=R.get('pole_optimization') or {}; sel=R.get('pole_optimized_selection')
    out=['V5.22 POLE OPTIMIZATION (opt-in; certified minimum order unchanged)','='*70,
         'Status: '+str(rep.get('status'))+'   objective: '+str(rep.get('objective'))+
         '   slowest pole |Re| >= '+str(rep.get('min_pole_decay')),
         'Requested (base) poles: '+', '.join(rep.get('base_poles',[]))]
    for k in ('note','reason'):
        if rep.get(k): out.append(k.capitalize()+': '+rep[k])
    for e in rep.get('evaluated',[]):
        w=e.get('worst_NJHE_log10')
        out.append(f"  {e['label']:<30} {e.get('status')}; max|N,J,H,E| = "+(f'{10**w:.4g}' if w is not None else 'n/a')
                   +f"; via {e.get('source')}")
    if sel:
        rz=sel['realization']
        out += ['','SELECTED POLES ('+('CHANGED' if rep.get('poles_changed') else 'unchanged')+'): '
                +', '.join(str(x) for x in sel['poles']),
                'Realization: '+str(sel['source'])+
                (f"; float64 transfer {_fe(sel['float64_transfer_rel_error'],2)}" if sel.get('float64_transfer_rel_error') is not None else '')+
                (f", impulse {_fe(sel['float64_impulse_rel_error'],2)}" if sel.get('float64_impulse_rel_error') is not None else ''),
                'Equations: wdot = N w + J y + H u ;  zhat = '+('C_z w + E y' if 'C_z' in rz else 'first r rows of (w + E y)')]
        for k in ('N','J','H','E','C_z'):
            if rz.get(k) is not None:
                out += [f'\n{k} =',_decimal_matrix_table(sp.Matrix(rz[k]))]
        ch=rz.get('checks')
        if ch: out.append('\nExact checks: '+', '.join(f"{k}={'PASS' if v else 'FAIL'}" for k,v in ch.items()))
    out.append('\nSampled screens are diagnostics, not certificates of robustness between samples.')
    return '\n'.join(out)+'\n'

REALIZATION_OPTS={'balance':True}


def _run_fixed_pole_search(result,A,B,C,L,poles,limit,max_err,n_random,budget):
    """V5.16: search distinct admissible observers with the SAME order and the SAME poles."""
    if C.rows == 1:
        # V1.0: with one output each W_lambda is one-dimensional, so for given poles the observer is
        # unique up to row scaling (q_min = n0 - 1: the reduced-order Luenberger observer of the
        # observable subsystem). A search over kernels/gains can only rebuild it; skip it.
        print('[FIXED-POLE SEARCH] p = 1: the observer is unique for the given poles '
              '(reduced-order Luenberger observer of the observable subsystem); search not needed',
              flush=True)
        result['fixed_pole_search']={'status':'NOT_NEEDED',
            'reason':'p = 1: observer unique for the given poles (reduced-order Luenberger observer '
                     'of the observable subsystem)'}
        result['fixed_pole_selection']=None
        result['_modal_candidates']=[]
        return
    from fixed_pole_search_v5_16 import fixed_pole_search_stage
    print(f'[FIXED-POLE SEARCH] order q={len(poles)} and poles {[str(x) for x in poles]} are fixed; '
          'searching distinct admissible kernels/gains (modal-row families)',flush=True)
    from stage_deadline import deadline,StageTimeout
    allc=[]
    try:
      # V1.0: hard deadline - a single exact candidate can outlast the whole run otherwise
      with deadline(budget+60 if budget else None) as _own:
        rep,sel=fixed_pole_search_stage(A,B,C,L,poles,limit=limit,max_float_error=max_err,
                                        random_orders=n_random,time_budget=budget,
                                        log=lambda m: print(m,flush=True),collect=allc)
        # V5.18: candidates that meet the coefficient limit but fail the float64 screens in modal
        # form get an exact rational near-balanced realization (same observer, same poles, same E)
        if rep.get('status')!='ACCEPTED_SAMPLED' and REALIZATION_OPTS.get('balance',True):
            from realization_v5_18 import balanced_realization
            rep['balanced_attempts']=[]
            for order,o in allc:
                if not o['meets_limit']:
                    rep['balanced_attempts'].append(dict(order=order,status='SKIPPED_E_LIMIT',log10_E=round(o['log10']['E'],3))); continue
                b=balanced_realization(o,A,B,C,L,o['poles'],limit=limit,max_float_error=max_err)
                rec=dict(order=order,status='ACCEPTED_SAMPLED' if b['accepted'] else 'REJECTED',
                         max_abs_log10={k:round(v,3) for k,v in b['log10'].items()},
                         float64_transfer_rel_error=b['float64_transfer_rel_error'],
                         float64_impulse_rel_error=b['float64_impulse_rel_error'],exact_checks=b['checks'])
                rep['balanced_attempts'].append(rec)
                print(f"[REALIZATION] {order}: balanced rational similarity {rec['status']}; transfer "
                      f"{_fe(b['float64_transfer_rel_error'],2)}, impulse {_fe(b['float64_impulse_rel_error'],2)}",flush=True)
                if b['accepted']:
                    rep=dict(rep,status='ACCEPTED_SAMPLED',selected=dict(order=f'{order} (balanced rational similarity)',
                             float64_transfer_rel_error=b['float64_transfer_rel_error'],
                             float64_impulse_rel_error=b['float64_impulse_rel_error']))
                    sel=b; break
    except StageTimeout:
        if not _own.fired:
            raise   # an enclosing deadline (the run's tuning limit) expired
        print(f'[FIXED-POLE SEARCH] time budget of {budget:g} s used; keeping the verified observer',flush=True)
        rep,sel={'status':'NOT_COMPLETED','reason':f'time budget of {budget:g} s reached'},None
    except Exception as err:   # optional stage never discards the verified design
        rep,sel={'status':'NOT_COMPLETED','reason':str(err)[:300]},None
    result['fixed_pole_search']=rep
    result['fixed_pole_selection']=sel
    try: result['_modal_candidates']=[(f'modal-row search ({o_})',c_) for o_,c_ in allc]
    except NameError: result['_modal_candidates']=[]
    # V5.17: tight r>=2 cases - search rational curves of the admissible variety (same poles, same order)
    if rep.get('status')!='ACCEPTED_SAMPLED' and TIGHT_OPTS.get('budget',0)>0:
        try:
          with deadline(TIGHT_OPTS['budget']+60) as _own_t:
            from tight_family_search_v5_18 import tight_family_stage
            trep,tacc,tbest=tight_family_stage(A,B,C,L,poles,limit=limit,max_float_error=max_err,
                                               time_budget=TIGHT_OPTS['budget'],n_random=TIGHT_OPTS.get('random',12),
                                               log=lambda m: print(m,flush=True))
        except StageTimeout:
            if not _own_t.fired:
                raise   # an enclosing deadline expired
            trep,tacc,tbest={'status':'NOT_COMPLETED','reason':'time budget reached'},None,None
        except Exception as err:
            trep,tacc,tbest={'status':'NOT_COMPLETED','reason':str(err)[:300]},None,None
        result['tight_family_search']=trep
        if tbest is not None: result.setdefault('_modal_candidates',[]).append(('tight-family search',tbest))
        if trep.get('status')!='NOT_APPLICABLE':
            print('[TIGHT SEARCH] '+trep.get('status','?'),flush=True)
        if tacc is not None:
            rep=dict(rep); rep['status']='ACCEPTED_SAMPLED'
            sr=trep['selected']
            rep['selected']=dict(order='V5.18 tight-family '+sr['name']+' ('+str(sr.get('realization'))+')',
                                 float64_transfer_rel_error=sr['float64_transfer_rel_error'],
                                 float64_impulse_rel_error=sr['float64_impulse_rel_error'])
            result['fixed_pole_search']=rep; result['fixed_pole_selection']=tacc
        elif tbest is not None:
            prev=(rep.get('selected') or {})
            pe=max(x for x in (prev.get('float64_transfer_rel_error'),prev.get('float64_impulse_rel_error'),float('inf')) if x is not None) if prev else float('inf')
            te=max(trep['best_exact']['float64_transfer_rel_error'],trep['best_exact']['float64_impulse_rel_error'])
            if te<pe or sel is None:
                result['fixed_pole_selection']=tbest
                result['fixed_pole_search']=dict(rep,selected_observer_source='V5.18 tight-family (best exact, NOT accepted)')
    # recommendation across V5.15 bounded forms and the V5.16/V5.17 searches (same poles, same order)
    opts=[]
    b=result.get('bounded_coefficients') or {}
    if b.get('status')=='LIMIT_MET' and b.get('numerical_status','').startswith('PASS'):
        opts.append((b.get('float64_transfer_rel_error') or 0.0,'V5.15 '+_form_label(b.get('selected_form'))))
    if rep.get('status')=='ACCEPTED_SAMPLED':
        sr=rep['selected']
        opts.append((max(sr['float64_transfer_rel_error'],sr['float64_impulse_rel_error']),
                     ('' if sr['order'].startswith('V5.18') else 'V5.16 fixed-pole search (')+sr['order']+('' if sr['order'].startswith('V5.18') else ')')))
    result['recommended_realization']=(min(opts)[1] if opts else
        'NONE ACCEPTED - exact observers only; sampled double-precision screen not passed')
    print('[FIXED-POLE SEARCH] '+rep.get('status','?')+'; recommended realization: '+result['recommended_realization'],flush=True)


def format_fixed_pole_search(R):
    rep=R.get('fixed_pole_search') or {}
    o=R.get('fixed_pole_selection')
    out=['FODC V2.0 — FIXED-POLE DESIGN SEARCH (same certified order, same prescribed poles)','='*70,
         'Status: '+str(rep.get('status')),'Prescribed poles (unchanged): '+', '.join(rep.get('prescribed_poles',[])),
         'Method: '+str(rep.get('method','')),
         'Recommended realization overall: '+str(R.get('recommended_realization'))]
    if rep.get('reason'): out.append('Reason: '+rep['reason'])
    if rep.get('p_equals_one_note'): out.append('Note: '+rep['p_equals_one_note'])
    for c in rep.get('candidates',[]):
        if 'worst_NJHE_log10' in c:
            out.append(f"  {c['order']:>12}: {c['status']}; modes per row {c['stage_modes']}, free directions "
                       f"{c['stage_free_directions']}; max|N,J,H,E| 10^{c['worst_NJHE_log10']}; "
                       f"float64 transfer {_fe(c['float64_transfer_rel_error'],2)}, impulse {_fe(c['float64_impulse_rel_error'],2)}")
        else:
            out.append(f"  {c['order']:>12}: {c['status']} {c.get('reason','')}")
    for c in rep.get('balanced_attempts',[]):
        if c['status']=='SKIPPED_E_LIMIT':
            out.append(f"  V5.18 balance {c['order']}: skipped (max|E| = 10^{c['log10_E']} exceeds the limit; E is realization-invariant)")
        else:
            out.append(f"  V5.18 balance {c['order']}: {c['status']}; max|N,J,H,E| 10^{max(c['max_abs_log10'][k] for k in 'NJHE'):.3f}; "
                       f"float64 transfer {_fe(c['float64_transfer_rel_error'],2)}, impulse {_fe(c['float64_impulse_rel_error'],2)}")
    if o:
        bal=o.get('form')=='BALANCED_RATIONAL_SIMILARITY'
        out += ['','Selected observer:  wdot = N w + J y + H u ;  zhat = C_z w + E y   (zhat estimates L x)',
                ('Realization: exact rational near-balanced similarity of the modal observer (T rounded to '
                 f"{o.get('T_digits')} digits); N is dense with exactly the prescribed eigenvalues." if bal else
                 'N is real block-diagonal (modal); P rows lie in rowspace C(A - lambda I)^{-1}.'),
                'Exact checks: '+', '.join(f"{k}={'PASS' if v else 'FAIL'}" for k,v in o['checks'].items())]
        for k in ('N','J','H','E','C_z'):
            out += [f'\n{k} =',_decimal_matrix_table(o[k])]
    t=R.get('tight_family_search')
    if t and t.get('status')!='NOT_APPLICABLE':
        out += ['','V5.18 TIGHT-FAMILY SEARCH (rational curves: pole partition x functional flag; objective '+str(t.get('objective'))+')',
                'Status: '+str(t.get('status'))+f"; evaluations {t.get('evaluations')} in {t.get('search_time_s')} s; stage sizes {t.get('stage_sizes')}"]
        if t.get('reason'): out.append('Reason: '+t['reason'])
        for c in t.get('candidates',[]):
            if 'worst_NJHE_log10' in c:
                out.append(f"  {c['name']} [{c.get('realization')}]: {c['status']}; flag {c['flag_perm']} {c['flag_params']}; max|N,J,H,E| 10^{c['worst_NJHE_log10']}; "
                           f"float64 transfer {_fe(c['float64_transfer_rel_error'],2)}, impulse {_fe(c['float64_impulse_rel_error'],2)}")
        if R.get('fixed_pole_search',{}).get('selected_observer_source'):
            out.append('Observer shown above: '+R['fixed_pole_search']['selected_observer_source'])
    out.append('\nSampled screens are diagnostics, not certificates of robustness between samples.')
    return '\n'.join(out)+'\n'


def format_report(R,A,B,C,L,show_inputs=True):
    chunks=['FODC V2.0 — CERTIFICATION AND OBSERVER DESIGN','='*70]
    if show_inputs:
        for name,m in (('A',A),('B',B),('C',C),('L',L)):
            chunks += [f'\n{name} =',_matrix_table(m)]
    fo=R['functional_observability']
    chunks += [f"\nFUNCTIONAL OBSERVABILITY (A,C,L): {'YES' if R['functional_observable'] else 'NO'}",
               'Criterion: rank([O_C;O_L]) = rank(O_C), where O_C = [C; CA; ...; CA^(n-1)]',
               f"rank(O_C) = {fo['rank_observability']}",
               f"rank([O_C;O_L]) = {fo['rank_augmented']}",
               f"Full state observability (C,A): {'YES' if fo['state_observable'] else 'NO'}"]
    if not R['functional_observable']:
        chunks += ["\nSTOPPED: The triple (A,C,L) is NOT functionally observable.",
                   'No observer-order search or observer construction was attempted.',
                   'No minimum-order claim is made.',
                   'This check concerns functional observability, not merely detectability.']
        if fo.get('counterexample_v') is not None:
            vec=fo['counterexample_v']
            chunks += ['\nCounterexample state direction v (O_C*v=0, but L*v != 0):',
                       _matrix_table(vec),
                       'L*v =',_matrix_table(matrix(L)*vec)]
        return '\n'.join(chunks)+'\n'
    chunks += [f"\nObservable quotient: n={fo['n']}, n0={fo['rank_observability']}, hidden={fo['n']-fo['rank_observability']}; reduction {'ENABLED' if R.get('quotient_enabled',True) else 'DISABLED'}", f"\neta = {R['eta']}",f"q_0 = {R['q0']}",
               f"Observer at q_0: {R['q0_feasibility']}",
               f"Admissible order range: {R['q0']}..{R['qTerminal']}",
               *([f"Proved lower bound q_LB = max(q0, n0 - p - sum_j min(t-1, e_j)) = {R['lower_bound']['q_LB']}"]
                 if (R.get('lower_bound') or {}).get('q_LB') is not None else []),
               'Order results: (A)+(S) FULL complex-plane pole-assignability feasibility',
               'Note: fixed-pole or detectability-only functional observers are a different problem.']
    chunks += [f'  q={q}: {status}' for q,status in R['order_statuses']]
    certificates=[o for o in R['analysis']['orders'] if o.get('certificate')]
    if certificates:
        chunks += ['Structural certificates (full pole assignability only):']
        chunks += [f'  q={o["q"]}: {o["certificate"]["type"]} — {o["feasibility"]}' for o in certificates]
    chunks += [f"Checkpoint: {R['analysis']['checkpointPath']}",
               f"Minimum status: {R['minimum']['status']}",
               f"nu_min: {R['minimum']['q'] if R['minimum']['status']=='PROVED_MINIMUM' else 'NOT CERTIFIED'}"]
    if R.get('fixed_pole_conditioning'):
        ff=R['fixed_pole_conditioning']
        chunks += ['\nV5.13.24 fixed-pole numerical coordinate screening: '+ff['status'],
                   '  Pole locations held fixed exactly; numerical conditioning remains a float64 diagnostic.',
                   '  Candidate coordinate similarity cannot improve the exact external measurement-noise transfer.']
    if R.get('augmentation_optimization'):
        aopt=R['augmentation_optimization']; old=aopt['original_metrics']; new=aopt['selected_metrics']
        chunks += ['\nAugmentation-family exploration: '+aopt['selected_source'],
                   f"Distinct feasible kernels sampled: {aopt['distinct_feasible_kernels_found']} in {aopt['random_kernel_trials']} random trials",
                   f"Largest coefficient log10 before/after: {old['max_coefficient_log10']:.2f} -> {new['max_coefficient_log10']:.2f}",
                   f"Float64 eigenvector condition (diagnostic): {old['float64_eigenvector_condition']:.4g} -> {new['float64_eigenvector_condition']:.4g}",
                   'Finite search, not a global optimum; exact observer equations and order certificate checked separately.']
    if R.get('joint_optimization'):
        jj=R['joint_optimization']
        chunks += ['\nV5.13.21 exact joint-design exploration:',
                   f"  Evaluated exact candidates: {jj['total_exact_candidates']}",
                   f"  Different feasible kernels: {jj['unique_kernel_count']}",
                   f"  Additional exact pole-gain attempts: {jj['pole_gain_trials_attempted']}",
                   f"  Pareto-nondominated candidates: {len(jj['pareto_frontier_ids'])}"]
        if jj.get('local_refinement',{}).get('enabled'):
            ref=jj['local_refinement']
            chunks.append(f"  Local augmentation refinement: {ref['proposals_evaluated']} exact checked proposals; {ref['exact_designs_constructed']} exact designs; {ref['accepted_new_candidates']} new candidates.")
        if jj.get('multidimensional_refinement',{}).get('enabled'):
            mref=jj['multidimensional_refinement']
            chunks.append(f"  Joint multidimensional refinement: {mref['proposals_evaluated']} exact checked proposals; {mref['dimensions_used']} parameter dimensions; {mref['exact_designs_constructed']} exact designs.")
        chunks.append(f"  Noise metric: {jj.get('noise_method','sampled')} (not a certified H-infinity norm)")
        for purpose,best_record in jj['best_by_objective'].items():
            mm=best_record['metrics']
            chunks.append(f"  Best found {purpose}: candidate {best_record['id']}; "
                          f"log10 max coefficient={mm['max_coefficient_log10']:.3f}, "
                          f"eigvec condition={mm['float64_eigenvector_condition']}, "
                          f"sampled noise gain={mm['noise_sampled_peak_gain']}, "
                          f"rounded pole error={mm['rounded_N_max_pole_error']}")
        chunks.append('  All optimization scores are heuristic; an optional exact, conservative full-frequency noise bound is saved separately.')
    if R.get('certified_noise_selection'):
        cc=R['certified_noise_selection']
        chunks += ['\nV5.13.21 certified H-infinity selection: '+cc['status']]
        if cc.get('certified_count'):
            chunks += [f"  Certifiably tested: {cc['certified_count']} candidates; uncertified: {cc['failed_count']}",
                       f"  Chosen exact norm interval: [{cc['selected_lower_exact']}, {cc['selected_upper_exact']})",
                       '  Decision minimizes a rigorously certified UPPER BOUND within the tested shortlist.']
            if not cc.get('strictly_better_than_each_certified_comparator'):
                chunks += ['  WARNING: overlapping certificates do not prove the chosen observer has the smallest true H-infinity norm.']
        chunks += ['  No global augmentation optimality is asserted.']
    if R.get('coordinate_scaling'):
        sc=R['coordinate_scaling']
        chunks += ['\nNumerical coefficient scaling: ' + ('APPLIED' if sc.get('applied') else 'NOT APPLIED')]
        if sc.get('applied'):
            if 'exponents' in sc:
                chunks += [f"V5.13.23 exact per-row scaling: base {sc['radix']}, exponents={sc['exponents']}",
                           f"Coordinate T log10 condition number: {sc['scale_spread_log10']:.3f} (cap {sc['maximum_spread_allowed']})",
                           f"Fixed-observer output-row coefficient lower bound log10: {sc['target_row_lower_bound_log10']:.3f} ({sc['target_row_lower_bound_source']})"]
            else:
                chunks += [f"Auxiliary observer coordinates multiplied by 10^({sc['exponent']}); first r functional coordinates unchanged."]
            chunks += [f"Largest |coefficient| log10 before/after: {sc['before_log10']:.2f} -> {sc['after_log10']:.2f}"]
        chunks += ['Exact pole assignment is unchanged; smaller coefficients do NOT establish low sensitivity or numerical robustness.']
    if R['Lcal'] is None:
        if R.get('design_skipped'):
            chunks += ['\nObserver construction was deliberately skipped (--no-design).']
        else:
            chunks += ['\nNo certified feasible witness available: Lcal/observer design not reported.']
        return '\n'.join(chunks)+'\n'
    if R.get('display_rounding_diagnostics'):
        diag=R['display_rounding_diagnostics']
        if 'max_sylvester_residual_log10' in diag:
            chunks += [f"Four-decimal DISPLAY numerical test: maximum Sylvester residual log10 = {diag['max_sylvester_residual_log10']:.2f}; input residual log10 = {diag['max_input_residual_log10']:.2f}",
                       'This is a warning about rounded coefficients, not an error in the exactly verified observer.']
    chunks += [f"\nAugmented functional Lcal, order {R['selected_order']}:",_matrix_table(R['Lcal']),
               '\nNullspace witness Z_kernel (not the observer gain):',_matrix_table(R['Z_kernel'])]
    if R['minimum']['status']!='PROVED_MINIMUM':
        chunks += ['WARNING: Lcal is a feasible augmentation but minimality is not proved.']
    chunks += [f"\nObserver design status: {R['observer_status']}"]
    if not R['standard']:
        chunks += [R.get('observer_error','No observer design is available.')]
        return '\n'.join(chunks)+'\n'
    d=R['standard']
    chunks += ['Observer equations: wdot=N*w+J*y+H*u; zhat=w+E*y',
               f'Original L*x estimates are the first {matrix(L).rows} components of zhat.',
               'Required poles: '+str(d['poles'])]
    chunks += ['\nFUNCTIONAL OBSERVER MATRICES (4 decimal places; exact values retained in JSON):']
    for name in ('N','J','H','E','P','K','F','G','Z'):
        display_name='Z_gain' if name=='Z' else name
        chunks += [f'\n{display_name} =',_decimal_matrix_table(d[name])]
    chunks += ['\nVerification:']
    for name,v in d['checks'].items():
        chunks += [f'  {name}: {"PASS" if v else "FAIL"}']
    chunks += ['\nSylvester residual PA - NP - JC =',_matrix_table(d['sylvester_residual']),
               'Input residual H - PB =',_matrix_table(d['input_residual']),
               'Characteristic polynomial = '+str(d['characteristic_polynomial'])]
    if R.get('bounded_coefficients') is not None:
        chunks += ['\n'+format_bounded_observer(R)]
    return '\n'.join(chunks)+'\n'


def format_bounded_observer(R):
    """V5.15 bounded-coefficient realization (exact; 4-decimal display)."""
    rep=R.get('bounded_coefficients') or {}
    sel=R.get('bounded_selection')
    lim=rep.get('limit')
    out=['FODC V2.0 — BOUNDED-COEFFICIENT OBSERVER REALIZATION','='*70,
         f"Target: max|entry| of N, J, H, E below {lim} (Lcal / C_z / P are not limited).",
         'Status: '+str(rep.get('status'))]
    for a in rep.get('attempts',[]):
        if 'forms' not in a:
            out.append(f"  poles x {a.get('scale')}: design failed ({a.get('error')})"); continue
        parts=[]
        for f,sm in a['forms'].items():
            if sm.get('status')=='NOT_AVAILABLE': parts.append(f'{f}: n/a'); continue
            fl=sm.get('feedthrough_floor_log10',sm.get('output_row_floor_log10'))
            err=sm.get('float64_relative_transfer_error')
            err_text=f'{err:.1e}' if err is not None else sm.get('finite_precision_diagnostic',{}).get('status','not available')
            parts.append(f"{f}: worst 10^{sm['worst_NJHE_log10']:.2f} (E floor 10^{fl:.2f}, float64 screen {err_text})")
        out.append(f"  poles x {a['scale']}: "+'; '.join(parts)+(f" -> {_form_label(a['selected_form'])}" if a.get('selected_form') else ''))
    out.append('Numerical status: '+str(rep.get('numerical_status','NOT_VALIDATED')))
    out.append('Fixed-pole policy: no automatic changes to user-prescribed pole locations.')
    out.append('Sampled frequency check is NOT an all-frequency or time-domain guarantee.')
    if rep.get('note'): out.append('Note: '+rep['note'])
    if rep.get('reason'): out.append('Reason: '+rep['reason'])
    if not sel: return '\n'.join(out)+'\n'
    rz=sel['realization']
    out += ['Selected form: '+_form_label(rep.get('selected_form',rz['form'])),
            'Poles changed from the request: '+('YES - scaled by '+str(rep.get('selected_pole_scale')) if rep.get('poles_changed') else 'NO'),
            'Observer poles: '+', '.join(str(x) for x in sel['observer']['poles'])]
    if rz['form']=='MODAL':
        out += ['Equations: wdot = N w + J y + H u ;  zhat = C_z w + E y  (zhat estimates L x)',
                'N is the real modal (diagonal / 2x2-block) form; C_z absorbs the row scaling.',
                'E = first r rows of the standard E: this y->zhat feedthrough is invariant under every',
                'observer coordinate change, so it is the only coefficient floor of the modal form.']
    else:
        out += ['Equations: wdot = N w + J y + H u ;  zhat = w + E y  (first r rows estimate L x)',
                'Obtained from the standard design by Lcal -> T Lcal + D C (T diagonal powers of two).']
    out.append('max|.|  '+', '.join(f'{k}=10^{v:.2f}' for k,v in rz['log10'].items()))
    if rep.get('float64_transfer_rel_error') is not None:
        out.append(f"float64 transfer-function check vs 40-digit reference: rel. error {_fe(rep['float64_transfer_rel_error'],2)}")
    names=('N','J','H','E','C_z') if rz['form']=='MODAL' else ('N','J','H','E')
    for k in names:
        out += [f'\n{k} =',_decimal_matrix_table(rz[k])]
    out.append('\nExact verification: '+', '.join(f"{k}={'PASS' if v else 'FAIL'}" for k,v in rz['checks'].items()))
    return '\n'.join(out)+'\n'


def format_observer_parameters(R):
    """Concise 4-decimal N/J/H/E display with exact verification."""
    lines = ['FUNCTIONAL OBSERVER PARAMETERS', '=' * 70,
             'Display: 4 decimal places (rounded for presentation).',
             'Calculations and verification: exact; JSON retains full rational values.']
    sc=R.get('coordinate_scaling') or {}
    if sc.get('applied'):
        if 'exponents' in sc:
            lines += [f"V5.13.23 individual auxiliary exponents (base {sc['radix']}): {sc['exponents']}",
                      f"Coordinate T condition (log10): {sc['scale_spread_log10']} (scale spread cap {sc['maximum_spread_allowed']})",
                      f"Maximum coefficient log10 before/after: {sc['before_log10']:.2f} / {sc['after_log10']:.2f}"]
        else:
            lines += [f"Exact auxiliary-coordinate scaling: 10^({sc['exponent']})",
                      f"Maximum coefficient log10 before/after: {sc['before_log10']:.2f} / {sc['after_log10']:.2f}"]
        if 'target_row_lower_bound_log10' in sc:
            lines += [f"Fixed-observer output-row lower bound (log10): {sc['target_row_lower_bound_log10']:.2f}",
                      'This invariant is NOT a bound across distinct augmentation kernels.']
        lines += ['WARNING: Smaller coefficients do not guarantee numerical stability or safe four-decimal implementation.']
    d = R.get('standard')
    if d is None:
        lines += [f"Status: {R.get('observer_status', 'NOT_DESIGNED')}"]
        if R.get('functional_observable') is False:
            lines += ['STOPPED: (A,C,L) is not functionally observable. '
                      'Observer design was not attempted.']
        else:
            lines += [R.get('observer_error','No verified observer parameters are available.')]
        return '\n'.join(lines) + '\n'
    q = d['order']
    lines += [f'Observer order: {q}', f"Assigned poles: {d['poles']}",
              'wdot = N*w + J*y + H*u', 'zhat = w + E*y',
              'z = Lcal*x (first r components estimate original L*x)']
    for key in ('N', 'J', 'H', 'E'):
        m = matrix(d[key])
        lines += [f'\n{key} ({m.rows} x {m.cols}) =', _decimal_matrix_table(m)]
    lines += ['\nExact verification:',
              f"  Sylvester PA - NP - JC = 0: {'PASS' if d['checks']['sylvester_verified'] else 'FAIL'}",
              f"  Input H - PB = 0: {'PASS' if d['checks']['input_verified'] else 'FAIL'}",
              f"  Requested poles: {'PASS' if d['checks']['characteristic_polynomial_verified'] else 'FAIL'}",
              '\nSylvester residual PA - NP - JC =', _matrix_table(d['sylvester_residual']),
              '\nInput residual H - PB =', _matrix_table(d['input_residual'])]
    return '\n'.join(lines) + '\n'


def _report_json(R):
    out={k:R[k] for k in ('version','eta','q0','q0_feasibility','qTerminal','minimum','observer_status')}
    if R.get('lower_bound') is not None: out['lower_bound']=R['lower_bound']
    if R.get('chain_decision') is not None: out['chain_decision']=R['chain_decision']
    fo=R['functional_observability']
    out['functional_observable']=R['functional_observable']
    out['functional_observability']={key:value for key,value in fo.items()
                                     if key not in ('counterexample_v','_OC')}
    if fo.get('counterexample_v') is not None:
        out['functional_observability']['counterexample_v']=_json_mat(fo['counterexample_v'])
    out['order_statuses']=[dict(q=q,status=st) for q,st in R['order_statuses']]
    out['checkpoint_path']=R['analysis']['checkpointPath']
    out['design_skipped']=R.get('design_skipped',False)
    out['observable_quotient']={'state_dimension':fo['n'],'observable_dimension':fo['rank_observability'],'hidden_dimension':fo['n']-fo['rank_observability'],'reduction_enabled':R.get('quotient_enabled',True)}
    out['input_sha256']=R.get('input_sha256')
    out['display_precision_decimal_places']=4
    out['exact_values_in_json']=True
    out['coordinate_scaling']=R.get('coordinate_scaling',{'applied':False})
    if R.get('fixed_pole_conditioning'):
        out['fixed_pole_conditioning']=R['fixed_pole_conditioning']
    if R.get('augmentation_optimization'):
        out['augmentation_optimization']=R['augmentation_optimization']
    if R.get('joint_optimization'):
        out['joint_optimization']=R['joint_optimization']
    out['structural_certificates']=[{**o['certificate'],'q':o['q']}
                                   for o in R['analysis']['orders'] if o.get('certificate')]
    out['chart_summaries']=[{'q':o['q'],'charts':[{'I':list(ch.get('I',())),
            'status':ch['status'],'elapsedSeconds':ch.get('elapsedSeconds'),
            'fromCheckpoint':ch.get('fromCheckpoint',False),
            'decision':ch.get('decision'), 'reason':ch.get('reason')} for ch in o['charts']]}
            for o in R['analysis']['orders']]
    if R['Lcal'] is not None:
        out['Lcal']=_json_mat(R['Lcal'])
        out['Z_kernel']=_json_mat(R['Z_kernel'])
        out['selected_order']=R['selected_order']
    if R['standard'] is not None:
        d=R['standard'];out['poles']=[str(x) for x in d['poles']];out['checks']=d['checks']
        for key in ('N','J','H','E','P','K','F','G','Z','sylvester_residual','input_residual'):
            out['Z_gain' if key=='Z' else key]=_json_mat(d[key])
    if R.get('display_rounding_diagnostics'):out['display_rounding_diagnostics']=R['display_rounding_diagnostics']
    if R.get('standard_stage') is not None:
        from standard_form_v5_23 import standard_json
        out['standard_stage']=R['standard_stage']
        if R.get('standard_observer'):
            out['standard_observer']=standard_json(R['standard_observer'],_json_mat)
            out['run_default_poles']=out['standard_observer']['poles']
    if R.get('pole_optimization') is not None:
        out['pole_optimization']=R['pole_optimization']
        ps=R.get('pole_optimized_selection')
        if ps:
            rz=ps['realization']
            out['pole_optimized_observer']={'poles':[str(x) for x in ps['poles']],'source':ps['source'],
                **{k:_json_mat(sp.Matrix(rz[k])) for k in ('N','J','H','E','C_z','P','Lcal','T') if rz.get(k) is not None},
                'exact_checks':rz.get('checks')}
    if R.get('fixed_pole_search') is not None:
        out['fixed_pole_search']=R['fixed_pole_search']
        if R.get('tight_family_search') is not None: out['tight_family_search']=R['tight_family_search']
        out['recommended_realization']=R.get('recommended_realization')
        o=R.get('fixed_pole_selection')
        if o:
            out['fixed_pole_observer']={'form':o['form'],'poles':[str(x) for x in o['poles']],
                **{k:_json_mat(o[k]) for k in ('N','J','H','E','C_z','P')},
                **({'T_similarity':_json_mat(o['T'])} if o.get('T') is not None else {}),
                'equations':'wdot=N*w+J*y+H*u; zhat=C_z*w+E*y; P*A-N*P-J*C=0; H=P*B; C_z*P+E*C=L',
                'exact_checks':o['checks']}
    if R.get('bounded_coefficients') is not None:
        out['bounded_coefficients']=R['bounded_coefficients']
        sel=R.get('bounded_selection')
        if sel:
            rz=sel['realization']
            out['bounded_realization']={'form':rz['form'],
                'poles':[str(x) for x in sel['observer']['poles']],
                **{k:_json_mat(rz[k]) for k in ('N','J','H','E','P') if k in rz},
                **({'C_z':_json_mat(rz['C_z'])} if 'C_z' in rz else {'Lcal':_json_mat(rz['Lcal'])}),
                'equations':('wdot=N*w+J*y+H*u; zhat_L=C_z*w+E*y; P*A-N*P-J*C=0; H=P*B; L=C_z*P+E*C'
                             if rz['form']=='MODAL' else
                             'wdot=N*w+J*y+H*u; zhat=w+E*y (first r rows estimate L*x); P=Lcal-E*C; P*A-N*P-J*C=0; H=P*B'),
                'exact_checks':rz['checks']}
    if R.get('observer_error'):out['observer_error']=R['observer_error']
    return out


def format_certification_diagnostics(R):
    """Human-readable per-order evidence, not a substitute for an audit."""
    out=['FODC V2.0 — CERTIFICATION DIAGNOSTICS',
         '='*70,
         'Structural certificates are exact mathematical implications.',
         'A bounded chart search or a solver summary is not a portable UNSAT proof.',
         'Use audit_certificates_v5_13_9.py for an independent exact audit.',
         '']
    if not R['functional_observable']:
        out.append('Stopped: triple is not functionally observable.')
        return '\n'.join(out)+'\n'
    for order in R['analysis']['orders']:
        out.append(f"q={order['q']}: {order['feasibility']}")
        cert=order.get('certificate') or {}
        typ=cert.get('type')
        if typ:
            out.append('  Certificate: '+typ)
            if typ=='HIGHER_ORDER_KRYLOV_AND_PREIMAGE_OBSTRUCTION':
                out.append(f"  d={cert['d']}; rank(CA on ker C)={cert['rankCA_on_kerC']}; "
                           f"dim K={cert['dimK']}; kappa={cert['kappa']}")
                for c in cert.get('eliminated_cases',[]):
                    out.append(f"  rank(CAZ)={c['rankCAZ']}: {c['obstruction'] or 'NOT EXCLUDED'}")
            elif typ in ('SINGLE_OUTPUT_FULL_OBSERVABLE', 'SINGLE_OUTPUT_FUNCTIONALLY_OBSERVABLE'):
                a=cert.get('applicability',{})
                out.append(f"  Single-output pencil obstruction: q<{a.get('rankObservability', 'n0')}-1; "
                           'requires full complex-plane pole assignability.')
            elif typ=='FUNCTIONAL_OBSERVABILITY_TERMINAL_THEOREM':
                out.append('  Feasible terminal observer by functional observability.')
        witness=order.get('witness')
        if witness:
            out.append(f"  Exact witness Z: {witness['Z'].rows}x{witness['Z'].cols}; "
                       f"source={witness.get('source','unknown')}")
        charts=order.get('charts',[])
        if charts and not typ:
            from collections import Counter
            counts=Counter(ch['status'] for ch in charts)
            out.append('  Charts: '+', '.join(f'{k}={v}' for k,v in sorted(counts.items())))
            if order['feasibility']=='PROVED_INFEASIBLE':
                out.append('  CAUTION: chart UNSAT summaries are NOT independent proof objects.')
        if order['feasibility'] in ('RESOURCE_LIMIT','NOT_CERTIFIED','MODEL_EXTRACTION_FAILED'):
            out.append('  This order remains mathematically unresolved.')
        out.append('')
    out.append('Minimum reported: '+str(R['minimum']))
    return '\n'.join(out)+'\n'



def _stored_rational_matrix(record):
    """Restore a matrix written by _json_mat without floating conversion."""
    rows=record['rows']
    M=sp.Matrix([[sp.Rational(cell) for cell in row] for row in rows])
    if list(M.shape)!=record['shape']:
        raise ValueError('Saved exact matrix has incorrect dimensions')
    return M


def _save_high_precision_sensitivity(observer, destination, digits):
    """Optional post-design numerical report, NEVER changes the pole set.

    An independent full exact algebraic check remains the responsibility of
    the already completed observer-design checker. Eigenvector sensitivity
    is estimated using high precision at the certified exact roots.
    """
    if digits is None:
        return None
    from high_precision_sensitivity_v5_13_25 import high_precision_pole_sensitivity, float64_eigenspectrum_error
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    try:
        if not all(observer['checks'].get(k) for k in (
                'sylvester_verified','input_verified','characteristic_polynomial_verified')):
            raise AssertionError('Prior exact observer checks have not passed')
        result=high_precision_pole_sensitivity(
            observer['N'],observer['poles'],digits=digits,
            verify_exact_polynomial=False)
        result['prior_exact_observer_checks']=True
        result['float64_max_pole_error']=float64_eigenspectrum_error(observer['N'],observer['poles'])
        print('[HIGH PRECISION] max log10 modal sensitivity:',
              result['max_log10_eigenvalue_condition'],
              'float64 max pole error:',result['float64_max_pole_error'],flush=True)
    except (AssertionError,ArithmeticError,OverflowError,ValueError,ZeroDivisionError) as ex:
        result={'status':'HIGH_PRECISION_DIAGNOSTIC_UNAVAILABLE',
                'reason':str(ex)[:300], 'precision_decimal_digits':digits,
                'pole_locations_optimized':False}
        print('[HIGH PRECISION] Not available:',result['reason'],flush=True)
    (destination/'high_precision_sensitivity_v5_13_25.json').write_text(
        json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def redesign_after_minimum(A,B,C,L,baseline,pole_spec,dest,attempts=400,
                           fixed_pole_conditioning_spread=None,
                           high_precision_sensitivity_digits=None,
                           coefficient_limit=2000,max_float64_error=1e-6,
                           fixed_pole_search=True,fixed_pole_search_random=0,fixed_pole_search_budget=900):
    """Second-stage pole redesign, preserving the first exact default design.

    Uses the exact Lcal from a successful, certified original run. There
    is no new minimum-order claim and no repeat of lower-order searches.
    """
    from audit_certificates_v5_13_9 import source_digest
    from observer_coordinate_scaling_v5_13_15 import max_log10_coefficient
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if baseline.get('minimum',{}).get('status')!='PROVED_MINIMUM':
        raise ValueError('The minimum observer order has NOT been certified; custom-pole redesign is deferred')
    if baseline.get('observer_status')!='EXACTLY_VERIFIED':
        raise ValueError('An exactly verified default-pole observer is required before redesign')
    if baseline.get('input_sha256')!=source_digest(A,B,C,L):
        raise ValueError('Saved observer belongs to a different input system (SHA-256 mismatch)')
    q=baseline.get('selected_order')
    if q != baseline['minimum']['q']:
        raise ValueError('Saved observer order does not equal its certified minimum')
    poles=parse_pole_list(pole_spec,q)
    Lcal=_stored_rational_matrix(baseline['Lcal'])
    if Lcal.rows!=q or Lcal[:L.rows,:]!=L:
        raise ValueError('Saved augmentation does not preserve the original L')
    if rank(sp.Matrix.vstack(C,Lcal))!=C.rows+q:
        raise ValueError('Saved [C;Lcal] lacks required row rank')
    Zker=_stored_rational_matrix(baseline['Z_kernel'])
    if C*Zker!=sp.zeros(C.rows,Zker.cols) or Lcal*Zker!=sp.zeros(q,Zker.cols):
        raise ValueError('Saved exact kernel / augmentation identity failed')
    if baseline['poles'] != [str(z) for z in default_poles(q)]:
        raise ValueError('Baseline poles differ from expected -1,-2,...,-q')
    print(f'[CUSTOM POLES] Minimum q={q} has been certified. Designing exactly for {list(map(str,poles))}',flush=True)
    ob=standard_design(A,B,C,Lcal,poles=poles,attempts=attempts)
    if not all(ob['checks'].values()):
        raise AssertionError('Custom observer exact checks failed')
    # Reaudit the original system equations, not just the affine parameterisation.
    if ob['P']*A-ob['N']*ob['P']-ob['J']*C!=sp.zeros(q,A.rows):
        raise AssertionError('Custom observer Sylvester identity failed')
    if ob['H']!=ob['P']*B:
        raise AssertionError('Custom observer input identity failed')
    if any(sp.simplify(sp.im(x))!=0 for k in ('N','J','H','E','P') for x in ob[k]):
        raise AssertionError('Custom observer is not real valued')
    fixed_pole_report = None
    if fixed_pole_conditioning_spread is not None:
        from fixed_pole_conditioning_v5_13_24 import optimise_fixed_pole_coordinates
        adjusted=optimise_fixed_pole_coordinates(A,B,C,L,Lcal,ob,
                  poles=poles,max_spread=fixed_pole_conditioning_spread)
        Lcal,ob=adjusted['Lcal'],adjusted['observer']
        fixed_pole_report=adjusted['report']
        print('[CUSTOM POLES] Fixed-pole conditioning: '+fixed_pole_report['status'],flush=True)
    score=max_log10_coefficient(Lcal,ob)
    out={'version':'V5.23','stage':'CUSTOM_POLE_REDESIGN',
         'minimum_order_proven_in_baseline':True,
         'minimum_certificate_origin':'baseline certification_manifest.json; optional independent_audit.json',
         'input_sha256':baseline['input_sha256'],'order':q,
         'default_poles':baseline['poles'],'requested_poles':[str(z) for z in poles],
         'exact_checks':ob['checks'],'max_coefficient_log10':score,
         'fixed_pole_conditioning':fixed_pole_report,
         'Lcal':_json_mat(Lcal),
         **{k:_json_mat(ob[k]) for k in ('N','J','H','E','P','K','F','G','Z')},
         'caution':'Exact equations and poles are proved, not numerical robustness or an improved coefficient optimum.'}
    # Independently screen the user's *new* specified pole set. This stage
    # never changes those poles and never asserts that sampled accuracy proves
    # general numerical robustness.
    second=dest/'custom_poles';second.mkdir(exist_ok=True)
    # V1.0: tuning at the user's poles runs under the run's deadline; when it expires the exact
    # observer at the user's poles (verified above) is kept, so the redesign is never lost.
    from stage_deadline import deadline as _deadline, StageTimeout as _StageTimeout
    _left=None if DESIGN_OPTS.get('deadline_at') is None else max(1.0,DESIGN_OPTS['deadline_at']-time.time())
    out.setdefault('bounded_coefficients',{'status':'NOT_COMPLETED','numerical_status':'NOT_VALIDATED'})
    try:
      with _deadline(_left):
        from bounded_realization_v5_15 import bounded_stage
        try:
            if coefficient_limit>0:
                bounded_report,bounded_selected=bounded_stage(A,B,C,L,Lcal,ob,
                       limit=coefficient_limit,max_float_error=max_float64_error,
                       auto_poles=False,log=lambda m: print(m,flush=True))
            else:
                bounded_report,bounded_selected={'status':'DISABLED_BY_USER',
                       'numerical_status':'NOT_VALIDATED'},None
        except Exception as exc:
            bounded_report,bounded_selected={'status':'NOT_COMPLETED',
                  'numerical_status':'NOT_VALIDATED','reason':str(exc)},None
        out['bounded_coefficients']=bounded_report
        out['bounded_numerical_status']=bounded_report.get('numerical_status','NOT_VALIDATED')
        if fixed_pole_search and coefficient_limit>0:
            tmp={'bounded_coefficients':bounded_report}
            pre=_design_standard_first(A,B,C,L,ob,coefficient_limit,max_float64_error)
            if not _pre_accepted(pre):
                _run_fixed_pole_search(tmp,A,B,C,L,poles,coefficient_limit,max_float64_error,
                                       fixed_pole_search_random,fixed_pole_search_budget)
            else:
                tmp['fixed_pole_search']={'status':'NOT_NEEDED',
                    'reason':'certified design already meets the target in standard form'}
            out['fixed_pole_search']=tmp.get('fixed_pole_search')
            out['recommended_realization']=tmp.get('recommended_realization')
            o=tmp.get('fixed_pole_selection')
            if o:
                out['fixed_pole_observer']={'form':o['form'],'poles':[str(x) for x in o['poles']],
                    **{k:_json_mat(o[k]) for k in ('N','J','H','E','C_z','P')},
                    **({'T_similarity':_json_mat(o['T'])} if o.get('T') is not None else {}),
                    'equations':'wdot=N*w+J*y+H*u; zhat=C_z*w+E*y; P*A-N*P-J*C=0; H=P*B; C_z*P+E*C=L',
                    'exact_checks':o['checks']}
            (second/'fixed_pole_search.txt').write_text(format_fixed_pole_search(tmp),encoding='utf-8')
            _run_standard_stage(tmp,A,B,C,L,Lcal,ob,coefficient_limit,max_float64_error,attempts,allow_pole_selection=False,pre=pre)
            from standard_form_v5_23 import standard_json
            out['standard_stage']=tmp['standard_stage']; out['recommended_realization']=tmp['recommended_realization']
            if tmp.get('standard_observer'): out['standard_observer']=standard_json(tmp['standard_observer'],_json_mat)
            (second/'standard_observer.txt').write_text(format_standard_observer(tmp),encoding='utf-8')
    except _StageTimeout:
        print('[CUSTOM POLES] Time limit for parameter tuning reached; keeping the exact observer at your poles',flush=True)
        out['tuning_status']='NOT_COMPLETED_TIME_LIMIT'
        for _k in ('standard_observer','standard_stage','recommended_realization','fixed_pole_observer'):
            out.pop(_k,None)
    (second/'observer_results.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    _save_high_precision_sensitivity(ob,second,high_precision_sensitivity_digits)
    report=['FODC V2.0 — SECOND-STAGE USER POLE REDESIGN',
         'Minimum order certified in default-pole run: q='+str(q),
         'Original default poles: '+str(baseline['poles']),
         'User-requested poles: '+str(out['requested_poles']),
         'All exact observer equations and characteristic polynomial: PASS',
         'Max coefficient log10: '+str(round(score,5)),
         'WARNING: Large entries / finite-precision fragility may remain.',
         'The earlier minimum-order audit belongs to the unchanged system and kernel.',
         'Observer equations: wdot=N*w+J*y+H*u, zhat=w+E*y.',
         'The first r rows estimate the required L*x.']
    for k in ('N','J','H','E'):
        report.extend(('',k+' (4-decimal display; exact JSON retained):',_decimal_matrix_table(ob[k])))
    report.extend(('', 'Exact Sylvester residual:',_matrix_table(ob['sylvester_residual']),
                   'Exact input residual:',_matrix_table(ob['input_residual'])))
    (second/'observer_parameters.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('[CUSTOM POLES] Exact real observer verified. Saved to '+str(second),flush=True)
    return out


def run():
    from display_terms_v5_23 import ScrubbedStream
    if not isinstance(sys.stdout,ScrubbedStream):
        sys.stdout=ScrubbedStream(sys.stdout)
    p=argparse.ArgumentParser(description='Functional Observer V5.13 with chart timeouts and resumable certification')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--input',type=str,help='Python file defining A, B, C, L')
    source.add_argument('--example',choices=['paper1','paper2'],help='Built-in paper examples, illustrative B=e1')
    p.add_argument('--quick',action='store_true',help='Finite witness search only, no infeasibility proof')
    p.add_argument('--hard-timeout',type=float,default=300,metavar='SEC',
                   help='Hard wall-clock limit for the ENTIRE program (default 300s)')
    p.add_argument('--full-spectrum',action='store_true',help='Analyse all orders even after minimum proved')
    p.add_argument('--known-paper2-witness',action='store_true',help='Use preverified paper2 q=4 witness')
    p.add_argument('--rational-Lcal',action='store_true',help='Use rational basis instead of optional LLL shortening')
    p.add_argument('--output-dir',default='outputs_v5_13',help='Directory for result files')
    p.add_argument('--checkpoint-dir',default='checkpoints_v5_13',help='Persistent per-chart results')
    p.add_argument('--fresh',action='store_true',help='Ignore matching checkpoint and recompute charts')
    p.add_argument('--no-chain-witness',action='store_true',help='Disable the V5.24 Krylov-chain witness pre-search')
    p.add_argument('--no-chain-decision',action='store_true',help='Disable the V5.25 chain decision procedure for the minimum order')
    p.add_argument('--no-formula',action='store_true',help='Disable the V2.0 exact minimum-order formula (use the V1.0 chain decision)')
    p.add_argument('--witness-from-partition',action='store_true',help='(experimental) Build the witness at q_min from the chain decision partition instead of searching')
    p.add_argument('--chart-timeout',type=float,default=40,metavar='SEC',help='Hard wall-clock limit per chart (default 40s)')
    p.add_argument('--run-timeout',type=float,default=300,metavar='SEC',help='Total analysis budget (default 300s)')
    p.add_argument('--heartbeat',type=float,default=10,metavar='SEC',help='Progress heartbeat interval (default 10s)')
    p.add_argument('--branch-timeout-ms',type=int,default=5000,metavar='MS',help='Timeout per Z3 query (default 5000ms)')
    p.add_argument('--max-branches',type=int,default=50,metavar='N',help='Max exact rank branches per chart')
    p.add_argument('--grid-points',type=int,default=None,metavar='N',help='Exact screening points/chart (default 0, quick: 60)')
    p.add_argument('--random-trials',type=int,default=None,metavar='N',help='Random exact screening points/chart (default 0, quick: 10)')
    p.add_argument('--orders',type=int,nargs='+',help='Restrict to specified observer orders; limits minimum proof')
    p.add_argument('--no-quotient',action='store_true',help='Diagnostic comparison: disable observable-quotient structural reduction (can be slower)')
    p.add_argument('--no-coordinate-scaling',action='store_true',help='Keep the original exact observer coordinates (can produce huge coefficients)')
    p.add_argument('--legacy-augmentation-completion',action='store_true',
                   help='Use the V5.13.22 row-completion basis; n>=25 now defaults to a compact exact rational basis')
    p.add_argument('--coordinate-balance-spread',type=int,default=None,metavar='K',
                   help='V5.13.23: exactly verified independent auxiliary-coordinate balancing; limit log10(cond(T)) to K decades (e.g. 6, 12, 180); off by default')
    p.add_argument('--high-precision-sensitivity-digits',type=int,default=None,metavar='D',
                   help='V5.13.25: optionally report high-precision exact-pole eigenvector sensitivity (40-250 digits; use 100 for q=21); no optimization')
    p.add_argument('--fixed-pole-conditioning-spread',type=int,default=None,metavar='K',
                   help='V5.13.24: optional bounded exact auxiliary-coordinate search for eigenvalue conditioning; fixed poles, no improvement guarantee; K=6 suggested')
    p.add_argument('--augmentation-trials',type=int,default=0,metavar='N',
                   help='Optional V5.13.16 random search over distinct feasible augmentation kernels; 0 disables')
    p.add_argument('--augmentation-objective',choices=['coefficients','conditioning','poles','noise','balanced','rounded-poles'],
                   default='coefficients',help='Finite heuristic objective for selecting an exact augmentation')
    p.add_argument('--augmentation-seed',type=int,default=2026,help='Reproducible augmentation kernel search seed')
    p.add_argument('--pole-trials',type=int,default=0,metavar='N',
                   help='V5.13.24: alternative exact gain solutions at the SAME fixed prescribed poles per kernel; never changes pole locations; 0 disables')
    p.add_argument('--pole-kernels',type=int,default=3,metavar='K',
                   help='Number of distinct feasible kernels used for pole-gain optimization (default 3)')
    p.add_argument('--local-refine-evals',type=int,default=0,metavar='N',
                   help='V5.13.18: maximum exact tests for continuous-proposal, rational local kernel refinement; 0 disables')
    p.add_argument('--local-refine-directions',type=int,default=4,metavar='K',
                   help='Number of rank-one augmentation-kernel search directions (default 4)')
    p.add_argument('--local-refine-radius',type=float,default=1.,metavar='R',
                   help='Local rational-parameter search radius (default 1.0)')
    p.add_argument('--joint-refine-evals',type=int,default=0,metavar='N',
                   help='V5.13.21: maximum exact tests of multidimensional rational kernel proposals; 0 disables')
    p.add_argument('--joint-refine-dimensions',type=int,default=2,metavar='K',
                   help='V5.13.21: simultaneous parameter dimensions (default 2)')
    p.add_argument('--joint-refine-radius',type=float,default=1.0,metavar='R',
                   help='V5.13.21: bound on each joint kernel parameter')
    p.add_argument('--certify-noise-bound',action='store_true',
                   help='Certify full-band measurement-noise gain: exact Hamiltonian/Sturm interval for q<=10, Lyapunov fallback otherwise')
    p.add_argument('--noise-bound-method',choices=['auto','hamiltonian','lyapunov'],default='auto',
                   help='Full-band certificate method; auto uses Hamiltonian for q<=10, exact Lyapunov otherwise')
    p.add_argument('--noise-bound-decimals',type=int,default=4,metavar='N',
                   help='Decimal-rational precision of H-infinity interval, between 1 and 8 (default 4)')
    p.add_argument('--certified-noise-selection',type=int,default=0,metavar='K',
                   help='V5.13.21: choose smallest independently certified H-infinity upper bound among K exact designs; 0 disables (recommend 2-3, q<=10)')
    p.add_argument('--certified-noise-refine-decimals',type=int,default=0,metavar='N',
                   help='Optionally refine overlapping exact norm intervals to N decimals (0 disables; N > noise-bound-decimals)')
    p.add_argument('--noise-certify-alternatives',type=int,default=0,metavar='K',
                   help='Also certify up to K distinct joint-design alternatives by exact Hamiltonian method (default 0)')
    p.add_argument('--noise-method',choices=['sampled','adaptive'],default='sampled',
                   help='V5.13.21: adaptive refinement of frequency peaks (estimated, not certified H-infinity)')
    p.add_argument('--noise-grid',type=int,default=41,metavar='N',
                   help='Number of positive frequencies in sampled noise transfer gain (default 41)')
    p.add_argument('--poles',type=str,default=None,metavar='LIST',
                   help='Second-stage poles after certified default-pole design (e.g. --poles=-1+2j,-1-2j); exactly q entries')
    p.add_argument('--no-pole-prompt',action='store_true',
                   help='Do not prompt interactively after the first certified default design')
    p.add_argument('--redesign-from',default=None,metavar='JSON',
                   help=argparse.SUPPRESS)
    p.add_argument('--no-design',action='store_true',help='Skip construction of N,J,H,E; certification only')
    p.add_argument('--coefficient-limit',type=float,default=2000,metavar='X',
                   help='V5.15: seek exact realizations with max|N|,|J|,|H|,|E| < X (default 2000; 0 disables)')
    p.add_argument('--auto-poles',action='store_true',
                   help='DEPRECATED in V5.15: prohibited because pole changes require explicit user choice')
    p.add_argument('--auto-poles-budget',type=float,default=300,metavar='SEC',
                   help='V5.15: wall-clock budget for the --auto-poles search (default 300 s)')
    p.add_argument('--no-fixed-pole-search',action='store_true',
                   help='V5.16: skip the search over distinct admissible kernels/gains at the certified order and fixed poles')
    p.add_argument('--fixed-pole-search-random',type=int,default=0,metavar='K',
                   help='V5.16: add K random assignments of modes to functional rows (same poles) to the search (default 0)')
    p.add_argument('--fixed-pole-search-budget',type=float,default=900,metavar='SEC',
                   help='V5.16: wall-clock budget for the fixed-pole search (default 900 s)')
    p.add_argument('--tight-search-budget',type=float,default=600,metavar='SEC',
                   help='V5.17: budget for the tight r>=2 rational-curve search when V5.16 accepts nothing (0 disables; default 600 s)')
    p.add_argument('--no-balanced-realization',action='store_true',
                   help='V5.18: do not try exact rational near-balanced realizations for float64-rejected candidates')
    p.add_argument('--no-optimize-poles',action='store_true',
                   help='V5.23: keep the requested/default poles even if no standard form meets the limit')
    p.add_argument('--optimize-poles',action='store_true',
                   help='V5.22 OPT-IN: allow the program to change the poles (certified order unchanged) to bring '
                        'max|N|,|J|,|H|,|E| below --coefficient-limit; every change is reported')
    p.add_argument('--pole-objective',choices=('least-change','minimize'),default='least-change',
                   help='V5.22: least-change = slow the poles only as far as needed (default); '
                        'minimize = smallest max|N,J,H,E| within the allowed region')
    p.add_argument('--min-pole-decay',default='1/8',metavar='A',
                   help='V5.22: every optimized pole must satisfy |Re(pole)| >= A (default 1/8; observer speed floor)')
    p.add_argument('--pole-search-budget',type=float,default=1800,metavar='SEC',
                   help='V5.22: wall-clock budget for the pole optimization (default 1800 s)')
    p.add_argument('--tight-search-random',type=int,default=12,metavar='K',
                   help='V5.17: random pole partitions in the tight search (default 12)')
    p.add_argument('--max-float64-error',type=float,default=1e-6,metavar='EPS',
                   help='V5.15: a bounded realization is accepted only if its float64 transfer function matches the exact one to relative error EPS (default 1e-6)')
    p.add_argument('--audit-certificates',action='store_true',
                   help='Run separate exact Smith-form/structural audit after producing a certificate manifest (can be slower)')
    args=p.parse_args()
    TIGHT_OPTS.update(budget=args.tight_search_budget,random=args.tight_search_random)
    CHAIN_OPTS.update(enabled=not args.no_chain_witness,decision=not args.no_chain_decision,formula=not args.no_formula,witness_from_partition=args.witness_from_partition)
    POLE_OPTS.update(enabled=not args.no_optimize_poles,objective=args.pole_objective,min_decay=args.min_pole_decay,budget=args.pole_search_budget)
    REALIZATION_OPTS.update(balance=not args.no_balanced_realization)
    if args.auto_poles:
        p.error('--auto-poles is disabled in V5.15: pole locations are user specifications. '
                'Use --poles=LIST after minimum-order certification for a new, explicit design.')
    if not (math.isfinite(args.coefficient_limit) and args.coefficient_limit>=0):
        p.error('--coefficient-limit must be finite and nonnegative')
    if not (math.isfinite(args.max_float64_error) and args.max_float64_error>=0):
        p.error('--max-float64-error must be finite and nonnegative')
    for name in ('chart_timeout','run_timeout','heartbeat','hard_timeout'):
        if getattr(args,name)<=0:p.error('--'+name.replace('_','-')+' must be positive')
    if args.max_branches<=0 or args.branch_timeout_ms<=0:p.error('branch limits/timeouts must be positive')
    if args.grid_points is not None and args.grid_points<0:p.error('--grid-points must be nonnegative')
    if args.random_trials is not None and args.random_trials<0:p.error('--random-trials must be nonnegative')
    if args.augmentation_trials<0:p.error('--augmentation-trials must be nonnegative')
    if args.coordinate_balance_spread is not None and not 0<=args.coordinate_balance_spread<=2000:
        p.error('--coordinate-balance-spread must be between 0 and 2000')
    if args.coordinate_balance_spread is not None and args.no_coordinate_scaling:
        p.error('--coordinate-balance-spread is incompatible with --no-coordinate-scaling')
    if args.high_precision_sensitivity_digits is not None and not 40<=args.high_precision_sensitivity_digits<=250:
        p.error('--high-precision-sensitivity-digits must be 40..250')
    if args.fixed_pole_conditioning_spread is not None:
        if not 0<=args.fixed_pole_conditioning_spread<=12:
            p.error('--fixed-pole-conditioning-spread must be between 0 and 12')
        if args.no_coordinate_scaling or args.coordinate_balance_spread is not None:
            p.error('--fixed-pole-conditioning-spread cannot be combined with --no-coordinate-scaling or --coordinate-balance-spread')
    if args.pole_trials<0:p.error('--pole-trials must be nonnegative')
    if args.pole_kernels<=0:p.error('--pole-kernels must be positive')
    if args.noise_grid<4:p.error('--noise-grid must be at least 4')
    if not 1<=args.noise_bound_decimals<=8:p.error('--noise-bound-decimals must be 1..8')
    if args.noise_certify_alternatives<0:p.error('--noise-certify-alternatives must be nonnegative')
    if args.certified_noise_selection<0:p.error('--certified-noise-selection must be nonnegative')
    if args.certified_noise_refine_decimals and not (args.noise_bound_decimals<args.certified_noise_refine_decimals<=8):
        p.error('--certified-noise-refine-decimals must exceed --noise-bound-decimals and be <=8')
    if args.joint_refine_evals<0:p.error('--joint-refine-evals must be nonnegative')
    if args.joint_refine_dimensions<2:p.error('--joint-refine-dimensions must be at least two')
    if not (math.isfinite(args.joint_refine_radius) and args.joint_refine_radius>0):
        p.error('--joint-refine-radius must be finite and positive')
    if args.local_refine_evals<0:p.error('--local-refine-evals must be nonnegative')
    if args.local_refine_directions<1:p.error('--local-refine-directions must be positive')
    if not (math.isfinite(args.local_refine_radius) and args.local_refine_radius>0):
        p.error('--local-refine-radius must be finite and positive')
    if args.input:
        A,B,C,L=load_system(args.input)
        if args.known_paper2_witness:p.error('--known-paper2-witness requires --example paper2')
    else:
        A,C,L=paper1_example() if args.example=='paper1' else paper2_example()
        B=sp.eye(A.rows,1)
        print('NOTICE: B=e1 is ILLUSTRATIVE; replace with your actual input matrix.',flush=True)
        if args.known_paper2_witness and args.example!='paper2':
            p.error('--known-paper2-witness requires --example paper2')
    if args.redesign_from is not None:
        if not args.poles:
            p.error('--redesign-from requires --poles')
        saved_path=Path(args.redesign_from).expanduser()
        baseline=json.loads(saved_path.read_text(encoding='utf-8'))
        try:
            from display_terms_v5_23 import scrub_text_files
            out=redesign_after_minimum(A,B,C,L,baseline,args.poles,
                                          saved_path.parent,attempts=400,
                                          fixed_pole_conditioning_spread=args.fixed_pole_conditioning_spread,
                                          high_precision_sensitivity_digits=args.high_precision_sensitivity_digits,
                                          coefficient_limit=args.coefficient_limit,
                                          max_float64_error=args.max_float64_error,
                                          fixed_pole_search=not args.no_fixed_pole_search,
                                          fixed_pole_search_random=args.fixed_pole_search_random,
                                          fixed_pole_search_budget=args.fixed_pole_search_budget)
            scrub_text_files(saved_path.parent)
            return out
        except (PoleSpecificationError,PoleAssignmentError,ValueError) as ex:
            p.error(str(ex))
    known={4:q4_exact_witness()} if args.known_paper2_witness else None
    grid=args.grid_points if args.grid_points is not None else (60 if args.quick else 0)
    trials=args.random_trials if args.random_trials is not None else (10 if args.quick else 0)
    try:
        R=analyse_and_design(A,B,C,L,quick=args.quick,full_spectrum=args.full_spectrum,
               known_witnesses=known,short_rows=not args.rational_Lcal,
               checkpoint_dir=args.checkpoint_dir,fresh=args.fresh,
               chart_seconds=args.chart_timeout,run_seconds=args.run_timeout,
               heartbeat_seconds=args.heartbeat,branch_timeout_ms=args.branch_timeout_ms,
               maxbranches=args.max_branches,grid_points=grid,search_trials=trials,
               orders_requested=args.orders,no_design=args.no_design,quotient_enabled=not args.no_quotient,
               coordinate_scaling=not args.no_coordinate_scaling,
               coordinate_balance_spread=args.coordinate_balance_spread,
               fixed_pole_conditioning_spread=args.fixed_pole_conditioning_spread,
               legacy_augmentation_completion=args.legacy_augmentation_completion,
               augmentation_trials=args.augmentation_trials,
               augmentation_objective=args.augmentation_objective,
               augmentation_seed=args.augmentation_seed,pole_trials=args.pole_trials,
               pole_kernels=args.pole_kernels,noise_grid=args.noise_grid,
               local_refine_evals=args.local_refine_evals,
               local_refine_directions=args.local_refine_directions,
               local_refine_radius=args.local_refine_radius,
               joint_refine_evals=args.joint_refine_evals,
               joint_refine_dimensions=args.joint_refine_dimensions,
               joint_refine_radius=args.joint_refine_radius,noise_method=args.noise_method,
               certified_noise_selection=args.certified_noise_selection,
               certified_noise_refine_decimals=args.certified_noise_refine_decimals,
               noise_bound_decimals=args.noise_bound_decimals,
               coefficient_limit=args.coefficient_limit,auto_poles=args.auto_poles,
               max_float64_error=args.max_float64_error,auto_poles_budget=args.auto_poles_budget,
               fixed_pole_search=not args.no_fixed_pole_search,fixed_pole_search_random=args.fixed_pole_search_random,
               fixed_pole_search_budget=args.fixed_pole_search_budget)
    except KeyboardInterrupt:
        print('\nStopped safely. Resume by running the SAME command (without --fresh).',flush=True)
        return None
    report=format_report(R,A,B,C,L)
    dest=Path(args.output_dir).expanduser()
    dest.mkdir(parents=True,exist_ok=True)
    from audit_certificates_v5_13_9 import source_digest
    R['input_sha256']=source_digest(A,B,C,L)
    (dest/'observer_report.txt').write_text(report,encoding='utf-8')
    (dest/'observer_parameters.txt').write_text(format_observer_parameters(R),encoding='utf-8')
    (dest/'observer_results.json').write_text(json.dumps(_report_json(R),indent=2),encoding='utf-8')
    if R.get('fixed_pole_search') is not None:
        (dest/'fixed_pole_search.txt').write_text(format_fixed_pole_search(R),encoding='utf-8')
    if R.get('pole_optimization') is not None:
        (dest/'pole_optimized_observer_v5_22.txt').write_text(format_pole_optimization(R),encoding='utf-8')
    if R.get('standard_stage') is not None:
        (dest/'standard_observer.txt').write_text(format_standard_observer(R),encoding='utf-8')
    if R.get('bounded_coefficients') is not None:
        (dest/'bounded_observer.txt').write_text(format_bounded_observer(R),encoding='utf-8')
    if R.get('observer_status')=='EXACTLY_VERIFIED':
        _save_high_precision_sensitivity(R['standard'],dest,args.high_precision_sensitivity_digits)
    (dest/'order_diagnostics.txt').write_text(format_certification_diagnostics(R),encoding='utf-8')
    if R.get('joint_optimization'):
        import csv
        if R['joint_optimization'].get('local_refinement',{}).get('enabled'):
            (dest/'local_refinement_summary.json').write_text(
                json.dumps(R['joint_optimization']['local_refinement'],indent=2,allow_nan=False)+'\n',
                encoding='utf-8')
        if R['joint_optimization'].get('multidimensional_refinement',{}).get('enabled'):
            (dest/'multidimensional_refinement_summary.json').write_text(
               json.dumps(R['joint_optimization']['multidimensional_refinement'],indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (dest/'joint_optimization_results.json').write_text(
            json.dumps(R['joint_optimization'],indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (dest/'joint_observer_alternatives.json').write_text(
            json.dumps(R['joint_alternatives'],indent=2,allow_nan=False)+'\n',encoding='utf-8')
        with (dest/'joint_candidate_metrics.csv').open('w',newline='') as f:
            cols=['id','source','max_coefficient_log10','float64_eigenvector_condition',
                  'float64_max_pole_error','noise_sampled_peak_gain','noise_estimated_peak_gain','rounded_N_max_pole_error','balanced_score']
            writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
            for rr in R['joint_optimization']['candidates']:
                writer.writerow({k:(rr['metrics'].get(k) if k in rr['metrics'] else rr.get(k)) for k in cols})
    if R.get('certified_noise_selection'):
        cert_report=R['certified_noise_selection']
        (dest/'certified_noise_selection.json').write_text(
            json.dumps(cert_report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        if cert_report.get('certified_count',0):
            from certified_noise_selection_v5_13_21 import audit_certified_noise_selection
            if not audit_certified_noise_selection(cert_report,L.rows):
                raise AssertionError('Saved certified H-infinity selection failed re-audit')
    if (args.certify_noise_bound or args.certified_noise_selection) and R.get('standard') is not None:
        from noise_bound_v5_13_19 import exact_lyapunov_noise_bound
        from noise_hinf_certificate_v5_13_20 import certify_hinf_interval, audit_hinf_interval
        ob=R['standard'];q=ob['N'].rows
        method=args.noise_bound_method
        if method=='auto':method='hamiltonian' if q<=10 else 'lyapunov'
        print(f'[NOISE] Full-frequency certificate method: {method}; observer order q={q}',flush=True)
        try:
            if method=='hamiltonian':
                initial=None
                if R.get('augmentation_optimization'):
                    initial=R['augmentation_optimization'].get('selected_metrics',{}).get('noise_estimated_peak_gain')
                selection=R.get('certified_noise_selection',{})
                if (selection.get('certified_count',0)>0 and
                    selection.get('selected_certificate') is not None):
                    bound=selection['selected_certificate']
                    print('[NOISE] Reusing independently audited selected-candidate interval.',flush=True)
                else:
                    bound=certify_hinf_interval(ob,L.rows,initial_estimate=initial,
                                                decimal_places=args.noise_bound_decimals)
                if not audit_hinf_interval(ob,L.rows,bound):
                    raise AssertionError('H-infinity interval failed independent recomputation')
                (dest/'noise_hinf_interval_certificate.json').write_text(
                   json.dumps(bound,indent=2,allow_nan=False)+'\n',encoding='utf-8')
                print(f"[NOISE] CERTIFIED ||G||_Hinf in [{bound['lower_bound_approx']}, "
                      f"{bound['upper_bound_approx']}) across ALL frequencies",flush=True)
                with (dest/'observer_report.txt').open('a',encoding='utf-8') as fp:
                    fp.write('\nCERTIFIED FULL-FREQUENCY H-INFINITY INTERVAL: '
                             f"[{bound['lower_bound_exact']}, {bound['upper_bound_exact']})\n"
                             'Exact Hamiltonian/Sturm polynomial certificate: noise_hinf_interval_certificate.json\n')
            else:
                bound=exact_lyapunov_noise_bound(ob,L.rows)
                (dest/'noise_upper_bound_certificate.json').write_text(
                    json.dumps(bound,indent=2,allow_nan=False)+'\n',encoding='utf-8')
                print('[NOISE] Exact Lyapunov full-frequency upper bound (conservative):',
                      bound['upper_bound_approx'],flush=True)
                with (dest/'observer_report.txt').open('a',encoding='utf-8') as fp:
                    fp.write('\nEXACT FULL-FREQUENCY NOISE UPPER BOUND (conservative): '
                             +str(bound['upper_bound_approx'])+'\n'
                             +'Exact radical expression: '+bound['upper_bound_exact']+'\n')
            if args.noise_certify_alternatives and method=='hamiltonian' and R.get('joint_alternatives'):
                import csv
                from audit_certificates_v5_13_9 import mat
                records=[];used=set()
                for name,entry in sorted(R['joint_alternatives'].items(),
                          key=lambda pair:pair[1]['metrics'].get('noise_estimated_peak_gain') or float('inf')):
                    key=entry['id']
                    if key in used:continue
                    used.add(key)
                    if len(used)>args.noise_certify_alternatives:break
                    alternative={k:mat(entry[k]) for k in ('N','J','E')}
                    cc=certify_hinf_interval(alternative,L.rows,
                        initial_estimate=entry['metrics'].get('noise_estimated_peak_gain'),
                        decimal_places=args.noise_bound_decimals)
                    if not audit_hinf_interval(alternative,L.rows,cc):
                        raise AssertionError('Alternative H-infinity audit failed')
                    records.append({'name':name,'candidate_id':key,
                      'lower_exact':cc['lower_bound_exact'],'upper_exact':cc['upper_bound_exact'],
                      'lower':cc['lower_bound_approx'],'upper':cc['upper_bound_approx'],
                      'adaptive_estimate':entry['metrics'].get('noise_estimated_peak_gain')})
                with (dest/'noise_certified_alternatives.csv').open('w',newline='') as f:
                    if records:
                        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
                print(f'[NOISE] Certified {len(records)} exact joint-design alternatives.',flush=True)
        except (ValueError,ArithmeticError,AssertionError,sp.PolynomialError) as exc:
            print('[NOISE] Full-frequency bound NOT CERTIFIED:',str(exc),flush=True)
            (dest/'noise_upper_bound_notice.txt').write_text(
                'NOISE BOUND NOT CERTIFIED: '+str(exc)+'\n',encoding='utf-8')
    if R['functional_observable']:
        from audit_certificates_v5_13_9 import make_manifest
        manifest=make_manifest(A,B,C,L,R)
        (dest/'certification_manifest.json').write_text(
            json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        if args.audit_certificates:
            from audit_certificates_v5_13_9 import audit
            print('[AUDIT] Starting independent exact certificate audit...',flush=True)
            audit_result=audit(A,B,C,L,manifest)
            (dest/'independent_audit.json').write_text(json.dumps(audit_result,indent=2)+'\n',encoding='utf-8')
            for ar in audit_result['orders']:
                print(f"[AUDIT] q={ar['q']}: {ar['status']} ({ar['reported']})",flush=True)
            print(f"[AUDIT] independent minimum check: {audit_result['minimum']['status']}",flush=True)

    custom_issue=False
    if args.poles is not None:
        try:
            custom=redesign_after_minimum(A,B,C,L,_report_json(R),args.poles,dest,
                          fixed_pole_conditioning_spread=args.fixed_pole_conditioning_spread,
                                          high_precision_sensitivity_digits=args.high_precision_sensitivity_digits,
                                          coefficient_limit=args.coefficient_limit,
                                          max_float64_error=args.max_float64_error,
                                          fixed_pole_search=not args.no_fixed_pole_search,
                                          fixed_pole_search_random=args.fixed_pole_search_random,
                                          fixed_pole_search_budget=args.fixed_pole_search_budget)
            print('[CUSTOM POLES] Requested: '+str(custom['requested_poles']),flush=True)
            (dest/'custom_pole_notice.txt').unlink(missing_ok=True)
        except (PoleSpecificationError,PoleAssignmentError,ValueError) as ex:
            custom_issue=True
            print('[CUSTOM POLES] Design NOT completed: '+str(ex),flush=True)
            (dest/'custom_pole_notice.txt').write_text(str(ex)+'\n',encoding='utf-8')
    from display_terms_v5_23 import scrub_text_files
    scrub_text_files(dest)
    print('\n'+report,flush=True)
    print('\n'+format_observer_parameters(R),flush=True)
    print(f'Files written: {dest}/observer_report.txt, {dest}/observer_results.json, '
          f'{dest}/observer_parameters.txt, {dest}/order_diagnostics.txt'
          + (f', {dest}/certification_manifest.json' if R['functional_observable'] else ''),flush=True)
    return 2 if custom_issue else R


def _watchdog_main():
    """macOS/Linux parent watchdog bounding ALL phases, even native SymPy calls.

    A fresh process group prevents orphaned chart workers from continuing
    after the top-level job has reached its time budget. This is a resource
    limit, never a mathematical infeasibility certificate.
    """
    if '--internal-worker' in sys.argv:
        sys.argv.remove('--internal-worker')
        result=run()
        return result if isinstance(result,int) else 0
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument('--hard-timeout',type=float,default=300)
    pre.add_argument('--output-dir',default='outputs_v5_13')
    options,_=pre.parse_known_args()
    if options.hard_timeout<=0:
        pre.error('--hard-timeout must be positive')
    if os.name!='posix':
        result=run()
        return result if isinstance(result,int) else 0
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--internal-worker',*sys.argv[1:]]
    proc=subprocess.Popen(command,start_new_session=True)
    started=time.monotonic()
    try:
        while proc.poll() is None:
            remaining=options.hard_timeout-(time.monotonic()-started)
            if remaining<=0:
                raise subprocess.TimeoutExpired(command,options.hard_timeout)
            try:
                proc.wait(timeout=min(10., remaining))
            except subprocess.TimeoutExpired:
                elapsed=time.monotonic()-started
                if elapsed < options.hard_timeout:
                    print(f'[WATCHDOG] {elapsed:.0f}s elapsed; full-run '
                          f'limit {options.hard_timeout:g}s. '
                          'Preprocessing/design may still be computing.',flush=True)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            proc.wait()
        message=(f'[HARD RESOURCE LIMIT] Full-run wall clock reached '
                 f'{options.hard_timeout:g}s (including preprocessing, structural '
                 'checks, charts and observer design). No infeasibility conclusion '
                 'is implied. Completed chart checkpoints remain saved.')
        print('\n'+message,flush=True)
        try:
            destination=Path(options.output_dir).expanduser()
            destination.mkdir(parents=True,exist_ok=True)
            (destination/'resource_limit_notice.txt').write_text(
                message+'\nPrevious report files, if any, may belong to an earlier run.\n',
                encoding='utf-8')
        except OSError:
            pass
        return 124
    except KeyboardInterrupt:
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        print('\n[INTERRUPTED] Stopped the entire process group. '
              'Saved chart checkpoints can be resumed.',flush=True)
        return 130
    # User input is deliberately handled only AFTER the watchdog's first
    # exact default design has finished. Thinking time is not timeout time.
    if proc.returncode==0 and sys.stdin.isatty() and ('--no-pole-prompt' not in sys.argv) and not any(
            x=='--poles' or x.startswith('--poles=') or x=='--redesign-from' or x.startswith('--redesign-from=')
            for x in sys.argv):
        data_path=Path(options.output_dir).expanduser()/'observer_results.json'
        try:
            baseline=json.loads(data_path.read_text(encoding='utf-8'))
            if baseline.get('minimum',{}).get('status')=='PROVED_MINIMUM' and baseline.get('observer_status')=='EXACTLY_VERIFIED':
                q=baseline['minimum']['q']
                print('\n[POLES] Minimum observer order CERTIFIED: q='+str(q)+'.',flush=True)
                rdp=baseline.get('run_default_poles')
                if rdp and (baseline.get('standard_stage') or {}).get('poles_changed'):
                    print('[POLES] Default poles SELECTED BY THE PROGRAM for this run (standard form, '
                          f"max|N,J,H,E| = {baseline['standard_observer']['max_abs_NJHE']:.4g}):",flush=True)
                    print('[POLES]   '+', '.join(rdp),flush=True)
                else:
                    print('[POLES] The default poles -1,-2,...,-q have already been exactly verified.',flush=True)
                spec=input(f'[POLES] Enter {q} different poles separated by commas (Enter keeps defaults): ').strip()
                if spec:
                    try:parse_pole_list(spec,q)
                    except PoleSpecificationError as ex:
                        print('[POLES] Invalid pole list: '+str(ex),flush=True)
                        return 2
                    # Do not redo the minimum-order search. Replay only the
                    # exact second-stage observer synthesis with a fresh limit.
                    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--internal-worker',
                             *sys.argv[1:],'--no-pole-prompt','--redesign-from',str(data_path),
                             '--poles='+spec]
                    # The redesign is a new process with its own hard timeout.
                    try:
                        new=subprocess.run(command,timeout=options.hard_timeout,
                                           start_new_session=True)
                        return new.returncode
                    except subprocess.TimeoutExpired:
                        print('[CUSTOM POLES] Resource limit; default certified design is preserved. '
                              'No claim of pole non-assignability.',flush=True)
                        return 124
            elif baseline.get('minimum',{}).get('status')!='PROVED_MINIMUM':
                print('[POLES] Minimum order is not yet certified; no custom-pole prompt.',flush=True)
        except (OSError,ValueError,EOFError,KeyboardInterrupt) as ex:
            print('[POLES] Interactive redesign cancelled or unavailable: '+str(ex),flush=True)
    return proc.returncode


if __name__=='__main__':
    sys.exit(_watchdog_main())
