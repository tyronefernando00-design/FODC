"""End-to-end smoke tests for V5.13.7; uses actual subprocesses (macOS spawn-safe)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'run_observer_design_v5_13.py'
sys.path.insert(0,str(ROOT))


def execute(inp,options,work):
    out=work/'output'
    ck=work/'checkpoints'
    cmd=[sys.executable,str(RUN),'--input',str(ROOT/inp),
         '--output-dir',str(out),'--checkpoint-dir',str(ck)]+options
    ret=subprocess.run(cmd,cwd=str(ROOT),capture_output=True,text=True,timeout=100)
    if ret.returncode:
        raise AssertionError(f'Command failed: {cmd}\n{ret.stdout[-3500:]}\n{ret.stderr[-3500:]}')
    return ret.stdout,json.loads((out/'observer_results.json').read_text())


def run():
    with tempfile.TemporaryDirectory(prefix='observer_v513_test_') as tmp:
        root=Path(tmp)
        _,result=execute('three_state_demo.py',['--run-timeout','25','--chart-timeout','10'],root/'small')
        assert result['functional_observable'] is True
        assert result['functional_observability']['criterion'] == 'rank([O_C; O_L]) == rank(O_C)'
        assert result['minimum']['status']=='PROVED_MINIMUM'
        assert result['minimum']['q']==2
        assert result['observer_status']=='EXACTLY_VERIFIED'
        assert all(result['checks'].values())
        print('PASS: 3-state exact design and Sylvester verification')

        common=['--run-timeout','30','--chart-timeout','12','--heartbeat','2']
        first,r1=execute('test_tiny_chain.py',common,root/'chain')
        assert r1['minimum']['status']=='PROVED_MINIMUM' and r1['minimum']['q']==3
        assert r1['observer_status']=='EXACTLY_VERIFIED'
        assert all(r1['checks'].values())
        second,r2=execute('test_tiny_chain.py',common,root/'chain')
        assert r2['minimum']['status']=='PROVED_MINIMUM'
        assert 'STRUCTURAL CERTIFICATE' in second
        print('PASS: 4-state exact single-output theorem and design')

        first,r3=execute('previous_8state_example.py',
            ['--run-timeout','3','--chart-timeout','1',
             '--heartbeat','0.5','--branch-timeout-ms','500','--max-branches','3',
             '--no-design'],root/'random')
        assert r3['functional_observable'] is True
        assert r3['minimum']['status']=='PROVED_MINIMUM'
        assert r3['minimum']['q']==7
        assert [x['status'] for x in r3['order_statuses']]==[
            'PROVED_INFEASIBLE','PROVED_INFEASIBLE','PROVED_FEASIBLE']
        assert first.count('STRUCTURAL CERTIFICATE')==2
        print('PASS: user-uploaded 8-state q5/q6 infeasibility theorem, q7 feasible')

        # The user's dense 10-state example used to hit RESOURCE_LIMIT at q=4..7.
        # Exact dimension/rank obstructions now rule out q=4/5, and a small
        # K-first exact witness proves q=6 with explicit observer parameters.
        # (chain pre-search disabled so that the engine's own structural witness path is tested)
        log,ten=execute('random_10state_example.py',
            ['--run-timeout','30','--chart-timeout','5','--no-chain-witness','--no-formula','--no-chain-decision'],root/'tenstate')
        assert ten['functional_observable'] is True
        assert ten['q0']==4
        assert ten['minimum']['status']=='PROVED_MINIMUM' and ten['minimum']['q']==6
        assert [row['status'] for row in ten['order_statuses']] == [
            'PROVED_INFEASIBLE','PROVED_INFEASIBLE','PROVED_FEASIBLE']
        assert ten['observer_status']=='EXACTLY_VERIFIED' and all(ten['checks'].values())
        assert log.count('[STRUCTURAL CERTIFICATE]')==2
        assert '[EXACT STRUCTURAL WITNESS]' in log
        print('PASS: user 10-state q4,q5 infeasible; q6 feasible with exact N,J,H,E')
        # same system with the V5.24 chain pre-search (default): identical certified result
        log2,ten2=execute('random_10state_example.py',
            ['--run-timeout','30','--chart-timeout','5','--no-formula'],root/'tenstate_chain')
        assert ten2['minimum']['status']=='PROVED_MINIMUM' and ten2['minimum']['q']==6
        assert '[CHAIN WITNESS] exact Krylov-chain witness at q=6' in log2
        assert ten2['observer_status']=='EXACTLY_VERIFIED' and all(ten2['checks'].values())
        print('PASS: chain witness pre-search gives the same certified minimum q=6')
        # same system with the V2.0 exact minimum-order formula (default)
        log3,ten3=execute('random_10state_example.py',
            ['--run-timeout','30','--chart-timeout','5','--no-chain-decision'],root/'tenstate_formula')
        assert ten3['minimum']['status']=='PROVED_MINIMUM' and ten3['minimum']['q']==6
        assert '[MINIMUM-ORDER FORMULA] q_min = n0 - p - sum(b)' in log3
        assert ten3['observer_status']=='EXACTLY_VERIFIED' and all(ten3['checks'].values())
        assert ten3['audit']['status']=='PASS' if isinstance(ten3.get('audit'),dict) else True
        print('PASS: exact minimum-order formula gives the same certified minimum q=6')

        # Two pure 3-state integrator chains (n=6, p=2, r=1): the generic random-system
        # formula predicts 3, but q_min = 2; the proved chain lower bound gives exactly 2.
        tlog,two=execute('two_chain_6state_example.py',['--run-timeout','30','--no-formula'],root/'twochain')
        assert two['minimum']['status']=='PROVED_MINIMUM' and two['minimum']['q']==2
        assert two['observer_status']=='EXACTLY_VERIFIED' and all(two['checks'].values())
        assert '[CHAIN DECISION] minimum order q=2' in tlog
        from chain_decision_modp_v5_25 import decide_qmin
        import runpy as _rp
        _d=_rp.run_path(str(ROOT/'two_chain_6state_example.py'))
        _r=decide_qmin(_d['A'],_d['C'],_d['L'],q_lo=0)
        assert _r['q_min']==2 and all(o['exact'] for o in _r['orders'].values() if not o['feasible'])
        print('PASS: two-chain 6-state example, q_min = q_LB = 2')
        flog,ftwo=execute('two_chain_6state_example.py',['--run-timeout','30','--no-chain-decision'],root/'twochain_formula')
        assert ftwo['minimum']['status']=='PROVED_MINIMUM' and ftwo['minimum']['q']==2
        assert ftwo['observer_status']=='EXACTLY_VERIFIED' and all(ftwo['checks'].values())
        assert ftwo['lower_bound']['q_LB']==2 and ftwo['lower_bound']['profile']==[2]
        print('PASS: two-chain 6-state example with the formula, q_min = q_LB = 2')

        # A negative triple must stop BEFORE any expensive certification.
        negative_log,bad=execute('test_nonfunctional.py',[],root/'nonfunctional')
        assert 'rank([O_C;O_L])' in negative_log
        assert bad['functional_observable'] is False
        assert bad['functional_observability']['rank_observability']==1
        assert bad['functional_observability']['rank_augmented']==2
        assert bad['order_statuses']==[] and bad['minimum']['status']=='NOT_ATTEMPTED'
        assert bad['observer_status']=='NOT_ATTEMPTED_FUNCTIONAL_UNOBSERVABILITY'
        assert '[STOP]' in negative_log and '[ORDER]' not in negative_log
        assert bad['functional_observability']['counterexample_v']
        print('PASS: non-functionally-observable triple stops early and saves the exact rank witness')

        # Full state observability is not necessary for functional observability.
        partial_log,partial=execute('test_functional_not_state.py',
            ['--no-design','--run-timeout','15','--chart-timeout','4'],root/'partial')
        assert partial['functional_observable'] is True
        assert partial['functional_observability']['state_observable'] is False
        assert partial['functional_observability']['rank_observability']==3
        assert partial['functional_observability']['rank_augmented']==3
        assert '[FUNCTIONAL OBSERVABILITY] YES' in partial_log
        assert 'rank([O_C;O_L]) = 3' in partial_log
        print('PASS: functionally observable but not state-observable system is allowed')

        _,r4=execute('three_state_demo.py',['--quick','--no-design','--run-timeout','10','--chart-timeout','2'],root/'quick')
        assert r4['minimum']['status'] in ('FEASIBLE_UPPER_BOUND','PROVED_MINIMUM')
        print('PASS: quick-search mode unchanged')
    test_generic_nu_reaches_zero()
    test_formula_paper_examples()
    print('ALL FODC SOLVER TESTS PASSED')


def test_formula_paper_examples():
    """V2.0: the exact minimum-order formula on the examples of the paper (Section IX), with an
    independent recheck of each certificate."""
    import sympy as sp
    from min_order_formula_v2 import minimum_order, recheck_certificate
    def e(i,n):
        v=sp.zeros(1,n); v[i-1]=1; return v
    def shift(n,maps):
        A=sp.zeros(n,n)
        for j,i in maps.items(): A[i-1,j-1]=1
        return A
    A=sp.Matrix([[0,1,0,1,0,0,0,0],[0,-1,1,0,0,0,0,-1],[1,0,-1,1,0,0,1,-1],[-1,-1,0,-2,0,0,0,0],
                 [0,0,0,0,-2,0,0,1],[0,0,0,0,0,-2,1,0],[0,0,0,0,0,-1,-2,1],[0,0,0,0,0,0,1,-2]])
    C=sp.Matrix([[-2,-2,2,-2,-1,0,1,-3],[0,0,1,2,2,3,-1,-2]])
    L=sp.Matrix([[-2,-1,-2,-3,-1,3,2,0],[1,-1,-2,1,0,2,0,1]])
    cases=[('IX-A',A,C,L,4,[2],3,4),
           ('IX-E',shift(6,{3:1,4:3,5:2}),sp.Matrix.vstack(e(1,6),e(2,6)),sp.Matrix.vstack(e(4,6),e(5,6)),3,[],2,2),
           ('Remark 7',shift(5,{3:1,4:3,5:2}),sp.Matrix.vstack(e(1,5),e(2,5)),e(5,5),1,[2],1,1)]
    for name,A,C,L,q,b,q0,qlb in cases:
        r=minimum_order(A,C,L)
        assert (r['q_min'],r['profile'],r['q0'],r['q_LB'])==(q,b,q0,qlb),(name,r['q_min'],r['profile'])
        ok,why=recheck_certificate(A,C,L,r); assert ok,(name,why)
    print('PASS: minimum-order formula on the paper examples IX-A, IX-E and Remark 7')


def test_generic_nu_reaches_zero():
    """Regression (V1.0.6): when the invariant-subspace recursion in generic_nu reaches the zero
    space, nu must be 0. Previously the last nonzero space was kept, over-reporting nu for
    partitions whose parts are all 1. Here the single chain (1,) is feasible, so nu = 0."""
    from sympy import Matrix
    from chain_exact_rules_v5_26 import generic_nu
    from chain_witness_search_v5_24 import ChainSpaces
    A=Matrix([[2,0,0,-1,0,0],[-1,0,-1,0,0,0],[1,1,0,0,0,-1],[1,0,-1,0,0,2],[2,-1,0,-1,-1,1],[0,0,0,-1,0,0]])
    C=Matrix([[1,0,-1,0,-1,0],[-1,2,0,0,-1,-1]])
    L=Matrix([[2,0,0,0,-1,2],[0,-1,0,-1,0,1]])
    nu=generic_nu(A,C,L,3,[1],ChainSpaces(A,C,L))
    nu=nu[0] if isinstance(nu,tuple) else nu
    assert nu==0, f'generic_nu returned {nu}, expected 0'
    print('PASS: generic nu is 0 when the recursion reaches the zero space')


if __name__=='__main__':run()
