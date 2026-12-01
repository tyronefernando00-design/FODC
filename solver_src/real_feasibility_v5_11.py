"""Exact QF_NRA real feasibility for rational-polynomial branches.

Backends:
  * Native Z3 C library via ctypes (Linux libz3.so.4, or the native library
    bundled with the pip `z3-solver` package on Windows/macOS/Linux).
  * SymPy Groebner-unit-ideal precheck for complex-emptiness certificates.

Z3 uses exact real nonlinear arithmetic, not floating-point optimisation.
An UNSAT result certifies *real* emptiness of the stated conjunction.
SAT proves existence; exact algebraic model values are converted to SymPy
real algebraic numbers when possible. Resource exhaustion and solver UNKNOWN are never called infeasible.
No external Python Z3 binding is needed if a native Z3 library is available.
"""
from __future__ import annotations

import ctypes, sys
from ctypes.util import find_library
import importlib.util
import os
import re
import hashlib
import sympy as sp


class Z3Unavailable(RuntimeError):
    pass


class Z3QueryError(RuntimeError):
    pass


def _find_z3():
    candidates=[]
    lib=find_library('z3')
    if lib: candidates.append(lib)
    candidates += ['libz3.so.4','libz3.so','libz3.dylib','libz3.dll','z3.dll']
    try:
        spec=importlib.util.find_spec('z3')
        if spec and spec.submodule_search_locations:
            root=list(spec.submodule_search_locations)[0]
            for nm in ('libz3.so','libz3.so.4','libz3.dylib','libz3.dll','z3.dll'):
                candidates.insert(0,os.path.join(root,'lib',nm))
    except (ImportError, ValueError): pass
    # Frozen FODC_Engine (PyInstaller): the z3 native library is bundled under _MEIPASS.
    base=getattr(sys,'_MEIPASS',None)
    if base:
        for sub in (('z3','lib'),('z3',),()):
            for nm in ('libz3.so','libz3.so.4','libz3.dylib','libz3.dll','z3.dll'):
                candidates.insert(0,os.path.join(base,*sub,nm))
    for name in dict.fromkeys(candidates):
        try: return ctypes.CDLL(name),name
        except OSError: continue
    raise Z3Unavailable('Z3 shared library not found; install z3-solver or libz3')


class NativeZ3:
    """One isolated Z3 context per independent SMT-LIB2 query."""
    def __init__(self):
        self.lib,self.library_path=_find_z3()
        z=self.lib
        z.Z3_mk_config.restype=ctypes.c_void_p
        z.Z3_mk_context.argtypes=[ctypes.c_void_p]
        z.Z3_mk_context.restype=ctypes.c_void_p
        z.Z3_del_config.argtypes=[ctypes.c_void_p]
        z.Z3_del_context.argtypes=[ctypes.c_void_p]
        z.Z3_eval_smtlib2_string.argtypes=[ctypes.c_void_p,ctypes.c_char_p]
        z.Z3_eval_smtlib2_string.restype=ctypes.c_char_p
        self.config=z.Z3_mk_config()
        self.ctx=z.Z3_mk_context(self.config)
        z.Z3_del_config(self.config)
        self.config=None

    def execute(self,script):
        if self.ctx is None: raise RuntimeError('Z3 context closed')
        output=self.lib.Z3_eval_smtlib2_string(self.ctx,script.encode('utf-8'))
        if not output: raise Z3QueryError('Z3 returned null')
        result=output.decode('utf-8')
        if result.lstrip().startswith('(error'): raise Z3QueryError(result)
        return result

    def close(self):
        if self.ctx is not None:
            self.lib.Z3_del_context(self.ctx)
            self.ctx=None

    def __enter__(self): return self
    def __exit__(self,*args):self.close()


def _smt_expr(expr,names):
    expr=sp.sympify(expr)
    if expr in names: return names[expr]
    if expr.is_Rational:
        num,den=expr.as_numer_denom()
        a=int(num);b=int(den)
        def numeral(i):return str(i) if i>=0 else f'(- {-i})'
        return numeral(a) if b==1 else f'(/ {numeral(a)} {b})'
    if expr.is_Add:
        v=[_smt_expr(x,names) for x in expr.args]
        return v[0] if len(v)==1 else '(+ '+' '.join(v)+')'
    if expr.is_Mul:
        v=[_smt_expr(x,names) for x in expr.args]
        return v[0] if len(v)==1 else '(* '+' '.join(v)+')'
    if expr.is_Pow:
        b,e=expr.args
        if not e.is_Integer or e<0:
            raise ValueError(f'Not a polynomial: {expr}')
        return '(^ '+_smt_expr(b,names)+' '+str(int(e))+')'
    raise ValueError(f'Unsupported nonpolynomial operation: {expr}')


def _parse_sexprs(text):
    """Small SMT-LIB S-expression parser for exact get-value outputs."""
    toks=re.findall(r'\(|\)|[^\s()]+',text)
    def read(i):
        if toks[i]!='(':return toks[i],i+1
        out=[];i+=1
        while i<len(toks) and toks[i]!=')':
            item,i=read(i);out.append(item)
        if i==len(toks):raise ValueError('Unbalanced model')
        return out,i+1
    values=[];i=0
    while i<len(toks):
        x,i=read(i);values.append(x)
    return values


def _model_to_sympy(form):
    if isinstance(form,str):
        if re.fullmatch(r'-?\d+',form):return sp.Integer(form)
        if re.fullmatch(r'-?\d+(?:\.\d+)?',form):return sp.Rational(form)
        if form=='true':return sp.true
        if form=='false':return sp.false
        if form=='x':return sp.Symbol('x')
        raise ValueError(f'Unknown atom in model: {form}')
    if not form:raise ValueError('Empty algebraic expression')
    op=form[0];args=[_model_to_sympy(x) for x in form[1:]] if op!='root-obj' else None
    if op=='+':return sp.Add(*args)
    if op=='*':return sp.Mul(*args)
    if op=='-':return -args[0] if len(args)==1 else args[0]-sum(args[1:])
    if op=='/':return args[0]/args[1]
    if op=='^':return args[0]**args[1]
    if op=='root-obj':
        poly=_model_to_sympy(form[1]);index=int(form[2]);x=sp.Symbol('x')
        roots=sp.Poly(poly,x).real_roots()
        if index<1 or index>len(roots):raise ValueError(f'Bad Z3 root index: {index}')
        return roots[index-1]
    raise ValueError(f'Unknown model operation: {op}')


def _extract_model(output,names):
    data=_parse_sexprs(output)
    if len(data)!=1 or not isinstance(data[0],list):
        raise ValueError('Unexpected Z3 get-value format: '+str(output)[:150])
    name_to_sym={v:k for k,v in names.items()}
    model={}; failures={}
    for item in data[0]:
        if not isinstance(item,list) or len(item)!=2:continue
        if item[0] not in name_to_sym:continue
        try:model[name_to_sym[item[0]]]=_model_to_sympy(item[1])
        except Exception as exc:failures[item[0]]=str(exc)
    return model,failures


def _nonzero_poly(e):
    return sp.expand(sp.together(e).as_numer_denom()[0])


def univariate_real_cad(equations, nonzero, variable):
    """Complete, exact 1-dimensional real-algebraic cell decomposition.

    All polynomial coefficients must be rational. Equalities give the real
    algebraic point cells of their polynomial GCD; inequations remove cells
    on which one of their polynomials vanishes. If there are no equalities,
    a rational sample outside the finitely many forbidden points is found.

    For multiple variables this function does NOT perform full CAD; the
    complete Z3 QF_NRA engine is used instead.
    """
    x=variable
    eq=[sp.Poly(sp.expand(t), x, domain=sp.QQ) for t in equations]
    neq=[sp.Poly(sp.expand(t), x, domain=sp.QQ) for t in nonzero]
    if any(t.is_ground and t.LC()!=0 for t in eq):
        return dict(status='UNSAT',method='CAD_1D_CONSTANT_OBSTRUCTION',values={})
    if any(t.is_zero for t in neq):
        return dict(status='UNSAT',method='CAD_1D_FORBIDDEN_ZERO',values={})
    eq=[t for t in eq if not t.is_zero]
    neq=[t for t in neq if not t.is_ground]
    if eq:
        g=eq[0]
        for p in eq[1:]:g=sp.gcd(g,p)
        if g.degree()==0:
            return dict(status='UNSAT',method='CAD_1D_NO_COMMON_COMPLEX_ROOT',values={})
        g=g.sqf_part()
        for p in neq:
            # Remove whole irreducible factors whose roots are disallowed.
            g=g.exquo(sp.gcd(g,p))
            if g.degree()==0:
                return dict(status='UNSAT',method='CAD_1D_ALL_ROOTS_EXCLUDED',values={})
        roots=g.real_roots()
        if not roots:
            return dict(status='UNSAT',method='CAD_1D_NO_REAL_ROOT',values={})
        return dict(status='SAT',method='CAD_1D_REAL_ROOT_ISOLATION',
                    values={x:roots[0]},certificate='EXACT_REAL_ALGEBRAIC_POINT')
    # A nonzero degree-D polynomial vanishes at <=D distinct rationals.
    # With finitely many inequalities, sampling 0..sum(degrees) must find
    # a rational satisfying ALL exclusions, with an exact rational check.
    degree_bound=sum(max(t.degree(),0) for t in neq)
    for j in range(degree_bound+1):
        v=sp.Integer(j)
        if all(t.eval(v)!=0 for t in neq):
            return dict(status='SAT',method='CAD_1D_RATIONAL_OPEN_CELL',
                        values={x:v},certificate='EXACT_RATIONAL_POINT')
    raise AssertionError('Univariate exact cell sampler exhausted mathematical bound')


def real_feasibility(equations, nonzero, variables, timeout_ms=None,
                     use_groebner=False, get_model=True, use_univariate_cad=True,
                     decision_tactics=("default","qfnra-nlsat")):
    """Decide a conjunction of rational-polynomial equations & disequalities.

    Returns {'status': 'SAT'|'UNSAT'|'RESOURCE_LIMIT', 'method', 'values', ...}.
    UNSAT is a proof of emptiness over R; SAT is a proof of existence in R.
    Values may be algebraic. No infeasibility conclusion from RESOURCE_LIMIT.  Parameters are all
    universally real, with rational polynomial coefficients only.
    """
    vs=list(dict.fromkeys(variables))
    eqs=[_nonzero_poly(e) for e in equations]
    neqs=[_nonzero_poly(e) for e in nonzero]
    if any(e.is_number and e!=0 for e in eqs) or any(e==0 for e in neqs):
        return dict(status='UNSAT',method='CONSTANT_OBSTRUCTION',values={})
    eqs=[e for e in eqs if e!=0]
    neqs=[e for e in neqs if not (e.is_number and e!=0)]
    allfree=set().union(*(e.free_symbols for e in eqs+neqs)) if eqs+neqs else set()
    if not allfree.issubset(set(vs)):
        raise ValueError('Non-parameter symbols in polynomial equations: '+str(allfree-set(vs)))
    # Constant-only satisfiable systems need no Z3.
    if not eqs and not neqs:
        return dict(status='SAT',method='TRIVIAL',values={v:sp.S.Zero for v in vs},model='')
    # A full exact real decision for one variable is inexpensive and avoids
    # solver timeouts / approximate root sampling entirely.
    if len(vs)==1 and use_univariate_cad:
        try:
            return univariate_real_cad(eqs,neqs,vs[0])
        except (sp.polys.polyerrors.PolynomialError, ValueError, TypeError):
            pass  # Delegate unusual coefficient domains to the general solver.
    if use_groebner and eqs and vs:
        # Complex emptiness implies real emptiness. Include every !=0 via a
        # Rabinowitsch auxiliary variable (discarded from the report).
        t=sp.Dummy('rab')
        pe=sp.prod(neqs) if neqs else sp.S.One
        constraints=eqs+([sp.expand(t*pe-1)] if neqs else [])
        try:
            gb=sp.groebner(constraints,*(vs+([t] if neqs else [])),order='grevlex',domain=sp.QQ)
            if gb.is_one:
                return dict(status='UNSAT',method='GROEBNER_COMPLEX_EMPTY',values={})
        except Exception:
            pass
    names={v:f'p{i}' for i,v in enumerate(vs)}
    script=['(set-logic QF_NRA)', '(set-option :produce-models true)']
    if timeout_ms is not None and timeout_ms>0:
        script.append(f'(set-option :timeout {int(timeout_ms)})')
    script += [f'(declare-const {names[v]} Real)' for v in vs]
    script += [f'(assert (= {_smt_expr(e,names)} 0))' for e in eqs]
    script += [f'(assert (not (= {_smt_expr(e,names)} 0)))' for e in neqs]
    prelude='\n'.join(script)
    reasons=[]
    for tactic in decision_tactics:
        command='(check-sat)' if tactic=='default' else f'(check-sat-using {tactic})'
        try:
            with NativeZ3() as z:
                ret=z.execute(prelude+'\n'+command).strip().splitlines()
                status=ret[-1].strip() if ret else 'unknown'
                method='Z3_QF_NRA' if tactic=='default' else 'Z3_QF_NRA_'+str(tactic)
                if status=='unsat':
                    return dict(status='UNSAT',method=method,values={},
                                certificate='EXACT_UNSAT')
                if status!='sat':
                    reasons.append(f'{tactic}: '+(' '.join(ret) or 'unknown'))
                    continue
                values={};failed={};model_text=''
                if get_model and vs:
                    try:
                        model_text=z.execute('(get-value ('+' '.join(names.values())+'))').strip()
                        values,failed=_extract_model(model_text,names)
                    except (ValueError,Z3QueryError,IndexError) as exc:
                        failed={'get-value':str(exc)}
                        values={}
                return dict(status='SAT',method=method,values=values,
                            model=model_text,modelParseErrors=failed,
                            certificate='EXACT_REAL_SAT')
        except Z3Unavailable as exc:
            return dict(status='RESOURCE_LIMIT',method='NO_REAL_DECIDER',
                        values={},reason=str(exc))
        except Z3QueryError as exc:
            reasons.append(f'{tactic}: '+str(exc))
    return dict(status='RESOURCE_LIMIT',method='Z3_QF_NRA',values={},
                reason='; '.join(reasons) or 'No configured decision tactic completed')


if __name__=='__main__':
    x,y=sp.symbols('x y',real=True)
    samples=[([x*x+1],[],[x]),([x*x-2],[],[x]),
             ([x+y-2],[x-1],[x,y]),([x*x+1],[x-1],[x]),
             ([],[x**2+1],[x]),([x**2-1],[x-1],[x])]
    for eq,neq,vs in samples:
        ans=real_feasibility(eq,neq,vs)
        print(eq,neq,ans)
