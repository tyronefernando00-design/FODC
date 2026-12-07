# FODC for Python

*Certified minimum-order functional observers, computed exactly.*

The Python interface to FODC (Functional Observer Design Calculator). It runs the same
**FODC Solver** as `FODC.m` in MATLAB, so Python and MATLAB give the same certified
results: the minimum observer order q_min with an exact certificate, an independent audit,
and an exact observer of that order.

```
System:    xdot = A x + B u,   y = C x,   z = L x      (z: the functionals to estimate)
Observer:  wdot = N w + J y + H u,   zhat = [I_r 0] (w + E y)
```

## Quick start

```python
import fodc

res = fodc.design(A, B, C, L)        # certify q_min and design an exact observer
res.q_min, res.audit                 # e.g. 4, 'PASS'
res.N, res.J, res.H, res.E           # float arrays
res.default.exact['N']               # exact values (fractions)

res2 = res.redesign([-2+1j, -2-1j, -3, -4])   # your poles, never changed

# In an interactive console, design() then asks, as FODC.m does:
#   Would you like to specify different observer poles? (Y/N):
# (scripts and notebooks never ask; interactive=True/False forces the choice)
sim = res2.simulate(t, u=lambda s: [s, 1])     # check that zhat converges to z
```

`A, B, C, L` may be NumPy arrays, nested lists, or SymPy matrices, with entries that are
integers, floats, `fractions.Fraction`, `decimal.Decimal`, strings such as `'1/3'`, or SymPy
rationals. A python-control or SciPy `StateSpace` model (continuous-time, D = 0) can be
given instead of A, B, C: `fodc.design(sys, L)`. The tutorial `examples/fodc_tutorial.py` (also as a notebook,
`examples/fodc_tutorial.ipynb`) is a guided tour; it follows the MATLAB tutorial section by
section.

## Run it in Google Colab (free, nothing to install)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tyronefernando00-design/FODC/blob/main/python/examples/FODC_Colab.ipynb)

`examples/FODC_Colab.ipynb` runs FODC on a free Google machine: the paper examples,
your own system (matrices typed as in MATLAB, or a `.json`/`.mat` file), and batches of
many systems saved to Google Drive as they finish. The link works once the repository is
public.

## Many systems

```python
rows = fodc.run_batch('cases/', 'results/', hard_timeout=600)
```

runs every `.json` or `.mat` file in a folder (or a `.zip`), writes each result to
`results/results.csv` as soon as it is ready and the exact observer and certificate to
`results/observers/<system>.json`. Run it again with the same output folder to continue
after an interruption: finished systems are skipped. `fodc.load_system(path)` reads one
file; `fodc.parse_matrix('[1 2; -1/3 0.25]')` reads a matrix typed as in MATLAB
(entries kept exact).

## Installation

The interface needs Python 3.9 or later and NumPy. It also needs FODC Solver, which is
included in the FODC download packages (`bin/FODC_Solver`, or `FODC_Solver.exe` on Windows).

**From an FODC download package**: the solver is found automatically in the package's `bin`
folder. Either run Python from the package's `python` folder, or install the interface in
place, so that it keeps finding the solver:

```
cd FODC_V1.x_<platform>/python
pip install -e .
```

**Elsewhere**: tell the interface where the solver is, in one of these ways:

```python
fodc.set_solver(executable='/path/to/FODC_Solver')    # for this Python session
fodc.design(A, B, C, L, executable='/path/to/FODC_Solver')
```

or set the environment variable `FODC_SOLVER` to the solver's path.

**From the source repository (developers)**: with no executable present, the interface runs
the solver source `solver_src/fodc_engine.py` with the current Python. That requires the
solver's own packages (`pip install -r solver_src/requirements.txt`).

## Numbers are used exactly

The rules are those of `FODC.m`:

- floats are used exactly, as the shortest decimal that reproduces them (`0.1` is 1/10);
- by default (`round_digits='auto'`) only floats that need more than 8 significant digits,
  such as random numbers or long computed values, are rounded to 4 decimal places, because
  16–17-digit values make exact arithmetic extremely slow; FODC prints a message when this
  changes any entry;
- exact entries (integers, Fractions, Decimals, strings, SymPy rationals) are never rounded
  unless `round_digits` is given explicitly;
- `round_digits=k` rounds every entry to k decimal places; `round_digits=None` keeps every
  entry exactly as given.

The observer is exact for the system actually used, which is returned in `res.A`, `res.B`,
`res.C`, `res.L` (exact values in `res.system_exact`).

## Results

`fodc.design` returns a `fodc.Result`:

| Field | Meaning |
|---|---|
| `q_min` | the observer order; proved minimal when `status == 'PROVED_MINIMUM'` |
| `q0`, `lower_bound` | the order q0 and the proved lower bound q_LB |
| `audit` | the independent audit: `PASS`, `PASS_PROBABILISTIC`, `UNVERIFIED` or `FAIL` |
| `default` | the designed `Observer` |
| `custom` | the observer at your poles, after `redesign` |
| `N, J, H, E, P, Lcal, poles` | the latest observer's matrices (float) and poles |
| `luenberger_note` | set when q_min is the reduced-order Luenberger order n0 − p |
| `work_directory` | the folder with the reports and the certificate |
| `reply` | the solver's full reply |

An `Observer` has the float matrices `N, J, H, E, P, Lcal`, the exact values in
`exact['N']` and so on (`ExactMatrix`: `.tolist()` gives fractions, `.to_sympy()` a SymPy
matrix), the solver's exact `checks`, the float64 diagnostics, and `summary()`.

## Options

As in `FODC.m`: `optimize_default_poles`, `pole_objective`, `min_pole_decay`,
`coefficient_limit` (a target, not a requirement), `max_float64_error`,
`pole_search_budget` and `hard_timeout` (seconds; `None` scales them with n),
`round_digits`, `verbose` (show the solver's progress), `display` (print the summary),
`work_directory`, and `executable` / `solver_script` / `python` (which solver to run).

## When no observer exists

If z = L x is not functionally observable, no observer of any order exists. This is a result,
not an error: `fodc.design` prints "Result: NOT FUNCTIONALLY OBSERVABLE" and returns a
`fodc.NotObservableResult` with `functionally_observable = False`, `status =
'NOT_FUNCTIONALLY_OBSERVABLE'` and `q_min = None`. Every other result has
`functionally_observable = True`.

## Errors

- `fodc.FODCError` with `code`, for example `BAD_INPUT` (such as `[C; L]` without full row
  rank, which means the outputs and functionals are redundant), `BAD_POLES`, or
  `RESOURCE_LIMIT`.
- `ValueError` for malformed input (shapes, non-finite or complex entries, wrong number of
  poles).

## Tests

```
cd python
pip install -e .[test]
pytest                 # interface tests and the fast reference systems
pytest -m slow         # the larger reference systems (n = 15-27, a few minutes)
```

The tests run the 24 reference systems of `FODC_acceptance_tests.m` and re-verify every
observer independently in exact arithmetic (P A − N P = J C, H = P B,
L = [I_r 0] (P + E C), eigenvalues of N equal to the poles).

## Licence and citation

BSD 3-Clause, as for FODC. If you use FODC in published work, please cite
T. Fernando, arXiv:2609.33615 and arXiv:2609.37992 (see `fodc.version()` or `fodc.CITATION`).
