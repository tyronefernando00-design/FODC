# FODC roadmap

Where FODC is heading, and where help is welcome. Items marked **help wanted** are good
places to start; open an issue to discuss before starting larger work (see
[`CONTRIBUTING.md`](.github/CONTRIBUTING.md)).

## V1.0: first public release

Certified minimum order and exact observer design from MATLAB, with standalone solvers
for macOS (Apple silicon), Windows and Linux, and a Python interface (preview) with a Google
Colab notebook. Tested on 1,000 random systems (999 certified; one was rejected as invalid input, with
rank [C; L] < p + r), 600 structured systems (557 certified and independently audited, all
exactly; the other 43 were correctly identified as not functionally observable) and a
42-system sample run with default settings (all 42 certified).

## V1.1: planned

- **Python interface on PyPI** (`pip install fodc`). The interface is in V1.0 as a preview
  (`python/`, with a Google Colab notebook); still to do: publish on PyPI with the solver
  bundled per platform, and settle the interface.
- **Stable internal module names** (replacing the development `_v5_xx` names).
- **Cleaner observer entries.** The free design parameters are chosen in floating point and
  then converted to exact fractions, so an entry that should be 0 can come out as a tiny
  exact fraction (for example about -1e-38 in N; the observer is still exact and verified).
  Round parameters that are negligible relative to the others to exactly 0 before the
  exact verification, so that, e.g., N = diag(-3, -2) comes out exactly. Needs a full
  benchmark re-run, since it changes the designs.
- **Tutorial as a Live Script and a Jupyter notebook**, using the examples from the papers.

## Help wanted

- **Faster tuning for large observers.** Certifying q_min takes seconds; designing a
  well-scaled observer can take minutes when q is close to n. Ideas welcome.
- **Faster design with decimal data.** Decimal entries make the exact design up to ten
  times slower than integer data (certification is unaffected). Designing on an
  integer-scaled copy of the system and mapping back exactly may remove most of this.
- **Speed for large systems.** Reduce the computation time as the system order n grows.
- **Intel Mac and Linux ARM builds.**
- **Examples from applications** (power systems, robotics, networks, process control):
  systems where functional observers help, contributed as test cases.
- **An independent certificate checker**: a short program that re-checks FODC's
  certificates without using the solver.

## Research questions

- **A closed-form expression for q_min.** Once z = L x is known to be functionally
  observable, determine q_min directly from (A, C, L), or from quantities computed from them
  (such as ranks, indices and invariant subspaces), without verifying conditions (A) and (S)
  order by order as FODC does now.
- The complexity of the residual search, and which structures make it hard.
- Possible extensions, to be assessed: systems with unknown inputs, descriptor systems,
  time-delay systems, nonlinear systems, etc.

Tyrone Fernando, the maintainer of FODC (tyrone.fernando@uwa.edu.au), welcomes discussion
of contributions to these questions, which may lead to joint publications.

## Project

- Publication of the method (paper 3) and a short software paper (JOSS).
- MATLAB File Exchange and Add-On Explorer; Zenodo DOI for every release.
