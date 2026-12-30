# FODC V2.0 User Guide

**FODC — Functional Observer Design Calculator**
*Certified minimum-order functional observers, computed exactly*

Copyright © 2026 Tyrone Fernando. BSD 3-Clause licence (see `LICENSE.txt`).

---

## 1. What FODC does

Consider the linear system

  ẋ = A x + B u,  y = C x,

and a functional **z = L x** that you want to estimate from the measured outputs y and the inputs u.

FODC finds the smallest observer that can do this, proves that it is the smallest, and designs it.

1. **Tests functional observability.** If z cannot be estimated from y, FODC stops and says so.
2. **Certifies the minimum observer order q_min.** It proves, in exact rational arithmetic, that no observer of smaller order exists with freely assignable poles.
3. **Checks that certificate independently.** A separate audit re-derives the proof from A, C and L.
4. **Designs an observer of order q_min** in the standard form

   ẇ = N w + J y + H u,  ẑ = [I_r 0] (w + E y),

   where r is the number of rows of L. Here w + E y estimates 𝓛x, and its first r rows estimate z. E is q × p, and its rows r+1, …, q are zero. The observer is verified exactly: the Sylvester equation, the input matrix, the output equation and the poles. FODC also returns the augmented functional 𝓛 (`Lcal`) that the observer estimates; its first r rows are L (see §10).
5. **Chooses default poles.** It starts from −1, −2, …, −q and moves them as little as needed to obtain well-scaled observer matrices.
6. **Accepts your own poles.** You can redesign at poles you choose, and FODC never changes them.

FODC has two parts:

- **`FODC.m`** is the MATLAB calculator that you call.
- **FODC Solver** (`FODC_Solver`, or `FODC_Solver.exe` on Windows) is a standalone program that does the exact computation. Python is **not** needed to run it.

The theory is in the papers listed in §14. The figure shows where FODC fits: Luenberger's observer (order n − p) and Darouach's observer (order r) are the two ends of the range, functional observability decides whether z can be estimated at all, and FODC certifies the minimum order q_min in between and returns the augmented functional 𝓛 to which Darouach's design is applied.

![Functional observers: from Luenberger (1966) to Darouach (2000) to Fernando (2026)](docs/FODC_where_it_fits_v6.png)

Luenberger's and Darouach's routes can each stop in two ways before reaching a minimal observer; FODC stops only when z is not functionally observable, that is, when no functional observer exists.

### Benchmark results: where each route stops

FODC was run on 2,000 test systems in four categories. The table counts the systems for which each route reaches a **minimal** observer.

| Benchmark | Systems | Invalid input | Not FO | FO | Luenberger (1966) | Darouach (2000) | Fernando (2026), FODC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random dense | 1,000 | 1 | 0 | 999 | 255/999 | 152/999 | **999/999** |
| Large random | 100 | 0 | 0 | 100 | 20/100 | 0/100 | **100/100** |
| Sensor selection | 300 | 0 | 79 | 221 | 48/221 | 32/221 | **221/221** |
| Structured | 600 | 0 | 43 | 557 | 99/557 | 97/557 | **557/557** |
| **Total** | **2,000** | **1** | **122** | **1,877** | **422/1,877** | **281/1,877** | **1,877/1,877** |
| **%** | 100% | 0.05% | 6.1% | 93.9% | 22.5% | 15.0% | **100%** |

- **Random dense:** dense random integer systems, n = 5–30; generic, all observable.
- **Large random:** dense random integers, n = 20–30; tests scaling.
- **Sensor selection:** each sensor measures one state (rows of C are unit vectors); dense, sparse and network-like A.
- **Structured:** decimal and sparse data, mass-spring chains, block-diagonal subsystems, repeated eigenvalues, unobservable systems, functionals built from C, CA, CA² (low orders expected).

FO: functionally observable. Invalid input: rank [C; L] < p + r. Systems that are not FO have no observer of any order, so no route can succeed. Route percentages are of the FO systems; the other percentages are of all systems. Every certificate is exact and passed FODC's independent audit. The generators of the large, sensor and structured sets, with their seeds, are in [`benchmarks/`](benchmarks/).

**Observer coefficients.** The table is about the order of the observer. For the large majority of the functionally observable systems, every coefficient of the observer that FODC returns (N, J, H, E) is within the target of 2,000 in magnitude (option `CoefficientLimit`). For some systems, mostly structured ones, an observer of the minimum order needs larger coefficients at every pole set that FODC tries. Their largest coefficients are then usually fixed once the poles and the augmentation 𝓛 are chosen, so no change of coordinates can reduce them. Every result reports its largest coefficient (`maxAbsNJHE`) and whether the target is met, and FODC also checks the observer in double precision.

## 2. Requirements

- **MATLAB** R2019b or later. FODC uses `jsonencode`, `jsondecode` and `string` functions.
- **Symbolic Math Toolbox:** needed only if you pass `sym` matrices.
- **A computer supported by a release package** (each package contains FODC Solver for one platform, in its `bin/` folder):

  | Package | Runs on |
  |---|---|
  | `FODC_V2.0_macOS_arm64.zip` | Macs with Apple silicon (M1, M2, M3, M4 and later), macOS 11 or later. **Not Intel Macs.** |
  | `FODC_V2.0_Windows_x64.zip` | 64-bit Windows 10 or 11 on Intel or AMD processors |
  | `FODC_V2.0_Linux_x64.zip` | 64-bit Linux on Intel or AMD processors (Ubuntu 22.04 or newer, or similar) |

  To check a Mac: Apple menu → About This Mac → "Chip: Apple M…" (Apple silicon) or "Processor: Intel…".
- **Other platforms** (Intel Macs, ARM Linux or Windows): build FODC Solver yourself from `solver_src/` (§12) on that computer.

## 3. Installation

1. Unzip the release and move the folder to where you want to keep it (for example Documents; not Downloads, if you tidy that folder), and keep its layout. The folder is named after the platform
   (`FODC_V2.0_macOS_arm64`, `FODC_V2.0_Windows_x64` or `FODC_V2.0_Linux_x64`); below it is called `FODC_V2.0`:
   ```
   FODC_V2.0/
     matlab/      FODC.m, FODC_setup.m, FODC_install.m, FODC_tutorial.m, FODC_demo.m, FODC_acceptance_tests.m
     bin/         FODC_Solver  (FODC_Solver.exe on Windows) and its _internal/ folder
     solver_src/  source code of FODC Solver and build scripts
     README.md, USER_GUIDE.md, LICENSE.txt, CITATION.cff,
     THIRD_PARTY_NOTICES.txt, CHANGELOG.md
   ```
2. **Run `FODC_setup` once.** In MATLAB's Current Folder panel, open the `matlab` folder of the download (the folder that contains `FODC.m`), then double-click `FODC_setup.m` and press *Run*, or type `FODC_setup`. No path needs to be typed. It adds the folder to the MATLAB path and saves it for future sessions, removes any other copy of FODC from the path, on macOS removes the download block (step 3), checks that FODC Solver is present and prints the version. If you move the FODC folder later, run `FODC_setup` again from its new place.

   On Windows, "Extract All" may add one more folder level, for example `E:\FODC\FODC_V2.0_Windows_x64\FODC_V2.0_Windows_x64\matlab`; just open folders until you see `FODC.m`.

   To do the same by hand:
   ```matlab
   addpath('/full/path/to/FODC_V2.0_Windows_x64/matlab')   % the folder that contains FODC.m
   which FODC -all          % should list only this copy
   savepath                 % optional: keep it for future sessions
   FODC('version')          % check the installation
   ```
3. **macOS:** `FODC_setup` does this for you. If macOS still reports that "FODC_Solver cannot be opened", remove the download block from the FODC folder once, in Terminal:
   ```
   xattr -dr com.apple.quarantine /full/path/to/FODC_V2.0
   ```
4. **Windows:** if SmartScreen warns about an unrecognised app, choose *More info → Run anyway* once.

**From MATLAB Add-Ons or File Exchange.** You can also install FODC from MATLAB: *Add-Ons → Get Add-Ons*, search for "FODC" and click *Add*. This installs the MATLAB files but not FODC Solver, which is different for each computer. The first time FODC needs the solver, it offers to download it; you can also do this in advance:
```matlab
FODC_install            % downloads FODC Solver for this computer from the GitHub release (once)
```
`FODC_install` downloads the V2.0 package for your computer from the GitHub release, checks its SHA-256 checksum, puts FODC Solver in a `bin` folder next to `FODC.m`, and runs the solver's self-test. On macOS it also removes the download block, so step 3 above is not needed. `FODC_install('Force')` downloads it again.

FODC Solver is the program `bin/FODC_Solver` together with the folder `bin/_internal/` beside it, which holds its libraries; keep the two together. FODC finds the solver automatically in `../bin` or `bin` next to `FODC.m`. If you keep it elsewhere, set the environment variable `FODC_SOLVER` to its full path, or pass `'Executable','/path/to/FODC_Solver'`.

## 4. Quick start

```matlab
A = [0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1; -1 -2 -3 -2 -1];
B = [0; 0; 0; 0; 1];
C = [1 0 0 0 0];
L = [0 0 1 0 0];          % estimate z = x3
R = FODC(A,B,C,L);
```

FODC prints its progress and then the results (§5). Finally, it asks whether you want to specify different poles.

**A short example with your own poles.** A three-state system with one output, estimating the third state (the same example as in §11 for Python):

```matlab
>> A = [0 1 0; 0 0 1; -1 -2 -3];  B = [0; 0; 1];  C = [1 0 0];  L = [0 0 1];
>> R = FODC(A,B,C,L);
...
Minimum observer order: q_min = 2   (proved minimum; lower orders excluded by exact certificates)
Independent audit of the minimum-order certificate: PASS
Default poles for this run: [ -0.75, -1.5 ]
=== DEFAULT OBSERVER (standard form) ===
...
Exact checks: sylvester PASS, input PASS, output PASS, poles PASS, rank_P_equals_q PASS

Would you like to specify different observer poles? (Y/N): y
Poles: [-2 -3]
=== OBSERVER AT YOUR POLES (not changed by the program) ===
Poles: [ -2, -3 ]
...
>> R.minimumOrder             % 2
>> R.N                        % observer matrices N, J, H, E of the latest design (doubles)
>> R.custom.exact.N           % the same matrix, exact (fractions as text)
```

Poles are typed as a MATLAB vector; complex poles as `[-1+1i, -1-1i, -2]`, exact fractions as `sym([-1 -3/2])`. You can call FODC from any folder once it is on the MATLAB path (§3); its working files go to a temporary folder (`R.workDirectory`).

`FODC_demo.m` contains this example and a 20-state example. `FODC_tutorial.m` is a guided tour: the example from [arXiv:2609.33615](https://arxiv.org/abs/2609.33615), checking the observer by simulation, choosing your own poles, the single-output case, and what happens when no observer exists.

The first call in each MATLAB session can take 10–20 seconds before any output appears, while the solver starts.

## 5. Reading the output

**Minimum order.** One of two lines is printed:

```
Minimum observer order: q_min = 10   (proved minimum; lower orders excluded by exact certificates)
```

```
Observer order found: q = 12   (FEASIBLE_UPPER_BOUND: smaller orders not all excluded, so q_min <= 12)
```

The second form appears only when the time limit was reached before every smaller order was excluded. The observer is still correct, but it may not be the smallest.

**How smaller orders were excluded.** The text in brackets says how:

| Text | Meaning |
|---|---|
| `exact certificates` | Every smaller order was excluded by an exact algebraic certificate. |
| `exact certificates (incl. chain decision)` | Some orders were excluded by the exact chain decision procedure (§9). |
| `chain decision (partly randomized certificate)` | At least one order was excluded by a randomized test (§9). This is rare; the error probability is negligible, but the proof is not exact. |

**Proved lower bound.** Next comes a line such as

```
Proved lower bound: q_LB = max(q0, n0 - p - sum_j min(t-1, e_j)) = 10   (attained)
```

This lower bound is computed from (A, C, L) alone. Here q₀ is the algebraic lower bound from the functional observability indices, n₀ is the dimension of the observable part, p = rank C, t = rank[C; CA] − p, and e_j counts how much the chain spaces N_j shrink. "(attained)" means that q_min equals the bound. This is the case for most systems; structured systems can have q_min above it.

**The rest of the output:**

- **Audit:** the result of the independent audit of the q_min certificate: PASS, PASS_PROBABILISTIC, UNVERIFIED or FAIL (see §9).
- **Poles:** the nominal poles (−1, …, −q) and this run's default poles.
- **Observer:** the observer matrices N, J, H and E, and the result of the exact checks.

## 6. Choosing your own poles

**Interactively:** answer **Y** when FODC asks, then enter q poles as a MATLAB vector:

```
Poles: [-1+1i, -1-1i, -2, -3]
```

**Directly:**

```matlab
R2 = FODC(R,'Poles',[-1+1i, -1-1i, -2, -3]);
R3 = FODC(R,'Poles',sym([-1/2 -1 -3/2 -2]));   % exact fractions
```

Rules for poles:

- Enter exactly q poles, all with negative real parts.
- Complex poles must come in conjugate pairs.
- The saved certificate is reused, so q_min is not recomputed.
- The observer is designed **exactly at your poles**.

## 7. Options

Options are name/value pairs, for example `FODC(A,B,C,L,'Interactive',false)`.

| Option | Default | Meaning |
|---|---|---|
| `Interactive` | `true` | Ask whether to enter different poles. |
| `RoundDigits` | automatic | Not set: entries are used exactly, except entries needing more than 8 significant digits, which are rounded to 4 decimal places (§8). A number k rounds every entry to k places; `[]` means no rounding at all. |
| `OptimizeDefaultPoles` | `true` | Let FODC choose the run's default poles. With `false`, FODC uses −1, …, −q. |
| `MinPoleDecay` | `'1/8'` | Smallest allowed \|Re\| of a pole chosen by FODC. |
| `CoefficientLimit` | `2000` | A target, not a requirement, used when choosing default poles. |
| `MaxFloat64Error` | `1e-6` | Tolerance of the double-precision check of the observer. |
| `PoleSearchBudget` | automatic | Time limit in seconds for choosing the default poles, used as a safety net: the search itself is limited by counts, so its result is the same on every computer unless this limit is reached (the result then reports `time_limited`). Automatic: 1800 s up to n = 25, plus 120 s per extra state. |
| `HardTimeout` | automatic | Seconds after which the solver stops cleanly. Automatic: 2 h up to n = 25, plus 15 min per extra state. |
| `Verbose` | `true` | Show the solver's progress. |
| `WorkDirectory` | temporary folder | Folder for reports and the saved certificate. |
| `Executable` | `../bin/FODC_Solver` | Path to FODC Solver, if it is kept elsewhere. |
| `SolverScript`, `Python` | — | For development only: run the solver from `solver_src/fodc_engine.py` with the given Python. |

## 8. Input data and rounding

FODC computes in **exact rational arithmetic**.

- Each numeric entry is sent to the solver as the shortest decimal that reproduces it exactly, so `0.1` is used as 1/10 and `2.375` as 2.375. Integers, decimals and `sym` fractions are used exactly as given.
- **By default, only entries that need more than 8 significant digits are rounded**, to 4 decimal places. These are values such as `rand` output or results of long computations (`1/2.37` = 0.42194092827004219), whose 16–17 digits make exact arithmetic extremely slow. FODC prints a message saying how many entries were rounded; all other entries are untouched.
- The observer is exact for the system actually used, which is saved in `R.A`, `R.B`, `R.C` and `R.L`.
- `'RoundDigits',k` rounds **every** numeric entry to k decimal places. `'RoundDigits',[]` switches rounding off completely.
- If rounding turns a nonzero entry into 0, FODC warns you, because that can change the structure of the system. In that case, rescale the model or use `'RoundDigits',[]`.
- `sym` input is rounded only if you set `RoundDigits` explicitly.
- Results are displayed to 4 decimal places; the exact values are kept in the result files.

## 9. How q_min is certified

![How FODC certifies the minimum order q_min](docs/FODC_how_qmin_v3.png)

q_min lies between q₀ and n₀ − p: condition (A) always has solutions there, and condition (S) decides whether an observer of that order exists. Below q₀, condition (A) is impossible; beyond n₀ − p, no observer is possible. Since V2.0, FODC finds q_min directly from the formula q_min = n₀ − p − Σⱼ bⱼ ([arXiv:2609.37992v3](https://arxiv.org/abs/2609.37992v3)), where b = (b₁, b₂, …) is the greatest feasible chain-length profile. FODC builds b one entry at a time with an exact prefix test, and every rejected prefix is kept as an exact certificate. Feasible orders may have gaps, so the formula locates q_min without testing the orders one by one. When the chain decision procedure below settles the order quickly with exact rules, FODC uses that result instead. When every ηⱼ = 1 and (A, C) is observable, the green band runs from r to n − p, with Darouach's and Luenberger's observers at its two ends.

FODC looks for the smallest order q at which a *witness subspace* exists: a subspace of ker C ∩ ker L that satisfies the algebraic observer condition (A) and the spectral condition (S) of the papers in §14.

- **Feasible orders** are always proved by an explicit exact witness. The observer built from it is verified exactly.
- **Infeasible orders** are excluded by one of the following:
  - **Exact algebraic certificates:** single-output and structural theorems, and exact chart searches.
  - **The chain decision procedure.** Every witness is a sum of Krylov chains z, Az, A²z, … inside ker C ∩ ker L, so an order can be decided by checking the finitely many possible chain lengths. Each one is excluded by an exact rank rule: start spaces, the number of chain exits, a Rado condition, a subspace inclusion, a *fixed invariant part* (rule E7), an exact symbolic computation, or a monotonicity argument. Rule E7 finds a constant subspace F with A F ⊆ F + S for every chain choice, so condition (S) fails for all of them. It proves this identity by exact rank computations at the points of a finite lattice, with no symbolic algebra and no randomness.
  - **The minimum-order formula (V2.0):** the rejected prefixes of the greatest chain-length profile prove that no order below q_min = n₀ − p − Σⱼ bⱼ is feasible. The audit rechecks each rejection exactly.
  - **Randomized test (fallback):** if no exact rule settles a case within its time limit, that case is tested at random points modulo a large prime. Results that rely on this are labelled as partly randomized. Since rule E7, no case in the benchmarks needs it.
- **The independent audit** re-derives every certificate from (A, C, L) and reports one of:
  - **PASS:** every step was re-derived exactly.
  - **PASS_PROBABILISTIC:** everything was re-derived exactly except some infeasible orders whose proof uses the randomized test. The audit re-ran that test independently, with a different prime (2⁸⁹ − 1) and fresh random points, and it confirmed the result. By the Schwartz–Zippel lemma, the chance that the re-run wrongly confirms a partition is at most 2⁻²⁰⁷, so a result with N such partitions is wrong with probability at most N × 2⁻²⁰⁷. This bound assumes truly random points; FODC uses a seeded pseudo-random generator so that every run is reproducible, which is standard practice. This is not an exact proof.
  - **UNVERIFIED:** some step could not be re-checked.
  - **FAIL:** the audit found an error.

## 10. Results

| Field | Content |
|---|---|
| `R.N, R.J, R.H, R.E` | The observer matrices of the latest design, as doubles. |
| `R.Lcal` | The augmented functional 𝓛 (q × n) that the observer estimates; its first r rows are L. Printed after N, J, H, E. |
| `R.P` | The matrix P = 𝓛 − [E; 0] C (q × n), to which the observer state w converges. |
| `R.poles` | The poles of the latest design. |
| `R.minimumOrder` | The minimum order (or the order found, if not certified). |
| `R.lowerBound` | The proved lower bound q_LB and the quantities used to compute it. |
| `R.default`, `R.custom` | Full records of the default and custom observers. |
| `.exact` | The exact rational value of every matrix, as strings. Use these if the doubles are not accurate enough. |
| `.checks` | The exact identities, each PASS or FAIL. |
| `.float64TransferError`, `.float64ImpulseError` | The double-precision check. Small values (≲ 1e-6) mean the double matrices behave like the exact ones. |
| `R.defaultRun.independent_audit.status` | The result of the independent audit. |
| `R.workDirectory` | The work folder. It contains `observer_report.txt`, `standard_observer.txt`, `observer_results.json` (the certificate), `independent_audit.json` and `solver_log.txt`. |

### The augmented functional 𝓛

An observer of order q estimates q functionals of the state, not only the r functionals in z = L x. FODC returns them as the q × n matrix

  𝓛 = [ L ; R ],

whose first r rows are L and whose other q − r rows R are the additional functionals that the observer estimates along the way. In the standard form E has r rows; writing Ē = [E; 0] for E padded with q − r zero rows and P = 𝓛 − Ē C,

  P A − N P − J C = 0,  H = P B.

Then the error e = w − P x satisfies ė = N e, so w + Ē y − 𝓛 x = e → 0 at the rate set by the poles. The first r components give ẑ → L x = z. The exact checks verify these identities: `sylvester` (P A − N P − J C = 0), `input` (H = P B) and `rank_P_equals_q` (P has full row rank q, so no observer state is redundant).

For q = q_min, 𝓛 is an augmentation of L of the smallest possible size. It is not unique: other choices of R give observers of the same order. FODC returns one whose observer matrices are well scaled. `R.Lcal` holds it as doubles and `R.default.exact.Lcal` (or `R.custom.exact.Lcal`) as exact fractions; in Python, `res.Lcal` and `res.default.exact['Lcal']`.

### Checking your installation

`FODC_acceptance_tests` runs 24 reference systems with known q_min and reports PASS or FAIL for each one. It also writes `FODC_acceptance_results.csv`.

```matlab
FODC_acceptance_tests                     % all 24 systems, a few minutes
testList = 1:23; FODC_acceptance_tests    % skip the largest system
```

### Typical run times

These times include certification, design and the audit, measured on a 2-core Linux machine. A recent Mac is usually faster.

| System | Typical total time |
|---|---|
| Small examples (n ≤ 10) | under 1 second |
| Structured systems, n = 11–17 | 2–17 seconds |
| Random integer systems, n = 18–27 | 5–80 seconds |
| Integer systems, n = 30–40 | a few minutes |
| Dense data rounded to 4 decimals, n ≈ 20–30 | 10 minutes or more |

During long runs FODC keeps printing progress lines, which shows it is still working.

## 11. Using FODC from Python (preview)

The `python/` folder holds a Python interface to the same FODC Solver, so Python and MATLAB give the same certified results. It is a preview in V2.0: the interface may still change.

**Getting started.**

1. Install once: in a terminal, go to the `python` folder of the unzipped FODC folder and run `pip install -e .` (details below).
2. Start Python with `python3` (on Windows: `python`). You can start it from any folder: `import fodc` works everywhere, and FODC finds its solver by itself. Files you read or write without a full path are taken from the folder you started in, so start in the folder where you keep your work.
3. Use the same Python you installed FODC into. With Anaconda or conda environments, `import fodc` works only in the environment where you ran `pip install`.
4. Leave Python with `exit()` or Ctrl+D (Ctrl+Z then Enter on Windows).

If FODC reports that `FODC_SOLVER` points to a missing file, that environment variable is left over from an earlier setting: clear it in the terminal with `unset FODC_SOLVER` (Windows: `set FODC_SOLVER=`), or open a new terminal window.

When `fodc.design` asks whether to specify different poles (see *Interactive* below), type the answer rather than pasting several lines at once: a pasted empty line counts as "No".

**A short example.** A three-state system with one output, estimating the third state:

```python
>>> import fodc
>>> A = [[0, 1, 0], [0, 0, 1], [-1, -2, -3]]
>>> B = [[0], [0], [1]]
>>> C = [[1, 0, 0]]
>>> L = [[0, 0, 1]]
>>> R = fodc.design(A, B, C, L)
...
Minimum observer order: q_min = 2   (proved minimum; lower orders excluded by exact certificates)
Independent audit of the minimum-order certificate: PASS
Default poles for this run: [ -0.75, -1.5 ]
=== DEFAULT OBSERVER (standard form) ===
...
Exact checks: sylvester PASS, input PASS, output PASS, poles PASS, rank_P_equals_q PASS

Would you like to specify different observer poles? (Y/N): y
Poles: -2, -3
=== OBSERVER AT YOUR POLES (not changed by the program) ===
Poles: [ -2, -3 ]
...
>>> R.q_min, R.poles
(2, array([-2.+0.j, -3.+0.j]))
>>> R.N                       # the observer matrices N, J, H, E (floats)
>>> R.custom.exact['N']       # the same matrix, exact (fractions)
```

The same system in MATLAB is `R = FODC(A, B, C, L)` with `A = [0 1 0; 0 0 1; -1 -2 -3]` and so on.

```python
import fodc

res = fodc.design(A, B, C, L)                # as FODC(A, B, C, L)
res.q_min, res.status, res.audit             # 4, 'PROVED_MINIMUM', 'PASS'
res.N, res.J, res.H, res.E                   # float arrays
res.default.exact['N']                       # exact values (fractions)
res2 = res.redesign([-2+1j, -2-1j, -3, -4])  # your poles, used exactly
sim = res2.simulate(t)                       # check that zhat converges to z
```

- **Install:** in the unzipped FODC folder, `cd python` and `pip install -e .` (Python 3.9 or later, NumPy). Keep the `-e`: it installs the interface in place, so it finds the solver in the package's `bin` folder by itself. Otherwise set it with `fodc.set_solver(executable=...)` or the environment variable `FODC_SOLVER`.
- **Interactive, as in MATLAB:** in an interactive Python or IPython console, `fodc.design` shows the default observer and then asks whether to enter different poles, like `FODC(A,B,C,L)`. Type them as `-2+1i, -2-1i, -3, -7/2` (commas or spaces; `j` also works; fractions are exact). Scripts, notebooks and `run_batch` never ask; `interactive=True` or `False` forces the choice.
- **Input:** NumPy arrays, nested lists, SymPy matrices, or a python-control or SciPy `StateSpace` model (`fodc.design(sys, L)`). Entries may be integers, floats, fractions, decimals, SymPy numbers or strings such as `'1/3'`. The exact-number rules are those of §8; the option is `round_digits` (`'auto'`, a number k, or `None`).
- **Options:** the same as in §7, in Python spelling (`coefficient_limit`, `hard_timeout`, `pole_objective`, …).
- **No observer exists:** if z = L x is not functionally observable, `fodc.design` prints "Result: NOT FUNCTIONALLY OBSERVABLE" and returns a `fodc.NotObservableResult` (`functionally_observable = False`, `q_min = None`). This is a result, not an error.
- **Errors:** `fodc.FODCError` with the solver's code (`BAD_INPUT`, `BAD_POLES`, …), as in §13.
- **Many systems:** `fodc.run_batch(folder, output_folder)` runs every `.json` or `.mat` file in a folder and writes `results.csv` as it goes. Running it again continues after an interruption.
- **Google Colab:** `python/examples/FODC_Colab.ipynb` runs FODC free of charge in a browser, with nothing to install. It covers the paper examples, your own system and batches saved to Google Drive.
- **Tutorial and tests:** `python/examples/fodc_tutorial.ipynb` follows the MATLAB tutorial; `pytest` in `python/` runs the interface tests and the 24 acceptance systems.

See `python/README.md` for details.

## 12. Building FODC Solver from source

The complete source is in `solver_src/`. It needs Python 3.10 or later; the build script installs all other packages into a private environment.

```bash
cd FODC_V2.0/solver_src
bash build_solver_mac.sh          # macOS  (or: bash build_solver_linux.sh)
build_solver_windows.bat          # Windows, from a Command Prompt
```

The script builds `bin/FODC_Solver` (with its `bin/_internal/` folder), copies the licences of the bundled packages into `THIRD_PARTY_LICENSES/`, and runs a self-test that should end with `SELF-TEST PASSED`.

- **Using a particular Python:** prefix the command with `PYTHON=/path/to/python3`.
- **Apple-silicon and Intel Macs** need separate builds, each made on that type of Mac.

## 13. Troubleshooting

| Message | Cause and remedy |
|---|---|
| `FODC Solver not found` | `bin/FODC_Solver` or `bin/_internal/` is missing, or the folder layout was changed. Restore the layout, set `FODC_SOLVER`, or pass `'Executable'`. |
| macOS: "cannot be opened" / "unidentified developer" | Run the `xattr` command in §3. |
| `FODC BAD_INPUT` | A matrix entry is not a finite rational number, the matrix sizes do not match, or [C; L] does not have full row rank p + r. In the last case the input is redundant: an output repeats others, a functional repeats others, or a combination of the functionals can be read directly from y. FODC says which, and stops before any search. |
| `FODC BAD_POLES` | Wrong number of poles, a pole with Re ≥ 0, or a complex pole without its conjugate. |
| "Result: NOT FUNCTIONALLY OBSERVABLE" | Not an error: this is FODC's answer. z = L x cannot be estimated from y, so no observer of any order exists (`results.functionallyObservable` is false). Only more measurements (C) or a different functional (L) can change this. |
| `FODC RESOURCE_LIMIT` | `HardTimeout` was reached. This is not an infeasibility result. Increase `HardTimeout`, or use fewer `RoundDigits`. |
| `FODC NO_OBSERVER` / `INTERNAL_ERROR` | See `solver_log.txt` in the work folder, and report the problem, with the matrices if possible. |
| A note that the float64 check did not pass | The exact observer is correct, but its double-precision version is inaccurate. Use the `.exact` values, or try different poles. |

## 14. How to cite

If you use FODC in published work, please cite:

1. T. Fernando, "A Minimum-Order Functional Observer Beyond the Darouach and Luenberger Constructions," arXiv:2609.33615, 2026.
2. T. Fernando, "Complete Characterization of Minimum-Order Functional Observers from Darouach to Luenberger," arXiv:2609.37992, 2026. FODC V2.0 is based on version 3 of this paper ([arXiv:2609.37992v3](https://arxiv.org/abs/2609.37992v3)), which gives the chain-length profile formula; later versions present the minimum order through a rank recursion.

Machine-readable details are in `CITATION.cff`.

Background (the earlier results shown in the figure in §1):

- D. G. Luenberger, "Observers for multivariable systems," *IEEE Trans. Automatic Control*, 11(2):190–197, 1966. doi:10.1109/TAC.1966.1098323
- M. Darouach, "Existence and design of functional observers for linear systems," *IEEE Trans. Automatic Control*, 45(5):940–943, 2000. doi:10.1109/9.855556
- T. Fernando, H. Trinh and L. Jennings, "Functional observability and the design of minimum order linear functional observers," *IEEE Trans. Automatic Control*, 55(5):1268–1273, 2010; T. Fernando, L. Jennings and H. Trinh, "Functional observability," *Proc. 5th IEEE ICIAfS*, Colombo, Sri Lanka, pp. 421–423, 2010.
- T. Fernando, "A Minimum-Order Functional Observer Beyond the Darouach and Luenberger Constructions," arXiv:2609.33615, 2026; "Complete Characterization of Minimum-Order Functional Observers from Darouach to Luenberger," arXiv:2609.37992, 2026.

## 15. Licence

FODC is distributed under the BSD 3-Clause licence (`LICENSE.txt`). You may use, modify and redistribute it, including commercially, provided the copyright notice and licence are kept. FODC Solver contains open-source components under their own licences; see `THIRD_PARTY_NOTICES.txt`.

MATLAB is a registered trademark of The MathWorks, Inc. FODC is an independent project and is not affiliated with or endorsed by MathWorks.
