# Changelog

## V2.0.0 (release date to be set)

- **New (exact minimum order):** every minimum order FODC reports is now certified exactly; no step is randomized. The V1.0 chain decision runs first, as before. When it settles q_min with its exact rules (E1–E7), its result is used unchanged; this is the case for all 2,769 functionally observable systems of the 3,000-system test set, on which the formula on its own gives the same minimum orders. When it cannot — some lower order would be excluded only by its randomized test, or it runs out of time — the FODC Solver uses the exact minimum-order formula of the revised paper on minimum-order functional observers (Fernando, arXiv:2609.37992, revised version): q_min = n₀ − p − (b₁ + b₂ + …), where b is the greatest feasible chain-length profile, found greedily by the exact prefix criterion. Its decisions use ranks over the rationals and over number fields, an exact witness for every accepted saturated position, an exact pair of nonproportional coefficient vectors for every rejected one, and an exact check of the final witness at every complex frequency. The witness at q_min is verified exactly in the order analysis as before; orders q₀, …, q_min − 1 receive a new certificate, `MINIMUM_ORDER_FORMULA_EXACT`, which lists each rejection and its exact reason.
- Speed: the exact rules of the chain decision now get 5 s per partition (previously 60 s) before the formula takes over. On the three mass–spring systems that V1.0 certified only with its randomized test after about 100 s, V2.0 gives an exact certificate in about 20 s.
- Speed: an order that the chain decision or the formula has already excluded with an exact certificate no longer goes through the slower structural search first (5–24 s per order on large systems). Structured case 249 now takes 53 s instead of 137 s.
- **Independent audit:** the audit rechecks the new certificate from A, C, L: it recomputes the chain data and re-verifies every rejection the greedy recursion must have made from its recorded evidence.
- `--no-formula` switches the formula off (V1.0 behaviour); `--no-chain-decision` uses the formula alone.
- Output: when the formula is used, the lower bound is reported as q_LB = n₀ − p − Σₖ min(ρ₀ − 1, ρₖ) (the same value as before, in the notation of the paper), with ρ₀, ρₖ, q₀ and the profile b, and the proof of the minimum as `MINIMUM_ORDER_FORMULA_EXACT` ("lower orders excluded by the exact minimum-order formula").
- **New (smaller observer coefficients):** for each standard-form candidate the solver also tries optimised coordinates: an exact change of coordinates T = [[I, 0], [K, I]] with K chosen by a linear programme to make the largest entry of N₁₁ − N₁₂K as small as possible, followed by power-of-two scaling, now also chosen by a linear programme. The new observer is verified exactly and checked in double precision like any other candidate. When the default augmentation's coefficient floor is above the target, the solver compares 16 alternative augmentations by their floor and keeps the lowest. When the best standard form found misses the target and is larger than the certified exact design, the certified design is kept. On the 3,000-system test set, 2,658 of the 2,769 functionally observable systems (96.0%) now get an observer whose largest coefficient is at most 2,000.
- **New (same result on every computer):** the observer no longer depends on the processor or its speed. The staircase basis is computed in mpmath instead of the processor's linear-algebra library; the double-precision transfer and impulse checks use fixed-order arithmetic (`det_float64.py`); and the pole search is limited by counts (at most 10 first-pass and 4 second-pass pole-set builds) instead of seconds. The pole search time limit (`PoleSearchBudget` in MATLAB, `pole_search_budget` in Python) remains as a safety net; when it cuts the search short, the result records `time_limited` and may then differ between computers.
- Speed: exact linear algebra uses python-flint when it is installed (included in the packages): the same observers, about 1.8 times faster overall on a set of 82 hard systems, and 222 s → 61 s on the largest test case. The self-test checks that the packaged solver uses it.
- Fix: a pole search could stop with an error when the double-precision check returned no value, and the solver then fell back to the exact design at the nominal poles; this happened on a few systems of the test set.
- Fix: the largest coefficient (`max_abs_NJHE`, and `max_abs` per matrix) is now computed from the exact values. A matrix too large for double precision was left out, so the reported maximum came from the other matrices, or was 0 when all were too large. Values beyond double range are now reported as the largest double; the new field `max_abs_NJHE_log10` gives the exact size.
- Fix: with a very small pole search time limit, the first pole-set build now always gets at least 60 s, and when no usable observer has been built, the best-available build gets at least 10 minutes.
- Requirements: `solver_src/requirements.txt` adds python-flint (optional when running from source: without it the results are the same, only slower).
- Packages are now named `FODC_V2.0_<platform>.zip`; `FODC_install` downloads the V2.0.0 packages.
- Solver tests: the paper's examples (Section IX-A, IX-E, Remark 7), with an independent recheck of each certificate, and full runs with the chain decision, with the formula alone and with both.

## V1.0.6 (15 Dec 2026)

- **Fix (exact certificates):** in the exact generic test (rule E5), the invariant-subspace recursion kept its previous space when the next space was zero, so it could over-report the number of unassignable eigenvalues for chain partitions whose parts are all 1. Such a partition could then be wrongly reported as excluded by E5, or by E6 through such a sub-partition. FODC uses these rules only after its witness search has failed, so the minimum orders FODC reports were not affected in the cases checked, including the 2,000-system benchmark, which never used E5 or E6. A regression test is added to the solver self-test. `FODC_install` now downloads the V1.0.6 packages.
- Acknowledgement: README and CONTRIBUTORS now acknowledge ChatGPT (OpenAI) alongside Claude (Anthropic) for assistance with programming and testing.
- Documentation: a figure showing where FODC fits, from Luenberger (1966) to Darouach (2000) to Fernando (2026), with references, in the README (§ Where FODC fits) and the user guide (§1). Source: `docs/FODC_overview_theory.tex`.
- README: the observer output is written ẑ = [I 0](w + Ey), as everywhere else.
- Documentation: a figure showing how FODC certifies the minimum order q_min (orders q₀ to n₀ − p, each decided exactly), in the user guide (§9). The README shows the axis part of the figure and links to §9. Sources: `docs/FODC_how_qmin.tex`, `docs/FODC_how_qmin_axis.tex`.
- README and user guide: benchmark results on 2,000 systems, showing where each route reaches a minimal observer.

## V1.0.5 (7 Dec 2026)

The V1.0.4 release on GitHub was published without its files; V1.0.5 contains the same changes, with the files. The release packages are the same as those built for V1.0.4.

## V1.0.4 (7 Dec 2026)

FODC Solver update: E is now reported as the full q × p matrix. The observers FODC computes are unchanged. `FODC_install` now downloads the V1.0.4 packages.

- **Output (changes the size of E):** E is now the full q × p matrix, and the observer output is written ẑ = [I_r 0](w + Ey), matching the papers. Rows r+1, …, q of E are zero in FODC's standard form, so the observer itself is unchanged: w + Ey estimates 𝓛x and its first r rows estimate z = Lx. Previously FODC returned only the first r rows of E (r × p) with ẑ = [I_r 0]w + Ey. Code that used `E` as r × p should use `E(1:r,:)` (MATLAB) or `E[:r]` (Python), or apply [I_r 0] to w + Ey. Updated in the solver output, `FODC.m`, the Python interface and simulator, the tutorials, the Colab notebook, the user guide and the tests.
- Citation: the software DOI is now the Zenodo all-versions DOI 10.5281/zenodo.24741679, which always resolves to the latest release (previously the v1.0.0 DOI 10.5281/zenodo.24741680). Updated in the README, `CITATION.cff`, `FODC('version')`, `fodc.CITATION` and the Colab notebook.
- README and `CITATION.cff`: a note for readers who obtained FODC from Zenodo that the archive is the source code and the ready-to-run packages are on GitHub Releases. The `CITATION.cff` abstract becomes the Zenodo description of future releases.

- Colab: running the set-up cell again in the same session (closing the tab does not end it) now updates FODC to the latest version.
- Output: the observer heading now says that the values are computed exactly and shown rounded, with the exact fractions in `.exact`.
- Colab 4b: the results table of the reference batch describes each system in plain words and shows its known q_min.
- Colab: *Run all* no longer stops to wait for input. Section 3b uploads a file only when UPLOAD_A_FILE is ticked, and section 4a saves to Google Drive only when SAVE_TO_DRIVE is ticked (otherwise download the results in 4b).
- Citation: `FODC('version')`, `fodc.CITATION` and the Colab notebook also give the software DOI (10.5281/zenodo.24741679); the Colab notebook lists the citations directly.
- **`FODC_setup`** keeps FODC on the path also where MATLAB's own path file cannot be written (common on Windows, where MATLAB is installed in Program Files): it then adds one `addpath` line to the user's `startup.m` in their MATLAB folder, which needs no administrator rights. A line added for an earlier location is replaced.

## V1.0.3 (3 Dec 2026)

The V1.0.2 release on GitHub was published without its files; V1.0.3 contains the same changes, with the files.

## V1.0.2 (3 Dec 2026)

FODC Solver and the computed results are unchanged from V1.0.

- **`FODC_setup`.** New: run it once from the `matlab` folder of the download (double-click `FODC_setup.m`, then *Run*) to put FODC on the MATLAB path for good, without typing a path. It also removes other copies of FODC from the path and, on macOS, removes the download block.
- Documentation: the quick start and the user guide use `FODC_setup`; the paper example is identified by its arXiv number; the Colab notebook counts a session once.

## V1.0.1 (2 Dec 2026)

MATLAB toolbox update; FODC Solver and the release packages are unchanged from V1.0.

- **MATLAB Online.** `FODC_install` now also installs FODC Solver where symbolic links cannot be created, such as MATLAB Drive in MATLAB Online: it copies the library files the links point to. Tested in MATLAB Online, where the solver's self-test passes.

## V1.0 (first public release)

Based on internal development version V5.26.

Added before release (30 Nov 2026):

- **Exact rule E7 (fixed invariant part).** A new exact rule in the chain decision. It proves the minimality certificates that the earlier pre-release solver could only check by a randomized test. All 7 structured benchmark cases that were PASS_PROBABILISTIC with the earlier pre-release solver (241, 247, 248, 251, 268, 276, 370) now pass the independent audit exactly (PASS), with the same q_min, and 3–42 times faster (same machine and options). On 8 other structured cases, results are identical and the new solver is never slower (up to 8 times faster). The rule needs no symbolic algebra and no randomness: exact ranks at the points of a finite lattice prove a polynomial identity. The audit re-derives it, and the solver's self-test checks that it certifies one case and rejects a forged one. New CI regression: structured case 268 must pass the audit exactly.
- **"Not functionally observable" is reported as a result, not an error.** `FODC` prints "Result: NOT FUNCTIONALLY OBSERVABLE" and returns results with `functionallyObservable = false` (no observer exists, so `minimumOrder` is empty); every other result has `functionallyObservable = true`. In Python, `fodc.design` returns a `fodc.NotObservableResult` instead of raising an exception. The acceptance tests show this case as "NOT FUNCTIONALLY OBSERVABLE".
- **Faster start-up: FODC Solver is shipped as a folder.** `bin/FODC_Solver` now comes with a `bin/_internal/` folder holding its libraries, instead of being a single self-extracting file. A single file unpacks its libraries afresh on every run, and macOS checks newly unpacked libraries each time, which added about 4–10 s to every FODC call from MATLAB on a Mac. Paths and usage are unchanged. On macOS, the download block is now removed from the whole folder (`xattr -dr com.apple.quarantine <FODC folder>`).
- **Python interface (preview).** `fodc.design(A, B, C, L)` and `result.redesign(poles)` run the same FODC Solver as `FODC.m`, so certified results are identical. Input may be NumPy arrays, nested lists, SymPy matrices or a python-control/SciPy `StateSpace` model, with exact entries (fractions, decimals, `'1/3'`) and the same exact-number and rounding rules as MATLAB. Results keep exact values alongside floats; `result.simulate(t)` checks convergence. In an interactive console `fodc.design` offers to redesign at your poles, as `FODC.m` does (`interactive=`). Includes a tutorial (script and Jupyter notebook) and tests mirroring the MATLAB acceptance tests. See `python/README.md`.
- **Google Colab notebook** (`python/examples/FODC_Colab.ipynb`): FODC in the browser, free of charge, for the paper examples, your own system (MATLAB-style matrix text or a `.json`/`.mat` file) and batches of systems saved to Google Drive. `fodc.run_batch` writes results as it goes and continues an interrupted run; `fodc.parse_matrix` and `fodc.load_system` read matrices and system files.

Pre-release changes from the 1,000-system benchmark:

- **Exact input by default.** Entries are used exactly; only entries needing more than 8 significant digits are rounded to 4 decimal places (`RoundDigits` now defaults to this automatic mode).
- **Certified results are never lost to a time limit.** Optional parameter tuning stops at a deadline derived from the run limit and the certified observer is returned.
- **Single output (p = 1).** q_min = n0 − 1 (reduced-order Luenberger observer of the observable subsystem); redundant searches are skipped and FODC reports when q_min equals the Luenberger order n0 − p.
- **Input checks.** Rank-deficient C, L or [C; L] are rejected with a clear message.
- **Time for the certificate.** The chain decision, which proves q_min, may use up to half of the time left in the run (previously a fixed 300 s), so large systems are certified instead of ending with an upper bound.
- **Unobservable systems.** The unobservable part is computed with fast exact arithmetic (it could stall for over an hour at n ≈ 30), and the observer found by the certification step is passed on for unobservable systems too, so it is no longer re-searched.
- **Time for the order analysis.** Like the certification step, the order analysis may use up to half of the time left in the run.
- **Audit of randomized proofs.** When part of a minimality proof uses the randomized test, the independent audit re-runs that test with a different prime (2⁸⁹ − 1) and fresh random points, and reports PASS_PROBABILISTIC (error at most 2⁻²⁰⁷ per partition) instead of UNVERIFIED.
- **Robustness.** Exact modular full-rank tests in the chain-witness search; hard deadlines on optional searches; large-integer support in the standalone solver.

- **Certified minimum order.** q_min is certified with exact proofs that no smaller order exists. They combine algebraic certificates with the new chain decision procedure.
- **Proved lower bound.** FODC reports the bound q_LB = max(q0, n0 − p − Σ_j min(t − 1, e_j)) and says when q_min attains it.
- **Independent audit.** A separate audit re-derives every certificate, including chain-decision certificates.
- **Standard observer form.** The observer is ẇ = Nw + Jy + Hu, ẑ = [I 0]w + Ey, with exact verification and automatic choice of default poles.
- **Custom poles.** You can redesign exactly at poles you choose, including complex-conjugate pairs.
- **New names.** FODC.m (the calculator) calls FODC Solver (`FODC_Solver`). The environment variable is `FODC_SOLVER`; the pre-release names `FODC_Engine` and `FODC_ENGINE` are still accepted.
- **Acceptance tests.** `FODC_acceptance_tests.m` runs 24 reference systems.
- **Licence.** FODC is released under the BSD 3-Clause licence.
