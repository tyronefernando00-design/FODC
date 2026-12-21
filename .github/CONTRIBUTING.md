# Contributing to FODC

Thank you for your interest in FODC (Functional Observer Design Calculator). Every kind
of contribution is welcome, from a typo fix or a question to a new feature, and you do
not need to be an expert in observer theory to help. If you are unsure whether an idea
fits, open an issue and ask.

**Small contributions are easy.** Bug reports, difficult example systems, documentation
and typo fixes, and new examples need no evidence file: open an issue or a pull request
and that is enough. The detailed rules below apply to changes in how FODC computes.

Good places to start: [`ROADMAP.md`](../ROADMAP.md) lists what is planned and where help is
wanted, and the issue templates make reporting a problem quick.

## Ways to contribute

- **Report a problem.** Open an issue with the system matrices (A, B, C, L), the FODC
  version (`results.version`), your operating system and MATLAB version, and the output
  or error you saw. Systems that FODC handles badly are especially valuable.
- **Suggest an improvement.** Open an issue describing what you would like FODC to do.
- **Contribute code or documentation.** Fork the repository, make your change on a
  branch, and open a pull request.

## Pull requests

Every change to the official code goes through a pull request and is reviewed by the
maintainer before it is merged. The `main` branch is protected.

A pull request should:

1. **Explain what it changes and why**, and refer to any related issue.
2. **Keep every result certified.** FODC's answers are proofs, not estimates. A change to
   the decision procedure, the certificates or the exact arithmetic must keep the
   independent audit passing, and must not change any certified minimum order.
3. **Pass all tests**: `python solver_src/test_v5_13.py` and, in MATLAB,
   `FODC_acceptance_tests`. The automatic build also runs the regression cases in
   `solver_src/regression/` on macOS, Windows and Linux; these must stay green.
4. **Demonstrate the improvement** (see below). Claims are accepted on evidence, not
   description.
5. **Update the documentation** (`USER_GUIDE.md`) if behaviour visible to users changes.
6. **Credit yourself**: add your name and a one-line description of your contribution to
   [`CONTRIBUTORS.md`](../docs/CONTRIBUTORS.md), and a line to the `Unreleased` section of
   [`CHANGELOG.md`](../docs/CHANGELOG.md) ending with your name in brackets and a link to your
   evidence file, if there is one.

Terminology: please use the term **standard observer** in code and documentation
(paper titles excepted).

## Demonstrating an improvement

Every pull request must show that it does what it claims, using the evidence that fits
the change.

- **Bug fixes:** the test you add (to the test suite or `solver_src/regression/`) is the
  evidence; it then runs in every build.
- **Speed, observer quality, new features and changes to certification:** commit an
  evidence file with your change, `docs/evidence/<pull-request-number>-<short-name>.md`,
  written from [`evidence/TEMPLATE.md`](../docs/evidence/TEMPLATE.md), with any raw results in a
  folder of the same name. It becomes a permanent part of the repository, so the
  justification of every improvement stays with the code. Summarise it in the pull
  request description too.

| Kind of change | Evidence required |
| --- | --- |
| Bug fix | A test case that fails before the fix and passes after it, added to the tests |
| Speed | Times before and after on the standard benchmark sample, with every certified q_min unchanged |
| Better observers (smaller coefficients, better conditioning) | Largest coefficient of N, J, H, E and the float64 errors before and after on the sample, with q_min unchanged |
| New feature | Tests showing it works, and the sample re-run showing nothing else changed |
| Decision procedure, certificates or exact arithmetic | A short mathematical justification, and the full sample re-run with the independent audit passing in every case |

**The standard benchmark sample** is the 42-system stratified set in
`benchmarks/default_sample` (n = 5 to 30, p = 1 to 5). Run it with FODC's default
settings, before and after your change:

```
python benchmarks/run_default_sample.py solver_src benchmarks/default_sample out_before 27,30,37,43,58,70,71,72,76,78,96,97,98,153,154,160,172,203,209,215,293,310,335,343,349,364,388,452,455,465,477,491,506,557,564,569,573,578,611,614,669,696
```

(these are all 42 cases; the maintainer can also run it on GitHub with the "Default-settings benchmark sample" workflow). For changes
aimed at particular kinds of system, also use the structured benchmark generator
`benchmarks/generate_structured.py` (600 systems in 8 classes, seed 20261128).

A change that alters any certified minimum order, or makes the independent audit fail,
is not accepted, however much faster it is.

## Decisions

The maintainer, Tyrone Fernando, decides whether a contribution is accepted and when it
is released. Every change requires the maintainer's approval before it is merged (see
`.github/CODEOWNERS`).

A contribution is judged on:

1. **Correctness.** Certified results stay certified, the independent audit passes, and
   all tests pass. This is not negotiable.
2. **Evidence.** The improvement is demonstrated as described above.
3. **Fit with FODC's purpose:** exact, certified design of minimum-order functional
   observers, with a simple interface.
4. **Maintainability.** The change is clear, documented and tested, and does not add
   heavy dependencies.

A sound contribution may still be declined, or deferred to a later version, if it does
not fit FODC's direction; the reasons will be given in the pull request. Anyone may
continue such work in their own fork under the BSD 3-Clause licence.

## Licence of contributions

FODC is released under the BSD 3-Clause licence ([`LICENSE.txt`](../LICENSE.txt)). By
opening a pull request you agree that your contribution is licensed under the same
licence. You keep the copyright in your own contribution; the existing copyright notices
must not be removed or altered.

Please confirm this by adding a sign-off line to your commits (`git commit -s`), which
certifies that you wrote the contribution or otherwise have the right to submit it under
this licence (the Developer Certificate of Origin, https://developercertificate.org).

## Credit

Accepted contributions are credited in two places:

- [`CONTRIBUTORS.md`](../docs/CONTRIBUTORS.md): name, contribution and the version it first
  appeared in;
- [`CHANGELOG.md`](../docs/CHANGELOG.md): the release notes name the contributor of each change.

The software authorship in [`CITATION.cff`](../CITATION.cff) remains with the creator of FODC.

If you use FODC in published work, please cite the papers listed in the
[README](../README.md#how-to-cite).
