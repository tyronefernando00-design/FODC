![FODC — Functional Observer Design Calculator](docs/FODC_banner.png)

# FODC — Functional Observer Design Calculator

*Certified minimum-order functional observers, computed exactly.*

<p>Try FODC in your browser, nothing to install:&nbsp;&nbsp;<a href="https://colab.research.google.com/github/tyronefernando00-design/FODC/blob/main/python/examples/FODC_Colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" height="50" align="absmiddle"></a>&nbsp;&nbsp;&nbsp;&nbsp;or install it in MATLAB:&nbsp;&nbsp;<a href="https://www.mathworks.com/matlabcentral/fileexchange/185350-fodc"><img src="https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg" alt="View FODC on File Exchange" height="50" align="absmiddle"></a></p>

[![Latest release](https://img.shields.io/github/v/release/tyronefernando00-design/FODC?label=release)](https://github.com/tyronefernando00-design/FODC/releases/latest)
[![Downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Ftyronefernando00-design%2FFODC%2Fstats%2Fbadge_downloads.json)](https://github.com/tyronefernando00-design/FODC/blob/stats/STATS.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24741679.svg)](https://doi.org/10.5281/zenodo.24741679)
[![Licence: BSD-3-Clause](https://img.shields.io/badge/licence-BSD--3--Clause-blue)](LICENSE.txt)
· [Usage statistics](https://github.com/tyronefernando00-design/FODC/blob/stats/STATS.md)

> **Got FODC from Zenodo?** The Zenodo archive holds the source code of a release. The ready-to-run packages for Windows, macOS and Linux, with FODC Solver included, are on [GitHub Releases](https://github.com/tyronefernando00-design/FODC/releases/latest).

Given a linear system ẋ = Ax + Bu, y = Cx, and a functional z = Lx to estimate, FODC:

- tests whether z can be estimated from y (functional observability);
- **certifies the minimum observer order q_min**, with exact proofs that no smaller order exists;
- designs an observer of order q_min in standard form, ẇ = Nw + Jy + Hu, ẑ = [I 0](w + Ey), and verifies it exactly;
- chooses default poles automatically, or designs exactly at poles you choose.

New to functional observers? See [Where FODC fits](#where-fodc-fits).

## Quick start

FODC can be used in three ways:

- **In your browser**, with nothing to install: the Colab notebook (button above).
- **In MATLAB on your computer**: **`FODC.m`**, the MATLAB calculator you call, with **FODC Solver**, a standalone exact solver included in the download. Python is not needed. You can also install FODC from MATLAB Add-Ons (search "FODC") or [File Exchange](https://www.mathworks.com/matlabcentral/fileexchange/185350-fodc); the first run then offers to download FODC Solver.
- **In Python on your computer**: the `fodc` package, which uses the same solver and gives the same certified results (see below).

1. **Download** FODC for your computer (MATLAB and Python, with FODC Solver included):

   | Windows | macOS | Linux |
   |:---:|:---:|:---:|
   | [**FODC for Windows**](https://github.com/tyronefernando00-design/FODC/releases/latest/download/FODC_V2.0_Windows_x64.zip)<br>x64, about 70 MB | [**FODC for macOS**](https://github.com/tyronefernando00-design/FODC/releases/latest/download/FODC_V2.0_macOS_arm64.zip)<br>Apple silicon (M1 or later), about 70 MB | [**FODC for Linux**](https://github.com/tyronefernando00-design/FODC/releases/latest/download/FODC_V2.0_Linux_x64.zip)<br>x64, about 110 MB |

   Intel Macs and other computers can build the solver from `solver_src/` (see the user guide, §12). All files and release notes: [latest release](https://github.com/tyronefernando00-design/FODC/releases/latest).

2. **Unzip it and move the folder** to where you want to keep it, for example Documents.

3. **Inside MATLAB, change directory to the `matlab` folder** in the downloaded folder (for example `C:\Users\<name>\Documents\FODC_V2.0_Windows_x64\matlab`) and then, at the MATLAB command prompt, type `FODC_setup`. Thereafter FODC works from any folder, every time you start MATLAB. If you move the FODC folder later, run `FODC_setup` again.

4. **Try it** in the MATLAB Command Window:

   ```matlab
   A = [0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1; -1 -2 -3 -2 -1];
   B = [0; 0; 0; 0; 1];  C = [1 0 0 0 0];  L = [0 0 1 0 0];
   R  = FODC(A,B,C,L);                          % certify q_min and design the observer
   R2 = FODC(R,'Poles',[-1+1i -1-1i -2 -3]);    % redesign exactly at your poles
   ```

   or run `FODC_demo`.

Installed FODC from MATLAB Add-Ons or File Exchange instead? Then skip steps 1–3: the first run offers to download FODC Solver.

See **[USER_GUIDE.md](USER_GUIDE.md)** for installation, output, options and troubleshooting. To check an installation, run `FODC_acceptance_tests`, which uses 24 reference systems.

**From Python (preview).** The same solver can be used from Python; see [`python/README.md`](python/README.md). To try FODC without installing anything, use the Colab notebook (button at the top).

```python
import fodc
res  = fodc.design(A, B, C, L)                 # same certified result as FODC.m
res2 = res.redesign([-1+1j, -1-1j, -2, -3])
```

**Questions, examples and research discussion:** [FODC Discussions](https://github.com/tyronefernando00-design/FODC/discussions)

## Inputs and outputs

**Inputs:** the system matrices `A` (n × n), `B` (n × m), `C` (p × n) and the functional `L` (r × n). No poles are needed at the start: their number is q_min, which FODC determines.

**What FODC returns.** The first run certifies q_min and returns the augmented functional 𝓛 (q_min × n), together with an observer designed with default poles. FODC then asks whether you want different poles:

- **Yes:** enter q_min poles, and FODC redesigns the observer exactly at them.
- **No:** keep the observer with the default poles.

Either way you can also design the observer yourself: 𝓛 satisfies Darouach's existence conditions, so replacing L by 𝓛 in the design method of Darouach (2000) gives an observer of order q_min with freely chosen poles.

**Outputs** (in the structure `R`; full list in the [user guide, §10](USER_GUIDE.md#10-results)):

| Field | Content |
|---|---|
| `R.minimumOrder` | The certified minimum order q_min |
| `R.Lcal` | The augmented functional 𝓛 (q_min × n); its first r rows are L |
| `R.N`, `R.J`, `R.H`, `R.E` | The observer ẇ = Nw + Jy + Hu, ẑ = [I 0](w + Ey) |
| `R.poles` | Its poles |

```matlab
% First run: finds q_min, returns 𝓛 and an observer with default poles,
% then asks whether you want to choose the poles yourself.
R = FODC(A,B,C,L);

% Redesign the observer at poles you choose (one pole per row of 𝓛, here q_min = 4).
R2 = FODC(R,'Poles',[-1+1i -1-1i -2 -3]);

% Take 𝓛 to design the observer yourself, e.g. with the method of Darouach (2000).
Lcal = R.Lcal;
```

In Python: `res.Lcal` and `res.redesign(poles)`.

## Where FODC fits

![Functional observers: from Luenberger (1966) to Darouach (2000) to Fernando (2026)](docs/FODC_where_it_fits_v6.png)

**Luenberger (1966)** estimates the unmeasured part of the state with an observer of order n − p. **Darouach (2000)** gave the conditions for an observer of the same order r as the functional z = Lx. **Functional observability** decides whether z can be estimated by an observer of some order: it was defined by Fernando, Trinh and Jennings (IEEE TAC, 2010), and its rank condition is given in Fernando, Jennings and Trinh (ICIAfS, 2010). **FODC (Fernando, 2026)** finds that order: it certifies the minimum order q_min, between r and n₀ − p (n₀ = rank 𝒪_C, the dimension of the observable subsystem), and returns the augmented functional 𝓛 = [L; R] to which Darouach's design is then applied. Luenberger's and Darouach's observers are the two ends of this range.

Luenberger's and Darouach's routes can each stop in two ways before reaching a minimal observer; FODC stops only when z is not functionally observable, that is, when no functional observer exists.

- D. G. Luenberger, "Observers for multivariable systems," *IEEE Trans. Automatic Control*, 11(2):190–197, 1966. [doi:10.1109/TAC.1966.1098323](https://doi.org/10.1109/TAC.1966.1098323)
- M. Darouach, "Existence and design of functional observers for linear systems," *IEEE Trans. Automatic Control*, 45(5):940–943, 2000. [doi:10.1109/9.855556](https://doi.org/10.1109/9.855556)
- T. Fernando, H. Trinh and L. Jennings, "Functional observability and the design of minimum order linear functional observers," *IEEE Trans. Automatic Control*, 55(5):1268–1273, 2010; T. Fernando, L. Jennings and H. Trinh, "Functional observability," *Proc. 5th IEEE ICIAfS*, Colombo, Sri Lanka, pp. 421–423, 2010.
- T. Fernando, "A Minimum-Order Functional Observer Beyond the Darouach and Luenberger Constructions," [arXiv:2609.33615](https://arxiv.org/abs/2609.33615), 2026; "Complete Characterization of Minimum-Order Functional Observers from Darouach to Luenberger," [arXiv:2609.37992](https://arxiv.org/abs/2609.37992), 2026.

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

![How FODC certifies the minimum order q_min](docs/FODC_how_qmin_axis_v3.png)

q_min lies between q₀ and n₀ − p. FODC finds it directly from the formula q_min = n₀ − p − Σⱼ bⱼ ([arXiv:2609.37992v3](https://arxiv.org/abs/2609.37992v3)), where b is the greatest feasible chain-length profile, found by an exact test, so the q_min that FODC reports is certified. When every ηⱼ = 1 and (A, C) is observable, the green band runs from r to n − p, with Darouach's and Luenberger's observers at its two ends. Condition (A) is the algebraic observer condition and condition (S) the spectral condition of the FODC papers. The full figure and details are in [§9 of the user guide](USER_GUIDE.md#9-how-q_min-is-certified).

## Contents

| Folder or file | Contents |
|---|---|
| `matlab/` | `FODC.m`, `FODC_tutorial.m` (guided tour), `FODC_demo.m`, `FODC_acceptance_tests.m` |
| `python/` | Python interface (preview): the `fodc` package, tutorial notebook and tests |
| `bin/` | FODC Solver for the platforms in the release |
| `solver_src/` | Complete source code of FODC Solver, with build scripts for macOS, Linux and Windows |
| `docs/` | Banner, icons and overview image |

## How to cite

If you use FODC in published work, please cite the two papers (the theory behind FODC) and the software (FODC itself):

1. T. Fernando, "A Minimum-Order Functional Observer Beyond the Darouach and Luenberger Constructions," [arXiv:2609.33615](https://arxiv.org/abs/2609.33615), 2026.
2. T. Fernando, "Complete Characterization of Minimum-Order Functional Observers from Darouach to Luenberger," [arXiv:2609.37992](https://arxiv.org/abs/2609.37992), 2026. FODC V2.0 is based on version 3 of this paper ([arXiv:2609.37992v3](https://arxiv.org/abs/2609.37992v3)), which gives the chain-length profile formula; later versions present the minimum order through a rank recursion.
3. T. Fernando, *FODC: Functional Observer Design Calculator*, version 1.0, 2026, [doi:10.5281/zenodo.24741679](https://doi.org/10.5281/zenodo.24741679).

Machine-readable details are in [`CITATION.cff`](CITATION.cff).

If you extend or build on FODC, please cite these papers as well as the software.

## Contributing

Contributions are welcome: bug reports, difficult examples, documentation, speed-ups and
new features. See [`CONTRIBUTING.md`](.github/CONTRIBUTING.md) for how to propose a change and
[`ROADMAP.md`](ROADMAP.md) for what is planned and where help is wanted; every change is
reviewed before it is merged, and contributors are credited in
[`CONTRIBUTORS.md`](docs/CONTRIBUTORS.md) and the [`CHANGELOG.md`](docs/CHANGELOG.md).

## Author

**Tyrone Fernando**  
Professor, The University of Western Australia  
Email: [tyrone.fernando@uwa.edu.au](mailto:tyrone.fernando@uwa.edu.au) ·
[UWA profile](https://research-repository.uwa.edu.au/en/persons/tyrone-fernando/) ·
[ORCID](https://orcid.org/0000-0003-0140-8887) ·
[Google Scholar](https://scholar.google.com/citations?user=VWaICC8AAAAJ)

## Acknowledgement

FODC was designed and written by Tyrone Fernando, with the assistance of two AI
systems, Claude (Anthropic) and ChatGPT (OpenAI), for programming and testing the software. The theory and the
results it implements are those of the papers listed above.

## Licence

BSD 3-Clause; see [`LICENSE.txt`](LICENSE.txt). FODC Solver bundles open-source components under their own licences; see [`THIRD_PARTY_NOTICES.txt`](docs/THIRD_PARTY_NOTICES.txt).

MATLAB is a registered trademark of The MathWorks, Inc. FODC is an independent project and is not affiliated with or endorsed by MathWorks.
