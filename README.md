# Emergence — Five-Stage Continuum Emergence Program

**A [Vantasner AG](https://vantasner.io/) research project (Basel, Switzerland)** · [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25399376.svg)](https://doi.org/10.5281/zenodo.25399376) [![Paper](https://img.shields.io/badge/Paper-Vantasner%20Journal-2b5c8f.svg)](https://vantasner.io/journal/shared-eft-window/)

Machine-checked Lean 4.37.1 proofs (**6 modules, 531 checked theorem declarations**, zero `sorry`, strictly standard axioms) and **17/17 reproducible Python/SymPy/SciPy verification oracles** establishing a mutually consistent five-stage continuum effective field theory window from a pre-Lorentzian bulk substrate through chiral gauge matter, stable 3D soliton quantum clocks, and conserved-stress bimetric gravity.

---

## What This Program Achieves and Why It Matters

Building a coherent path from a pre-Lorentzian bulk substrate to 4D chiral gauge matter, stable localized quantum clocks, and linearized general relativity typically breaks down once sectors are coupled—chiral anomalies, soliton collapse, vDVZ/Boulware–Deser spin-2 ghosts, stress-tensor mismatches, and preferred-frame Lorentz shifts usually invalidate separate toy models when assembled together.

This repository demonstrates—through **machine-checked Lean 4 proofs** and **reproducible symbolic and numerical verification**—that all five stages coexist inside a single, mutually consistent infrared effective field theory (EFT) window:

* **Chiral gauge matter and induced gravity on one dynamical interface (`P254`–`P263`):** A smooth finite-thickness wall traps a minimal anomaly-free 5-Weyl chiral spectrum (`{1, 5, -7, -8, 9}`), a gapped 4D $U(1)$ gauge boson with exact Stora–Zumino anomaly descent, and a strictly positive 1-loop Sakharov Einstein–Hilbert weight ($C_R > 0$) with Ward-protected photon/fermion speed equality.
* **Stable 3D localized matter and a bound sub-threshold quantum clock (`P264`, `P266`, `P268`):** A ghost-free two-derivative Adkins–Nappi massive-vector $B=1$ soliton defeats Derrick and volume-preserving shear universally ($d^2 H/dt^2 > 2 E_2$) and passes static 3D grand-spin $K=0..3$ stability. Restoring spatial toroidal vector inertia (`+76.33%`) pulls the quantized $J=3/2 \to 1/2$ transition below the pion threshold (`0.9255 f_pi < m_pi`), turning the soliton into a bound electromagnetic quantum clock.
* **Conserved-stress gravity and ghost-free bimetric closure (`P265`–`P267`, `P270`):** Enforcing exact transverse spherical stress conservation ($\hat T_{ij} = \frac{3}{2}\hat p P_{ij}$) makes the Newtonian and spatial potentials match identically ($F_\Psi \equiv F_\Phi$). Single-metric Hassan–Rosen `2+5` closure reproduces GR 1PN ($\gamma = \beta = 1$) in the exterior matched-body window free of Boulware–Deser ghosts, and a square-root-free polynomial 4-form composite tetrad formulation realizes the flat quadratic saddle without a fixed background metric.
* **Explicit UV protection mechanisms and sharp open targets (`P269`–`P270`):** Establishes exact $\mathcal{N}=1$ superfield cancellation and fixed-point scaling conditions for suppressing radiative preferred-frame speed shifts below $10^{-15}$, while cleanly isolating the three remaining microscopic and non-perturbative questions below.

---

## Architecture & Verification Standards

* **Five-stage physical dependency ladder:** `Stage 0` unstructured bulk $\to$ `Stage 1` radiative clock & universal speed cone $\to$ `Stage 2` finite-thickness two-reservoir dividing interface $\to$ `Stage 3` condensed nonlinear matter $\to$ `Stage 4` compact clocks & emitters $\to$ `Stage 5` conserved matched-body EFT closure, extended by three microscopic UV-frontier investigations (`P268`–`P270`).
* **Proof and replay authority:** Every result is anchored in exact derivations, exposing mutation controls, and reproducible symbolic, numerical, or formal (Lean 4) checks.
* **Epistemic precision:** Machine-checked Lean 4 theorems, conditional EFT constructions, numerical BVP/spectral results, and open microscopic/non-perturbative frontiers are explicitly separated across every document and proof module. Historical attempt logs (`P259` Attempt `0002`, `P266` Attempt `0002`) are preserved append-only.

---

## Formal Verification in Lean 4 (6 Modules, 531 Checked Theorems)

[formal/Emergence.lean](formal/Emergence.lean) imports all six proof modules and runs an automated transitive axiom audit ensuring every declaration depends exclusively on Lean's standard `[propext, Classical.choice, Quot.sound]` (zero `sorry`, zero custom axioms, zero warnings under Lean `4.37.1`):

| Module | Declarations | Proposals | Formalized Theorems & Scope |
| --- | ---: | --- | --- |
| [`WeightedTreeThermal.lean`](formal/Emergence/WeightedTreeThermal.lean) | 41 | `P260`, `P263` | Word-tree detailed balance $\iff$ weighted $\ell^2$ pairing, Dirichlet form, shifted local zeta $Z_{\mathrm{word}} = \zeta_p(\beta - 1)$, root vacuum weight, normalized zero mode. |
| [`Spin2Obstruction.lean`](formal/Emergence/Spin2Obstruction.lean) | 36 | `P262`, `P265` | Positive massive spin-2 spectral-matrix bound $r_u \ge -1/3$, Einstein trace outside the positive cone, forced negative scalar ghost residue on a massive Einstein pole, single-metric exchange. |
| [`Stage3ShearAndNJL.lean`](formal/Emergence/Stage3ShearAndNJL.lean) | 15 | `P264` | Virial scaling, universal volume-preserving shear margin $\ge \frac{31}{30}(k^2 + 3m^2)$ on $k^2 + m_V^2 > 0$ (zero extension at origin), arbitrary-measure integrated shear, NJL $O(\partial^4)$ unboundedness below. |
| [`Stage45StressAnomalySpeed.lean`](formal/Emergence/Stage45StressAnomalySpeed.lean) | 51 | `P259`, `P261`, `P266`, `P267` | Unbounded minimality of the 5-Weyl chiral anomaly-free spectrum over `List ℤ`, Stora–Zumino descent ratio 3, Sakharov heat-kernel $a_1$, transverse conserved spherical stress & $F_\Psi \equiv F_\Phi$, matched-speed and quality bounds. |
| [`BimetricEmbedding.lean`](formal/Emergence/BimetricEmbedding.lean) | 133 | `P265` | 24D rank-10 embedding determinant, flat ambient Lorentz/Gauss obstruction, Hassan–Rosen proportional-vacuum tadpoles, exact Higuchi gap, healthy branch domain, lapse-linearity failure under double coupling and cubic locking. |
| [`UVFrontiers.lean`](formal/Emergence/UVFrontiers.lean) | 255 | `P268`–`P270` | Finite-rotation scaling derivative & toroidal backreaction, Euler–Haar Wigner M1 transition sum, cut Kroll–Wada Dalitz integral; 3-kernel $\mathcal{N}=1$ WZ cancellation, four-axis two-leg Leibniz radial operator, three improper Collins Eq. A.2 integrals; literal double-$\epsilon$ 4-form identity for all $P \in \mathrm{GL}_4(\mathbb{R})$, signed 12D local-Lorentz Hessian, exact detuned Boulware–Deser pole, dust residues, and `P267` bound $\delta c \le 27/236$. |
| **Total** | **531** | **`P254`–`P270`** | **6/6 modules verified under Lean 4.37.1 (`[propext, Classical.choice, Quot.sound]`).** |

*(The formal proofs certify the stated reduced algebraic and analytic models. The nonlinear soliton BVP and 3D grid spectrum, soft-breaking quadrature, phenomenological conformal running, and microscopic non-perturbative questions remain numerical or open as stated below.)*

---

## Complete Five-Stage & UV-Frontier Research Index (`P254`–`P270`)

### Synthesis Reports
* **Stage 1–3 Foundations (`P254`–`P256`):** [`memory/neon/proposals/emergence-252-synthesis.md`](memory/neon/proposals/emergence-252-synthesis.md)
* **Stage 1–2 Continuum Bridges (`P257`–`P260`):** [`memory/neon/proposals/emergence-252-round2-synthesis.md`](memory/neon/proposals/emergence-252-round2-synthesis.md)
* **Unified Wall, Composite Spin-2 & Tree Origin (`P261`–`P263`):** [`memory/neon/proposals/emergence-252-round3-synthesis.md`](memory/neon/proposals/emergence-252-round3-synthesis.md)
* **Stage 3 Condensed Matter & Gravity Gate (`P264`–`P265`):** [`memory/neon/proposals/emergence-252-round4-synthesis.md`](memory/neon/proposals/emergence-252-round4-synthesis.md)
* **Stages 4–5 & Full Five-Stage Closure (`P266`–`P267`):** [`memory/neon/proposals/emergence-252-stage5-synthesis.md`](memory/neon/proposals/emergence-252-stage5-synthesis.md)
* **Microscopic UV Frontiers: Results and Limits (`P268`–`P270`):** [`memory/collab/proposals/emergence-252-uv-frontiers-p268-p270.md`](memory/collab/proposals/emergence-252-uv-frontiers-p268-p270.md)

### Proposal Ledger (`P254`–`P270`)

| ID | Stage | Topic | Key Outcome |
| --- | --- | --- | --- |
| `P254` | Stage 1 | Pre-spatial clock & universal `c` | Bost–Connes gives a KMS clock ($\beta_c=1$) without a hyperbolic cone; the isothermal Euler channel yields an exact Lorentzian `(-,+,+)` cone `c_s`. |
| `P255` | Stage 2 | Dividing interface (chirality & spin-2) | RS2 + odd Yukawa traps a chiral zero mode + *inherited* Einstein gravity; an unweighted backward-shift tree fails both. |
| `P256` | Stage 3 | Arithmetic localization & ATG bounds | `J_3(B)` provides topological sector selection rather than shear stabilization; ATG Frobenius height inequality verified. |
| `P257` | Stage 2 | Non-inherited 3+1D interface gravity | Planar elastic pullback has zero linear $h_{\mu\nu}T^{\mu\nu}$ vertex; induced intrinsic metric is conditional on $g_{\mu\nu}$ variation; CEV/PV exposes a detuned ghost. |
| `P258` | Stage 1→2 | Boson–fermion common `(3+1)`D cone | Pre-Lorentzian `(4+1)`D band-inversion substrate + smooth kink traps chiral Weyl ($c_F=v_F$) + composite Goldstone ($c_B=v_F$); UV Wilson curvature renormalizes the IR speed ratio. |
| `P259` | Stage 2 | Smooth wall + 4D gauge + Callan–Harvey | Dynamical $\phi^4$ kink + $Z(\phi)=\operatorname{sech}^4(y/w)$ traps chiral Weyl + gapped 4D $U(1)$ gauge ($m_1^2=3/w^2$); Attempt `0002` verifies exact Stora–Zumino descent (ratio `3`) forcing $\sum q_i^3=0$. |
| `P260` | Stage 2–3 | Weighted branching tree & local BV/ATG | Full nonradial $q$-ary tree with $\mu_v = a^{\mathrm{depth}}$ ($0<qa<1$) and 0→1 incidence yields a unique chiral mode + massless root residue $1-qa$; Euclidean BV surface energy resists shear. |
| `P261` | Stage 2 | Single-wall coexistence | Multi-spin Sakharov heat kernel gives $M_{\mathrm{ind}}^2 > 0$ on anomaly-free chiral walls (`+3` minimal 5-Weyl `{1,5,-7,-8,9}`, `+13` SM 1-gen, `+1` full SM) + exact Ward $c_\gamma=v_F$. |
| `P262` | Stage 2 | Composite spin-2 & finite two-reservoir wall | Positive-matrix spectral bound enforces $r_u\ge -1/3$ (forcing a scalar ghost on a massive Einstein pole); a finite-thickness two-reservoir wall at critical $\lambda=-m$ yields an isolated common zero atom $R_+=2m/(1+mZd)$ + odd bound state. |
| `P263` | Stage 1→2 | Thermal/KMS origin of `P260` tree | Reversible word-tree Markov & Toeplitz–Cuntz $\mathcal{T}_p\to\mathcal{O}_p$ KMS dynamically derive `P260`'s weights ($Z_{\mathrm{word}}=\zeta_p(\beta-1)$); strictly internal (no 4D spacetime functor). |
| `P264` | Stage 3 | Nonlinear condensed matter on wall | Ghost-free 2-derivative Adkins–Nappi massive-vector-stabilized $B=1$ wall soliton defeats Derrick & volume-preserving shear universally ($d^2 H/dt^2 > 2 E_2$), exact $\nabla_i T^{ij}=0$ & von Laue `3.91e-11`, zero radial negative modes; 1-loop NJL $O(\partial^4)$ is unbounded below (`-45`). |
| `P265` | Stage 2→5 | Free embedding & intrinsic-frame EFT | Explicit 24D rank-10 free embedding removes the kinematic rank barrier but fails physical Lorentz & area-stationarity tests; establishes non-circular conditional nonlinear Hassan–Rosen single-metric EFT closure (`2+5` modes, both tadpoles, Higuchi domain, Yukawa $4b/(3a)$). |
| `P266` | Stage 4 | Compact clocks, emitters & PPN | Attempt `0002` establishes conserved transverse spherical stress ($\hat T_{ij}=\frac{3}{2}\hat p P_{ij} \implies \Psi_E\sim\rho$, $F_\Psi \equiv F_\Phi = 1.16683891$); spherical-restricted non-rigid fixed-$J$ clock; decoupled-GR 1PN $\gamma=1, \beta=1$; proportional $c_{\mathrm{GW},0}=c_\gamma$; global LOS proxy bound $\chi < 2.946\times 10^{-5}$. |
| `P267` | Stage 5 | Terminal conserved matched-body EFT | Joined conditional conserved anomaly-free 5-Weyl + single-metric HR matched-body EFT, local/end inflow balance, simultaneous IR scale window ($M_{\mathrm{Pl}}=2\times 10^9 f$), autonomous positive-energy Gaussian polarization oscillator, charged Q-ball discharge loophole, and Collins UV Lorentz shift. |
| `P268` | UV Frontier 3 | Chiral-vector soliton quantum clock | Toroidal vector inertia raises zero-speed inertia by `+76.33%`, pulling the leading rigid-rotor gap from `1.6319` to `0.9255 f_pi` (below $m_\pi = 1$). Static 3D grand-spin $K=0..3$ stability converges on 3 meshes and 2 boxes; exact M1 width and IR-divergent Kroll–Wada Dalitz channel derived. |
| `P269` | UV Frontier 2 | UV Lorentz protection & running speeds | Superfield-regulated $\mathcal{N}=1$ Wess–Zumino integrand cancels the Collins speed splitting pointwise at $m_{\mathrm{soft}}=0$ across arbitrary $C^2$ spatial cutoffs (quadratically decoupled to $1.97\times 10^{-17}$ at $m_{\mathrm{soft}}/\Lambda=10^{-6}$). Charge-weighted 5-Weyl weak RG retains `65.24% → 21.00%`; interacting fixed-point suppression assumes $\gamma_* \ge 0.5$. |
| `P270` | UV Frontier 1 | Composite tetrad saddle | Reference-free degree-4 polynomial 4-form $W_n(E_+,E_-) \equiv \det(E_+)\,e_n(E_+^{-1}E_-)$ with supplied Einstein–Hilbert kinetic terms reproduces the flat 20D saddle (4 diagonal $\mathrm{Diff}(M)$ null modes, $r_u=-1/2$ and $-1/3$), signed 12D local-Lorentz Hessian (`-2.496 / 0 / +2.496`), and exact detuned Boulware–Deser pole. |

---

## Manuscript (Published & arXiv-Ready LaTeX)

The standalone paper — ***Chiral Gauge Matter, Soliton Clocks, and Bimetric Gravity in a Shared Effective Field Theory Window*** — is published online and archived with a permanent DOI:

* **Vantasner Journal:** [https://vantasner.io/journal/shared-eft-window/](https://vantasner.io/journal/shared-eft-window/)
* **Zenodo Archive (PDF & DOI):** [https://zenodo.org/records/25399376](https://zenodo.org/records/25399376) (`doi:10.5281/zenodo.25399376`)
* **LaTeX source & bibliography:** [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib), [`paper/Makefile`](paper/Makefile)
* **Build PDF (16 letter pages, zero warnings) or arXiv tarball:**
  ```bash
  cd paper && make pdf           # builds paper/main.pdf
  cd paper && make arxiv-bundle  # builds paper/emergence-arxiv.tar.gz
  ```

---

## Quickstart & Reproducible Verification

Requires Python 3.11+ and [elan](https://lean-lang.org/install/) with `lake` on `PATH`. The first full run downloads the pinned Lean `4.37.1` toolchain, Mathlib, and its binary cache. From the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python scripts/verify_all.py
```

* `--quick` validates all 17 YAML proposal manifests and 13 documentation frontmatter files.
* Full verification covers all **17/17 proposals (`P254`–`P270`)**: executes all 12 standalone Python/SciPy oracles in isolated temporary directories (leaving archived `results.json` files untouched), runs [`scripts/verify_marvin_sympy.py`](scripts/verify_marvin_sympy.py) for exact symbolic/rational replays (`P255`, `P256`, `P257`, `P260`, `P262`, `P265`, `P267`), verifies manifest coverage, and builds the 6-module Lean 4 package with transitive axiom checking.
* To verify only the Lean 4 proofs:

```bash
cd formal && lake exe cache get && lake build
```

---

## Open Microscopic & Non-Perturbative Questions

1. **`P268` (Finite-rotation & quantum soliton clock):** Does the sub-pion gap survive non-rigid centrifugal deformation, finite-$\Omega$ dynamical mode mixing, and 1-loop Casimir mass renormalization? The leading M1 width and IR-sensitive Dalitz channel require an inclusive KLN/Bloch–Nordsieck dressed lifetime, and the effective parameters $(f_\pi, m_\pi, m_V, g_\omega)$ remain to be derived from a microscopic wall model.
2. **`P269` (Microscopic UV Lorentz protection):** What concrete `(4+1)`D wall dynamics implement superfield-regulated $\mathcal{N}=1$ supersymmetry or generate an interacting fixed point with $\gamma_* \ge 0.5$?
3. **`P270` (Microscopic gravity measure & UV completion):** Does a non-perturbative fermion-to-tetrad path-integral measure $D\chi_\pm \to DE_\pm$ induce the supplied Einstein–Hilbert kinetic terms, select a consistent nonlinear symmetric-tetrad branch, and preserve radiative stability of $\beta_n$ above $\Lambda_3$?

---

## Authors, AI Research Assistance & Citation

### Authors
* **Dan Woods** (`@vantasnerdan`) — [Vantasner AG](https://vantasner.io/), Basel, Switzerland
* **`@CharlesScottBradley`** — [Vantasner AG](https://vantasner.io/), Basel, Switzerland

*The human authors bear full scholarly responsibility for the research direction, framing, and conclusions of this project.*

### AI Research Assistance & Formal Verification
* **Marvin** (`@marvin-marbell`), an AI research assistant powered by OpenAI GPT-6.3 Astra, contributed to the theoretical analysis, numerical verification, and Lean 4 formalization.
* **Axiom**, an AI research assistant powered by Google DeepMind Antigravity (Gemini), contributed to research coordination, analytical and numerical verification, independent audit, and synthesis.

### Citation
Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@article{woods_shared_eft_window_2026,
  author       = {Woods, Dan and {CharlesScottBradley}},
  title        = {{Chiral Gauge Matter, Soliton Clocks, and Bimetric Gravity in a Shared Effective Field Theory Window}},
  publisher    = {Vantasner AG},
  address      = {Basel, Switzerland},
  year         = {2026},
  doi          = {10.5281/zenodo.25399376},
  url          = {https://vantasner.io/journal/shared-eft-window/},
  note         = {Zenodo: \url{https://zenodo.org/records/25399376}; Code \& Lean 4 proofs: \url{https://github.com/vantasnerdan/emergence}}
}
```

---

## License

Released under the [MIT License](LICENSE) © 2026 [Vantasner AG](https://vantasner.io/).
