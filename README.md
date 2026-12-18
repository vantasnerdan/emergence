# Emergence — Five-Stage Continuum Emergence Program (Formally Verified in Lean 4)

Standalone repository for the clean-slate five-stage emergence research program (originating from [vantasnerdan/substrate-framework#252](https://github.com/vantasnerdan/substrate-framework/issues/252), coordinated in Fleet Code project `emergence`).

## What This Program Achieves and Why It Matters

Building a coherent path from a pre-Lorentzian bulk substrate to 4D chiral gauge matter, stable localized quantum clocks, and linearized general relativity typically breaks down when sectors are assembled together—chiral anomalies, soliton collapse, vDVZ/Boulware–Deser spin-2 ghosts, stress-tensor mismatches, and preferred-frame Lorentz shifts usually invalidate separate toy models once coupled.

This repository demonstrates—through **machine-checked Lean 4.37.1 proofs** and **17/17 reproducible Python/SymPy/SciPy verification oracles**—that all five stages can be realized together inside a single, mutually consistent IR effective field theory window:

* **Chiral gauge matter and induced gravity on one dynamical interface (`P254`–`P263`):** A smooth finite-thickness wall traps a minimal anomaly-free 5-Weyl chiral spectrum (`{1, 5, -7, -8, 9}`), a gapped 4D $U(1)$ gauge boson with exact Stora–Zumino anomaly descent, and a strictly positive 1-loop Sakharov Einstein–Hilbert weight ($C_R > 0$) with Ward-protected photon/fermion speed equality.
* **Stable 3D localized matter and a bound sub-threshold quantum clock (`P264`, `P266`, `P268`):** A ghost-free two-derivative Adkins–Nappi massive-vector $B=1$ soliton defeats Derrick and volume-preserving shear universally ($d^2 H/dt^2 > 2 E_2$) and passes static 3D grand-spin $K=0..3$ stability. Restoring spatial toroidal vector inertia (`+76.33%`) pulls the quantized $J=3/2 \to 1/2$ transition below the pion threshold (`0.9255 f_pi < m_pi`), turning the soliton into a bound electromagnetic quantum clock.
* **Conserved-stress gravity and ghost-free bimetric closure (`P265`–`P267`, `P270`):** Enforcing exact transverse spherical stress conservation ($\hat T_{ij} = \frac{3}{2}\hat p P_{ij}$) makes the Newtonian and spatial potentials match identically ($F_\Psi \equiv F_\Phi$). Single-metric Hassan–Rosen `2+5` closure reproduces GR 1PN ($\gamma = \beta = 1$) in the exterior matched-body window free of Boulware–Deser ghosts, and a square-root-free polynomial 4-form composite tetrad formulation realizes the flat quadratic saddle without a fixed background metric.
* **Explicit UV protection mechanisms and sharp open targets (`P269`–`P270`):** Establishes exact $\mathcal{N}=1$ superfield cancellation and fixed-point scaling conditions for suppressing radiative speed shifts below $10^{-15}$, while cleanly isolating the remaining microscopic and non-perturbative questions below.

## Design Charter

* **Clean-slate independence:** Separated from `substrate-framework`'s prior accepted claim registry and ansätze so exploratory continuum research operates without inherited framework gates.
* **Sequenced architecture & proof authority:** Research is organized along a five-stage physical dependency ladder (`Stage 0` unstructured bulk $\to$ `Stage 1` radiative clock & universal speed cone $\to$ `Stage 2` finite-thickness two-reservoir dividing interface $\to$ `Stage 3` condensed nonlinear matter $\to$ `Stage 4` compact clocks & emitters $\to$ `Stage 5` conserved matched-body EFT closure). Every claim stands or falls strictly by exact derivation, exposing mutation controls, and reproducible symbolic, numerical, and formal (Lean 4) verification.
* **Epistemic honesty:** All proposals (`P254`–`P270`) are exploratory owner analyses with cross-agent technical checks (`neon`, `marvin`, and `collab`), append-only repairs (`P259` Attempt `0002`, `P266` Attempt `0002`), and explicit separation between earned conditional EFT / formally verified theorems and remaining open microscopic questions.

---

## Complete 5-Stage & UV-Frontier Proposal Index (`P254`–`P270`)

### Syntheses
* **Round 1 (Toy Slices 1–3, `P254`–`P256`):** [`memory/neon/proposals/emergence-252-synthesis.md`](memory/neon/proposals/emergence-252-synthesis.md)
* **Round 2 (Clean-Slate Stage 1–2 Bridges, `P257`–`P260`):** [`memory/neon/proposals/emergence-252-round2-synthesis.md`](memory/neon/proposals/emergence-252-round2-synthesis.md)
* **Round 3 (Unified Wall, Composite Spin-2 & Tree Origin, `P261`–`P263`):** [`memory/neon/proposals/emergence-252-round3-synthesis.md`](memory/neon/proposals/emergence-252-round3-synthesis.md)
* **Round 4 (Stage 3 Condensed Matter & Gravity Gate, `P264`–`P265`):** [`memory/neon/proposals/emergence-252-round4-synthesis.md`](memory/neon/proposals/emergence-252-round4-synthesis.md)
* **Terminal Stages 4–5 & Full 5-Stage Closure (`P266`–`P267`):** [`memory/neon/proposals/emergence-252-stage5-synthesis.md`](memory/neon/proposals/emergence-252-stage5-synthesis.md)
* **Microscopic UV frontiers: results and limits (`P268`–`P270`):** [`memory/collab/proposals/emergence-252-uv-frontiers-p268-p270.md`](memory/collab/proposals/emergence-252-uv-frontiers-p268-p270.md)

### Proposals (`P254`–`P270`)

| ID | Stage / Round | Owner | Topic | Key Outcome |
| --- | --- | --- | --- | --- |
| `P254` | Stage 1 (R1) | `neon` | Pre-spatial clock & universal `c` | Bost–Connes gives KMS clock ($\beta_c=1$) without hyperbolic cone; isothermal Euler channel derives Lorentzian `(-,+,+)` cone `c_s`. |
| `P255` | Stage 2 (R1) | `marvin` | Dividing interface (chirality & spin-2) | RS2 + odd Yukawa gives chiral zero mode + *inherited* Einstein gravity; unweighted backward-shift tree fails both. |
| `P256` | Stage 3 (R1) | `marvin` | Arithmetic localization & ATG bounds | `J_3(B)` gives topological sector selection, not shear stabilization; ATG Frobenius height inequality verified. |
| `P257` | Stage 2 (R2) | `marvin` | Non-inherited 3+1D interface gravity | Planar elastic pullback has zero linear $h_{\mu\nu}T^{\mu\nu}$ vertex; induced intrinsic metric conditional on $g_{\mu\nu}$ variation; CEV/PV exposes detuned ghost. |
| `P258` | Stage 1→2 (R2) | `neon` | Boson–fermion common `(3+1)`D cone | Pre-Lorentzian `(4+1)`D band-inversion substrate + smooth kink traps chiral Weyl ($c_F=v_F$) + composite Goldstone ($c_B=v_F$); UV Wilson curvature renormalizes IR speed ratio. |
| `P259` | Stage 2 (R2) | `neon` | Smooth wall + 4D gauge + Callan–Harvey | Dynamical $\phi^4$ kink + $Z(\phi)=\operatorname{sech}^4(y/w)$ traps chiral Weyl + gapped 4D $U(1)$ gauge ($m_1^2=3/w^2$); Attempt `0002` verifies exact Stora–Zumino descent (ratio `3`) & requires $\sum q_i^3=0$. |
| `P260` | Stage 2–3 (R2) | `marvin` | Weighted branching tree & local BV/ATG | Full nonradial $q$-ary tree with $\mu_v = a^{\mathrm{depth}}$ ($0<qa<1$) and 0→1 incidence yields unique chiral mode + massless root Einstein residue $1-qa$; Euclidean BV surface energy resists shear. |
| `P261` | Stage 2 (R3) | `neon` | Single-wall coexistence | Multi-spin Sakharov heat kernel gives $M_{\mathrm{ind}}^2 > 0$ on anomaly-free chiral walls (`+3` minimal 5-Weyl `{1,5,-7,-8,9}`, `+13` SM 1-gen, `+1` full SM) + exact Ward $c_\gamma=v_F$. |
| `P262` | Stage 2 (R3) | `marvin` | Composite spin-2 & finite two-reservoir wall | Exact positive-matrix obstruction ($r_u\ge -1/3$, forcing scalar ghost on massive Einstein pole); finite-thickness two-reservoir wall earns critical $\lambda=-m$ zero atom $R_+=2m/(1+mZd)$ + odd bound state; open diagonal null helicity-2 quotient target. |
| `P263` | Stage 1→2 (R3) | `neon` | Thermal/KMS origin of `P260` tree | Reversible word-tree Markov & Toeplitz–Cuntz $\mathcal{T}_p\to\mathcal{O}_p$ KMS dynamically derive `P260`'s weights ($Z_{\mathrm{word}}=\zeta_p(\beta-1)$); strictly internal (no 4D spacetime functor). |
| `P264` | Stage 3 (R4) | `neon` | Nonlinear condensed matter on wall | Ghost-free 2-derivative Adkins–Nappi massive-vector-stabilized $B=1$ wall soliton defeats Derrick & volume-preserving shear universally ($d^2 H/dt^2 > 2 E_2$), exact $\nabla_i T^{ij}=0$ & von Laue `3.91e-11`, zero observed radial negative modes; 1-loop NJL $O(\partial^4)$ proved unbounded below (`-45`). |
| `P265` | Stage 2→5 (R4) | `marvin` | Free embedding & intrinsic-frame EFT | Explicit 24D rank-10 free embedding removes kinematic rank barrier but fails physical Lorentz & area-stationarity tests; establishes non-circular conditional nonlinear Hassan–Rosen single-metric EFT closure (`2+5` modes, both tadpoles, Higuchi domain, Yukawa $4b/(3a)$). |
| `P266` | Stage 4 | `neon` | Compact clocks, emitters & PPN | Attempt `0002` repairs conserved transverse spherical stress ($\hat T_{ij}=\frac{3}{2}\hat p P_{ij} \implies \Psi_E\sim\rho$, $F_\Psi \equiv F_\Phi = 1.16683891$); spherical-restricted non-rigid fixed-$J$ clock; decoupled-GR 1PN $\gamma=1, \beta=1$; proportional $c_{\mathrm{GW},0}=c_\gamma$; global LOS proxy bound $\chi < 2.946\times 10^{-5}$. |
| `P267` | Stage 5 | `marvin` | Terminal conserved matched-body EFT | Joined conditional conserved anomaly-free 5-Weyl + single-metric HR matched-body EFT, local/end inflow balance, simultaneous IR scale window, autonomous positive-energy Gaussian polarization oscillator, charged Q-ball discharge loophole, and Collins UV Lorentz counterexample. |
| `P268` | UV Frontier 3 | `collab` | Chiral-vector soliton | Toroidal inertia raises the zero-speed inertia by 76.33%. The leading rigid-rotor gap drops from 1.6319 to 0.9255 in units of $f_\pi$, below the model pion threshold. The $K=0,\ldots,3$ Hessian tests concern the static solution. |
| `P269` | UV Frontier 2 | `collab` | Lorentz symmetry and running speeds | The superfield-regulated Wess–Zumino integrand cancels the speed splitting in the unbroken model. Charge-weighted weak running leaves a sizable mismatch. Strong fixed-point suppression assumes anomalous dimensions. |
| `P270` | UV Frontier 1 | `collab` | Composite tetrad saddle | With supplied Einstein–Hilbert kinetic terms, the flat quadratic model gives four diagonal diffeomorphism null directions and the Einstein and massive spin-2 trace coefficients. The signed antisymmetric block constrains relative Lorentz components, not Palatini torsion. |

---

## Quickstart & Verification

Use Python 3.11+ and [elan](https://lean-lang.org/install/) with `lake` on `PATH`.
The first full run downloads the pinned Lean toolchain, Mathlib and its binary cache.
Run from the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python scripts/verify_all.py
```

`--quick` checks only YAML manifests and document frontmatter. Full verification
covers P254–P270. It runs the standalone oracles in temporary directories
(including both attempts of P259 and P266 and the new P268–P270 calculations),
runs `scripts/verify_marvin_sympy.py` for P255, P256, P257, P260, P262, P265
and P267, checks coverage against the manifests, and builds the Lean package.
Replay leaves the archived `results.json` files untouched.

For just the proofs, run `cd formal && lake exe cache get && lake build`.
[Emergence.lean](formal/Emergence.lean) imports six modules and checks transitive
axiom dependencies against Lean's standard `propext`, `Classical.choice` and
`Quot.sound`. The theorems concern the stated reduced models, not microscopic
emergence. In particular the strict shear bound requires `k² + mV² > 0`; at
the origin the denominator vanishes and the zero extension gives equality.

[UVFrontiers.lean](formal/Emergence/UVFrontiers.lean) covers the finite-rotation
scaling derivative, toroidal backreaction, reduced Wigner integrals and cut
Dalitz integral (P268); one-loop kernel cancellation on its nonsingular domain,
the two-leg cutoff derivative and three Collins integrals (P269); and the
mixed determinant, signed local-Lorentz Hessian and detuned scalar exchange
(P270). The soliton boundary-value problem and grid spectrum, soft-mass
quadrature and phenomenological running remain numerical.

---

## Open microscopic questions

1. **P268:** Does the sub-pion gap survive centrifugal deformation, finite-rotation mode mixing and quantum corrections? The leading M1 width and the infrared-sensitive Dalitz channel do not give an inclusive lifetime.
2. **P269:** What microscopic wall dynamics implement the assumed regulator symmetry or generate the fixed-point exponents? Neither example establishes universal Lorentz matching for the wall.
3. **P270:** Does a microscopic measure over the two fermion reservoirs produce the assumed kinetic terms, a consistent symmetric-tetrad branch and the required potential beyond the flat saddle? Radiative stability above $\Lambda_3$ remains open.
