# Emergence — Five-Stage Continuum Emergence Program

**A [Vantasner AG](https://vantasner.io/) research project (Basel, Switzerland)** · [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25399376.svg)](https://doi.org/10.5281/zenodo.25399376) [![Paper](https://img.shields.io/badge/Paper-Vantasner%20Journal-2b5c8f.svg)](https://vantasner.io/journal/shared-eft-window/)

The current verification suite covers **49 proposals** and **37 Lean modules**. The [reviewed 31-row matrix](memory/collab/proposals/v030-31-row-complete-audit.md) links to the selected corrections for P284–P302. The [adversarial review](memory/collab/proposals/v030-adversarial-review.md) records the release findings, including failed predictions, fits and conditional results. The published Zenodo baseline remains at tag `v0.1.0`.

---

## What This Program Achieves and Why It Matters

Building a coherent path from a pre-Lorentzian bulk substrate to 4D chiral gauge matter, stable localized quantum clocks, and linearized general relativity typically breaks down once sectors are coupled—chiral anomalies, soliton collapse, vDVZ/Boulware–Deser spin-2 ghosts, stress-tensor mismatches, and preferred-frame Lorentz shifts usually invalidate separate toy models when assembled together.

The earlier work below describes a proposed shared infrared effective field theory (EFT) window. The results have distinct assumptions and benchmark parameters. Their compatibility across all 31 rows remains open.

* **Chiral gauge matter and dual-stereoma wall-to-soliton unification (`P254`–`P263`, `P272`):** A smooth finite-thickness wall traps a minimal anomaly-free 5-Weyl chiral spectrum (`{1, 5, -7, -8, 9}`) and a gapped 4D $U(1)$ photon. On the dual-stereoma slab (`P272`), bulk $SU(2)$ Wilson-line $A_y$ zero modes emerge as the 4D pion ($f_\pi^2 = 4/(g_5^2 I_0)$) with an induced YM Skyrme $E_4$ term ($\kappa_4 = 0.01733$, $r_{\mathrm{rms}} = 0.459\ \mathrm{fm}$, $M_{\mathrm{cl}} = 1267.5\ \mathrm{MeV}$), a vectorlike 4D electron ($m_e = 0.511\ \mathrm{MeV}$ on the same hadronic slab), and a robust conformal Sakharov weight $C_R = 2 N_D - 8 = +10$ ($+14$ minimal).
* **Localized matter and a non-rigid sub-pion rotating clock (`P264`, `P266`, `P268`, `P271`):** The massive-vector $B=1$ soliton defeats Derrick and volume-preserving shear universally ($d^2 H/dt^2 > 2 E_2$), passes static 3D grand-spin $K=0..3$ stability, and persists in unconstrained 3D GPU free evolution (`collab/openwave-m13-2`–`m13-5`). [P271](proposals/P271-nonrigid-rotating-clock/attempts/0001/branch.md) resolves the non-rigid sub-pion rotating branch ($\Omega_h = 0.93505 < m_\pi = 1$) and neutral WZW portal, verified dynamically in 3D GPU evolution (`M13.5`).
* **BPS UV Lorentz protection & two-face sequestering (`P269`, `P273`):** Establishes exact $\mathcal{N}=1$ superfield cancellation (`P269`) and embeds it in a 4D $\mathcal{N}=1$ wall superspace completion on compatible adjoint finite-interval domains (`P273` Attempt `0002`, $H_-/H_+$ split $2.09\times 10^{-13}$, eigenfunction-derived Yukawa overlaps, `P272`-slab sequestering $\Delta c = 1.23\times 10^{-17}$).
* **Induced-kinetic tetrad gravity, optics, dark matter & self-accelerating cosmology (`P265`–`P267`, `P270`, `P274`, `P275`):** Single-metric Hassan–Rosen closure reproduces GR 1PN ($\gamma = \beta = 1$) free of Boulware–Deser ghosts; `P274` Attempt `0002` gives corrected visible-face mixing $\chi = b/a = 6.80\times 10^{-6}$ at $\Lambda_-/\Lambda_+ = 1/420$, full $(3+1)$D ADM double-coupling Hessian rank 4, and algebraic 6D relative-Lorentz elimination; `P275` covers Newton/GEM, numerical null-geodesic light deflection & Shapiro delay, a geometric shadow-stereoma DM soliton proxy, and shared $c_{\mathrm{dS}} = 1$ zero-bare-$\Lambda$ cosmic self-acceleration.
* **OpenWave matrix workspaces (`P276`–`P279`, distinguishing dynamical PDE/BVP derivations from architectural SM compatibility checks):**
  - *Dynamical PDE / BVP / spectral results:* RTX 3070 5D Maxwell & 3D chiral pion Klein–Gordon waves (`P276`), 3D GPU $B=1$ fractional-split barrier & bound `P272` $B=2$ deuteron (`+4.08%`, axial $J=M=1, K=0$ Braaten–Carson lab quadrupole $Q_d = -\frac{1}{5} Q_{zz}^{\mathrm{body}} \approx +0.041\ \mathrm{fm}^2 > 0$ vs unbound toy Set A control) (`P277`), `P272` BVP positive-core/negative-shell neutron charge radius $\langle r_n^2\rangle = -0.295\ \mathrm{fm}^2 < 0$ (`P277`), dual-superconductor flux-tube BVP & 3D GPU $B=3, 4$ nuclear binding curve (`P279`).
  - *Architectural & EFT compatibility checks:* common-$f_\pi$ electron/Hydrogen/Larmor/Belinfante $J=\hbar/2$ benchmarks (`P276`), WZW 720° spin-$\frac{1}{2}$ phase & $SU(3)$ GMO mesons (`P277`), smooth multi-center stereoma overlap calibration for $e/\mu/\tau$, neutral neutrinos & 3-flavor PMNS ODE (`P278`), anomaly-forced fractional quarks & chiral $V-A$ weak decays (`P279`).
  - *(Note: `scripts/verify_all.py` replays all standalone Python/SymPy/SciPy oracles and builds all Lean 4 proofs; archived RTX 3070 CuPy scripts and JSON receipts live alongside `P276`, `P277`, and `P279`.)*

---

## Architecture & Verification Standards

* **Five-stage physical dependency ladder:** `Stage 0` unstructured bulk $\to$ `Stage 1` radiative clock & universal speed cone $\to$ `Stage 2` finite-thickness two-reservoir dividing interface $\to$ `Stage 3` condensed nonlinear matter $\to$ `Stage 4` compact clocks & emitters $\to$ `Stage 5` conserved matched-body EFT closure, extended by three microscopic UV-frontier investigations (`P268`–`P270`).
* **Proof and replay authority:** Every result is anchored in exact derivations, exposing mutation controls, and reproducible symbolic, numerical, or formal (Lean 4) checks.
* **Epistemic precision:** Machine-checked Lean 4 theorems, conditional EFT constructions, numerical BVP/spectral results, and open microscopic/non-perturbative frontiers are explicitly separated across every document and proof module. Historical attempt logs (`P259` Attempt `0002`, `P266` Attempt `0002`) are preserved append-only.

---

## Formal Verification in Lean 4

[formal/Emergence.lean](formal/Emergence.lean) imports the proof modules and audits transitive dependencies against Lean's standard `[propext, Classical.choice, Quot.sound]` under Lean `4.37.1`:

| Module | Declarations | Proposals | Formalized Theorems & Scope |
| --- | ---: | --- | --- |
| [`WeightedTreeThermal.lean`](formal/Emergence/WeightedTreeThermal.lean) | 41 | `P260`, `P263` | Word-tree detailed balance $\iff$ weighted $\ell^2$ pairing, Dirichlet form, shifted local zeta $Z_{\mathrm{word}} = \zeta_p(\beta - 1)$, root vacuum weight, normalized zero mode. |
| [`Spin2Obstruction.lean`](formal/Emergence/Spin2Obstruction.lean) | 36 | `P262`, `P265` | Positive massive spin-2 spectral-matrix bound $r_u \ge -1/3$, Einstein trace outside the positive cone, forced negative scalar ghost residue on a massive Einstein pole, single-metric exchange. |
| [`Stage3ShearAndNJL.lean`](formal/Emergence/Stage3ShearAndNJL.lean) | 15 | `P264` | Virial scaling, universal volume-preserving shear margin $\ge \frac{31}{30}(k^2 + 3m^2)$ on $k^2 + m_V^2 > 0$ (zero extension at origin), arbitrary-measure integrated shear, NJL $O(\partial^4)$ unboundedness below. |
| [`Stage45StressAnomalySpeed.lean`](formal/Emergence/Stage45StressAnomalySpeed.lean) | 51 | `P259`, `P261`, `P266`, `P267` | Unbounded minimality of the 5-Weyl chiral anomaly-free spectrum over `List ℤ`, Stora–Zumino descent ratio 3, Sakharov heat-kernel $a_1$, transverse conserved spherical stress & $F_\Psi \equiv F_\Phi$, matched-speed and quality bounds. |
| [`BimetricEmbedding.lean`](formal/Emergence/BimetricEmbedding.lean) | 133 | `P265` | 24D rank-10 embedding determinant, flat ambient Lorentz/Gauss obstruction, Hassan–Rosen proportional-vacuum tadpoles, exact Higuchi gap, healthy branch domain, lapse-linearity failure under double coupling and cubic locking. |
| [`UVFrontiers.lean`](formal/Emergence/UVFrontiers.lean) | 255 | `P268`–`P270` | Finite-rotation scaling derivative & toroidal backreaction, Euler–Haar Wigner M1 transition sum, cut Kroll–Wada Dalitz integral; 3-kernel $\mathcal{N}=1$ WZ cancellation, four-axis two-leg Leibniz radial operator, three improper Collins Eq. A.2 integrals; literal double-$\epsilon$ 4-form identity for all $P \in \mathrm{GL}_4(\mathbb{R})$, signed 12D local-Lorentz Hessian, exact detuned Boulware–Deser pole, dust residues, and `P267` bound $\delta c \le 27/236$. |
| [`NonrigidClock.lean`](formal/Emergence/NonrigidClock.lean) | 15 | `P271` | Fixed-charge Legendre completion, two-shape comparison, and conditional gap bound without assuming attainment. |
| [`StereomaUnification.lean`](formal/Emergence/StereomaUnification.lean) | 34 | `P272` | Dual-stereoma $Z(y)=\cosh^4(y/w)$ Darboux partner proof ($m_1^{\mathrm{per}} w > \sqrt{3}$), $U(2)$ Cartan traces, nonlinear-vs-linear CS ratio `2961/2560`, finite-interval Kaplan localized ceiling $m d < 1$, and conformal Sakharov weight $C_R = 2 N_D - 8$. |
| [`WallUVLorentz.lean`](formal/Emergence/WallUVLorentz.lean) | 28 | `P273` | 5D $\mathcal{N}=1$ 1/2-BPS kink Bogomol'nyi equation, exact Darboux SUSY-QM KK degeneracy, and two-face sequestering bound below $10^{-15}$. |
| [`InducedTetradGravity.lean`](formal/Emergence/InducedTetradGravity.lean) | 11 | `P274` | $\mathrm{SO}(1,3)$ metric invariance (1st & 2nd order), algebraic 6D relative-Lorentz Hessian non-degeneracy, corrected $\chi = b/a$ window, and full $(3+1)$D ADM double-coupling Hessian obstruction. |
| [`Pack3GravityDMCosmo.lean`](formal/Emergence/Pack3GravityDMCosmo.lean) | 11 | `P275` | Exact PPN $\gamma - 1 = -2\chi/(3+4\chi)$ Cassini clearance, shared $c_{\mathrm{dS}}=1$ zero-bare-$\Lambda$ HR self-acceleration & Higuchi stability, and $w_{\mathrm{eff}}$ bounds. |
| [`Pack1ElectronEMWaves.lean`](formal/Emergence/Pack1ElectronEMWaves.lean) | 12 | `P276` | Pöschl–Teller 5D Maxwell zero mode on $Z=\operatorname{sech}^4$, Klein–Gordon subluminal group-phase velocity product, 1-loop Schwinger $g > 2$, and Hydrogen Balmer ratios. |
| [`Pack2BaryonsSpinMesons.lean`](formal/Emergence/Pack2BaryonsSpinMesons.lean) | 5 | `P277` | Exact 720° WZW spin-statistics signs $(-1)^{N_c B}$, negative neutron charge radius criterion, positive Braaten–Carson deuteron quadrupole flip, $SU(3)$ Gell-Mann–Okubo identity, and $B=2$ rational-map unit norm. |
| [`Pack4StrongWeakFlavor.lean`](formal/Emergence/Pack4StrongWeakFlavor.lean) | 4 | `P278`–`P279` | Chiral wall anomaly-forced fractional quark hypercharges ($Q_u = +2/3, Q_d = -1/3$), $V-A$ Wu beta-asymmetry sign, and Koide ratio bounds. |
| [`SingleMetricStereoma.lean`](formal/Emergence/SingleMetricStereoma.lean) | 14 | `P280` | Bulk 5D $\cosh$ NEC diagnostic vs conditional 6D $\mathrm{AdS}_6$ null identity, first 3 Gegenbauer polynomial modes ($\lambda_2/\lambda_1=3$), VMD polynomial moments, KSRF-II $\ge 3/2$ given tower sum rule, generator-rescaling invariance, and positive face EM kinetic window. |
| [`ZeroFitPredictions.lean`](formal/Emergence/ZeroFitPredictions.lean) | 12 | `P281` | Exact $\kappa$-invariance of $g_A^2(\mu_S/\mu_V)$, mass-independent $\mu_p/\mu_n < -1$ rotor bound, toroidal $\omega$-inertia $\Delta - N$ reduction, untwisted $T^2/\mathbb{Z}_2$ even-generation counts ($M=4,5 \to 3$), and $(3,3,-6)$ single-Higgs two-fold degeneracy. |
| [`NECCleanStereoma.lean`](formal/Emergence/NECCleanStereoma.lean) | 4 | `P282` | Smooth interior vacuum 6D $\mathrm{AdS}_6$ NEC identity, finite UV-capped bulk photon norm $2S/g_5^2 > 0$, UV-cap extrinsic curvature anisotropy $K^\theta_\theta - K^\mu_\mu > 0$, and positive face kinetic matching window. |
| [`FlavorAlignmentAndCurrents.lean`](formal/Emergence/FlavorAlignmentAndCurrents.lean) | 5 | `P283` | Toroidal wrong-radius strict excess, minimally gauged $\Lambda_{\mu_V}^{\mathrm{min}} > \Lambda_{\mathrm{tot}}$ enhancement, $\mu_p/\mu_n$ monotonicity toward $-1$, Abe–Kobayashi–Ohki 3-generation parity counts, and Jarlskog diagonal phase cancellation ($J_{\mathrm{CP}} = 0$). |
| **Total** | **686** | **`P254`–`P283`** | **Eighteen modules, including generated theorem declarations.** |

*(The formal proofs certify the stated reduced algebraic and analytic models. The nonlinear soliton BVP and 3D grid spectrum, soft-breaking quadrature, phenomenological conformal running, and microscopic non-perturbative questions remain numerical or open as stated below.)*

---

## Five-Stage & UV-Frontier Research Index

### Synthesis Reports
* **Stage 1–3 Foundations (`P254`–`P256`):** [`memory/neon/proposals/emergence-252-synthesis.md`](memory/neon/proposals/emergence-252-synthesis.md)
* **Stage 1–2 Continuum Bridges (`P257`–`P260`):** [`memory/neon/proposals/emergence-252-round2-synthesis.md`](memory/neon/proposals/emergence-252-round2-synthesis.md)
* **Unified Wall, Composite Spin-2 & Tree Origin (`P261`–`P263`):** [`memory/neon/proposals/emergence-252-round3-synthesis.md`](memory/neon/proposals/emergence-252-round3-synthesis.md)
* **Stage 3 Condensed Matter & Gravity Gate (`P264`–`P265`):** [`memory/neon/proposals/emergence-252-round4-synthesis.md`](memory/neon/proposals/emergence-252-round4-synthesis.md)
* **Stages 4–5 & Full Five-Stage Closure (`P266`–`P267`):** [`memory/neon/proposals/emergence-252-stage5-synthesis.md`](memory/neon/proposals/emergence-252-stage5-synthesis.md)
* **Microscopic UV Frontiers: Results and Limits (`P268`–`P270`):** [`memory/collab/proposals/emergence-252-uv-frontiers-p268-p270.md`](memory/collab/proposals/emergence-252-uv-frontiers-p268-p270.md)

### Release proposal ledger (`P254`–`P283`)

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
| `P268` | UV Frontier 3 | Chiral-vector soliton quantum clock | Toroidal vector inertia raises zero-speed inertia by `+76.33%`, pulling the leading rigid-rotor gap from `1.6319` to `0.9255 f_pi` (below $m_\pi = 1$). Static 3D grand-spin $K=0..3$ stability on 3 meshes and 2 boxes; leading M1 estimate and resolution-cut Kroll–Wada channel. |
| `P269` | UV Frontier 2 | UV Lorentz protection & running speeds | Superfield-regulated $\mathcal{N}=1$ Wess–Zumino integrand cancels the Collins speed splitting pointwise at $m_{\mathrm{soft}}=0$ across arbitrary $C^2$ spatial cutoffs (quadratically decoupled to $1.97\times 10^{-17}$ at $m_{\mathrm{soft}}/\Lambda=10^{-6}$). Charge-weighted 5-Weyl weak RG retains `65.24% → 21.00%`; interacting fixed-point suppression assumes $\gamma_* \ge 0.5$. |
| `P270` | UV Frontier 1 | Composite tetrad saddle | Reference-free degree-4 polynomial 4-form $W_n(E_+,E_-) \equiv \det(E_+)\,e_n(E_+^{-1}E_-)$ with supplied Einstein–Hilbert kinetic terms reproduces the flat 20D saddle (4 diagonal $\mathrm{Diff}(M)$ null modes, $r_u=-1/2$ and $-1/3$), signed 12D local-Lorentz Hessian (`-2.496 / 0 / +2.496`), and exact detuned Boulware–Deser pole. |
| `P271` | `v0.2` Frontier | Non-rigid rotating soliton clock | Full 2D axisymmetric non-rigid rotating branch ($\Omega_h = 0.93505 < m_\pi = 1$, $\Delta E = 0.80079$), neutral WZW portal ($P_\gamma/\eta^2 = 0.093794$), and $m=2$ shear bound (`6.93425`), dynamically verified in 3D GPU evolution (`collab/openwave-m13-5`). |
| `P272` | `v0.2` Frontier | Dual-stereoma wall-to-soliton unification | Attempt `0002`: bulk $SU(2)$ Wilson-line emergent pion ($f_\pi^2 = 4/(g_5^2 I_0)$), Darboux proof $m_1^{\mathrm{per}} w > \sqrt{3}$, self-consistent AN+induced YM Skyrme $E_4$ BVP ($\kappa_4 = 0.01733$, $M_{\mathrm{cl}} = 1267.5\ \mathrm{MeV}$, $r_{\mathrm{rms}} = 0.459\ \mathrm{fm}$), common-scale wall electron ($0.511\ \mathrm{MeV}$ at $M_e = 701\ \mathrm{MeV}$), and $C_R = +10$ ($+14$ minimal). |
| `P273` | `v0.2` Frontier | 5D $\mathcal{N}=1$ 1/2-BPS wall UV Lorentz protection | Attempt `0002`: 4D $\mathcal{N}=1$ wall superspace completion on compatible adjoint finite-interval domains ($H_-/H_+$ split $2.09\times 10^{-13}$), eigenfunction-derived Yukawa overlaps $[1.0, 0.5885, 0.2959, 0.0878]$, and `P272`-slab sequestering ($\Delta c = 1.23\times 10^{-17}$). |
| `P274` | `v0.2` Frontier | Fermion-to-tetrad HS measure & induced gravity | Attempt `0002`: corrected visible-face mixing $\chi = b/a = (C_R^-/C_R^+)(\Lambda_-/\Lambda_+)^2 = 6.80\times 10^{-6}$ at $\Lambda_-/\Lambda_+ = 1/420$ ($< 8.625\times 10^{-6}$ `P266` LOS proxy), full $(3+1)$D ADM double-coupling Hessian rank 4, derived $\delta\beta_{1,2,3} = 0$, and algebraic 6D relative-Lorentz elimination ($\det H_6 = -64 c^6 c_1^6 \ne 0$). |
| `P275` | Pack 3 (Rows 19, 26–28) | Induced gravity optics, dark matter & cosmology | GEM factor 4, Cassini-safe $\gamma - 1 = -4.535\times 10^{-6}$, numerical null-geodesic deflection ($4.0\times 10^{-6}$ vs GR; $-25\%$ vDVZ control) & Shapiro delay; shadow $B_-=1$ DM soliton ($\sigma/m = 9.26\times 10^{-6}\ \mathrm{cm}^2/\mathrm{g}$ at $1\ \mathrm{GeV}$); Attempt `0002` shared $c_{\mathrm{dS}}=1$ zero-bare-$\Lambda$ HR self-acceleration (Higuchi `36,751 >> 1`, $q_0 = -0.5275$). |
| `P276` | Pack 1 (Rows 2, 5, 6, 20, 23, 29–31) | Electron, EM, waves & Hydrogen orbitals | RTX 3070 5D Maxwell ($v_g = 0.99944c$, $99.98\%$ wall frac, $1.6\times 10^{-15}$ superposition, KK1 $v_g = 0.8669$) & 3D $S^3$ Klein–Gordon ($c^2=0.99978$, max err $7.75\times 10^{-5}$); common $f_\pi$ anchor ($m_e=0.511, m_V=777.1\ \mathrm{MeV}$); $g=2$ + Schwinger + Larmor; Belinfante $J_z = 0.50000\hbar$; 5D KK $1/r$ Coulomb + $r\sim w$ crossover; radial Hydrogen `1s..3d` + wall shift $-7.03\times 10^{-10}\ \mathrm{eV}$. |
| `P277` | Pack 2 (Rows 1, 7, 13–16, 18) | Charge quantization, spin-$\frac{1}{2}$, baryons, deuteron & mesons | RTX 3070 `P272` $80^3$ bound $B=2$ deuteron ($+4.08\%$, corrected axial Braaten–Carson $Q_d = -\frac{1}{5} Q_{zz}^{\mathrm{body}} \approx +0.041\ \mathrm{fm}^2$, legacy archive used $-1/2$, vs unbound toy Set A control) & $B=1$ split barrier ($9.23\times E_1$, snap-back); 720° WZW sign $-1$ vs $+1$ controls; `P272` neutron positive-core/negative-shell ($\langle r_n^2\rangle = -0.295\ \mathrm{fm}^2 < 0$), $m_n - m_p = +1.293\ \mathrm{MeV}$ (fitted strong isospin shift vs EM-only control); $SU(3)$ GMO mesons. |
| `P278` | Pack 4A (Rows 9–11) | Smooth 3-gen leptons, neutrinos & PMNS | Smooth continuum multi-center stereoma overlaps on $H(y)=\operatorname{sech}^2(y/w)$ reproducing $e:\mu:\tau = 1:206.77:3477.2$ (ATG quad ratio `1.000`, Koide `0.666661`); shadow-displaced neutral neutrinos ($\sum m_\nu = 0.0598\ \mathrm{eV}$); unitary PMNS & real-time atmospheric/solar 3-flavor oscillation ODE. |
| `P279` | Pack 4B (Rows 12, 17, 22, 24–25) | Quarks, confinement, weak decays & $B=3, 4$ nuclei | Chiral anomaly-forced $Q_u=+2/3, Q_d=-1/3$; dual-superconductor flux-tube BVP ($\sigma = 0.950\ \mathrm{GeV/fm}$, charmonium $2S-1S = 621\ \mathrm{MeV}$); chiral $V-A$ muon decay ($\tau_\mu = 2.197\ \mu\mathrm{s}$) & neutron beta decay ($\tau_n = 878.9\ \mathrm{s}$, Wu $A_e = -0.1195$); RTX 3070 3D GPU $B=3, 4$ nuclei binding curve. |
| `P280` | Target A | Single-metric warped stereoma unification (zero supplied $Z$) | Eliminates both opposite dielectrics (`P259` $\operatorname{sech}^4$ vs `P272` $\cosh^4$): finite-$b$ 5D $\cosh(y/w)$ slab (induced face gravity + positive face EM kinetic term, universal KSRF-II $\ge 3/2$, exact $\Pi_{V-A}(Q^2)$ DtN) AND NEC-exact vacuum 6D $\mathrm{AdS}_6$ soliton 5D diameter probe ($R_{MN}=-5 g_{MN}$, $m_{a_1}/m_\rho = 1.6679$, $m_{\rho'}/m_\rho = 2.3498$, KSRF-II `1.5019`), plus exact 5D $U(2)$ CS $g_\omega = 8.7194$ and RTX 3070 single-metric Maxwell+$\rho$ & 3D $B=1,2$ GPU runs. |
| `P281` | Target B | Zero-fit hadron & overconstrained $T^2/\mathbb{Z}_2$ flavor predictions | Target B1: exact $\kappa$-independent $m_\rho r_{I=0} = 1.2217$ & $g_A^2(\mu_S/\mu_V) = 0.06985$, plus zero-fit Target A 5D CS + toroidal $\omega$-inertia $B=1$ conventional rotor estimates ($\mu_p/\mu_n = -1.522$ vs PDG `-1.460` [`4.2%`], $\Delta - N = 390.5\ \mathrm{MeV}$, truncated charge-profile $r_p = 0.741\ \mathrm{fm}$, finite-$b=2$ within `<0.25%`). Target B2: verifies all 3 negative $T^2$ discriminators and coprime $T^2/\mathbb{Z}_2$ $(4,5,-9)$ single-Higgs $k=4$ 1-parameter holdout ($m_\tau/m_\mu = 19.12$ vs PDG `16.82`) and 0-parameter $\tau = i\sqrt{3/2}$ ($m_\mu/m_e = 189.1, m_\tau/m_\mu = 18.45$), noting inverted-ordering $(k=0, k=4)$ overlap (`|V_13|=0.966, |V_31|=0.997`). |
| `P282` | Target A+ | Bulk-NEC-exact UV-capped 6D $\mathrm{AdS}_6$ unified stereoma | Resolves `P280`'s bulk-NEC vs. finite-photon-norm split on ONE UV-capped vacuum 6D Einstein $\mathrm{AdS}_6$ soliton 5D antipodal diameter probe ($r_{\mathrm{UV}}/r_0 = 10$, $S = 2.5799$, $a(s) = \cosh^{2/5}(5s/2)$, interior $R_{MN} = -5 g_{MN} \implies$ bulk NEC $= 0$, zero supplied $Z$): finite bulk photon norm (`0.0943`, positive face matching `10.8107`), $m_{a_1}/m_\rho = 1.6802$, universal $\mathrm{KSRF\text{-}II} = 1.5013 \ge 3/2$, derived $\kappa_4 = 0.018927, g_\omega = 8.6884$, and RTX 3070 5D Maxwell+$\rho$ & 3D $B=1,2$ GPU runs. |
| `P283` | Target B+ | Full gauged baryon currents & near-diagonal $T^2/\mathbb{Z}_2$ alignment | Resolves both `P281` debts on `P282`: toroidal wrong-radius discriminator (`1.35e-11`), consistent $\rho_{I=1}^{\mathrm{full}}$ ($\langle r_n^2\rangle = -0.2476\ \mathrm{fm}^2$, `20.4%` closer to PDG), direct $E_2+E_4+\omega$ Noether $g_A = 0.8209$ matching PCAC Ward identity (`6.98e-8`), and minimally gauged isovector moment identity (`2.18e-12`) giving zero-fit **$\mu_p/\mu_n = -1.4431$ (`1.15%` vs PDG `-1.4599`!)**; classifies all 16 Abe–Kobayashi–Ohki 3-gen $T^2/\mathbb{Z}_2$ bundles achieving true near-diagonal alignment (`diag = 0.999, 0.988, 0.989`) on $Q=(5,0,0,+)$ vs $R=6,7$ plus single-Higgs $J_{\mathrm{CP}} = 0$ theorem. |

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

* `--quick` checks proposal manifests, documentation frontmatter and the integrity of the archived P284–P302 JSON files. Run `.venv/bin/python scripts/test_verify_all.py` for negative tests of evidence handling.
* For P284–P302, `HISTORICAL` labels replays of superseded attempts. The runner compares regenerated results for the selected attempts against committed receipts. A pass can reproduce a counterexample. GPU simulations and discovery searches use archived data during ordinary verification. See the [P284 GPU instructions](proposals/P284-wzw-spin-half-statistics/attempts/0002/derivation.md) for the separate exchange replay.
* Full verification runs standalone oracles in isolated temporary directories, replays [`scripts/verify_marvin_sympy.py`](scripts/verify_marvin_sympy.py), checks coverage and builds Lean with the axiom audit. For P271 it checks the branch and the analytic response controls separately. To evolve the coupled modes and compute the radiated signal on the **same** profile, follow the [profile replay](proposals/P271-nonrigid-rotating-clock/attempts/0001/derivation.md#replay).
* To verify only the Lean 4 proofs:

```bash
cd formal && lake exe cache get && lake build
```

---

## Open Microscopic & Non-Perturbative Questions

1. **`P268` / `P271` (Quantum soliton clock):** Does the classical branch yield two localized spin-projected quantum levels after mode mixing and Casimir renormalization? A dressed lifetime requires the transition current and degenerate channels of those states, not just the power from a classical source. The strong and photon couplings still need microscopic matching.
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
