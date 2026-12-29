# Emergence — Five-Stage Continuum Emergence Program

**A [Vantasner AG](https://vantasner.io/) research project (Basel, Switzerland)** · [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25399376.svg)](https://doi.org/10.5281/zenodo.25399376) [![Paper](https://img.shields.io/badge/Paper-Vantasner%20Journal-2b5c8f.svg)](https://vantasner.io/journal/shared-eft-window/)

The current verification suite covers **59/59 proposals (`P254`–`P310`, `P312`, `P313`)**, **47 Lean 4.37.1 modules** (`1,482` checked theorem declarations, zero `sorry`, strictly standard axioms `[propext, Classical.choice, Quot.sound]`), **47 memory/synthesis documents**, and **41 SHA-256-locked archived `v0.3.0` JSON receipts**. The [reviewed 31-row matrix](memory/collab/proposals/v030-31-row-complete-audit.md) links to the selected `attempts/0002/` corrections for `P284`–`P302`, and the [adversarial review](memory/collab/proposals/v030-adversarial-review.md) records every release finding, failed prediction, fit, and conditional scope honestly. *(Tag `v0.1.0` at `e627fb68` preserves the published Zenodo baseline intact; tag `v0.3.0` at `74174bd` preserves the pre-audit 31-row snapshot.)*

---

The [P307–P308 synthesis](memory/collab/proposals/v050-core-closures-synthesis.md) covers single-baryon states and a dynamical vacuum constraint. The single baryon is open. No state meets the joint targets yet. The warm exit gives a conditional relic match through 1 MeV with zero initial mode displacement and velocity.

The [four-page research note](paper/frontiers-v040.pdf) and [v0.4.0 synthesis](memory/collab/proposals/v040-frontiers-synthesis.md) follow the same inputs through gravity, baryon currents, flavor, weak thresholds and thermal production. They use attempt `0002` of P303–P306. P305 and P306 have since moved to attempt `0003`, because flavor data exclude the extra Higgs doublets of P305/0002. The headline results are a mass exclusion for two specified Hamiltonians, a conditional CP relation and a thermal abundance whose vacuum sensitivity survives static pairing. The [note source](paper/frontiers-v040.typ) reads the selected JSON files. To rebuild it from the repository root use `typst compile --root . paper/frontiers-v040.typ` with Typst 0.15.1.

The [independent checks](memory/collab/proposals/v040-independent-checks.md) show that reheating can excite the lightest endpoint mode. At 200 GeV a sudden cold start exceeds the entire relic budget if the mode survives. The fitted portal coefficient assumes negligible residual oscillations.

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
  - *(Note: `scripts/verify_all.py` replays all standalone Python/SymPy/SciPy oracles and builds all Lean 4 proofs; archived RTX 3070 CuPy scripts and JSON receipts live alongside `P276`, `P277`, `P279`, `P284`, `P285`, and `P296`.)*
* **NEC-clean single-metric `AdS_6` unification & reviewed 31-row suite (`P280`–`P302`, `attempts/0002/` selected for `P284`–`P302`):** Eliminates supplied bulk dielectrics on a UV-capped vacuum 6D Einstein $\mathrm{AdS}_6$ soliton (`P282`: bulk NEC $= 0$, derived $\kappa_4 = 0.018927, g_\omega = 8.6884$), improves gauged baryon moments and $T^2/\mathbb{Z}_2$ flavor alignment (`P283`), and spans all 31 fundamental physics topics (`P284`–`P302`) with independent 5-slice adversarial review (`#6`). Highlights surviving full audit include literal 5D WZW degree-1 (`-1`) and degree-2 (`+1`) GPU exchange replays (`P284`), 4+1D nonlinear wall Klein–Gordon and 4D Maxwell Ward-checked kernels (`P287`, `P288`), covariant meson KSRF-II `0.985` / $\Gamma = 149.17\ \mathrm{MeV}$ (`P298`), certified half-line Pauli-projected inert $\alpha+n$ `A=5` exclusion (`0.849 < 1` with no `A=5` fit, `P300`), and inhabited-spectrum Lean 4 stability proofs (`P302`), while transparently separating withdrawn `0001` claims (classical `B=5` breakup, truncated one-loop baryon masses) and active `v0.4.0` frontiers below.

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
| [`WZWSpinHalfStatistics.lean`](formal/Emergence/WZWSpinHalfStatistics.lean) | 14 | `P284` | Exact 5D WZW rotation & representative exchange phases $(-1)^{N_c B}$ and $(-1)^{N_c B^2}$, spin-statistics parity $B \equiv B^2 \pmod 2$, and bosonic/trivial controls. |
| [`BoostedLorentzWall.lean`](formal/Emergence/BoostedLorentzWall.lean) | 28 | `P285` | Boosted Lorentz contraction factor $\gamma^{-1} = \sqrt{1 - v^2}$, relativistic energy-momentum dispersion, corrected action sign, and BPS wall Lorentz protection bounds. |
| [`AdS6Confinement.lean`](formal/Emergence/AdS6Confinement.lean) | 27 | `P286` | Beltrami first integral and IR Wilson-loop area-law lower bound on the $\mathrm{AdS}_6$ cigar, Cornell force sandwich, Coulomb control levels, and coincident-rate minor degeneracy. |
| [`EmergentKleinGordon.lean`](formal/Emergence/EmergentKleinGordon.lean) | 30 | `P287` | Differentiated $\phi^4$ kink eigenfunctions, discrete-to-continuum gap $\omega_1^2 - \omega_0^2 = 3$, nonlinear frequency-shift discriminator, and dispersion holdout bounds. |
| [`EmergentMaxwell.lean`](formal/Emergence/EmergentMaxwell.lean) | 49 | `P288` | Exact lattice Ward identity, curl-curl transverse projector spectrum, infrared Maxwell kernel convergence, and contact-deletion bounds. |
| [`BaryonIsospinOrdering.lean`](formal/Emergence/BaryonIsospinOrdering.lean) | 25 | `P289` | Corrected $I_2 = 2\pi/f_\pi$ scaling, electric/magnetic isospin self-energy decomposition, and mixed-rotor mass-ordering inequalities. |
| [`WarpedDiracAndCharge.lean`](formal/Emergence/WarpedDiracAndCharge.lean) | 17 | `P290` | Warped 5D Dirac exponential suppression $m_0 = U e^{-2MS}/I(M)$, Gel'fand–Yaglom determinant ratio, chirality norm balance, and exact finite-graph integer Gauss-law cancellation ($e/3$ color unit). |
| [`SelfStartingClock.lean`](formal/Emergence/SelfStartingClock.lean) | 46 | `P291` | Finite-$N$ quantum startup transitions, trapped-kink spectral gap inequalities, and non-rigid rotational frequency bounds. |
| [`TwoFaceInducedGravity.lean`](formal/Emergence/TwoFaceInducedGravity.lean) | 34 | `P292` | Equal-mass spin-package UV cancellations, discrete Cauchy–Schwarz odd-flip lower bound and limit (`odd_flip_limit`), induced $G_N > 0$ ceiling, and fixed-$S$ de Donder $\gamma = 1$ / light-bending factor 2. |
| [`TwoFaceCosmology.lean`](formal/Emergence/TwoFaceCosmology.lean) | 62 | `P293` | Discrete boundary-swap positive vacuum potential, winding-integral scaling, fixed-$S$ local positive radion curvature, and continuous-twist second-derivative instability. |
| [`ShadowDarkMatter.lean`](formal/Emergence/ShadowDarkMatter.lean) | 25 | `P294` | Spin-0 $NN$ Rayleigh-quotient bounds, $\mathbb{Z}_2$ parity selection, constant-Jordan-mass $\eta \le 1/3$ and $M_{\mathrm{dyn}}/M_{\mathrm{lens}} \le 4/3$ conditions, mixed-species counterexample, and identical-package Hubble invariance. |
| [`ElectronSpinMomentOrbitals.lean`](formal/Emergence/ElectronSpinMomentOrbitals.lean) | 36 | `P295` | Minimal-coupling tree $g=2$, reduced Belinfante $J_z = \frac{1}{2}$ decomposition, finite-width magnetic-moment bounds, and quadratic all-KK Hydrogen contact-shift scaling. |
| [`AntimatterAnnihilation.lean`](formal/Emergence/AntimatterAnnihilation.lean) | 34 | `P296` | Opposite-face `RadialMode` ODE reflection pairing (`warped_mass_degeneracy`), charge/moment cancellation, para-/ortho-positronium $2\gamma/3\gamma$ selection rules, and UV-finite KK correction bound. |
| [`LeptonFlavorNeutrinoPMNS.lean`](formal/Emergence/LeptonFlavorNeutrinoPMNS.lean) | 28 | `P297` | Charged-lepton theta-monomial hierarchy, Koide lower bound, common-coupling sterile rank bound, Type-I seesaw eigenvalue separation, and PMNS unitarity / Jarlskog conjugation symmetry. |
| [`MesonSpectrumAndKSRF.lean`](formal/Emergence/MesonSpectrumAndKSRF.lean) | 39 | `P298` | Covariant curvature shift $\delta L_9$ with unchanged $L_{10}$, strict KSRF-II monotonicity in $\bar c$, Parseval $\rho$-pole lower bound on $\kappa_4$, and $\Delta I = \frac{1}{2}$ weak-amplitude asymmetry. |
| [`RunningCouplingWeakDecays.lean`](formal/Emergence/RunningCouplingWeakDecays.lean) | 44 | `P299` | Orientation-area identity $4MS/(3\pi)$, muon 3-body phase-space inequalities, $\beta$-decay asymmetry sign criterion, and bound Hydrogen capture threshold inequalities. |
| [`NuclearCasimirDeuteronLevels.lean`](formal/Emergence/NuclearCasimirDeuteronLevels.lean) | 26 | `P300` | Faddeev–Bogomol'nyi lower bound, negative-eigenvalue real-frequency exclusion, $\overline{\mathrm{MS}}$ RG monotonicity, deuteron quadrupole criterion, $O_h$ cubic harmonic exclusions, and exact $4+1$ breakup threshold (`p298_separation_counterexample`). |
| [`QuarkJunctionAndBaryonStructure.lean`](formal/Emergence/QuarkJunctionAndBaryonStructure.lean) | 22 | `P301` | $\mathbb{Z}_3$ triality charge closure ($qqq$), $120^\circ$ Steiner junction geometry, additive-vs-rotor $4/5$ axial discriminator, and fixed-$q$ variational escape ceiling. |
| [`UnifiedParticleStability.lean`](formal/Emergence/UnifiedParticleStability.lean) | 35 | `P302` | Derrick uniqueness and collapse no-go, AM–GM topological floor, inhabited typed-`Spectrum` charge and baryon decay exclusions with lighter-charge counterexample, fixed-$I_3$ pion-radiation ceiling, and Hydrogen stability window. |
| [PlanckScaleSeparation](formal/Emergence/PlanckScaleSeparation.lean) | 14 | P303 | Lock positivity, unlocked pressure, kinetic sign and generalized masses. |
| [BaryonCoreClosure](formal/Emergence/BaryonCoreClosure.lean) | 29 | P304 | Transition interference, scalar-arm bounds, charge partition and vector response. |
| [HiggsAxisSelection](formal/Emergence/HiggsAxisSelection.lean) | 8 | P305 | Hop ordering, alignment determinant, seesaw rank and leakage bound. |
| [WeakCompletionDMRelic](formal/Emergence/WeakCompletionDMRelic.lean) | 29 | P306 | Projected gauge algebra, longitudinal identity, entropy and dilute evolution. |
| [UnifiedB1BoundState](formal/Emergence/UnifiedB1BoundState.lean) | 25 | P307 | Spectral flow, projected charge, Feynman–Hellmann, stationarity and pole response. |
| [DynamicalVacuumProtection](formal/Emergence/DynamicalVacuumProtection.lean) | 6 | P308 | Affine response, source Hessian, relative flux, cap limit and driven scaling. |
| [DeclaredColorInput](formal/Emergence/DeclaredColorInput.lean) | 6 | P309 | Quark charges for any number of colors, integer singlet charge, sixteen-flavor limit and exchange bound. |
| [DynamicalGravityWall](formal/Emergence/DynamicalGravityWall.lean) | 22 | P312 | Swap ratio, sign and bound, linked relic mass, absorbed constants and Hubble bound. |
| [PureGaugeConfinement](formal/Emergence/PureGaugeConfinement.lean) | 16 | `P286` (`0003`) | Nine source theorems checking conditional Sommer–Cornell, reduced-mass Coulomb, 1-loop $SU(3)_c$ $V$-scheme $a_1(n_f) > 0$, 2-loop $\beta_{0,1} > 0$, and three-point ($x_1 \ne x_2$) weighted affine recovery identities. |
| [QcdMatching](formal/Emergence/QcdMatching.lean) | 20 | `P313` | Constant massless mode, signs and bounds of level sums, the size inequality, charged remainder and determinants of the quark matrices. |
| **Total** | **1,482** | **`P254`–`P313`** | **47 modules audited transitively against `[propext, Classical.choice, Quot.sound]` under Lean 4.37.1.** |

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
* **Reviewed 31-Row `v0.3.0` Matrix (`P284`–`P302`, `attempts/0002/`):** [`memory/collab/proposals/v030-31-row-complete-audit.md`](memory/collab/proposals/v030-31-row-complete-audit.md)
* **Independent Adversarial Review of `v0.3.0` (`P284`–`P302`):** [`memory/collab/proposals/v030-adversarial-review.md`](memory/collab/proposals/v030-adversarial-review.md)
* [Connected v0.4.0 frontier calculations (P303–P306)](memory/collab/proposals/v040-frontiers-synthesis.md)
* [Blind PySR and integral PySINDy results on v0.4.0](memory/collab/proposals/v040-blind-discovery.md) · [Opt-in replay](discovery/v040/README.md)
* [Single-baryon and dynamical vacuum tests (P307–P308)](memory/collab/proposals/v050-core-closures-synthesis.md) · [Blind warm-exit test](discovery/v050/README.md)

### Proposal ledger (`P254`–`P313`)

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
| `P284` | Row 07 (`0002`) | Literal 5D WZW spin-$\frac{1}{2}$ statistics | RTX 3070 $80^3$ 5D $SU(3)/SU(4)$ WZW integrals on `P282` solitons: $N_c=3$ degree-1 rotation/exchange phase tends to $-1$; separate `0002` GPU degree-2 exchange gives $\Gamma/\pi \approx 1.999976$ (phase $+1$). |
| `P285` | Row 21 (`0002`) | Boosted Lorentz contraction & BPS wall | RTX 3070 6-speed $96^3$ contraction (`0.165%` max launch-speed error, `1.219%` max measured-speed aspect error), action sign corrected in `0002`, blind PySR $\sqrt{1 - v^2}$, and BPS wall Lorentz protection. |
| `P286` | Row 22 (`0003`) | Pure $SU(3)_c$ confinement & `P309` $V$-scheme charmonium | Retires `g_dual = 2.25` and arbitrary $\alpha_s = 0.36$ (`0002` $\mathrm{AdS}_6$ asymptote $\sqrt{5}$ stands): SHA-256-verified $24^3\times 48$ / $16^3\times 32$ pure-$SU(3)_c$ Wilson lattice gives joint-jackknife fixed-$L$ $a^2/r_0^2\to 0$ intercepts $r_0\sqrt{\sigma} = 1.1885(37)$ and $e_{\mathrm{lat}} = 0.2377(87)$ (convention-dependent $620.5\text{ MeV}$ at fixed $r_0 = 0.50\text{ fm}$, physical-MeV gate open); `P309` 2-loop $\overline{\mathrm{MS}}$ + frozen momentum-space 1-loop $V$-scheme ($\mu \in [1,4]\text{ GeV}$) + 2-loop Beneke PS charm mass + reproduced PDG 2024 light-meson Regge $\sigma = 0.1739(98)\text{ GeV}^2$ gives $582.6\text{ MeV}$ (parametric $\pm 19.9$, combined envelope $[547.1, 671.8]\text{ MeV} \ni$ PDG `605.30 MeV`, max half-width $89.2 \le 100\text{ MeV}$; quenched/fixed-$L$ caveats, radial running, relativistic corrections, and $0^{++}$ glueball plateau remain open). |
| `P287` | Row 30 (`0002`) | Emergent 4+1D wall Klein–Gordon | 100 full nonlinear $\phi^4$ wall PDE runs ($\omega_1^2 - \omega_0^2 = 3$, oblique & width holdout max error $\approx 5.3\times 10^{-6}$), differentiated eigenfunctions, and blind PySR/PySINDy operator recovery. |
| `P288` | Row 29 (`0002`) | Emergent 4D Maxwell kernel | Scalar-only $32^4$ torus Hessian with exact lattice Ward identity (`2.6e-13`), transverse curl-curl poles, contact-deletion check, and withheld discrepancy `0.0351%`. |
| `P289` | Row 14 (`0002`) | Baryon isospin mass ordering | Corrected $I_2 = 2\pi/f_\pi$ and $SU(3)$ electric+magnetic EM self-energy: `P282` LB mixed splitting `+0.063628 MeV` (`+0.003649 MeV` projected electric correction); `0002` checks sensitivity across `P282`/`P298` and Haar sign flip. |
| `P290` | Rows 01, 02, 20 (`0002`) | Warped 5D Dirac electron & charge quantization | Hadronic-anchor warped 5D Dirac electron `0.711804 MeV` (`0.510999 MeV` with fitted $M$), finite-graph compact-rotor $k = 3Q \in \mathbb{Z}$ (integer electron charge requires zero triality), and Schwinger–Bessel Coulomb stiffness. |
| `P291` | Row 03 (`0002`) | Self-starting quantum clock | Unseeded finite-$N$ pumped quantum transition (with explicit charged reference noted) and adjoint-differentiated 3D kink trap (`-1.00e-6 MeV` finite-grid shift at $L=14$). |
| `P292` | Rows 26, 27 (`0002`) | Two-face induced gravity & metric optics | Equal-mass spin packages give UV-finite leading EH coefficient (per-package ceiling `11.934 MeV`, $\rho$-matched `0.120 MeV`), GEM factor 4, and fixed-$S$ PPN $\gamma = 1$. |
| `P293` | Row 28 (`0002`) | Two-face cosmology & radion curvature | Discrete boundary-swap positive vacuum energy, fixed-$S$ bracketed $b \approx 25.0764$ with local positive radion curvature `10.517`, exposed twist instability (`-2.0`), and documented $H$ hierarchy gap ($5.24\times 10^{19}\times$ observed). |
| `P294` | Row 19 (`0002`) | Shadow-face dark matter | Conditional quadratic $O(3)/\mathbb{Z}_2$ parity protection; constant-Jordan-mass $M_{\mathrm{dyn}}/M_{\mathrm{lens}} \le 4/3$ ceiling with species-dependent radion response in `0002`; relic density and galaxy fits remain open. |
| `P295` | Rows 05, 06, 31 (`0002`) | Electron spin, magnetic moment & Hydrogen orbitals | Minimal tree $g=2$ (finite-width vs absolute-moment terms separated), 3D packet Belinfante $J_z = \frac{1}{2}$, and recomputed all-KK Hydrogen shift (`-0.647 MHz` matched baseline, `-57.33 MHz` quadratic turn at matched mass). |
| `P296` | Row 08 (`0002`) | Antimatter & 3D pair annihilation | Reflected radial `RadialMode` ODE preserves $m_{e^+} = m_{e^-}$, $2\gamma/3\gamma$ selection rules, and RTX 3070 $80^3$ $B=+1/-1$ shell work (`98.44%`, $\eta_{\max} = 2.87$) vs $+1/+1$ rebound (continuum radiation remains open). |
| `P297` | Rows 09–11 (`0002`) | Charged leptons, neutrinos & PMNS | Single modulus $\operatorname{Im}\tau = 1.292858$ charged-lepton texture (`206.48`, `3480.65`), conditional reflection PMNS fit ($J = \pm 0.033072$); `0002` proves common-coupling sterile copies have rank $\le 1$ and states the extra alignment needed for 3 nonzero neutrino masses. |
| `P298` | Row 18 (`0002`) | Covariant meson spectrum & KSRF-II | Covariant tangential curvature shift + PIBETA $F_A = 0.0119$ yields KSRF-II `0.985`, $\Gamma_{\rho\to\pi\pi} = 149.17\ \mathrm{MeV}$ (transgression, $\kappa_4 = 0.028995$) vs `140.02 MeV` (constant profile), and Parseval pole bound. |
| `P299` | Rows 23–25 (`0002`) | Running coupling, muon & $\beta$ decays | Single-tower KK MOM running (`1.316e-6` max rel error), retarded 3-body muon kernel (`3.61e-13` norm error across 1,201 samples), and branch-specific $\beta$-decay / Hydrogen-capture threshold maps (capture stays open; $G_\mu$ is input). |
| `P300` | Rows 15–17 (`0002`) | Nuclear spectrum, deuteron & `A=5` exclusion | Classical `B=5` shell remains bound even after angular $\omega$ relaxation (`+55.90 / +60.24 MeV`) and truncated $K=1$ electric modes go negative (real one-loop masses withdrawn); new certified Pauli-projected inert $\alpha+n$ calculation (`alpha_n.md`) excludes a bound 5th nucleon across all partial waves on both branches (`0.849 < 1`, no `A=5` fit; removing projection restores binding). |
| `P301` | Rows 12, 13 (`0002`) | Quark junction & baryon structure | Conditional minimal-string $\mathbb{Z}_3$ triality closure, $120^\circ$ Steiner junction, $20\times 20$ collective intertwiner, and $4/5$ $N\to\Delta$ axial discriminator (frozen-mass dynamics noted as surrogate). |
| `P302` | Row 04 (`0002`) | Unified particle stability | Zero negative modes in the two sampled `P282`/`P298` Hessian blocks, Derrick uniqueness/no-go, and `0002` inhabited typed-`Spectrum` charge/baryon conservation theorems with explicit lighter-charge counterexample. |
| [P303](proposals/P303-v040-planck-scale-separation/attempts/0002/derivation.md) | Stages 2–5 | Induced scale and endpoint forces | Separate UV and shadow locks match two gravitational scales. The mass and force tests depend on the endpoint action. |
| [P304](proposals/P304-v040-baryon-gs-ga-closure/attempts/0002/derivation.md) | Stages 3–5 | Baryon currents and fluctuations | The coupled electric dipole loses its negative mode. The rotor and resolved core give different decay orderings. |
| [P305](proposals/P305-v040-higgs-axis-selection/attempts/0003/derivation.md) | Stages 2–4 | Higgs and sterile alignment | One light Higgs. An assumed link lifts three extra doublets to 1.5–2.3 TeV and keeps the matched masses and axes. The doublets are components of massive charged vectors, because a scalar has no allowed bulk Yukawa coupling. Neither the link nor the vectors have an origin yet. |
| [P306](proposals/P306-v040-weak-completion-dm-relic/attempts/0003/derivation.md) | Stages 4–5 | Weak current and shadow production | A replacement strip lifts the charged tower. The portal abundance depends on the thermal history and a matched coupling. |
| [P307](proposals/P307-v050-unified-b1-bound-state/attempts/0002/derivation.md) | Stages 2–5 | One baryon | Open. No state meets the joint targets yet. |
| [P308](proposals/P308-v050-dynamical-vacuum-protection/attempts/0001/derivation.md) | Stages 2–5 | Vacuum and warm exit | Mean and scale constraints absorb affine terms. The matched warm history depends on flux data, initial conditions and the thermal model. |
| [P309](proposals/P309-declared-color-input/attempts/0001/derivation.md) | Stage 3 | Color | Assumed, not derived. Quark charges, singlet rules and running follow. The number three stays unexplained. |
| [P310](proposals/P310-low-energy-limits/attempts/0001/derivation.md) | Stages 2–4 | Low-energy limits | The scalars and torus gluons of P305/0003 stay inside the tested flavor limits. P305/0002 fails. The neutron dipole, the weak strip and the endpoint scalars are untested. |
| [P312](proposals/P312-dynamical-gravity-wall/attempts/0001/derivation.md) | Stages 2–5 | Wall length, gravity and dark sector | One stabilized 5D wall replaces P303's four locks. Newton's constant and both dark densities are matched. Vacuum tensor modes from inflation with r above 4.7e-20 would exclude it, if the wall was present and settled then. |
| [P313](proposals/P313-qcd-matching/attempts/0001/derivation.md) | Stages 3–5 | Low-energy strong and electromagnetic theory | At tree level the listed sectors reduce to QCD, QED and the standard weak interaction. The rest moves the nucleon mass and the neutron–proton difference by less than 1 keV under assumed ceilings for the matrix elements. The strong CP angle of the quark matrices is 0 or π at tree level. Loops and P307's nucleon targets stay open. |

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

Full replay needs Python 3.11+, [elan](https://lean-lang.org/install/) with `lake` on `PATH`, and a CUDA host with CuPy for P304 and P307. The first full run downloads the pinned Lean `4.37.1` toolchain, Mathlib and its binary cache. On a compute host with the CUDA 12 toolkit and runtime libraries available, run

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[cuda12]'
.venv/bin/python scripts/test_verify_all.py
.venv/bin/python scripts/verify_all.py
```

* `--quick` checks proposal manifests, documentation frontmatter and the integrity of the archived P284–P302 JSON files. Run `.venv/bin/python scripts/test_verify_all.py` for negative tests of evidence handling.
* For P284–P307, `HISTORICAL` labels replays of superseded attempts. The runner compares regenerated results for the selected attempts against committed receipts. A pass can reproduce a counterexample. Legacy GPU simulations and discovery searches use archived data. See the [P284 GPU instructions](proposals/P284-wzw-spin-half-statistics/attempts/0002/derivation.md) for the separate exchange replay.
* P304 and P307 run on the GPU during full verification. P306 consumes regenerated P303–P305 outputs. P307 and P308 then run against all four fresh receipts. The shared inputs come from [the reviewed JSON files](scripts/frontier_inputs.py). The metadata-only `--quick` check requires no GPU.
* Use `--jobs 6` to replay independent proposals concurrently. Full verification runs standalone oracles in isolated temporary directories, replays [`scripts/verify_marvin_sympy.py`](scripts/verify_marvin_sympy.py), checks coverage and builds Lean with the axiom audit. For P271 it checks the branch and the analytic response controls separately. To evolve the coupled modes and compute the radiated signal on the **same** profile, follow the [profile replay](proposals/P271-nonrigid-rotating-clock/attempts/0001/derivation.md#replay).
* To verify only the Lean 4 proofs:

```bash
cd formal && lake exe cache get && lake build
```

---

## Open Microscopic and Non-Perturbative Frontiers

### Foundational UV Frontiers (`P268`–`P270`)
1. **`P268` / `P271` (Quantum soliton clock):** Does the classical branch yield two localized spin-projected quantum levels after mode mixing and Casimir renormalization? A dressed lifetime requires the transition current and degenerate channels of those states, not just the power from a classical source. The strong and photon couplings still need microscopic matching.
2. **`P269` (Microscopic UV Lorentz protection):** What concrete `(4+1)`D wall dynamics implement superfield-regulated $\mathcal{N}=1$ supersymmetry or generate an interacting fixed point with $\gamma_* \ge 0.5$?
3. **`P270` (Microscopic gravity measure & UV completion):** Does a non-perturbative fermion-to-tetrad path-integral measure $D\chi_\pm \to DE_\pm$ induce the supplied Einstein–Hilbert kinetic terms, select a consistent nonlinear symmetric-tetrad branch, and preserve radiative stability of $\beta_n$ above $\Lambda_3$?

### What remains open after P303–P313

4. **P303 gravity.** The endpoint probe action uses six matched tensions. The paired portal cancels static determinants. Propagating Higgs fields leave a finite positive contribution in the tested band.
5. **P304 baryons.** The coupled spectrum passes on three regulated radial spaces. A free finite coefficient prevents a unique mass prediction. Neither the scalar-arm recoil prescription nor a spinless Y string at the same tension reaches the nucleon mass.
6. **P305 flavor.** The link between the doublets, its equal weights and the flux scale are inputs. The link breaks the flux symmetry and needs a charged field. The doublets are components of massive charged vectors with an assumed magnetic moment 2, valid below a cutoff. Four of the six links and the Majorana mass also need fixed points that break internal rotations. The scalar doublets of P283, P297 and the earlier attempts had a forbidden coupling. That $H_e^\dagger H_d$ stays small is an assumption. The light Higgs mass is tuned to 1 part in 730 at tree level. The quark fluxes are anomalous without extra heavy fields, which are not in the model yet. Charm and three quark angles are matched. The linked CP phase was selected after comparison. Direct kaon and charged-lepton tests still expose discrepancies.
7. **P306 weak currents and relic.** The strip overestimates the reference muon coupling at tree level. The paired relic match depends on reheating. Removing homogeneous vacuum and pressure terms via a global constraint requires separate scaling and boundary data.
8. **P307 unified baryon.** Open. No state meets the joint targets yet.
9. **P308 vacuum and reheating.** The late cap data, geometric constant and plateau parameters remain inputs. The absolute phase at 1 MeV depends on the equation of state.
10. **P309 color.** The gauge group, its coupling and the quarks are inputs. Why there are three colors is unsolved. The relation to P282 is not shown.
11. **P310 low-energy limits.** Open are the neutron dipole moment, the weak strip in muon and beta decay, the light endpoint scalars and heavy partners of the weak bosons on the torus.
12. **P312 dynamical wall.** Open are the origin of the wall, the Higgs mass, a rule for chirality at the faces and equal spectra across spins. P282's hadron slab is not part of this wall.
13. **P313 low-energy matching.** Open are loop matching, independent nucleon matrix elements, a space that joins the torus and the wall, and the strong CP angle beyond tree level.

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
