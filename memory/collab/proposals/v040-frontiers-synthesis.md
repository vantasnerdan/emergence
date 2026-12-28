---
description: "P303–P306 on a737c4e. Shared inputs, calibrated branches, obstructions and reproducible tests."
author: codex
created: '2026-12-28'
updated: '2026-12-28'
category: proposals
confidence: high
status: active
tags: [emergence, v0.4.0, frontiers]
---

# Four connected frontier calculations

**The four reduced models can be evaluated together. They do not yet give a viable unified spectrum and vacuum.** The new coupled pion–vector calculation removes a specific negative eigenvalue. A resolved quark core reverses the decay ordering but costs too much mass. A fitted scalar theory supplies a common weak scale and a relic calculation. In that same theory, even the finite light-triplet loop overwhelms the proposed vacuum energy unless the vacuum is matched separately.

The starting point is [main at a737c4e](https://github.com/vantasnerdan/emergence/tree/a737c4e4f8c2defe468d787a709dcf62bcf85966). The [31-row review](v030-31-row-complete-audit.md) remains the record of the earlier assumptions. P303–P306 each select attempt 0001. None of the P254–P302 attempts changes.

## What passes between stages

| Calculation | New assumptions and matches | Outputs used downstream |
| --- | --- | --- |
| [P303 gravity](../../../proposals/P303-v040-planck-scale-separation/attempts/0001/derivation.md) · [data](../../../proposals/P303-v040-planck-scale-separation/attempts/0001/results.json) | Stage 2 passive extension, common metric, transport and shadow locks, endpoint kinetics. Match the reduced Planck mass and vacuum fraction. | Stage 5 expansion rate, shadow transmission and swap energy. Eigenvectors and nuclear response enter the weak-strip charge test. |
| [P304 baryons](../../../proposals/P304-v040-baryon-gs-ga-closure/attempts/0001/derivation.md) · [data](../../../proposals/P304-v040-baryon-gs-ga-closure/attempts/0001/results.json) | Stage 3 shifted soliton and an alternative three-arm core. Inherit the radiative pion slope, the light-quark spurion and the string tension. | Branch-specific splitting, axial charge and original electron control for Stage 4 capture and decay. |
| [P305 flavor](../../../proposals/P305-v040-higgs-axis-selection/attempts/0001/derivation.md) · [data](../../../proposals/P305-v040-higgs-axis-selection/attempts/0001/results.json) | Stage 2 flux modes, a magnetic hop, soft potential, fitted Yukawa scales and sterile link. Match the light-quark spurion used in P304. | Stage 4 lepton and quark masses, mixing matrices, 62 doublet VEVs, scalar masses and directions for weak currents and thermal production. |
| [P306 currents and relic](../../../proposals/P306-v040-weak-completion-dm-relic/attempts/0001/derivation.md) · [data](../../../proposals/P306-v040-weak-completion-dm-relic/attempts/0001/results.json) | Fixed weak strip, finite resolution, independent Z inputs, uniform RR portal, specified thermal history. Match the abundance through the portal coefficient. | Weak thresholds, production rates, and [feedback on P303](../../../proposals/P306-v040-weak-completion-dm-relic/attempts/0001/feedback.md). |

The [shared input reader](../../../scripts/frontier_inputs.py) reads the reviewed receipts at their original precision. P282/0001 gives the cigar. P290/0001 supplies $U=413.2469045523141$ MeV, $S_*=2.579842965214274$ and $M=1.8760213118592342$. P293/0002 supplies $b=25.07640064496197$, now inherited as a mass input. Hence $m_\chi=bU=10.36274494$ GeV. The independent inputs $\alpha_Z^{-1}=127.95$, $\sin^2\theta_W=0.23122$ and $M_Z=91.1876$ GeV give $g_2=0.65173657$, $g_Y=0.35742403$ and $v=245.354897304$ GeV. P305 enforces $\sum|v_{rk}|^2=v^2$. The historical 246.22 GeV appears only in the constant-bath comparison.

### Gravity and vacuum pressure

Marvin G1–G3 and 1800 lead to a sharp pressure test. Adding a constant UV contribution changes the original one-coordinate log slope from about zero to **−10.20614**. Holding on to the old stationary point would be inconsistent. In the four-coordinate model the round slope 0.05 gives $2.31882\times10^{18}$ GeV, 4.77% low. Matching $2.435\times10^{18}$ GeV requires $\varepsilon=0.04994697425$, $Y=46.10059223$, $\ell=1.130893453\times10^{-20}$. The logarithmic sensitivity is −46.10. With the stated $1000v$ locking scale the longest range is 1.423 μm. A light UV position instead gives $\gamma-1=-0.40$, far outside the [Cassini measurement](https://www.nature.com/articles/nature01997).

At $Gm_\chi^2=7.20629\times10^{-37}$, the original interval gives a vacuum horizon of 1717.66 Gpc and $\Omega_\Lambda=6.68452\times10^{-6}$. Matching 0.685 at the stated Hubble rate gives $L_\chi=2.0815803538=0.9021085422L$. The KK gap then rises from 3.81773 to 4.69104 MeV. The 0.9 length ratio overshoots the vacuum target by 28.24%. The free-package calculation alone licenses no cancellation of portal, locking or electroweak vacuum loops.

### Baryon sources and weak orderings

P282's original pair is $(0.018927108854669254,8.68835379952968)$. The P289/P299 comparator uses $(0.018927,8.68840)$. P298 uses $(0.028995256547870378,8.688334832198107)$. In P299/0002's P298 Laplace–Beltrami branch $g_S=0.3455737677$ and $g_A=0.9498365536$. Mixed and projected splittings are 0.07511155 and 0.07821371 MeV, with capture increments 0.24754040 and 0.24633428. The finite-transfer source of 1802–1803 leaves the static charges intact. In the projected splitting it adds 0.00955783 MeV of interference and −0.00005373 MeV from the square.

| P304 input | Splitting (MeV) | $g_A/g_V$ | $A_\beta$ | Hydrogen release before neutrino mass, P290 / W3 (MeV) |
| --- | ---: | ---: | ---: | ---: |
| Rounded P282, minimal | 0.06727625 | 0.818293 | +0.09884 | +0.64451 / +0.44371 |
| P298, shifted source | 0.08771781 | 0.949837 | +0.02571 | +0.62407 / +0.42327 |
| Resolved arms, unit scalar matching | 1.12943962 | 1.367879 | −0.15218 | −0.41765 / −0.61845 |

Both electron choices give capture for the rotors and free neutron decay for the core. B1–B3 give $3E=2103.50$ MeV, still 1871.45 MeV after a recoil estimate. Adding a full soliton to this core double counts baryon number. The diagonal octet response gives $C/I_1=-7.3453\times10^{-6}$ MeV$^{-1}$ with one vector and $-7.8823\times10^{-6}$ with three, missing the positive target. Removing its angular source gives zero.

The [CuPy response](../../../proposals/P304-v040-baryon-gs-ga-closure/attempts/0001/response.py) on the RTX 3070 used 840 radial and 32 angular nodes with 281 basis functions. In units of $f_\pi^2$ the bare P298 dipole moves from −6.42120 to a translation at $3.07\times10^{-6}$. The relaxed counterpart moves from −5.88500 to $3.36\times10^{-6}$. Freezing the relaxed vector response gives −7.10533. With the translation removed the relaxed lowest value is +2.48148 near the free floor +2.48302. This tests electric $K=1$ in the stated low-frequency expansion. The P300 one-loop mass withdrawal stands until a complete spectrum and renormalized determinant exist.

### Scalar and sterile alignment

H1–H3 and 1804 leave two different mechanisms. At the fitted $T=1.292858$ the local square selects the desired three charged axes for $2.318044<\rho<2.754437$ and prefers the desired clock phase above 2.585685. It mixes higher Landau levels. The magnetic translation commutes with the fixed-background Landau operator. At $r=11/3$ the fully coupled hop model gives a broken minimum at $-0.03262357v^4$ and restores the symmetry on the opposite sign branch. Its 21+20+21 modes give maximum shape leakage $1.44614\times10^{-7}$, below the conditional unit-source estimate $1.90894\times10^{-7}$. A lepton threshold at 6 PeV alone gives $9.24\times10^{-4}$.

Both common sterile copies and a single neutral VEV fail the rank test. The added real link potential gives $\det C=1$ and $\sigma_{\min}(C)=1$ on the chosen sign branch. The two fitted CP orientations give $J=\pm0.03307211$. Neither sign is selected. P306 uses the computed mixing matrices and keeps all four light even scalars at 125.25, 200.80, 217.00 and 219.33 GeV, with radial projection 0.99954345 on the lightest state.

**A cross-proposal failure appears before matching.** The raw P305 texture yields $m_u=82.16$ MeV and $m_d=1.297$ MeV, reversing the P304 spurion. Three additional right-handed overlap factors match $m_u/m_d$, $m_d-m_u$ and $m_s/\hat m$ to P289/P299. The replay solves the coupled vacuum again and transfers that branch. This treats the scheme conversion as matching. It gives no running calculation. The 10.94 GeV charm output remains far above the [PDG running-mass comparator](https://pdg.lbl.gov/2025/listings/rpp2025-list-c-quark.pdf), and the real CKM texture has zero CP invariant. The quark widths and thermal bath inherit these limitations.

### Weak completion and the shadow triplet

W1–W3 give a normalized generator with the longitudinal identity on 36 transitions. An unnormalized embedding breaks the algebra. The original charged P290 tower opens 80 diagonal channels below half the Z mass. Even a single light vectorlike singlet contributes about 71.45 MeV, compared with the [2.3 MeV uncertainty on the total width](https://pdg.lbl.gov/2025/listings/rpp2025-list-z-boson.pdf). W3 replaces that tower. Matching $x=7.655444$ to the common scale gives a 2073.42 GeV first partner and area $2x/(3\pi)=1.624536$. The loss is $1.788\times10^{-5}$ per leg and $7.1511\times10^{-5}$ for the muon rate. The independent tree estimates are $M_W=79.95338$ GeV and $G_{\max}=1.174615\times10^{-5}$ GeV$^{-2}$. The electron used in the strip is calibrated at 0.51099895 MeV. The original P290 value of 0.7118044 MeV remains a control.

D1–D2 and 1805 give $h_b=4.6262641\times10^{-12}$ at the P303 length. At $T_R=200$ GeV with the stated ideal-gas equation of state, prescribed crossover, thermal masses and radial interaction, the dilute calculation gives
$$
\Omega_\chi h^2=(0.40682562+0.00006640+0.00062240)c^2
=0.40751442c^2 .
$$
The terms are light decay, heavier decays and scattering. The constant-bath comparison gives $0.39791907c^2$. The full example gives 0.101879 at $c=1/2$. Matching 0.12 requires $c=0.54264916$, or $\lambda=2.5104383\times10^{-12}$. Dropping the entropy derivative lowers the coefficient to 0.39065149. Reheating at 20 GeV lowers it to 0.04163826. A local quadratic coupling opens at least 100 NN levels. The residual-parent example alone gives 0.144. The result requires selective production and a suitably empty initial sector.

The [integration tests](../../../scripts/test_verify_all.py) rerun the thermal sources under two independent changes. Keeping the shorter length and choosing the round transport slope lowers the coefficient to 0.38807009. Keeping the Planck match and restoring the original shadow length gives 0.00141312. Both track $\sqrt D\exp(-b L_\chi)$ during radiation domination. Changing the length alone while retaining a stale swap energy fails the winding test.

**The feedback calculation rules out inheriting the free cancellation without further matching.** At the thermal fit the light-triplet loop evaluated at $\mu=m_\chi$ gives $-7.71\times10^{-8}$ GeV$^4$, compared with $+2.52659\times10^{-47}$ GeV$^4$ from the swap. Even cancelling the loop value at the reference length leaves a pressure. Relaxation then changes the energy by about $-5.18\times10^{12}$ swap units. The comparison is scheme dependent. The relic example assumes a renormalized background with its pressure and value matched. No microscopic mechanism protecting those conditions is established.

## Replay and proof boundary

On a CUDA 12 compute host follow the [repository verification instructions](../../../README.md#quickstart--reproducible-verification). Run the negative and handoff tests before the full replay. The runner passes freshly computed P303–P305 receipts to P306 in a private tree. It checks both the original and the shifted rotor, both clock orientations, the thermal control histories and the signed pressure. The GPU reference used CuPy 14.3.0 and CUDA runtime 12090 on an RTX 3070. No GPU was needed for the finite Landau truncation.

The [Lean aggregator](../../../formal/Emergence.lean) inspects full declarations and their dependencies. The four modules cover the lock and kinetic inequalities, source and core bounds, clock and determinant identities, projected gauge algebra and dilute evolution. Numerical quadrature, the validity of the physical actions, and extrapolation beyond the recorded truncations remain outside those proofs.
