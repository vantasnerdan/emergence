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

**Static pairing survives a constant Higgs background and fails when the Higgs propagates.** The same partners change the thermal abundance. Independently, the scalar-arm core gives the desired weak ordering but fails a mass bound. The soliton loses its negative dipole while retaining an unfixed contribution to its one-loop mass.

[Four-page research note](../../../paper/frontiers-v040.pdf) · [Source](../../../paper/frontiers-v040.typ) · [First synthesis at eca90df](https://github.com/vantasnerdan/emergence/blob/eca90df27183bf669af95b22be576064c39b80d0/memory/collab/proposals/v040-frontiers-synthesis.md)

The starting point is [main at a737c4e](https://github.com/vantasnerdan/emergence/tree/a737c4e4f8c2defe468d787a709dcf62bcf85966). The [31-row review](v030-31-row-complete-audit.md) remains the record of the earlier assumptions. P303–P306 each select attempt 0002. None of the P254–P302 attempts changes.

## What passes between stages

**The portal match assumes negligible coherent oscillations.** The [independent tests](v040-independent-checks.md) use the same thermal potential and endpoint eigenvectors. A sudden start at the cold minimum gives $\Omega_{\rm osc}h^2=0.59759$ for the lightest stable mode alone. No real portal strength can match 0.12 in that case. Preparing the thermal minimum gives $3.55\times10^{-7}$. The alternative isospectral portal has the same preparation constraint.

| Calculation | New assumptions and matches | Outputs used downstream |
| --- | --- | --- |
| [P303 gravity](../../../proposals/P303-v040-planck-scale-separation/attempts/0002/derivation.md) · [data](../../../proposals/P303-v040-planck-scale-separation/attempts/0002/results.json) | Stage 2 passive extension, common metric, transport and shadow locks, six matched probe tensions and a projected partner sector. Match the reduced Planck mass and vacuum fraction. | Stage 5 expansion rate, shadow transmission and swap energy. Eigenvectors and nuclear response enter the weak-strip charge test. |
| [P304 baryons](../../../proposals/P304-v040-baryon-gs-ga-closure/attempts/0002/derivation.md) · [data](../../../proposals/P304-v040-baryon-gs-ga-closure/attempts/0002/results.json) | Stage 3 shifted soliton and an alternative three-arm core. Inherit the radiative pion slope, the light-quark spurion and the string tension. | Branch-specific splitting, finite vector and axial charges and original electron control for Stage 4 capture and decay. |
| [P305 flavor](../../../proposals/P305-v040-higgs-axis-selection/attempts/0002/derivation.md) · [data](../../../proposals/P305-v040-higgs-axis-selection/attempts/0002/results.json) | Stage 2 flux modes, a magnetic hop, soft potential, fitted Yukawa scales and sterile link with a boundary orientation. Match the light-quark spurion used in P304. | Stage 4 lepton and quark masses, mixing matrices, 62 doublet VEVs, scalar masses and directions for weak currents and thermal production. |
| [P306 currents and relic](../../../proposals/P306-v040-weak-completion-dm-relic/attempts/0002/derivation.md) · [data](../../../proposals/P306-v040-weak-completion-dm-relic/attempts/0002/results.json) | Fixed weak strip, finite resolution, independent Z inputs, paired portal and projected thermal potential. Match the abundance through the portal coefficient. | Weak thresholds, production rates, and [feedback on P303](../../../proposals/P306-v040-weak-completion-dm-relic/attempts/0002/global_response.md). |

The [shared input reader](../../../scripts/frontier_inputs.py) reads the reviewed receipts at their original precision. P282/0001 gives the cigar. P290/0001 supplies $U=413.2469045523141$ MeV, $S_*=2.579842965214274$ and $M=1.8760213118592342$. P293/0002 supplies $b=25.07640064496197$, now inherited as a mass input. Hence $m_\chi=bU=10.36274494$ GeV. The independent inputs $\alpha_Z^{-1}=127.95$, $\sin^2\theta_W=0.23122$ and $M_Z=91.1876$ GeV give $g_2=0.65173657$, $g_Y=0.35742403$ and $v=245.354897304$ GeV. P305 enforces $\sum|v_{rk}|^2=v^2$. The historical 246.22 GeV appears only in the constant-bath comparison.

### Gravity and vacuum pressure

Marvin G1–G3 and 1800 lead to a sharp pressure test. Adding a constant UV contribution changes the original one-coordinate log slope from about zero to **−10.20614**. Holding on to the old stationary point would be inconsistent. In the four-coordinate model the round slope 0.05 gives $2.31882\times10^{18}$ GeV, 4.77% low. Matching $2.435\times10^{18}$ GeV requires $\varepsilon=0.04994697425$, $Y=46.10059223$, $\ell=1.130893453\times10^{-20}$. The logarithmic sensitivity is −46.10. With the stated $1000v$ locking scale the longest range is 1.423 μm. A light UV position instead gives $\gamma-1=-0.40$, far outside the [Cassini measurement](https://www.nature.com/articles/nature01997).

At $Gm_\chi^2=7.20629\times10^{-37}$, the original interval gives a vacuum horizon of 1717.66 Gpc and $\Omega_\Lambda=6.68452\times10^{-6}$. Matching 0.685 at the stated Hubble rate gives $L_\chi=2.0815803538=0.9021085422L$. The KK gap then rises from 3.81773 to 4.69104 MeV. The 0.9 length ratio overshoots the vacuum target by 28.24%. The free-package calculation alone licenses no cancellation of portal, locking or electroweak vacuum loops.

The probe action realizes the kinetic metric at the reference geometry. Equality of tension and charge is imposed. Detuning the outer charge produces a force. Two real triplets and one Majorana triplet cancel the static portal determinant and its pressure and curvature for a positive common mass matrix. This choice changes the thermal source in P306.

### Baryon sources and weak orderings

P282's original pair is $(0.018927108854669254,8.68835379952968)$. The P289/P299 comparator uses $(0.018927,8.68840)$. P298 uses $(0.028995256547870378,8.688334832198107)$. In P299/0002's P298 Laplace–Beltrami branch $g_S=0.3455737677$ and $g_A=0.9498365536$. Mixed and projected splittings are 0.07511155 and 0.07821371 MeV, with capture increments 0.24754040 and 0.24633428. The finite-transfer source of 1802–1803 leaves the static charges intact. In the projected splitting it adds 0.00955783 MeV of interference and −0.00005373 MeV from the square.

| P304 input | Splitting (MeV) | $g_A/g_V$ | $A_\beta$ | Hydrogen release before neutrino mass, P290 / W3 (MeV) |
| --- | ---: | ---: | ---: | ---: |
| Rounded P282, minimal | 0.06727625 | 0.818293 | +0.09884 | +0.64451 / +0.44371 |
| P298, shifted source | 0.08771781 | 0.949837 | +0.02571 | +0.62407 / +0.42327 |
| Resolved arms, finite masses | 1.13160477 | 1.369047 | −0.15258 | −0.41982 / −0.62062 |

Both electron choices give capture for the rotors and free neutron decay for the core. In the chiral control B1–B3 give $3E=2103.50$ MeV, still 1871.45 MeV after a recoil estimate. Adding a full soliton to this core double counts baryon number. The diagonal octet response gives $C/I_1=-7.3453\times10^{-6}$ MeV$^{-1}$ with one vector and $-7.8823\times10^{-6}$ with three, missing the positive target. Removing its angular source gives zero.

The [CuPy response](../../../proposals/P304-v040-baryon-gs-ga-closure/attempts/0001/response.py) on the RTX 3070 used 840 radial and 32 angular nodes with 281 basis functions. In units of $f_\pi^2$ the bare P298 dipole moves from −6.42120 to a translation at $3.07\times10^{-6}$. The relaxed counterpart moves from −5.88500 to $3.36\times10^{-6}$. Freezing the relaxed vector response gives −7.10533. With the translation removed the relaxed lowest value is +2.48148 near the free floor +2.48302. This tests electric $K=1$ in the stated low-frequency expansion. The projected level is consistent with a box mode.

The [frequency-dependent determinant](../../../proposals/P304-v040-baryon-gs-ga-closure/attempts/0002/determinant.py) tests both parities through grand spin 6 and bounds the higher sectors on each discrete radial space. Deleting the velocity coupling changes both responses. At radius 6 the raw sums change from −175.27 to −341.75 GeV under refinement. A finite six-gradient coefficient shifts the mass by 9.19 MeV per $10^{-6}$ while preserving the meson inputs. Even exact regulated spectra leave this freedom.

For the independent arm model the finite current identity holds to $3.5\times10^{-13}$ MeV. A recoil bound gives at least 1531.67 MeV. A separate translation-invariant spinless Y Hamiltonian gives at least 1465.65 MeV at the same tension. A sufficiently strong added attraction can evade the second bound.

### Scalar and sterile alignment

The neutral link fixes the copy orientation by a boundary term. A common copy or one neutral VEV still gives deficient rank. Relative to the earlier three light-quark matches, the solution adds a 1.2730 GeV charm input and three quark angles. The phase product was chosen after comparison. Its values $J_q=3.05441\times10^{-5}$ and $J_\nu=-0.03307211$ reverse signs under conjugation. All nine CKM magnitudes lie within 0.90 marginal errors of the correlated unitary fit. The [individual comparisons](../../../proposals/P305-v040-higgs-axis-selection/attempts/0002/derivation.md#residuals-and-selection-bias) give +2.12 errors for the up–down element and +3.42 for the up–strange element from semileptonic kaon decays alone. The tree muon and tau masses fail as precision pole predictions.

The 62-mode solution has largest axis distortion $1.44606\times10^{-7}$ and even scalar masses 125.25, 200.8233, 216.9928 and 219.3160 GeV. A separate one-loop test with imposed mirror weights suppresses a directional threshold. A 50 ppm squared-mass detuning takes the response above $3\times10^{-7}$. Those heavy test fields are excluded from the nominal bath.

### Weak currents and thermal production

W1–W3 give a normalized generator with the longitudinal identity on 36 transitions. An unnormalized embedding breaks the algebra. The original charged P290 tower opens 80 diagonal channels below half the Z mass. Even a single light vectorlike singlet contributes about 71.45 MeV, compared with the [2.3 MeV uncertainty on the total width](https://pdg.lbl.gov/2025/listings/rpp2025-list-z-boson.pdf). W3 replaces that tower. Matching $x=7.655444$ to the common scale gives a 2073.42 GeV first partner and area $2x/(3\pi)=1.624536$. The loss is $1.788\times10^{-5}$ per leg and $7.1511\times10^{-5}$ for the muon rate. The independent tree estimates are $M_W=79.95338$ GeV and $G_{\max}=1.174615\times10^{-5}$ GeV$^{-2}$. The electron used in the strip is calibrated at 0.51099895 MeV. The original P290 value of 0.7118044 MeV remains a control.

The common filter gives a tree muon coupling 0.70254% above the reference. Matching it through the filter would lose 1.3975% of the unsuppressed rate. With the finite core current and strip electron the allowed static lifetime is 1972.59 s.

The paired portal has $h_b=4.6262641\times10^{-12}$ and inclusive production factor $s/(2m_\chi^2)$ relative to one real triplet. At $T_R=200$ GeV and zero initial yield, a common projected free energy gives $T_c=167.9824$ GeV. Decays to scalars and Majorana pairs followed by scattering into the same two final states contribute

$$
\Omega h^2=(0.913141+32.945578+0.001367+1.279398)c^2=35.139484c^2.
$$

Matching 0.12 gives $c=0.05843768$, $\lambda=2.70348\times10^{-13}$. The single real triplet with the same bath gives $0.457254c^2$. Dropping the entropy derivative gives $33.69035c^2$. Reheating at 20 or 300 GeV gives $3.11670c^2$ or $36.83969c^2$. Using static curvature masses as timelike poles would open a resonance. The chosen hard poles avoid it. Initial population, mediator abundance and opening additional towers can change the result.

The [integration tests](../../../scripts/test_verify_all.py) vary the expansion rate and transmission independently. The round transport slope gives $33.46282c^2$. The original shadow interval gives $0.121852c^2$ but loses the vacuum match. Both changes track $\sqrt{D}\exp(-bL_\chi)$.

### Vacuum feedback

At the paired match and actual scalar projection 0.99954059 the fluctuating-Higgs band contributes $7.50472\times10^{-26}$ GeV$^4$, or $2.97030\times10^{21}$ times the swap. This tests sensitivity to matching within a finite band. The full renormalized energy depends on additional terms. A [separate global constraint](../../../proposals/P306-v040-weak-completion-dm-relic/attempts/0002/global_response.md) cancels homogeneous matter energy and endpoint forces if the geometric sector is held fixed. Scaling the swap as matter cancels it too. Local pressure differences and the historical matter trace survive. This gives a conditional mechanism with finite spacetime boundary data.

## Replay and proof boundary

The four [additional checks](v040-independent-checks.json) run after the selected P306 replay. They cover the exact weak tower and thermal trace, the pion response to the first omitted scalar term, a same-branch flavor reconstruction and the thermal integral for the isospectral portal. The alternative portal is a separate interaction. Its coefficient cannot be substituted into the paired vacuum calculation.

On a CUDA 12 compute host follow the [repository verification instructions](../../../README.md#quickstart--reproducible-verification). Run the negative and handoff tests before the full replay. The runner passes freshly computed P303–P305 receipts to P306 in a private tree. It checks both the original and the shifted rotor, both clock orientations, the thermal control histories and the signed pressure. The GPU reference used CuPy 14.3.0 and CUDA runtime 12090 on an RTX 3070. No GPU was needed for the finite Landau truncation.

The [Lean aggregator](../../../formal/Emergence.lean) inspects full declarations and their dependencies. The four modules cover the lock and kinetic inequalities, source and core bounds, clock and determinant identities, projected gauge algebra and dilute evolution. Numerical quadrature, the validity of the physical actions, and extrapolation beyond the recorded truncations remain outside those proofs.
