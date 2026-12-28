# P310 · Do the model's extra scalars and gluons survive measured flavor limits?

[Verifier](verify_p310.py) · [Results](results.json) · Code: [rebuild](rebuild.py), [tree amplitudes](mixing.py), [scalar test](tree.py), [gluon test](gluon.py), [loop amplitudes](charged.py), [loop test](loops.py)

**Result.** [P305/0003](../../../P305-v040-higgs-axis-selection/attempts/0003/derivation.md) stays inside every flavor limit tested here, in the uncertainty scenarios prescribed beforehand. The tightest is $B_s$ mixing, at 0.83 of its allowed shift. Its predecessor P305/0002 is the failing control. It breaks five limits through its charged scalars, by factors up to 36. Heavy gluons break two more, $\Delta m_K$ by a factor 3.0 and $D$ mixing by 1.1.

This is a test of three kinds of low-energy effect. It derives nothing about the model, and it covers only part of what experiment constrains (last section). Limits, formulas and hadronic inputs were fixed before each amplitude was computed.

## 1. Neutral scalars at tree level

With $M_r=\sum_kv_kY_{rk}$ and $N_k=U_L^\dagger Y_kU_R$ in the quark mass basis, $\mathcal L=-\bar q_LN_kq_R(h_k\pm ia_k)+{\rm h.c.}$ Put $a_k=(N_k)_{sd}$ and $b_k=(N_k)^*_{ds}$. Exchange at zero momentum gives
$$
C_2=-\tfrac12\,b^T(H^{-1}-G^{+})b,\qquad \tilde C_2=-\tfrac12\,a^T(H^{-1}-G^{+})a,\qquad C_4=-a^T(H^{-1}+G^{+})b .
$$
$H$ and $G$ are P305's even and odd Hessians, and $G^+$ is the inverse of $G$ without the Goldstone direction.

**The four lowest doublets are harmless.** Each quark sector gets its mass from one of them, so their couplings are diagonal with the masses. In P305/0003 the largest off-diagonal charged coupling among them is $10^{-13}$ relative to the masses. The amplitude comes from the excited doublets and is below $3\times10^{-4}$ of every limit.

**This rests on a phase choice.** P305's tensors are real apart from one common left rotation. With a free phase the same kaon amplitude would reach 0.33 of the $\epsilon_K$ limit. In P305/0002 it would exceed the limit 6.6 times.

## 2. Heavy gluons at tree level

Quarks have wavefunctions on P305's torus, so the gluon field must be there too. Its even modes $\sqrt2\cos2\pi(kx+ly)$ have
$$m_{kl}^2=\frac{\pi}{6}B\left(Tk^2+\frac{l^2}{T}\right),\qquad T=1.292858 .$$
The first level is at $0.636\sqrt B$. The generations have different profiles, so these modes couple to them differently. In the mass basis this gives flavor-changing couplings $\Delta_L,\Delta_R$ and, for each level,
$$C_1=\frac{g_s^2\Delta_L^2}{6m^2},\qquad \tilde C_1=\frac{g_s^2\Delta_R^2}{6m^2},\qquad C_4=-\frac{g_s^2\Delta_L\Delta_R}{m^2},\qquad C_5=\frac{g_s^2\Delta_L\Delta_R}{3m^2}.$$

**Overlaps.** Between lowest modes of flux $M$ a plane wave acts as a translation times a Gaussian:
$$\langle i|e^{2\pi i(kx+ly)}|j\rangle\propto e^{-\pi(Tk^2+l^2/T)/2M}\,\delta_{i,\,j-k\bmod M}.$$
The exponent is $m_{kl}^2$ over four times the magnetic field, as it must be. The sum over levels converges to $10^{-12}$. A grid integral gives the same overlaps to $10^{-15}$, and the same profiles reproduce P305's Yukawa tensors.

**Right-handed quarks take the conjugate overlap.** P305's Yukawa integral $\int\psi_Q\psi_{u^c}\psi_H^*$ multiplies $Q\,u^c$, with fluxes $5+6=11$. So $\psi_{u^c}$ belongs to the left-handed $u^c$. The field $u_R$ is its conjugate, with flux $-6$, profile $\psi_{u^c}^*$ and overlap $\langle i|\cdot|j\rangle^*$. The same holds for $d_R$ with flux $-7$.
Two exact symmetries test this. The amplitude must not change under a common magnetic translation of $Q$, $u^c$ and $H$, nor under a different choice of modes. The translation test uses fluxes 3, 3 and 6, because 5, 6 and 11 have no common translation. The mode test uses P305's own $Q$ and $u^c$ bundles. The conjugate overlap passes both to $10^{-15}$. The unconjugated one fails by 14 and 95 percent.

**Result.**

| Ratio to limit, central values | $\sqrt B=6$ PeV (0002) | $\sqrt B=17$ PeV (0003) |
|---|---:|---:|
| $\Delta m_K$ | **3.03** | 0.38 |
| $D$ mixing, size | **1.14** | 0.14 |
| $\epsilon_K$ | 0.56 | 0.07 |
| $B_s$ | 0.012 | 0.0015 |
| $D$ mixing, CP | 0.003 | 0.0004 |
| $B_d$ | 0.0016 | 0.0003 |

The limit on $\Delta m_K$ is the full measured value, because the Standard Model part is not known precisely.

Neutral scalars are included in the same amplitude. The prescribed uncertainty scenario multiplies each ratio by 1.13 for two-sigma hadronic errors and by 1.42 for next-to-leading running. The smallest allowed $\sqrt B$ is then:

| PeV | $\Delta m_K$ | $D$ mixing | $\epsilon_K$ |
|---|---:|---:|---:|
| Central values | 10.5 | 6.4 | 4.5 |
| Prescribed scenario | 13.2 | 8.1 | 5.7 |

P305/0003 uses 1.25 times 13.2 PeV, rounded up.

The coupling is the Standard Model $g_s$ at the mass of each level, with no kinetic term at the fixed points. Such a term would change the numbers.

## 3. Charged scalars

P305 gives the odd and the charged states the same mass matrix. Write
$$-\mathcal L=\frac{\sqrt2}{v}H_i^+\left\{\bar u[\zeta_d^iVM_dP_R-\zeta_u^iM_uVP_L]d+\zeta_l^i\bar\nu M_lP_Rl\right\}+{\rm h.c.}$$
Each light mass matrix comes from one doublet, so $\zeta_f^i=W_{fi}v/v_f$. Removing the Goldstone direction gives
$$\sum_i(\zeta_u^i)^2=\frac{v^2}{v_u^2}-1,\qquad\sum_i\zeta_u^i\zeta_d^i=-1 .$$

The second sum does not depend on the vacuum values. In $b\to s\gamma$ it adds to the Standard Model amplitude. If the three states are degenerate, no choice of vacuum rescues light doublets. At 218 GeV the sum rule alone gives 1.8 times the allowed shift, any $\zeta_u^2$ adds to it, and the common mass must exceed 458 GeV.

For split masses the amplitude weights each product by its own mass, and products of opposite sign can cancel. The sum rule then gives no bound. The exclusion below is for the vacuum and masses of P305/0002 only.

| P305/0003: mass (GeV) | $\zeta_u$ | $\zeta_d$ | $\zeta_l$ |
|---:|---:|---:|---:|
| 1506 | −0.33 | −0.44 | 4.52 |
| 2178 | −0.91 | 1.09 | 1.10 |
| 2336 | −0.99 | 0.15 | −1.50 |

| Quantity | Measured or allowed | P305/0002 | Shift / allowed | P305/0003 | Shift / allowed |
|---|---:|---:|---:|---:|---:|
| $B\to X_s\gamma$, $10^{-4}$ | 3.49 ± 0.19 | 5.75 | **2.6** | 3.47 | 0.13 |
| $C_{B_d}$ | below 1.10 | 3.88 | **29** | 1.053 | 0.53 |
| $C_{B_s}$ | below 1.08 | 3.88 | **36** | 1.053 | 0.67 |
| $\epsilon_K$ shift, $10^{-3}$ | below 0.458 | 4.90 | **10.7** | 0.089 | 0.19 |
| $R_b$ | above 0.21519 | 0.21254 | **4.9** | 0.21576 | 0.17 |
| $\Delta m_K$, $B\to\tau\nu$, $D_s\to\tau\nu$, $\tau$ decay | | | 0.016 or less | | below $10^{-3}$ |

These are central values. For $B\to X_s\gamma$ the allowed range includes the theory error, so a larger error widens acceptance. Without it the two ratios are 5.8 and 0.17.

The prescribed uncertainty scenario takes the larger of two top-mass treatments and, except for $B\to X_s\gamma$, adds 10 percent. It gives 0.83 for $B_s$, 0.66 for $B_d$ and 0.26 for $\epsilon_K$. These are fixed prescriptions, not proven extremes. All three masses of P305/0003 could fall together by a factor 0.78 before $B_s$ reaches its limit at central values.

**Sum for $\epsilon_K$.** Gluons and charged scalars push the same way. With the prescribed uncertainties they are 0.11 and 0.26 of the limit, together 0.38.

## 4. What the pass depends on

- **The link and the flux scale are both needed.** The link of P305/0003 at 6 PeV passes all charged-scalar limits and still fails $\Delta m_K$ by 3.0 and $D$ mixing by 1.1.
- **Sign of CP violation.** The gluon shift has the sign of P305's quark phase. The selected branch has the measured sign, $J_q>0$. The gluon limits do not depend on this choice: the opposite shift reaches 0.12 of the tighter lower side of the limit, or 0.19 with the prescribed uncertainties. The branch with $J_q<0$ is excluded by the measured sign.
- **Right factors and mass scale.** Moving P305's right factors, running all quark masses to one scale or adding doublet levels changes no ratio above 0.1 by more than one percent, with one exception. Right factors on the selected mode raise $D$ mixing from 0.14 to 0.22.

## 5. Checks

- 0002's vacuum, masses and mixings are rebuilt to $10^{-8}$. Two independent matching codes agree.
- Rephasing the quarks changes nothing. Aligned couplings, equal generation profiles and zero couplings give zero.
- The conjugation of the right-handed overlaps is tested with two exact symmetries, and the unconjugated overlap is the failing control.
- Color and spin rearrangements for gluon exchange are checked with explicit matrices.
- Box and dipole functions agree with direct integrals. Published charged-scalar mass bounds of [1702.04571](https://arxiv.org/abs/1702.04571) and [2002.01548](https://arxiv.org/abs/2002.01548) are reproduced within 5 percent, and the $R_b$ crossings of [1002.1071](https://arxiv.org/abs/1002.1071) within 11 percent.
- The $R_b$ bounds of [1006.0470](https://arxiv.org/abs/1006.0470) are **not** reproduced (0.68 and 1.35 against 0.91 and 1.91). That paper uses a joint fit.

## 6. Open

**Further tests of the model's low-energy content, not done:**
- Test 3: the neutron electric dipole moment.
- Test 4: the weak strip in muon decay, beta decay and the CKM matrix together.
- Test 5: the light endpoint scalars.

**Missing inside the tests above.** Next-to-leading corrections to the scalar boxes. The two-loop $R_b$ term. One-loop corrections to P305's Yukawa tensors. Heavy fermions. Heavy partners of the weak bosons and the photon on the torus. Loops with the vector partners of the doublets, which P305/0003 estimates at up to 0.81 of the $D$-mixing CP limit without flavor suppression and 0.41 with the quark profiles. Lepton-flavor violation. QCD factors for $\epsilon_K$ and the leading-log dipole numbers were entered from memory.
