# P310 · Do the model's extra scalars and gluons survive measured flavor limits?

[Verifier](verify_p310.py) · [Results](results.json) · Code: [rebuild](rebuild.py), [tree amplitudes](mixing.py), [scalar test](tree.py), [gluon test](gluon.py), [loop amplitudes](charged.py), [loop test](loops.py)

**Result.** [P305/0003](../../../P305-v040-higgs-axis-selection/attempts/0003/derivation.md) stays inside every flavor limit tested here, with theory errors at their worst case. The tightest is $B_s$ mixing, at 0.83 of its allowed shift. Its predecessor P305/0002 is the failing control. It breaks five limits through its charged scalars, by factors up to 36, and a sixth test through heavy gluons, by 5.8.

This is a test of three kinds of low-energy effect. It derives nothing about the model, and it covers only part of what experiment constrains (last section). Limits, formulas and hadronic inputs were fixed before each amplitude was computed.

## 1. Neutral scalars at tree level

With $M_r=\sum_kv_kY_{rk}$ and $N_k=U_L^\dagger Y_kU_R$ in the quark mass basis, $\mathcal L=-\bar q_LN_kq_R(h_k\pm ia_k)+{\rm h.c.}$ Put $a_k=(N_k)_{sd}$ and $b_k=(N_k)^*_{ds}$. Exchange at zero momentum gives
$$
C_2=-\tfrac12\,b^T(H^{-1}-G^{+})b,\qquad \tilde C_2=-\tfrac12\,a^T(H^{-1}-G^{+})a,\qquad C_4=-a^T(H^{-1}+G^{+})b .
$$
$H$ and $G$ are P305's even and odd Hessians, and $G^+$ is the inverse of $G$ without the Goldstone direction.

**The four lowest doublets are harmless.** Each quark sector gets its mass from one of them, so their couplings are diagonal with the masses. In P305/0003 the largest off-diagonal charged coupling among them is $10^{-13}$ relative to the masses. The amplitude comes from the excited doublets and is below $2\times10^{-4}$ of every limit.

**This rests on a phase choice.** P305's tensors are real apart from one common left rotation. With a free phase the same kaon amplitude would reach 0.18 of the $\epsilon_K$ limit. In P305/0002 it would exceed the limit 6.6 times.

## 2. Heavy gluons at tree level

Quarks have wavefunctions on P305's torus, so the gluon field must be there too. Its even modes $\sqrt2\cos2\pi(kx+ly)$ have
$$m_{kl}^2=\frac{\pi}{6}B\left(Tk^2+\frac{l^2}{T}\right),\qquad T=1.292858 .$$
The first level is at $0.636\sqrt B$. The generations have different profiles, so these modes couple to them differently. In the mass basis this gives flavor-changing couplings $\Delta_L,\Delta_R$ and, for each level,
$$C_1=\frac{g_s^2\Delta_L^2}{6m^2},\qquad \tilde C_1=\frac{g_s^2\Delta_R^2}{6m^2},\qquad C_4=-\frac{g_s^2\Delta_L\Delta_R}{m^2},\qquad C_5=\frac{g_s^2\Delta_L\Delta_R}{3m^2}.$$

**Overlaps.** Between lowest modes of flux $M$ a plane wave acts as a translation times a Gaussian:
$$\langle i|e^{2\pi i(kx+ly)}|j\rangle\propto e^{-\pi(Tk^2+l^2/T)/2M}\,\delta_{i,\,j-k\bmod M}.$$
The exponent is $m_{kl}^2$ over four times the magnetic field, as it must be. The sum over levels converges to $10^{-12}$. A grid integral gives the same overlaps to $10^{-15}$, and the same profiles reproduce P305's Yukawa tensors.

**Result.** The shift has the sign of a larger $\epsilon_K$.

| Ratio to limit, central values | $\sqrt B=6$ PeV (0002) | $\sqrt B=23$ PeV (0003) |
|---|---:|---:|
| $\epsilon_K$ | **5.77** | 0.40 |
| $\Delta m_K$ | 0.78 | 0.054 |
| $D$ mixing, size | 0.41 | 0.028 |
| $D$ mixing, CP | 0.001 | $7\times10^{-5}$ |
| $B_s$ | 0.0012 | $7\times10^{-5}$ |
| $B_d$ | 0.0007 | $1\times10^{-5}$ |

Neutral scalars are included in the same amplitude. At the worst case (two-sigma hadronic error times 1.42 for next-to-leading running) $\epsilon_K$ requires $\sqrt B\ge18.3$ PeV, and 14.5 PeV with central values. $\Delta m_K$ requires 6.7 PeV. P305/0003 uses 1.25 times 18.3 PeV, rounded up.

The coupling is the Standard Model $g_s$ at the mass of each level, with no kinetic term at the fixed points. Such a term would change the numbers.

## 3. Charged scalars

P305 gives the odd and the charged states the same mass matrix. Write
$$-\mathcal L=\frac{\sqrt2}{v}H_i^+\left\{\bar u[\zeta_d^iVM_dP_R-\zeta_u^iM_uVP_L]d+\zeta_l^i\bar\nu M_lP_Rl\right\}+{\rm h.c.}$$
Each light mass matrix comes from one doublet, so $\zeta_f^i=W_{fi}v/v_f$. Removing the Goldstone direction gives
$$\sum_i(\zeta_u^i)^2=\frac{v^2}{v_u^2}-1,\qquad\sum_i\zeta_u^i\zeta_d^i=-1 .$$

The second sum does not depend on the vacuum values. It adds to the Standard Model amplitude in $b\to s\gamma$. No choice of vacuum rescues light doublets: with $\zeta_u\to0$ the sum rule alone gives 1.8 times the allowed shift at 218 GeV. The masses must rise.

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

These are central values. The worst case takes the larger of two top-mass treatments and adds 10 percent. It gives 0.83 for $B_s$, 0.66 for $B_d$ and 0.26 for $\epsilon_K$. All three masses of P305/0003 could fall together by a factor 0.78 before $B_s$ reaches its limit at central values.

**Sum for $\epsilon_K$.** Gluons and charged scalars push the same way. Their worst cases add to 0.90 of the limit.

## 4. What the pass depends on

- **The link and the flux scale are both needed.** The link of P305/0003 at 6 PeV passes all charged-scalar limits and still fails $\epsilon_K$ by 5.8.
- **Sign of CP violation.** The gluon shift has the sign of P305's quark phase. The selected branch has the measured sign, $J_q>0$. The opposite shift would face the tighter lower side of the limit, 0.65 at central values and 1.04 at the worst case. That branch has $J_q<0$ and is excluded already.
- **Right factors and mass scale.** Moving P305's right factors, running all quark masses to one scale or adding doublet levels changes no ratio above 0.1 by more than one percent.

## 5. Checks

- 0002's vacuum, masses and mixings are rebuilt to $10^{-8}$. Two independent matching codes agree.
- Rephasing the quarks changes nothing. Aligned couplings, equal generation profiles and zero couplings give zero.
- Color and spin rearrangements for gluon exchange are checked with explicit matrices.
- Box and dipole functions agree with direct integrals. Published charged-scalar mass bounds of [1702.04571](https://arxiv.org/abs/1702.04571) and [2002.01548](https://arxiv.org/abs/2002.01548) are reproduced within 5 percent, and the $R_b$ crossings of [1002.1071](https://arxiv.org/abs/1002.1071) within 11 percent.
- The $R_b$ bounds of [1006.0470](https://arxiv.org/abs/1006.0470) are **not** reproduced (0.68 and 1.35 against 0.91 and 1.91). That paper uses a joint fit.

## 6. Open

**Further tests of the model's low-energy content, not done:**
- Test 3: the neutron electric dipole moment.
- Test 4: the weak strip in muon decay, beta decay and the CKM matrix together.
- Test 5: the light endpoint scalars.

**Missing inside the tests above.** Next-to-leading corrections to the scalar boxes. The two-loop $R_b$ term. One-loop corrections to P305's Yukawa tensors. Heavy fermions. Heavy partners of the weak bosons and the photon on the torus. Lepton-flavor violation. QCD factors for $\epsilon_K$ and the leading-log dipole numbers were entered from memory.
