# P310 test 2 (draft): P305's charged scalars in loops and in tree-level currents

**Result: P305 as declared breaks measured limits.** The target is not met. Limits and formulas were fixed in `P310-PREREG-2.md` before evaluation. Its dated corrections list five errors or changes made on the way.

## Couplings
P305 gives the odd and the charged states the same mass matrix $G$. Write a physical charged state as $\sum_k W_{ki}\phi_k^+$ and
$$-\mathcal L=\frac{\sqrt2}{v}H_i^+\left\{\bar u[\zeta_d^iVM_dP_R-\zeta_u^iM_uVP_L]d+\zeta_l^i\bar\nu M_lP_Rl\right\}+{\rm h.c.}$$
Each light mass matrix comes from one dominant doublet, so $\zeta_f^i=W_{fi}v/v_f$ up to a relative $2\times10^{-5}$ in the charged current (checked). Completeness of $W$ together with the removed Goldstone direction $v_k/v$ gives, exactly in this limit,
$$\sum_i(\zeta_u^i)^2=\frac{v^2}{v_u^2}-1=3.150,\qquad \sum_i\zeta_u^i\zeta_d^i=-1 .$$
The second sum does not depend on the vacuum values. It is the type II value and it adds to the Standard Model amplitude in $b\to s\gamma$.

| Mass (GeV) | $\zeta_u$ | $\zeta_d$ | $\zeta_l$ |
| ---: | ---: | ---: | ---: |
| 198.334 | 1.7742 | -0.6139 | -0.5183 |
| 215.644 | 0.0366 | 2.2178 | -0.3095 |
| 218.441 | -0.0296 | -0.2708 | 2.3331 |

States from 561 TeV up contribute less than $10^{-9}$ of the light sum $\sum\zeta_u^2/M^2$.

## Results

| Quantity | P305 | Measured | 95 percent limit | Shift / allowed shift |
| --- | ---: | ---: | ---: | ---: |
| $B\to X_s\gamma$, $10^{-4}$ | 5.75 ± 0.46 (linear), 6.16 ± 0.54 (square) | 3.49 ± 0.19 | 4.30 | 2.6 |
| $C_{B_d}$ | 3.88 | see limit | 1.10 | 29 |
| $C_{B_s}$ | 3.88 | see limit | 1.08 | 36 |
| $\epsilon_K$ shift, $10^{-3}$ | +4.90 | total 2.228 | +0.458 | 10.7 |
| $R_b$ | 0.21254 | 0.21629 ± 0.00066 | 0.21519 | 4.9 |
| $\sigma(gg\to H)B(\tau\tau)$ at 200.8 GeV, pb | 0.43 ± 0.10 | none seen | 0.228 | 1.9 |
| $\Delta m_K$, short distance | $5.6\times10^{-17}$ GeV | $3.48\times10^{-15}$ | same | 0.016 |
| $B\to\tau\nu$ factor | 1.0011 | 1.32 ± 0.23 | 1.77 | 0.0014 |

$D_s\to\tau\nu$ and $\tau\to\mu\nu\bar\nu$ are below $10^{-3}$ of their limits. Charged-scalar searches are undetermined: the ATLAS range starts at 200 GeV and the state with the large top coupling is at 198.33 GeV.

At leading order the $b\to s\gamma$ rate is 2.06 to 2.43 times the Standard Model for $\mu_b$ from 2.5 to 5 GeV. The number in the table uses next-to-leading matching for the scalars in the linear formula of Misiak, Rehman and Steinhauser. That formula is meant for small shifts, and this one is large.

## Can a free choice of P305 remove this?
The other vacuum values cannot. Even with $\zeta_u^2$ set to zero and the heaviest of the three masses, $\sum\zeta_u\zeta_d=-1$ alone gives $4.81\times10^{-4}$, 1.8 times the allowed shift. The masses must rise. `needed_scale` holds the couplings and multiplies all light charged masses by one factor. `soft_mixing_needed` re-matches P305 with a larger soft inter-bundle coefficient, declared as an illustrative 1/8. Neither is a proposed change.

## Validation and limits of the calculation
Published type I and II mass bounds of 1702.04571 and 2002.01548 are reproduced within 5 percent. The $R_b$ crossings of 1002.1071 are reproduced within 7 and 10 percent, my shift being the larger. The $R_b$ bounds of 1006.0470 are **not** reproduced (0.68 and 1.35 against 0.91 and 1.91); that paper uses a joint fit. P305's effective coupling 1.775 also exceeds that weaker bound, 1.20 at this mass.
Not included: next-to-leading corrections to the scalar boxes, the two-loop $R_b$ term, neutral scalars in $R_b$. QCD factors for $\epsilon_K$ and the leading-log dipole numbers are from memory.
