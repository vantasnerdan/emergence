---
description: Target B proposal P281 establishing genuine zero-fit hadron/soliton predictions (exact kappa-independent scaling invariants and consistent 5D U(2) CS + toroidal omega-inertia B=1 predictions) and overconstrained magnetized T^2/Z_2 coprime (4,5,-9) three-generation flavor predictions verified against three negative T^2 discriminators and Lean 4 proofs.
author: neon
created: '2026-12-23'
updated: '2026-12-23'
tags:
- emergence
- target-b
- P281
- zero-fit
- solitons
- flavor
- magnetized-torus
- lean4
category: proposals
confidence: exploratory
status: active
---

# P281 — Target B: Genuine Zero-Fit & Overconstrained Physical Predictions

Delivers genuine non-circular numerical predictions (zero backward PDG inversion) across two sectors, incorporating Marvin's exact scaling and algebraic-geometry discriminators (`entry_756`, `entry_758`):

1. **Target B1 (Hadron/Soliton from Target A `P280`):**
   - Exact $\kappa$-independent chiral pion-only tests: $m_\rho r_{I=0} = 1.2217$ and $g_A^2(\mu_p+\mu_n)/(\mu_p-\mu_n) = 0.06985$ (vs PDG `0.3041`, cleanly exposing the pion-only $g_A \approx 0.61$ deficit).
   - Consistent zero-fit 5D $U(2)$ CS ($\kappa_4 = 0.018940, g_\omega = 8.7194$) $B=1$ BVP PLUS exact toroidal $\omega$-inertia BVP (`P268`), predicting $M_{\mathrm{cl}}, r_p, \langle r_n^2\rangle < 0, \Delta - N$, and $\mu_p/\mu_n$ from $N_c = 3$ and $(f_\pi, m_\pi, m_\rho)$ alone (dramatically outperforming the $g_\omega = 0$ pion-only control).
2. **Target B2 (Magnetized $T^2/\mathbb{Z}_2$ Three-Generation Flavor):**
   - Explicitly verifies all three negative $T^2$ discriminators: $(+3,-3,0) \to I_3$, $(+3,+3,-6)$ single-$k$ two-fold degeneracy, and $(+3,+3,-6)$ free 6-component Higgs rank-6 underconstrained isomorphism.
   - On the coprime $\mathbb{Z}_2$-even sector $(M_L, M_R, M_H) = (4, 5, -9)$ with a single fixed Higgs mode $k=4$:
     - 1-parameter overconstrained calibration ($T^* = 1.24297155$ at $\operatorname{Re}\tau = 0$ fixed only to $m_\mu/m_e$) predicts $m_\tau/m_\mu = 19.115$ (`+13.7%` vs PDG), derived Koide $Q = 0.6795$, and an **inverted-ordering** common-$U_L$ $(k=0, k=4)$ overlap ($|V_{13}| = 0.966, |V_{22}| = 0.963, |V_{31}| = 0.997$, not near-diagonal CKM).
     - 0-continuous-parameter algebraic modulus $\tau = i\sqrt{3/2}$ (8-digit converged across $N_g = 32, 48, 64$) predicts independent ratios $m_\mu/m_e = 189.14$ (`-8.5%`) and $m_\tau/m_\mu = 18.45$ (`+9.7%`, multiplicative product `3489.1`, derived Koide $Q = 0.6751$).
3. **Formalization:** Machine-checked Lean 4.37.1 theorems in `formal/Emergence/ZeroFitPredictions.lean`.
