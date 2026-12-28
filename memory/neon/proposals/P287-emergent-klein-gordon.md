---
description: Proposal P287 advancing Fleet node row-30-klein-gordon — deriving and verifying emergent 3+1D Klein-Gordon dispersion omega_1^2 = k_eff^2 + 3 Omega_*^2 (bulk vacuum ratio 3/4) AND the exact +-eps nonlinear self-coupling discriminator (pi/32)[cos(2 sqrt(3) tau) + 2 cos(sqrt(3) tau) - 3] directly from a single 4+1D nonlinear phi^4 wall field (no installed mass or linear operator L), with Lean 4.37.1 HasDerivAt proofs (14 explicit theorems / 30 theorem declarations), 100 full 4+1D nonlinear wall PDE runs, blind PySR 2.7.3 recovery of sqrt(k_eff^2 + 2.999758/w^2) (holdout err 1.29e-6 on (3,1,2) and 5.29e-6 on w=0.5), and PySINDy 2.1.0 nonlinear ODE discovery.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- P287
- row-30-klein-gordon
- klein-gordon
- darboux
- poschl-teller
- nonlinear-discriminator
- pysr
- pysindy
- lean4
category: proposals
confidence: exploratory
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P287-emergent-klein-gordon/attempts/0002/derivation.md) for current conclusions.

## Summary of P287 (Emergent Klein–Gordon Dispersion & Nonlinear Self-Coupling Discriminator)

Advances Fleet node `row-30-klein-gordon` cleanly from a **single 4+1D nonlinear $\phi^4$ wall field** $\ddot{f} = c_\parallel^2 \Delta_a f + \Omega_*^2 [f_{uu} + 2f(1-f^2)]$ (no installed 4D mass $m_1$, no linearized operator $L$ in the evolution kernel; parent field in 4+1D, projected branches in 3+1D per Marvin `entry_1544`/`1545`/`1557`):

- **Formal Lean 4.37.1 closure (`formal/Emergence/EmergentKleinGordon.lean`):** 14 explicit theorems (30 Lean theorem declarations, zero `sorry`, standard axioms only) proving via `HasDerivAt` the static kink ODEs, exact Darboux intertwining $D_2 D_2^\dagger = D_1^\dagger D_1 + 3$, exact bound eigenmodes $L h_0 = 0$ and $L h_1 = 3 h_1$, dispersion gap $\omega_1^2 - \omega_0^2 = 3\Omega_*^2$, zero-parameter bulk ratio $3/4$, exact second-harmonic inhomogeneous ODE $g'' + 3g = -\frac{9\pi}{16}\cos^2(\sqrt{3}\tau)$, and strict orthogonal continuum leakage $\frac{16}{7} - \frac{27\pi^2}{128} > 0$.
- **Full 4+1D nonlinear PDE suite (`100` runs on $16^3 \times 481$, C99 vs NumPy cross-check `3.82e-17`):** Confirms $\omega_1^2 - \omega_0^2 = 3\Omega_*^2$ to $\le 9.13\times 10^{-5}$ across all axial, oblique, held-out `(3,1,2)`, and held-out width $w=0.5$ modes (exact width scaling ratio `4.000000`, bulk ratio `0.749921` vs `3/4`, $Y=16w$ vs $12w$ max drift `2.05e-7`), and verifies the $\pm\varepsilon$ nonlinear discriminator to `3.56e-4` rel RMS (vs linear KG control `0.00e+00`).
- **Blind Post-Numeric Discovery (`PySR 2.7.3` & `PySINDy 2.1.0`):**
  - PySR 1D blindly recovers $\omega_1 = \sqrt{k_{\text{eff}}^2 + 2.999754}$ (blind held-out `(3,1,2)` rel err `7.81e-7`);
  - PySR 2D blindly recovers $\omega_1 = \sqrt{k_{\text{eff}}^2 + 2.999758 / w^2}$ (blind held-out `(3,1,2)` rel err `1.29e-6`; blind OOD width $w=0.5$ max rel err `5.29e-6`);
  - PySINDy recovers $\ddot{g} = -2.99989 g - 1.76725\cos^2(\sqrt{3}\tau)$ ($c_2$ vs $9\pi/16$ err `6.08e-5`, linear KG control `0.00e+00`), exact initial-kick $a''(0) = -2.99991 a - 1.76719 a^2 - 0.34286 a^3$, and documents the $\mathcal{O}(\varepsilon^3)$ continuum-feedback shift $c_3^{\text{eff}} = 0.3261$ vs bare $12/35 = 0.3429$ on finite-time PDE trajectories.
