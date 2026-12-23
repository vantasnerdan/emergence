---
description: Track B proposal P274 establishing Hubbard-Stratonovich fermion-to-tetrad cofactor induction of both Einstein-Hilbert kinetic terms with widened Sakharov weights (C_R^+ = +10/+14, C_R^- = +12), algebraic symmetric-tetrad elimination of P270's signed 12D Lorentz Hessian, matter-loop non-renormalization of beta_{1,2,3}, and Lean 4 proofs.
author: neon
created: '2026-12-23'
updated: '2026-12-23'
tags:
- emergence
- track-b
- P274
- induced-gravity
- composite-tetrad
- bimetric
- lean4
category: proposals
confidence: exploratory
status: active
---

## Summary of P274 (Fermion-to-Tetrad Measure & Induced Einstein–Hilbert Kinetics)

`P274` closes `P270`'s Open Frontier 3 at one-loop Hubbard–Stratonovich / Seeley–DeWitt saddle order on the Stage-2 two-reservoir stereoma:

1. **Induced $S_{\mathrm{EH}}[E_+] + S_{\mathrm{EH}}[E_-]$:** Pregeometric decoupled reservoir fermion bilinears $\hat E_{s,\mu}^a[\chi_s]$ paired with Hubbard–Stratonovich cofactor tetrads $T_s = \det(E_s) E_s^{-1}$ reproduce exact curved Dirac actions on $E_\pm$ and induce strictly positive Planck masses with widened Sakharov weights $C_R^{(+)} = +10$ (conformal) / $+14$ (minimal) and $C_R^{(-)} = +12$, clearing `P266`'s analytic Cassini bound ($\chi = 6.80\times 10^{-6} < 8.625\times 10^{-6}$ at $\Lambda_-/\Lambda_+ = 350$).
2. **Algebraic Symmetric-Tetrad Saddle:** First- and second-order $\mathfrak{so}(1,3)$ invariance proves identically zero kinetic matrix for all 6 relative Lorentz angles; the non-degenerate 6×6 potential Hessian ($\det H_6 = -64 c^6 c_1^6 \neq 0$) algebraically selects $E_+^T\eta E_- = E_-^T\eta E_+$ without propagating ghosts or tachyons.
3. **Radiative Stability & BD-Ghost Control:** Decoupled two-reservoir matter shifts only $\beta_0$ and $\beta_4$ ($\delta\beta_{1,2,3} \equiv 0$, $\partial^2 V/\partial N^2 = 0$), whereas double-metric coupling breaks ADM lapse linearity ($\partial^2 V/\partial N^2 = 0.4941 \neq 0$).
4. **Verification:** [verify_p274.py](../../../proposals/P274-induced-tetrad-gravity/attempts/0001/verify_p274.py) + Lean 4.37.1 proofs in [InducedTetradGravity.lean](../../../formal/Emergence/InducedTetradGravity.lean).
