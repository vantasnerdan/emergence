---
description: Proposal P289 auditing row-14 baryon isospin mass ordering on P282/P283 with meson-fixed tree L5+L8 action, proving and fixing a factor-of-2 bare strange inertia bug (I2 = 2*pi/f_pi vs Marvin entries 1575/1585 pi/f_pi), re-relaxing the extended radial soliton BVP (Derrick virial 8.0e-8), deriving consistent SU(3) electric + magnetic EM currents (Q_p=1, Q_n=0, positive-core/negative-shell neutron profile, zero-fit SU(3) mu_p/mu_n = -1.481), extracting PySR 2.7.3 sensitivity laws, and machine-checking 10 public Lean 4.37.1 theorems.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- row-14-baryons-mass-ordering
- P289
- isospin-mass-ordering
- chiral-perturbation-theory
- su3-skyrme
- pysr
- lean4
category: proposals
confidence: high
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P289-baryon-isospin-ordering/attempts/0002/derivation.md) for current conclusions.

## Summary of P289 (Baryon Isospin Mass Ordering Audit, Exact $I_2 = 2\pi/f_\pi$ Correction & Consistent $\mathrm{SU}(3)$ EM Self-Energy)

Independently audits and upgrades Marvin's `entry_1575`/`1585`–`1588` tree-level $L_5 + L_8$ baryon isospin handoff on `P282`/`P283` (zero fitted baryon parameters):

- **Exact Factor-of-2 Strange-Inertia Audit (`I2_bare = 2*pi/f_pi` vs. `pi/f_pi`):** Direct finite-differencing of $\mathcal{L}_2^{(Z)} + \mathcal{L}_4$ (`8.30e-13` relative error; `6.94e-18` across the full $7\times 7$ $I_{ab}(X_A)$ matrix), exact chiral-limit ($a \to 0$) scaling $I_2^{(2)}(Z)/I_2^{(2)}(1) = R = (f_K/f_\pi)^2 = 1.423249$ (vs. buggy $2R - 1 = 1.846498$), and Lean 4 uniqueness (`chiral_limit_i2_R_scaling_iff`) prove that Marvin's `entry_1575`/`1585` undercounted $I_2^{\text{bare}}$ by an exact factor of 2 (the Guadagnini/Weigel $I_2 = 2\beta^2$ convention pitfall).
- **Re-Relaxed Extended $L_5 + L_8$ Soliton BVP & Consistent $\mathrm{SU}(3)$ EM Currents:** Solving the extended $(F, \omega_0, \psi)$ BVP on $R_{\max} = 7, 9\,f_\pi^{-1}$ satisfies the exact Derrick virial identity $E_4 + K_\omega + 3 M_\omega = E_2^{(Z)} + 3 E_V$ to `8.02e-8` (box difference `6.9e-9 MeV`; Yabu–Ando `L=3, Nt=14` vs `L=5, Nt=22` convergence `2.68e-6 MeV`). The consistent $Z(U) + E_4 + \omega + \text{WZW}$ electric and spatial dipole EM currents preserve exact $Q_p = 1.000000, Q_n = 0.000000$, a robust positive-core / negative-shell neutron profile ($Q_{\text{core}} = +0.0527$, zero crossing `0.456 fm`, $\langle r_n^2 \rangle = -0.0722\text{ fm}^2$), and zero-fit $\mathrm{SU}(3)$ **$\mu_p / \mu_n = -1.4809$ (`1.44%` vs PDG `-1.4599`)**.
- **Honest Mass-Ordering Verdict (`I2_2pi`):**
  - *Electric-only Coulomb (`-1.038 to -1.046 MeV`):* fixing `I2_bare` flips `m_n - m_p` **negative** across all combinations (`-0.2054` Haar / `-0.1241` LB at EM-subtracted `6144.6 MeV^2`; `-0.2809` / `-0.2072` at LO Dashen `5160.9 MeV^2`), refuting `entry_1585`'s spurious electric-only `+0.314 / +0.645 MeV`.
  - *Full Static EM (`elec + mag`, SymPy + Lean 4 Legendre proof $\Delta H_{\text{mag}} = -\frac{1}{2}\int \mathbf{B}^2 < 0$):* mean-field $\langle\mathbf{J}\rangle^2$ (`+0.057 MeV`) remains negative (`-0.1483 / -0.0675 MeV`); quantum operator $\langle\mathbf{J}^2\rangle$ (`+0.188–0.190 MeV`, total EM $\sim -0.85\text{ MeV}$) places EM-subtracted `6144.6` at the razor-edge borderline (**`+0.0636 MeV` LB**, `-0.0156 MeV` Haar) and LO Dashen slightly negative (`-0.0193 / -0.0908 MeV`) — still ~`1.23 MeV` below PDG `+1.293 MeV`.
- **Symbolic Sensitivity Law (`PySR 2.7.3`) & Lean 4.37.1 Formalization:** PySR extracts $(m_n - m_p)_{\text{LB}}^{\text{full EM}} \approx 0.71815\,\tilde{\delta}\tilde{L}_5 - 0.85255\,\alpha/\alpha_{\text{EM}}\text{ MeV}$ ($R^2 = 0.999951$), and `formal/Emergence/BaryonIsospinOrdering.lean` proves 10 named public theorems (24 total theorem declarations audited in `formal/Emergence.lean`, zero `sorry`, standard axioms only).
