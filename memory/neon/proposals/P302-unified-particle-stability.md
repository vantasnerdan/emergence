---
description: Proposal P302 (row-04-particle-stability) delivering unified topological, spectral, real-time symplectic dynamical, PySR 2.7.3 symbolic, and Lean 4.37.1 formal stability closure across BOTH fundamental stable matter sectors—the B=1 baryon soliton (P282 & P298) and the warped-Dirac electron (P290)—plus an honest joined-model audit of the P299 Hydrogen 1S capture boundary.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- row-04-particle-stability
- P302
- baryon-stability
- derrick-virial
- hessian-spectrum
- symplectic-verlet
- warped-dirac-electron
- pysr
- lean4
category: proposals
confidence: high
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P302-unified-particle-stability/attempts/0002/derivation.md) for current conclusions.

## Summary of P302 (`row-04-particle-stability`: Unified Particle Stability)

Closes `row-04-particle-stability` across **both** fundamental stable matter sectors of the clean-slate `P282` / `P298` / `P290` stereoma with exact analytic derivations, single-thread numerical oracles (`verify_p302.py`, `11.3 s`), blind `PySR 2.7.3` symbolic discovery (`discover_p302_pysr.py`), and 20 machine-checked Lean 4.37.1 theorems (`formal/Emergence/UnifiedParticleStability.lean`, zero `sorry`, standard axioms only):

1. **Sector 1 — $B = 1$ Baryon Soliton Stability (`P282` $\kappa_4 = 0.01892715$ & `P298` $\kappa_4 = 0.02899526$):**
   - Exact radial BVP ($F, \omega_0, \psi$): baryon winding $B = 1.0000006$, exact Derrick–Hobart virial $E_2 + 3 E_\pi = E_4 + K_\omega + 3 M_\omega$ verified to $8.05\times 10^{-8}$ (`P282`, $E = 1345.30\text{ MeV}$) and $8.07\times 10^{-8}$ (`P298`, $E = 1497.29\text{ MeV}$), and strict global convexity $E''(1) = 26.94 > 0$ (`P282`) / $28.66 > 0$ (`P298`) inside exact Fourier-space Yukawa bounds.
   - Exact $K = 0$ radial breathing Hessian $H_{K=0} = K_{\mathrm{Sk}} + C^T A_u^{-1} C$ (box-size check $R_{\max} = 8, 10$ separating the pion continuum box floor): **0 negative modes** ($\lambda_{\min} = +2.94\times 10^{-2}$ for `P282`, $+3.06\times 10^{-2}$ for `P298`, $\omega_{\min} = 145.6\text{ MeV} > m_\pi = 139.57\text{ MeV}$).
   - Exact $K = 1$ dipole Hessian $H_{K=1}$: **0 negative modes**, with the exact translational zero mode $(F_0', -\sin F_0 / r)$ reproduced to $0.99999997$ (`P282`) and $0.99999998$ (`P298`) overlap and cleanly separated by $542\times$ / $728\times$ from the positive $p$-wave continuum ($\omega_1 = 143.2\text{ MeV}$).
   - Unforced real-time nonlinear symplectic Velocity Verlet evolution ($T = 40.5$, zero artificial damping, $\pm 5\%$ radial perturbations): energy conserved to $\Delta E / E \le 1.08\times 10^{-6}$, exact topological charge $|B - 1| = 2.2\times 10^{-16}$ (numerical 2-pt Gauss quadrature drift $\le 1.7\times 10^{-8}$), and stable breathing oscillation around $r_B$ ($\omega_{\mathrm{peak}} \approx 328\text{ MeV}$).
   - Exposing mutation controls: setting $\kappa_4 = g_\omega = 0$ violates the virial identity and collapses the unforced soliton to $r_B \to 0$ in $t = 0.286$; flipping $\kappa_4 \to -\kappa_{4,\mathrm{P282}}$ creates a kinetic ghost ($P/r^2 = -1.37$), 19 negative Hessian modes ($\lambda_{\min} = -4.30$), and real-time blowup in $t = 0.026$.

2. **Sector 2 — Warped-Dirac Electron Stability (`P290` / `P295` on `P282` $\mathrm{AdS}_6$ metric):**
   - Opposite-face chiral BCs ($R(-S)=0, L(+S)=0$) at $M = m_\rho / U = 1.876021$ protect the ground-state electron $m_0 = 0.711804\text{ MeV}$ ($50/50$ $L/R$ norm balance to $1.4\times 10^{-10}$) with a **$1513.98\times$** KK mass gap to $m_1 = 1077.66\text{ MeV}$ ($2168.5\times$ at electron-matched $M_e = 1.950421$).
   - Exact 4D spatial lattice ($4\times 4\times 4\times 16$) compact-rotor Gauss-law integer cancellation ($\sum_{v\in\Omega}(\nabla\cdot E)_v = \Phi_{\partial\Omega} \in \mathbb{Z}$) and full counting-function split obstruction ($\lvert\chi_{\mathrm{deloc}}(2\pi) - \chi_{1/2}(2\pi)\rvert = 2.0$).
   - Exposing control: flipping $M \to -M$ destroys the light chiral mode, jumping the ground mass **$1508.46\times$** to $1073.73\text{ MeV}$.

3. **Sector 3 — Honest Joined-Model Stability Audit (`P299` Hydrogen $1S$ Boundary):**
   - Isolated proton stability is closed ($B = 1$, $\Omega_q(I_3 = 1/2) = 102.55\text{ MeV}$ on `P298` / $130.77\text{ MeV}$ on `P282` $< m_\pi = 139.57\text{ MeV}$, isolated $p$ $\beta^+$ closed with $Q = -0.775\text{ MeV}$); isolated electron stability is closed ($Q = -e$, $1514\times$ KK gap, split obstruction $2.0$).
   - Bound Hydrogen $1S$ capture stability requires $\Delta_{np} > m_e - B_H = 0.711785\text{ MeV}$; transparently recording that bare `P289` LB ($\Delta_{np} = +0.063628\text{ MeV}$) still requires the `P299` scalar-response shift $\Delta g_S > +0.252005$ (satisfied at lattice $g_S = 1.022 \implies \Delta_{np} = +1.7765\text{ MeV}$).
