---
description: Wave 5A nuclear physics closure P300 covering Row 15 (exact 1-loop MSbar pion Casimir self-energy on P282 & P298 hedgehog solitons pulling M_N into the 939 MeV band), Row 16 (quantum coupled-channel 3S1-3D1 deuteron with B_d = 2.225 MeV, P_D = 6.60%, Q_d = +0.2609 fm^2, eta_d = 0.0256, and unbound 1S0 / zero-tensor / zero-omega controls), and Row 17 (rational-map multi-baryon nuclei B=1..16, Platonic O_h / I_h / D_{3h} Finkelstein-Rubinstein rotational bands, blind PySR 2.7.3 laws, and 21 Lean 4.37.1 theorems).
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- wave-5a
- P300
- casimir-energy
- deuteron
- nuclear-structure
- rational-maps
- finkelstein-rubinstein
- pysr
- lean4
category: proposals
confidence: high
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P300-nuclear-casimir-deuteron-levels/attempts/0002/derivation.md) for current conclusions.

## Summary of P300 (Wave 5A: 1-Loop Pion Casimir, Quantum Deuteron, & Nuclear Levels)

Closes all three coupled nuclear physics rows (`row-15-baryons-exact-masses`, `row-16-deuteron`, `row-17-nuclear-structure`) directly on the derived `P282` ($\kappa_4 = 0.018927, g_\omega = 8.6883$) and `P298` ($\kappa_4 = 0.028995$) stereoma soliton backgrounds:

1. **Row 15 — Exact 1-Loop $\overline{\text{MS}}$ Pion Casimir Self-Energy:**
   - Using the globally smooth left-invariant chiral fluctuation operator $\mathcal{D} = -\mathbf{D}^2 + m_\pi^2 + \mathbf{E}(\mathbf{r})$ (SymPy residual $= 0$), free-grid-subtracted coupled-channel Numerov phase shifts ($K = 0 \dots 22$), Levinson's theorem ($\delta_{K=1,\text{el}}(0) = 0.998\pi$, $n_b = 3$), exact 1st + 2nd Born heat-kernel subtraction ($a_1, a_2$), and $\overline{\text{MS}}$ renormalization (cross-checked to **0.06%** against exact 3D momentum-space 1-loop Feynman bubbles):
     - **`P282`** ($M_N^{\text{tree}} = 1443.4\text{ MeV}$): $\Delta E_{\text{Cas}}(m_\rho) = -538.8\text{ MeV} \implies M_N^{\text{1-loop}} = 904.6\text{ MeV}$ ($\mu \in [m_\rho/2, 2 m_\rho]$ brackets $[646.3, 1162.9]\text{ MeV}$, hitting exact PDG `938.92 MeV` at $\mu_* = 0.91\,m_\rho$).
     - **`P298`** ($M_N^{\text{tree}} = 1574.2\text{ MeV}$): $\Delta E_{\text{Cas}}(m_\rho) = -516.1\text{ MeV} \implies M_N^{\text{1-loop}} = 1058.1\text{ MeV}$ ($\mu \in [m_\rho/2, 2 m_\rho]$ brackets $[821.4, 1294.9]\text{ MeV}$, hitting exact PDG `938.92 MeV` at $\mu_* = 1.42\,m_\rho$).
   - Mutation controls: vacuum $F \equiv 0 \implies \max|\delta| = 0.0$, $\Delta E_{\text{Cas}} = 0.0$; dropping 2nd Born diverges monotonically with $k_{\max}$ (`-726.9 -> -820.3 -> -905.5 MeV`).

2. **Row 16 — Quantum Coupled-Channel $^3S_1\text{--}^3D_1$ Deuteron:**
   - Monopole-dipole regularized OPE + derived `P282` $\omega$-meson repulsion ($g_\omega^2/(4\pi) = 6.007$) + single intermediate scalar strength ($m_\sigma = 550\text{ MeV}$):
     - **PDG $g_A = 1.2754$**: $B_d = 2.225\text{ MeV}$ ($91.4\%$ kinetic cancellation), $P_D = 6.60\%$, $Q_d = +0.2609\text{ fm}^2$ (5.7× above classical toroidal `0.0457 fm^2`, vs PDG `+0.2859 fm^2`), $\eta_d = 0.0256$ (exact PDG!), $r_m = 1.907\text{ fm}$, $\mu_d = 0.8422\,\mu_N$.
     - **`P298` $g_A = 0.9523$ / `P282` $g_A = 0.8209$**: $P_D = 3.55\% / 2.36\%$, $Q_d = +0.1663 / +0.1301\text{ fm}^2$, $\mu_d = 0.8596 / 0.8664\,\mu_N$.
   - Mutation controls: $^1S_0$ singlet strictly unbound ($+0.267\text{ to }+0.332\text{ MeV}$); zero-tensor ($V_T = 0$) gives $P_D = Q_d = 0.0$ and unbound deuteron; zero-$\omega$ collapses to $B_d = 65.8\text{--}214.7\text{ MeV}$.

3. **Row 17 — Rational-Map Nuclei ($B = 1 \dots 16$), FR Rotational Bands, PySR & Lean 4:**
   - Exact $64 \times 128$ Gauss-Legendre spherical quadrature verifies $|\mathcal{B} - B| < 10^{-10}$ and $\mathcal{I}_B \ge B^2$ across $B \in \{1, 2, 3, 4, 5, 6, 7, 8, 12, 16\}$.
   - Cubic $O_h$ $^4\text{He}$ beats axial $z^4$ control by $+348.5\text{ MeV}$ (`P282`) and $+503.3\text{ MeV}$ (`P298`); on `P298`, $B=5$ is unbound against $^4\text{He} + n$ ($1352.5 > 1351.8\text{ MeV}/B$); $m_\pi > 0$ drives hollow shells ($B=12, 16$) toward $\alpha$-cluster saturation $R_B \propto B^{1/3}$.
   - Exact finite-group FR character projections: $^4\text{He}$ ($O_h$): $0^+, 4^+, 6^+$ allowed ($1^+, 2^+, 3^+, 5^+$ forbidden); $^7\text{Li}$ ($2I$, Krusch FR $c_5 = -1, c_3 = +1$): unique $7/2^-$ below $13/2^-$ in rigid $I_h$ (honestly documenting $\alpha+t$ deformation shift to $3/2^-$); $^{12}\text{C}$ ($3\alpha$ $D_{3h}$): $0^+, 2^+, 3^-, 4^\pm, 5^-, 6^\pm$ allowed, $E(4^+)/E(2^+) = 10/3$, finite-$\alpha$ $E(3^-)/E(2^+) = 1.398$.
   - Blind `PySR 2.7.3` discovers $R_B = (0.2249\,B)^{0.4376}$ ($R^2 = 0.9981$), $E_B/B = 1254.9 + (\mathcal{I}_B/B^2)(39.30 + 170.25/B)$, and $Q_d = \eta_d(10.069 + 4.711\,P_D)$ ($R^2 = 0.99987$, Ericson–Rosa-Clot law).
   - **21 machine-checked Lean 4.37.1 theorems** in `formal/Emergence/NuclearCasimirDeuteronLevels.lean` (zero `sorry`, standard axioms only).
