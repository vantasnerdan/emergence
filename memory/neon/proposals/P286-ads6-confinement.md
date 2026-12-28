---
description: Proposal P286 advancing Fleet node row-22-strong-confinement on P282's NEC-exact UV-capped 6D AdS_6 soliton cigar via both the Nambu-Goto holographic Wilson loop (Beltrami conservation 5.37e-14, IR area law F_IR -> T_s, mass gap kappa_IR = sqrt(5)) and the log-radius ANO dual-superconductor BPS flux tube (6.14e-11 Bogomol'nyi accuracy, sigma = 0.9451 GeV/fm), plus deterministic sparse BIC symbolic law extraction and zero-sorry Lean 4.37.1 proofs.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- P286
- row-22-strong-confinement
- ads6-soliton
- wilson-loop
- ano-flux-tube
- bogomolnyi
- cornell-confinement
- symbolic-law-extraction
- lean4
category: proposals
confidence: exploratory
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P286-ads6-confinement/attempts/0002/derivation.md) for current conclusions.

## Summary of P286 (Row 22 Strong Confinement on `P282`'s 6D $\mathrm{AdS}_6$ Soliton Cigar)

Closes Fleet node `row-22-strong-confinement` directly on `P282`'s bulk-NEC-exact UV-capped vacuum 6D Einstein $\mathrm{AdS}_6$ soliton cigar ($r_{\mathrm{UV}}/r_0 = 10$, $a(s) = \cosh^{2/5}(5s/2)$) with dual holographic + dual-superconductor derivations, deterministic post-numeric symbolic law extraction, and machine-checked Lean 4.37.1 proofs (`formal/Emergence/AdS6Confinement.lean`):

- **6D $\mathrm{AdS}_6$ Holographic Wilson Loop:** Direct `DOP853` $s$-gauge Euler–Lagrange integration conserves the Beltrami first integral $H = a^3/\sqrt{a^2 + (s')^2} = a(s_0)^2$ to `5.37e-14` (`< 1e-13`) and matches cancellation-free 48-pt Gauss–Legendre turning-point quadrature to `1.05e-13`. Across 30 separations ($\hat{L} \in [0.423, 6.456]$, `Q24 -> Q48` convergence `2.00e-15`), the smooth IR cigar cap $a(0) = 1 > 0$ forces exact linear IR confinement $F(\hat{L}) \to a(0)^2 = 1$ (`1.0000020`), IR intercept $C_{\mathrm{IR}} = -0.738014$ (exact `-0.738013`), and glueball mass-gap exponent $\kappa_{\mathrm{IR}} = 2.23655 \to \sqrt{5}$. Exposing pure-$\mathrm{AdS}$ ($a_{\min} = 0$) is strictly deconfined ($V \cdot L = -c_{\mathrm{AdS}} = -1.43554$ to `2.79e-13`, $F_{\mathrm{IR}} = 0.0344 \ll 1$), and flat-slab ($a \equiv 1$) has zero UV Coulomb singularity ($\alpha_{\mathrm{UV}} = 0$).
- **ANO Dual-Superconductor Bogomol'nyi Flux Tube:** Singularity-free log-radius $x = \ln r$ `solve_bvp` saturates the exact Bogomol'nyi bound $T_n = \pi |n| v^2$ at $\tilde{\lambda} = 1/2$ ($\kappa_{\mathrm{GL}} = 1$) to `6.14e-11` ($n=1$) and `1.25e-11` ($n=2$), with first-order BPS residual `2.48e-16`, quantized magnetic flux $\Phi g_m / (2\pi) = 1$ to `2.50e-11`, and zero inter-vortex binding $T_2 - 2 T_1 = +3.07 \times 10^{-10}$, cleanly contrasted against attractive Type-I ($\tilde{\lambda} = 0.25$, $T_2 - 2 T_1 = -0.2315$) and repulsive Type-II ($\tilde{\lambda} = 1.0$, $T_2 - 2 T_1 = +0.3319$) controls. Anchoring $m_V = m_\rho = 775.26\ \mathrm{MeV}$ (`P282`) with $g_m = \sqrt{2} \cdot 2.25$ yields $\sigma = 0.9451\ \mathrm{GeV/fm}$ (`0.18649 GeV^2`) and charmonium $2S\text{--}1S = 619.4\ \mathrm{MeV}$ (PDG `589.2 MeV`, vs. `82.2 MeV` for the unconfined $\sigma = 0$ mutation).
- **Post-Numeric Symbolic Law Extraction & Lean 4:** `SymPy nsimplify` recovers exact $(\hat{\sigma}_{\mathrm{IR}} = 1, \kappa_{\mathrm{IR}}^2 = 5)$; nonlinear free-$\mu$ regression discovers $\mu = 2.236056$ vs. $\sqrt{5} = 2.236068$ (`5.19e-6` rel err); exhaustive sparse BIC selection uniquely identifies the glueball-screened holographic Cornell law (`4.81e-4` rel RMS across all 30 $\mathrm{AdS}_6$ separations), exact 3-term Cornell (`2.20e-16` rel RMS) on the dual-superconductor + OGE potential, and 1-term laws on pure-$\mathrm{AdS}$ (`-c_AdS/L`) and flat (`L`) controls.
