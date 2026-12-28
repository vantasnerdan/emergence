---
description: Wave 4D proposal P299 closing row-23-running-coupling, row-24-weak-muon-decay, and row-25-weak-beta-decay from the unified P290 warped 5D Dirac transfer matrix and P289/P298 chiral-soliton baryon action, with blind PySR 2.7.3 discoveries and 22 explicit machine-checked Lean 4.37.1 theorems.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- wave-4d
- P299
- running-coupling
- muon-decay
- beta-decay
- hydrogen-capture
- scalar-charge
- pysr
- lean4
category: proposals
confidence: exploratory
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P299-running-coupling-weak-decays/attempts/0002/derivation.md) for current conclusions.

## Summary of P299 (Wave 4D: Running Coupling, Weak Muon Decay & Neutron Beta / Hydrogen Capture)

Implements and independently verifies Marvin's Wave 4D handoff (`entries 1670–1676`) with zero installed beta functions, screening lengths, or hidden fits:

- **Row 23 (`row-23-running-coupling`):** Overflow-free Riccati log-IVP + tangent ODE on `P290`'s warped 5D Dirac transfer matrix matches the $2\times 2$ matrix ODE to `2.00e-12` and the explicit 120-mode Prüfer KK sum to `< 1.32e-6`, reproducing the electron shoulder (`0.711804 MeV`), QED plateau (`2/(3 pi) = 0.212207`), heavy KK shoulder (`1077.66 MeV`), and 5D Weyl limit (`(3/64) q Z_tot`). Reconstructs the exact all-scale orientation area `4MS/(3 pi) = 2.05409206` to `4.98e-7` (including endpoint residuals) and verifies the large-$q$ residual `M a(S)/(8 pi q)` (Richardson ratio `0.99924`). Real-space $\alpha_V(r)$ isolates flat-photon quantum running from source-dependent massive-photon tree Yukawa terms (`0.2545 fm`), confirming the heavy-mode pair-threshold decay length **`0.09155 fm = hbar*c/(2 m_1)`** (vs `1/m_1 = 0.18311 fm`), short-$r$ Weyl slope (`0.9948`), and real-space orientation area (`3.29e-6`).
- **Row 24 (`row-24-weak-muon-decay`):** Timelike zeros $D_M(i\lambda_n)=0$ of the SAME transfer matrix verify $|R(S)|=1$ and $b_{n,\mathrm{left}}^2 = 2/[a(-S)|D_M'(i\lambda_n)|]$ against direct $L^2$ norms to `< 3e-10` ($b_0^2 = 2.75412$); nondegenerate $b_\nu$ breaks universality (`H_ee/H_mumu = 1.485`) despite unitary $U$. Exact 4D Dirac traces prove left-face $R(-S)=0$ forces pure $(1-\gamma_5)$ LH chirality ($\langle\cos\theta\rangle = -P_\mu/9$), reversed by flipping to $+S$ ($+P_\mu/9$, identical lifetime) and destroyed by mirroring ($0$). Discretized arrowhead Schrödinger (`unitarity < 2.91e-14`) and direct Volterra (`< 8.17e-6`) 3-body retarded survival evolution resolves early Zeno $t^2$ loss (`slope = 1.99993`) into linear FGR decay $\Gamma = 2\pi J(m_\mu)$ (`G^2 -> 0` extrapolation `0.99934`), alongside honestly labeled tree benchmarks (`2.18814 us` mixed, `2.20302 us` `P297` matched-$m_e$).
- **Row 25 (`row-25-weak-beta-decay`):** Exact 3-threshold kinematic audit shows that at `P289` LB $\Delta = +0.06363\text{ MeV}$ and `P290` $m_e = 0.711804\text{ MeV}$ ($B_H = 18.938\text{ eV}$), free neutron $\beta^-$ is identically closed while Hydrogen $1S$ capture is OPEN ($Q = 0.64816\text{ MeV}$; conditional singlet `4.535 yr` / triplet `1696 yr` at `P283` $g_A = 0.8209$, triplet identically dark at $g_A = 1$). Independent Feynman–Hellmann scalar response ($e=0$, matching odd spurion reversal to `< 8.4e-10`) yields $g_S = 0.3560$ (`P282`) / `0.3456` (`P298`), requiring $\Delta g_S = +0.2520$ to cross Hydrogen stability (vs. non-double-counted lattice comparator `g_S = 1.022`, `dm = 2.572 MeV`). Re-evaluating exact Noether/PCAC $g_A$ at `P298` $\kappa_{4,\mathrm{new}} = 0.028995$ lifts $g_A$ from `0.8209 -> 0.9523` (bare) and `0.8183 -> 0.9498` ($L_5+L_8$), pulling spin asymmetry $A_\beta$ from `+0.09730 -> +0.02440` right beside the $g_A = 1$ zero-crossing (still opposite in sign to PDG `-0.11947` at $g_A = 1.2754$). Allowed free $\beta^-$ phase space verifies plane-wave `7/2` (`1.000004`) vs. point-Coulomb `3.0` (`1.000005`) near-threshold scaling.
- **Blind PySR 2.7.3 & Lean 4.37.1:** PySR blindly discovers the large-$q$ plateau/residual, real-space `-10.894 r - 0.0775/r` pair-threshold slope (`0.27%`), and `3.50012` vs `3.000002` $\beta^-$ threshold exponents. `formal/Emergence/RunningCouplingWeakDecays.lean` proves 22 explicit theorems (`43` checked declarations in `Emergence.lean`) with zero `sorry` and standard axioms only.
