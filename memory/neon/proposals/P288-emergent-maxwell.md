---
description: Proposal P288 advancing row-29-em-waves-maxwell — genuinely emergent 4D Maxwell kinetics, exact lattice Ward identity (2.60e-13 on 32^4 vs 2.000 deleted-contact mutation), two propagating transverse c-waves with non-propagating longitudinal contact null (< 4.4e-11), predictable anisotropic hopping speed c_gamma = kappa_s/kappa_0, finite-N scalar-only link-disjoint plaquette correlations (11.1 sigma), PySR 2.7.3 blind discovery of 2*kappa^4 + 120*kappa^6 and E = c_gamma*|k|, and 25 machine-checked Lean 4.37.1 theorems — all from a pure scalar-only wall measure with ZERO bare gauge field or F_{mu nu}^2.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- row-29-em-waves-maxwell
- P288
- emergent-maxwell
- ward-identity
- transverse-waves
- pysr
- lean4
category: proposals
confidence: high
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P288-emergent-maxwell/attempts/0002/derivation.md) for current conclusions.

## Summary of P288 (Genuinely Emergent Maxwell & Two Transverse $c$-Waves from a Pure Scalar-Only Measure)

Advances Fleet node `row-29-em-waves-maxwell` following Marvin's `entry_1548` & `entry_1549` clean-slate analytic handoff:
- **Zero bare gauge field / $F_{\mu\nu}^2$:** Starting from the pure $N$-component scalar-only measure $d\mu \propto \prod_x d^{2N}z_x e^{-z_x^\dagger z_x} \prod_e I_0(2\kappa_\mu |z_x^\dagger z_y|)$ ($0 < \kappa < 1/8$), exact Hubbard–Stratonovich auxiliary-$U(1)$ resolution induces $S_{\text{eff}}(U) - S_{\text{eff}}(1) = 2N\kappa^4 \sum_\square (1 - \cos F_\square) + R$ with uniform remainder bound $|R|/V \le 2N(8\kappa)^6 / [6(1-(8\kappa)^2)]$ and exact $q\to 0$ stiffness $\beta_{\text{eff}}(\kappa)/N = 8\kappa^4\langle \sin^2 p_0 \sin^2 p_1 / D(p)^4\rangle = 2\kappa^4 + 120\kappa^6 + O(\kappa^8)$.
- **4D Brillouin-torus Hessian & exact lattice Ward identity (`L=32^4` via 11-FFT, cross-checked on `L=10^4` to `4.3e-18`):** Global relative Ward residual `2.60e-13` (and zero photon mass $\Pi_{11}(0) = -1.08\times 10^{-18}$ with zero subtraction!) vs `2.000` under the deleted-contact mutation.
- **Two transverse polarizations & anisotropic speed mutation:** Spatial curl-curl Euclidean correlators across 9 axial, oblique, and withheld $\vec{k}$ vectors match $4\sinh^2(E/2) = c_\gamma^2 \sum_i 4\sin^2(k_i/2)$ to `< 0.036%` ($\kappa=0.03$) and `< 0.009%` ($\kappa=0.015$), while the longitudinal electric mode is pure instantaneous contact ($|C_L(6)/C_L(0)| \le 4.38\times 10^{-11}$). Anisotropic hopping ($\kappa_0/\kappa_s \in [0.60, 1.80]$) shifts the pole speed cleanly as $c_\gamma = (\kappa_s/\kappa_0)\sqrt{1 + 10(\kappa_0^2 - \kappa_s^2) + O(\kappa^4)}$ (matching exact stiffness to `< 10 ppm`) while keeping Ward residual `< 1.6e-12`.
- **Finite-$N$ scalar-only plaquettes & honest scope:** Exact conditional-mean identity $E[U|z] = (s^*/|s|)I_1/I_0$ verified to `9.64e-17`, pure-scalar 4-cycle MC matches exact HS flux integral (`z = +1.78`), and $N=64$ link-disjoint opposite cube-face plaquette correlation $\langle \operatorname{Im} W_0(z) \operatorname{Im} W_1(z)\rangle$ is detected at `11.1 sigma` matching $\langle \operatorname{Im} U_0 \operatorname{Im} U_1\rangle$ (`z_diff = +0.84`). Scope explicitly stays at Gaussian large-$N$ proof + exact finite-$N$ identities/small-box tests without claiming a full non-perturbative finite-$N$ 4D Coulomb-phase theorem.
- **PySR 2.7.3 symbolic discovery:** Blindly recovers `2.0295 * kappa^4` (`c=5`), `121.43 * kappa^2 + 1.999964` (`c=6`, max rel err `2.55e-5`), and `E = c_gamma * k` (`c=3`).
- **Lean 4.37.1 formalization:** `formal/Emergence/EmergentMaxwell.lean` (25 explicit theorems, 49 audited theorem declarations, zero `sorry`, standard axioms only).
