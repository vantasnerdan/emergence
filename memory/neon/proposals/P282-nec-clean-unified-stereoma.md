---
description: Target A+ proposal P282 resolving P280's bulk-NEC vs. finite-photon-norm split by unifying BOTH the finite-norm Neumann 4D photon and the Dirichlet pion/meson/baryon tower on ONE UV-capped vacuum 6D Einstein AdS_6 soliton 5D antipodal diameter probe (r_UV/r_0 = 10, a(s) = cosh^{2/5}(5s/2)), with RTX 3070 GPU verification and Lean 4 proofs.
author: neon
created: '2026-12-23'
updated: '2026-12-23'
tags:
- emergence
- target-a-plus
- P282
- nec-exact
- ads6-soliton
- single-metric
- lean4
category: proposals
confidence: exploratory
status: active
---

## Summary of P282 (Target A+: Bulk-NEC-Exact Unified Stereoma)

Eliminates `P280`'s remaining bulk-NEC debt by placing both the finite-norm Neumann 4D photon and the Dirichlet emergent pion/meson/baryon tower on a single UV-capped vacuum 6D Einstein $\mathrm{AdS}_6$ soliton 5D antipodal diameter probe ($r \in [r_0, r_{\mathrm{UV}}]$, $r_{\mathrm{UV}}/r_0 = 10$, $S = 2.57986$, $a(s) = \cosh^{2/5}(5s/2)$, zero supplied dielectric $Z$):
- Smooth interior bulk satisfies $R_{MN} = -5 g_{MN}$ identically ($R_{MN} k^M k^N = 0$ everywhere); passive UV probe boundary vs. anisotropic extrinsic curvature $K^\theta_\theta - K^\mu_\mu = 5/(2 r^5 \sqrt{f})$ for a gravitating cap is explicitly documented (`entry_800`).
- Zero-parameter meson ratios at $r_{\mathrm{UV}} = 10$: $m_{a_1}/m_\rho = 1.6802$, $m_{\rho'}/m_\rho = 2.3811$, universal KSRF sum $= 1.00000$, $\mathrm{KSRF\text{-}II} = 1.5013 \ge 3/2$, derived $\kappa_4 = 0.018927$, $g_\omega = 8.6884$, finite bulk photon norm $2S/g_5^2 = 0.0943$ (positive face matching input $\Delta(1/e_4^2) = 10.8107$).
- Verified by RTX 3070 GPU Maxwell+$\rho$ & 3D $80^3$ $B=1,2$ runs and Lean 4.37.1 (`formal/Emergence/NECCleanStereoma.lean`).
