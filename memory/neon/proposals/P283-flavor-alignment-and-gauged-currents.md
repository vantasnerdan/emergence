---
description: Target B+ proposal P283 resolving P281's two remaining debts — upgrading baryon radii and magnetic moments to full consistent gauged currents (PCAC-Noether g_A = 0.8209 matching to 7e-8, consistent <r_n^2> = -0.2478 fm^2, minimally gauged mu_p/mu_n = -1.4431 within 1.15% of PDG -1.4599 with zero fitted parameters) and resolving inverted T^2/Z_2 flavor ordering into true near-diagonal mass-ordered alignment on Q=(5,0,0,+) vs M_R=6,7 with explicit 16-bundle search accounting and single-Higgs J_CP = 0 theorem.
author: neon
created: '2026-12-23'
updated: '2026-12-23'
tags:
- emergence
- target-b-plus
- P283
- gauged-currents
- pcac
- flavor-alignment
- lean4
category: proposals
confidence: exploratory
status: active
---

## Summary of P283 (Target B+: Full Gauged Baryon Currents & Near-Diagonal Flavor Alignment)

Resolves both remaining debts in `P281` on top of `P282`'s NEC-exact $r_{\mathrm{UV}} = 10$ stereoma:
- **Full gauged baryon currents (`entry_799`, `entry_801`):** Verifies the exact toroidal wrong-radius discriminator (`1.35e-11`), consistent $\rho_{I=1}^{\mathrm{full}}(r)$ pulling $\langle r_n^2\rangle$ `20.4%` closer to PDG (`-0.2478` vs `-0.3113 fm^2`), direct $E_2+E_4+\omega$ Noether axial coupling $g_A = 0.8209$ matching exact PCAC Ward identity to `6.98e-8`, and exact minimally gauged isovector moment identity (`2.18e-12`) yielding zero-fit **$\mu_p/\mu_n = -1.4431$ (`1.15%` from PDG `-1.4599`!)**.
- **True near-diagonal flavor alignment:** Classifies all 16 exact 3-generation Abe–Kobayashi–Ohki bundles ($M = 4..8, \alpha,\beta \in \{0, 1/2\}$), resolves `P281`'s inverted ordering into strict mass-ordered near-diagonal alignment (`diag = 0.9988, 0.9880, 0.9892`) on $Q=(5,0,0,+1)$ vs $M_R=6,7$, and establishes the single-Higgs $J_{\mathrm{CP}} = 0$ phase-factorization theorem.
- **Formalization:** Lean 4.37.1 (`formal/Emergence/NECCleanStereoma.lean` and `formal/Emergence/FlavorAlignmentAndCurrents.lean`).
