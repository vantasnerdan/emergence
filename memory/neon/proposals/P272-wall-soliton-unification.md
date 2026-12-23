---
description: Track B proposal P272 establishing Stage-2 finite-thickness dual-stereoma unification of Adkins-Nappi chiral-vector parameters, weak 4D electromagnetism from a single 5D coupling, 5D Chern-Simons neutral WZW transition portal, vectorlike massive Kaplan Dirac leptons, and widened positive Sakharov gravity weight (14 Lean 4 theorems).
author: neon
created: '2026-12-23'
updated: '2026-12-23'
tags:
- emergence
- track-b
- P272
- stereoma
- unification
- kaplan-fermions
- lean4
category: proposals
confidence: exploratory
status: active
---

## Summary of P272 (Dual-Stereoma Wall-to-Soliton & Vectorlike EM Unification)

Re-grounding in Stage 2's finite-thickness two-reservoir *stereoma* slab $y \in [-d/2, +d/2]$ (`P262`, LXX Gen 1–2 ordering `entry_206`) with warped dielectric $Z(y) = \cosh^4(y/w)$ (exact 5D electromagnetic dual of `P259`'s $\mathrm{sech}^4(y/w)$) unifies the wall, soliton, electromagnetic, and fermion-mass sectors on a single geometry:

1. **Exact Dual Pöschl–Teller & Zero Kinetic Mixing:** Separating Neumann $T^3 = \tau^3/2$ ($U(1)_{\mathrm{EM}}$) from Dirichlet $T^0 = \mathbf{1}/2$ ($U(1)_B$ $\omega_\mu$) enforces exact orthogonality $\mathrm{Tr}(T^3 T^0) \equiv 0$ at all finite $d$. The Dirichlet core vector ground mode approaches $\psi_1(y) = \mathrm{sech}^3(y/w)$ with exact mass $m_V \to \sqrt{3}/w$, the axial Wilson-line pion norm is exact $I_0(b) = 2w(\tanh b - \frac{1}{3}\tanh^3 b)$, and the Neumann photon norm is exact $I_{\mathrm{EM}}(b) = w(\frac{3}{4}b + \frac{1}{2}\sinh 2b + \frac{1}{16}\sinh 4b)$ with even KK gap $m_2^{\mathrm{N}} > \sqrt{3}/w$ (plus an odd inter-reservoir tunneling mode at $m_1^{\mathrm{N}} \approx 2 e_4 f_\pi$).
2. **One 5D Coupling $\to$ Strong Core + Weak EM:** Fixing $m_V / f_\pi = 8.41$ ($g_5/\sqrt{w} \approx 4.13$) yields physical $\alpha_{\mathrm{EM}}^{-1} = 137.036$ at $d/w = 4.288$ and `P267`'s benchmark $e_4 = 0.1$ at $d/w = 5.448$ from a single 5D gauge coupling.
3. **5D Chern–Simons Portal:** Vanishing Dirichlet boundary terms at $y = \pm d/2$ and $\mathrm{Tr}(T^3 T^0 T^3) = 1/4$ derive both $-g_\omega \omega_\mu B^\mu$ and the Bianchi-conserved neutral WZW transition operator $\frac{\eta_{\mathrm{dimless}}}{2}\pi^3 F_{\mu\nu}\tilde W^{\mu\nu}$ with $\eta_{\mathrm{dimless}} = e_4 g_\omega / (4\pi^2)$ while keeping the static $B=1$ hedgehog $T^3$-neutral ($\mathrm{Tr}(T^3) = 0$).
4. **Vectorlike Massive Kaplan Leptons & Widened Sakharov Weight:** Two-face Kaplan Dirac fermions cancel $\sum q$ and $\sum q^3$ identically, reproduce $m_e : m_\mu : m_\tau = 1 : 206.768 : 3477.228$ from $O(1)$ bulk mass ratios ($1 : 2.20 : 4.19$), widen $C_R$ from `+1` to `+10` (conformal) / `+14` (minimal) for 3 leptons + 1 quark doublet, and equate $-\log(m_i/(2M_i))$ to stereoma interval length $M_i d$.
5. **Verification:** Full Python/SymPy/SciPy oracle ([verify_p272.py](../../../proposals/P272-wall-soliton-unification/attempts/0001/verify_p272.py)) and 14 machine-checked Lean 4.37.1 theorems ([StereomaUnification.lean](../../../formal/Emergence/StereomaUnification.lean), strictly standard axioms).
