---
description: Proposal P284 advancing Fleet node row-07-spin-half-statistics via literal 5D Wess-Zumino-Witten 5-form integration on unconstrained 3D-relaxed P282 solitons (RTX 3070 GPU), confirming fermionic spin-1/2 double cover and two-core exchange sign (-1)^(N_c B) = -1 for (N_c=3, B=1), homotopy filling independence, and +1 across all exposing controls (4*pi, B=2 deuteron, B=0 polar, backtrack, N_c=2), backed by a < 1e-12 1D radial CPU oracle and 14 Lean 4.37.1 theorems.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- P284
- row-07-spin-half-statistics
- wzw
- spin-statistics
- 3d-solitons
- gpu
- lean4
category: proposals
confidence: high
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P284-wzw-spin-half-statistics/attempts/0002/derivation.md) for current conclusions.

## Summary of P284 (Row 7: Literal 5D WZW $720^\circ$ Rotation & Two-Core Exchange Sign on 3D `P282` Solitons)

Advances Fleet node `row-07-spin-half-statistics` directly on `P282`'s NEC-exact 3D solitons ($\kappa_4 = 0.018927, g_\omega = 8.6884, m_V = 8.3903, m_\pi = 1.5105$) with zero hard-coded signs and zero baryon-number substitutions:
- **Converged 3D `P282` solitons (RTX 3070 Spectral FFT Riemannian L-BFGS):** $B = 1$ hedgehog across $48^3, 64^3, 80^3$ ($E_1 = 14.55965\,f_\pi = 1345.31\ \mathrm{MeV}$ at $80^3$, matching 1D radial BVP to `< 1e-5`, $B_{\mathrm{tet}} = 1.000042$, virial $= -7.94 \times 10^{-5}$) and $B = 2$ deuteron torus across $64^3, 80^3$ ($E_2 = 27.85336\,f_\pi = 2573.65\ \mathrm{MeV}$, binding `116.97 MeV` / `4.35%`, $B_{\mathrm{tet}} = 2.000068$, virial $= -5.75 \times 10^{-5}$).
- **Literal 5D WZW $2\pi$ spatial rotation (`7a`):** Geodesic Lie-algebra Maurer–Cartan $SU(3)$ 5-form integral yields $\Gamma_{\mathrm{WZW}}/\pi = +1.000153$ ($e^{i N_c \Gamma} = -1.00000$, phase error `1.45e-3`, `|Im(Gamma)| = 1.0e-18`), confirmed filling-independent via both a deformed $q_2$-twisted same-class cap (`+1.000164`, diff `1.05e-5`) and a shifted-class $(1,3)$-block cap (`-1.000153`, exact $\Delta = -2.0003 \in 2\mathbb{Z}$, identical phase `-1`), plus asymmetric deformed $B = 1$ ($L_2 = 0.481 \implies +1.000191$) and time reversal ($\Gamma + \Gamma_{\mathrm{rev}} = 1.1 \times 10^{-14}$).
- **Literal 5D WZW two-core $B = 1 + 1$ exchange (`7b`):** Disjoint-support $SU(4)$ two-annulus 5-form integral yields $\Gamma_{\mathrm{WZW}}/\pi = +1.000007$ at $80^3$ (`6.5 ppm`, $54.3\times$ spectral refinement over $64^3$, phase error `6.14e-5`), with `altfill` ($\phi = 3\pi\tau$) shifting cleanly by $+2.000013$ to $+3.000019$ while preserving $e^{i N_c \Gamma} = -1$.
- **All exposing controls return $+1$:** $4\pi$ double rotation (`+2.0003`), $B = 2$ deuteron rotation (`+3.9984 = B^2`), $N_c = 2$ rotation & exchange (`S/pi = +2.000`), $B = 0$ polar loop (`-9.4e-5`), double exchange (`+1.99999`), and contractible backtrack (`6.5e-15`).
- **CPU Oracle & Lean 4.37.1:** `verify_p284.py` verifies the 1D `P282` radial WZW identity to `1.07e-14` (`exp(-3 m_pi R_cut)` tail `8.12e-9` at $R_{\mathrm{cut}}=2.18$) and all archived GPU invariants in `< 9 s`; `formal/Emergence/WZWSpinHalfStatistics.lean` proves 14 theorems (zero `sorry`, zero warnings, standard axioms only).
