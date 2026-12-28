---
description: Wave 3E proposal P294 advancing row-19-dark-matter — neutral O(3)/Z2-protected shadow conformal-scalar dark matter candidate m_chi = b U = 10.362745 GeV from the P293 discrete two-face swap, exact 4-BC KK spectrum & parity selection, universal unscreened dynamical-to-lensing mass ratio 1 <= M_dyn/M_lens <= 4/3 (K >= 0), dimensionless collisionless King-de Sitter halo check, PySR 2.7.3 blind symbolic discovery, Lean 4.37.1 proofs, and explicit honest GeV-slab horizon (2615 km vs NGC 3198) & strong-gravity (G_ind m_chi^2 = 2.96e8) scope disclosures.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- wave-3e
- P294
- row-19-dark-matter
- shadow-scalar
- z2-parity
- dynamical-lensing-ratio
- pysr
- lean4
category: proposals
confidence: exploratory
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P294-shadow-dark-matter/attempts/0002/derivation.md) for current conclusions.

## Summary of P294 (`row-19-dark-matter`: Shadow Conformal-Scalar Dark Matter & Universal Lensing Bound)

Advances `row-19-dark-matter` directly on top of Marvin's `P293` two-face radion background (`entry_1608`, `1618`, `1619`, `1625`–`1628`) with zero new matter fields and zero galaxy-fit overclaims:
- **Exact 4-BC KK spectrum & $O(3)/\mathbb{Z}_2$ stability:** Exchanging one shadow real conformal scalar pair (`RR, DD -> RD, DR`) leaves 3 neutral `RR` (`NN`) conformal scalars with exact ground mass **$m_\chi = b U = 10.362745\text{ GeV}$** strictly below lowest mixed `RD/DR` (`10.366563 GeV`) and `NN/DD` $n=1$ (`10.378007 GeV`), independently verified via Chebyshev collocation (`< 3.61e-15` rel. err) and $O(h^2)$ finite differences (`order 2.000`). Central reflection $\vec{\chi} \mapsto -\vec{\chi}$ strictly forbids single-$\chi$ decays (`max elem = 0.0`) while allowing pair annihilation; an exposing odd-portal mutation (`lambda_odd = 1e-3`) immediately causes rapid decay (`tau = 1.02e-15 s`).
- **Universal dynamical-to-lensing ratio & collisionless halos:** Independent Einstein-frame finite-difference check of `P293` $D(S)$ confirms $0 < \eta = (D'/D)^2/[2(K/D)+3(D'/D)^2] \le 1/3$ ($K \ge 0$, equality iff $K=0$), yielding **$1 \le M_{\mathrm{dyn}}/M_{\mathrm{lens}} = 1 + \eta \le 4/3$** with exact null-ray lensing cancellation $\Phi_{\mathrm{dyn}}+\Psi = 2\Phi_N$ (`< 3.6e-15`) across dimensionless King–de Sitter halos (plus WKB FRW dust $\langle w_\chi\rangle = 3.8\times 10^{-4}$ and coherent-Jeans breakdown $N_J = 7.04 \times 10^{-20}$).
- **Honest scope disclosures:** Explicitly documents that `P293`'s GeV-slab $H_\Lambda = 7.546\times 10^{-20}\text{ MeV}$ gives $R_H = 2615\text{ km}$ (`NGC 3198 = 3.03e14 R_H`, so NO static galaxy fit is attempted), $G_{\mathrm{ind}} m_\chi^2 = 2.96 \times 10^8 \gg 1$ precludes weak-gravity scattering claims, and resolving $D \to M_{\mathrm{Pl}}^2$ plus relic abundance remains open.
- **PySR 2.7.3 & Lean 4.37.1:** PySR blindly discovers $\pi^2 n^2 / L^2$ ($\pi^2$ rel. err `7.02e-15`) and $y/(2x+3y)$ (rel. err `1.09e-11`, held-out $R^2 = 1.0$); `formal/Emergence/ShadowDarkMatter.lean` certifies 23 theorem declarations with zero `sorry`.
