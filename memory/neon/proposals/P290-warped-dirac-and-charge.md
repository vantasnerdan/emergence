---
description: Coupled Frontier C proposal P290 on P282's actual warped 6D AdS_6 soliton metric advancing row-02-electron-rest-energy (zero-fit M = m_rho/U -> m_0 = 0.7118 MeV), row-20-coulomb-force (exact Gel'fand-Yaglom det ratio exp(-4MS) & all-kappa Schwinger-Bessel beta(kappa)), and row-01-charge-quantization (chirality balance, compact-rotor Gauss's law & counting-function 2pi-periodicity obstruction), with 17 Lean 4.37.1 theorems and blind PySR 2.7.3 symbolic law discovery.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- frontier-c
- P290
- warped-dirac
- gelfand-yaglom
- schwinger-bessel
- charge-quantization
- lean4
- pysr
category: proposals
confidence: exploratory
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P290-warped-dirac-and-charge/attempts/0002/derivation.md) for current conclusions.

## Summary of P290 (Coupled Frontier C on `P282` Warped 6D $\mathrm{AdS}_6$ Cigar)

Advances `row-02-electron-rest-energy`, `row-20-coulomb-force`, and `row-01-charge-quantization` directly on `P282`'s bulk-NEC-exact metric $a(s) = \cosh^{2/5}(5s/2)$ ($S = 2.579843$, $U = 413.247\ \mathrm{MeV}$):

1. **Warped 5D Dirac Electron (`row-02-electron-rest-energy`):** Zero-fit $M = m_\rho/U$ drops flat `P272`'s `701 MeV` by `985×` straight to **$m_0 = 0.711804\ \mathrm{MeV}$** ($m_1 = 1077.66\ \mathrm{MeV}$; asymptotic formula $U e^{-2MS}/I(M)$ accurate to `1.10e-6`). Sign-flip control $M \to -M$ eliminates the light mode (`1073.73 MeV`, `1508×` jump). Electron-matched $M_e = 806.005\ \mathrm{MeV}$ gives $m_0 = 0.5110\ \mathrm{MeV}$ and $m_1 = 1108.10\ \mathrm{MeV}$ (explicitly noting the open collider challenge of a $\sim\mathrm{GeV}$ excited charged partner).
2. **Gel'fand–Yaglom Determinant & Schwinger–Bessel EM Stiffness (`row-20-coulomb-force`):** Exact $\det H(+W)/\det H(-W) = e^{-4MS}$ verified via IVP (`1.19e-12`) and $N = 50..200$ Prüfer tower products with exact Sturm–Liouville tail correction (`1.43e-5`), giving UV-finite relative shift $\Delta(1/e^2) = 0.1635$ ($M=m_\rho$) / $0.1699$ ($m_e$-matched) vs `10.8107` needed (`~1.5%`, confirming absolute UV normalization requires a shared microscopic spectrum). Exact all-$\kappa$ Schwinger–Bessel stiffness $\beta(\kappa) = \frac{1}{3}\int_0^\infty t e^{-t/\kappa} I_0(2t)^2 I_1(2t)^2\,dt$ matches direct 4D lattice integration to `2.43e-14` across $\kappa \in [0.005, 0.1249]$ and reproduces universal $\frac{1}{48\pi^2}\ln(1/(\kappa^{-1}-8))$ critical running to `1.64e-6`.
3. **Compact-Rotor Gauss-Law & Counting-Function Split Obstruction (`row-01-charge-quantization`):** Exact chirality balance $\|L\|_z^2 = \|R\|_z^2 = 1/2$ (`2.91e-10`), exact discrete 5D lattice (`4×4×4×16`) oriented-edge Gauss cancellation $\Phi_{\partial\Omega} = Q_\Omega \in \mathbb{Z}$, and full counting-function periodicity proving 50/50 bi-localized unit charge $\chi_{\mathrm{deloc}}(\lambda) = (1 + e^{i\lambda})/2$ ($\mu = 1/2$, $\sigma^2 = 1/4$, $\chi(2\pi) = +1$) vs impossible sharp half-charge $\chi_{1/2}(\lambda) = e^{i\lambda/2}$ ($\sigma^2 = 0$, $\chi(2\pi) = -1 \neq +1$).
4. **Formal & Symbolic Closure:** **17 machine-checked Lean 4.37.1 theorems** in `formal/Emergence/WarpedDiracAndCharge.lean` (zero `sorry`, standard axioms only) and blind `PySR 2.7.3` symbolic discovery recovering both $\ln(m_0/U) = -5.1569 M + \ln(M - 0.4865) + 2.9819$ (`0.054%` from exact $-2S = -5.1597$) and $\beta(x) = -0.002110838(\ln x - 2.518 x) - 0.0006027$ (`9.5 ppm` from exact $1/(48\pi^2)$).
