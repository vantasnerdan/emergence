---
description: Wave 4B proposal P295 advancing row-05-magnetic-moment-g2, row-06-angular-momentum-spin, and row-31-orbital-quantization on the actual P290 warped 5D Dirac electron over P282's NEC-exact AdS_6 soliton probe (zero P259 dielectric), with 3D FFT Belinfante verification, W-weighted FEM all-KK cross-check, Chebyshev Hydrogen spectrum, Lean 4.37.1 proofs, and blind PySR 2.7.3 symbolic law discovery.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- wave-4b
- P295
- magnetic-moment-g2
- belinfante-spin
- hydrogen-contact-shift
- lean4
- pysr
category: proposals
confidence: exploratory
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P295-electron-spin-moment-orbitals/attempts/0002/derivation.md) for current conclusions.

## Summary of P295 (Wave 4B: Warped `P290` Electron Magnetic Moment, Finite-Width Belinfante Spin, and All-KK Hydrogen Contact-Shift Diagnostic)

Advances Fleet nodes `row-05-magnetic-moment-g2`, `row-06-angular-momentum-spin`, and `row-31-orbital-quantization` directly on the actual `P290` warped 5D Dirac electron over `P282`'s NEC-exact metric $a(s) = \cosh^{2/5}(5s/2)$ ($S = 2.579843$, $U = 413.247\ \mathrm{MeV}$, zero `P259` dielectric):

- **Exact rest $g = 2$ & chiral current balance (`row-05`):** Unit-normalized chiral densities $p_{L,R} = |L,R|^2/a$ give $\int \rho_V = 1$ and $\int \rho_A = 0$ identically (verified even under an asymmetric warp control), Breit-frame static $F_1(0) = 1$, $F_2(0) = 0$ ($g = 2$), weak-field Larmor precession $|\Omega_{\mathrm{spin}}|/\Omega_{\mathrm{orb}} = 2$, and exact Dirac Landau degeneracy $E_{0,\uparrow} = E_{1,\downarrow}$, while cleanly distinguishing exact $g = 2$ from absolute $|\mu|/\mu_B = 0.71789$ at `P290`'s zero-fit mass $m_0 = 0.711804\ \mathrm{MeV}$.
- **Finite-width Belinfante $J_z = 1/2$ vs. $\mu_z$ (`row-06`, `row-05`):** Exact SymPy spin-connection cancellation in 5D Hilbert $T_{0i}$ yields 4D Belinfante $T^{0i} = \operatorname{Re}(\psi^\dagger(-i\partial_i)\psi) + \frac{1}{4}\nabla\times(\psi^\dagger\boldsymbol{\Sigma}\psi)_i$. Direct 3D Cartesian FFT position-space integration across Gaussian widths $\sigma_p/m \in \{0.02, 0.1, 0.3, 0.7, 1.5\}$ (at $t=0$ and $t=0.5/m$) and thin shells $E/m \in [1.01, 4.0]$ confirms $J_z = L_z + S_z = 1/2$ (max err `2.29e-10`) for every radial width versus $\mu_z/(q/2m) = \langle m(2+m/E)/(3E)\rangle$ (`= 5/12` at $E = 2m$, extrapolating to $g = 2$ at rest), with drop-improvement and spin-reversal controls verified.
- **All-KK 1D flux-primitive Hydrogen contact shift (`row-31`):** Exact 1D flux-primitive $C_{ep} = (g_5^2/U^2)\int[F_e - F_P][F_p - F_P]\,ds/a^2$ matches the independent $W$-weighted P1 FEM eigenproblem ($N_{\mathrm{KK}} = 120$, rel err `8.32e-5`; Poincaré gap $m_1 \ge 27.98\ \mathrm{MeV}$ vs. FEM $m_1(0) = 28.02\ \mathrm{MeV}$), proves profile-independent $C_{ep}(\eta) - C_{ep}(0) = K\eta^2$ ($K = 1.1511\times 10^{-4}\ \mathrm{MeV}^{-2}$, err `< 5.4e-18` across 4 even profiles; nonzero symmetric baseline $C_{ep}(0) = 1.471\times 10^{-6}\ \mathrm{MeV}^{-2}$ documented; asymmetric-source second difference err `6.13e-18`), and even-Chebyshev spectral Hydrogen ($n=1..6$, $\ell=0,1,2$) verifies $E_n = -\mu\alpha_4^2/(2n^2)$, $1/n^3$ $S$-wave shifts, zero-face control $\alpha_{\mathrm{bulk}} = 0.8442$, and the leading-vector-exchange face-asymmetry turn $\Delta\nu_{\mathrm{turn}}(2S-2P) = -57.33\ \mathrm{MHz}\cdot\eta^2$ at matched $m_e$ (`-154.85 MHz * eta^2` at `P290` $m_0$; $\Delta\langle r^2\rangle = -293.27\ \mathrm{fm}^2$ at $\eta = 1$), yielding $|\eta| \le \sqrt{\sigma / 57.33}$ after independent baseline matching (`entry_1649`).
- **Lean 4.37.1 & PySR 2.7.3:** 19 explicit theorems (36 checked theorem declarations) in `formal/Emergence/ElectronSpinMomentOrbitals.lean` (zero `sorry`, standard axioms only), and blind PySR 2.7.3 recovery of $(2+1/x)/(3x)$, $K\eta^2$, and $-c/n^3$.
