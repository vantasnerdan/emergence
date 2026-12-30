---
description: Wave 5B proposal P301 closing Row 12 (CS N_c B = 3 junction, Z_3 triality-charge quantization, exact Fermat-Torricelli Y-junction Steiner law, P282 out-of-tip sqrt(5) U = 924.05 MeV gap, finite-arm star-graph modes) and Row 13 (exact 20x20 unitary Sym^3(2_f x 2_s) -> L^2(SU(2)) intertwiner, 4/5 axial N->Delta discriminator, signed local d-flavor negative pion tail on P282/P298, fixed-I_3 = 1/2 axisymmetric relaxation, proper fixed-q Hessian, and zero-damping symplectic Verlet stability vs three exposing controls), plus blind PySR 2.7.3 discovery and 18 Lean 4.37.1 theorems.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- wave-5b
- P301
- row-12-quarks
- row-13-baryons-bound-state
- y-junction
- triality
- intertwiner
- fixed-q-stability
- pysr
- lean4
category: proposals
confidence: verified
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P301-quark-junction-baryon-structure/attempts/0002/derivation.md) for current conclusions.

## Summary of P301 (Wave 5B: Quark CS-Junction & Y-Geometry + Baryon Bound-State Closure)

Independently audits and closes Marvin entries `1693`–`1695`, `1700`, `1702`–`1704` on top of `P282`/`P283`/`P298`, explicitly separating the minimal string completion (`a_J` Gauss law) hypothesis and the collective quantum map from observing three spatially resolved positive constituent quarks:

- **Row 12 (`row-12-quarks`):**
  - Verifies CS quark number $N_c B = 3$ is invariant under `P298`'s gauge-covariant tangential curvature shift; under the explicit minimal string completion hypothesis ($N_w - N_{\bar{w}} = N_c B$ replacing bulk central charge), gauge+gravitational anomaly cancellation fixes $Y_Q = 1/6, Q_u = +2/3, Q_d = -1/3$, even-$N_c$ ($N_c = 2, 4$) fails Witten's $SU(2)_L$ global anomaly, and $(SU(3)_c \times U(1)_{3Q})/\mathbb{Z}_3$ ($t + 3Q \equiv 0 \pmod 3$) enforces integer $Q$ on all $q\bar{q}$ and $qqq$ singlets while exposing wrong-triality $qq$ diquarks.
  - Verifies exact 2D Y-junction Steiner minimization across $\theta \in [30^\circ, 160^\circ]$ to `2.22e-16` with exact $120^\circ$ switch to $L_Y = 2$ and equilateral $L_Y/R = \sqrt{3}$; confirms `P282`'s warp $a(Us)^2 = 1 + \frac{5}{2} U^2 s^2 + \dots$ yields exact out-of-tip mass gap $\sqrt{5}\,U = 924.05\text{ MeV}$ (dropping to `0` on unwarped $a \equiv 1$ control) and finite-arm star-graph modes $(n+\frac{1}{2})\pi/l$ and $2\times n\pi/l$ to `2.36e-7`.
- **Row 13 (`row-13-baryons-bound-state`):**
  - Constructs all 20 orthonormal $\mathrm{Sym}^3(2_f \otimes 2_s)$ states and evaluates them on $SU(2)$ via exact Gauss–Legendre Haar quadrature: raw norms `1/6` ($4_N$) and `1/24` ($16_\Delta$), rescaled Gram $\|G - I_{20}\| = 1.55\times 10^{-15}$, exact $-1$ fermionic sign under $A \to -A$, exact `4/5` additive-vs-rotor $N \to \Delta$ discriminator (`1.07744` vs `1.34679` at `P298` $g_A = 0.95233$), and $\|G_{\mathrm{eff}} - 5(-D_{33})\| = 2.89\times 10^{-15}$ across all 400 entries.
  - Verifies signed local $d(r) = (3b-i)/2$ (using `P283`'s toroidal source weight) crosses zero into a strictly negative outer pion tail on both `P282` ($r_0 = 0.8868\text{ fm}$, $N_{d,-} = 0.0718$, $\langle r_d^2\rangle = -0.01073\text{ fm}^2 < 0$) and `P298` ($r_0 = 0.9515\text{ fm}$, $N_{d,-} = 0.0650$, $\langle r_d^2\rangle = +0.01183\text{ fm}^2$).
  - Verifies fixed-$q = |I_3| = 1/2$ stability on `P298`: variational ceiling $\Omega_q \le 102.55 < 139.57\text{ MeV}$, finite escape inequality, relaxed 2-profile axisymmetric charged soliton with toroidal $\omega_\varphi$ ($\Lambda_q = 0.48618 > \Lambda_0 = 0.45169$, $\Omega_q = 95.03\text{ MeV}$, charged tail `102.33` vs `102.22 MeV` = `0.102%` err), strictly positive proper fixed-$q$ Hessian ($\omega_{q,\min} = 113.78\text{ MeV}$, rank-1 Legendre identity err `1.61e-13`), and zero-damping symplectic Verlet evolution (`E_drift = 5.96e-8`, far-shell gain `+0.144 MeV` vs `+1432.4 MeV` above-threshold control, `+11.8 MeV` $\Omega$ shift without toroidal $\omega_\varphi$, and `6.7x` larger transient shedding from unrelaxed static seed).
- **Symbolic & Formal Closure:** Blind `PySR 2.7.3` recovers $2\sin(\theta/2 + \pi/6)$ (`loss = 1.72e-11`, test err `9.11e-6`) and $\sqrt{1 - (\Omega/m_\pi)^2}$ (complexity-5 Pareto cliff `loss = 1.31e-7`); 18 Lean 4.37.1 theorems in `formal/Emergence/QuarkJunctionAndBaryonStructure.lean` compile with zero `sorry`, zero warnings, and standard axioms only.
