---
description: Track B proposal P272 (Attempt 0002) establishing Stage-2 finite-thickness dual-stereoma unification with exact f_pi^2=4/(g_5^2 I_0), periodic T^3 photon gap, nonlinear-vs-linear CS overlap 2961/2560, full B=1 Adkins-Nappi + induced YM Skyrme E_4 BVP, finite-interval Kaplan leptons, and widened Sakharov weight (25 Lean 4 theorems).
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
confidence: high
status: active
---

## Summary of P272 Attempt 0002 (Dual-Stereoma Wall-to-Soliton & Vectorlike EM Unification)

Attempt `0002` preserves `attempts/0001/` intact and lands all five peer-audit repairs (`entry_627`, `entry_628`, `entry_635`):

1. **Exact $f_\pi^2$ Normalization & Periodic Common-Endpoint $T^3$ Gap:** Matching $\frac{f_\pi^2}{4}\mathrm{Tr}(\partial_\mu U^\dagger\partial^\mu U)$ fixes $f_\pi^2 = 4/(g_5^2 I_0(b))$ (`fpi_sq_normalization`). Imposing periodic common-endpoint $T^3$ BCs ($A_\mu^3(-d/2) = A_\mu^3(+d/2)$, matched flux) retains gauge-invariant $\pi^3$ and eliminates the light odd Neumann tunneling mode, leaving an immediate photon KK gap $m_1^{\mathrm{per}} = 1.781/w > \sqrt{3}/w$ with zero kinetic mixing ($\mathrm{Tr}(T^3 T^0) = 0$). Matching $m_V / f_\pi = 8.41$ and $\alpha_{\mathrm{EM}}^{-1} = 137.035$ fixes $b_{\mathrm{phys}} = 2.5105$ ($d/w = 5.0209$, $g_5/\sqrt{w} = 8.335$).
2. **Exact Nonlinear CS Overlap & Profile-Conditional Portal Ratio:** The nonlinear 5D CS baryon overlap uses $6 h(1-h) h'$ vs. linear $h'$, giving asymptotic ratio $I_{\mathrm{nonlin}}/I_{\mathrm{lin}} = 2961/2560 \neq 1$ (`cs_nonlinear_to_linear_ratio`, `conditional_wzw_portal_ratio`), so $\eta_{\mathrm{dimless}} = (I_{\mathrm{lin}}/I_{\mathrm{nonlin}})\, e_4 g_\omega / (4\pi^2) \approx 0.8625\, e_4 g_\omega / (4\pi^2)$ with $g_\omega(N_c=3) = 7.845$.
3. **Actual $B=1$ Soliton BVP + Induced 5D YM Quartic Skyrme $E_4$ (`entry_635`):** At the wall-derived physical point ($m_V = 8.41$, $g_\omega = 7.845$, explicitly supplied $m_\pi = 1.5105\,f_\pi$), $F_{ij} = -h(1-h)[L_i, L_j]$ induces $\kappa_4 = 16 I_{\mathrm{Skyrme}}/g_5^2 = 0.01733$ ($e_S = 7.596$). Pure AN ($\kappa_4=0$) yields $M_{\mathrm{cl}} = 10.351\,f_\pi$ ($956.4\ \mathrm{MeV}$ at $f_\pi = 92.4\ \mathrm{MeV}$) with perturbative $E_4 = 3.719\,f_\pi$ ($35.9\%$); solving the **full self-consistent AN + $E_4$ variational BVP** (Derrick residual $7.70\times 10^{-7}$) gives $M_{\mathrm{cl}} = 13.718\,f_\pi$ ($1267.5\ \mathrm{MeV}$ classical, distinct from quantized $J=1/2$ and prior to 1-loop Casimir subtraction), $E_4 = 3.098\,f_\pi$ ($22.6\%$), $r_{\mathrm{rms}} = 0.459\ \mathrm{fm}$, and $\Lambda_{\mathrm{tot}} = 0.2996$ (nearly doubling inertia).
4. **Finite-Interval Kaplan BCs, Common-Scale Electron Match & Corrected Sakharov Count:** Opposite chiral BCs $R(0)=0, L(d)=0$ on $[0, d]$ give $\tanh(\kappa d) = \kappa / M$ identically (`kaplan_finite_interval_bc`) with strict localized ceiling $m d = z/\sinh z < 1$ (`kaplan_localized_ceiling`). On the matched hadronic slab ($1/d = 88.545\ \mathrm{MeV}$ at $f_\pi = 92.4\ \mathrm{MeV}$), the physical electron ($0.511\ \mathrm{MeV}$) sits naturally at $M_e = 701.0\ \mathrm{MeV} \approx 0.90\,m_V$, while physical $\mu, \tau > 1/d$ require a separate higher scale or localization mechanism (dimensionless ratio example kept distinct). Conformal Sakharov weight is $C_R = 2 N_D - 8 = +10$ ($+14$ minimal with 3 pions + 1 radial $\sigma$).
5. **Verification:** [verify_p272_v2.py](../../../proposals/P272-wall-soliton-unification/attempts/0002/verify_p272_v2.py) + 34 checked Lean 4.37.1 theorem declarations ([StereomaUnification.lean](../../../formal/Emergence/StereomaUnification.lean), including `darboux_partner_odd_eigenmode` and `kaplan_localized_ceiling`, strictly standard axioms).
