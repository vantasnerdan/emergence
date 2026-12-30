---
description: Proposal P285 advancing Fleet node row-21-lorentz-covariance on pinned v0.2.1 P282 parameters — 6-speed 3D boosted soliton Lorentz contraction (max err 0.165%) and relativistic dispersion (max err 0.181%) sweep on RTX 3070, exposing IR magnetic-pinch broadening controls (mag_drop +6.3%/+12.4%, mag_flip +10.7%/+18.8%), PySR + SymPy post-numeric symbolic law extraction of sqrt(1 - v^2) and (1 - v^2)^(-1/2), P273 Attempt 0002 5D N=1 BPS wall UV sequestering (|Delta c| = 5.66e-18 on P282 slab vs 3 UV mutations > 4.7e-8), and 12 named Lean 4.37.1 theorems in Emergence.BoostedLorentzWall.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- row-21-lorentz-covariance
- P285
- boosted-soliton
- lorentz-contraction
- magnetic-pinch
- bps-wall
- symbolic-regression
- lean4
category: proposals
confidence: exploratory
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P285-boosted-lorentz-wall/attempts/0002/derivation.md) for current conclusions.

## Summary of P285 (Boosted 3D `P282` Soliton Lorentz Covariance & `P273` BPS Wall UV Protection)

Advances Fleet node `row-21-lorentz-covariance` with full IR + UV closure on pinned `v0.2.1` `P282` zero-fit hadronic parameters ($\kappa_4 = 0.0189270$, $g_\omega = 8.68840$):
- **6-speed 3D RTX 3070 GPU boost sweep (`p285_gpu_results.json`, $96^3, L=4.0, T=6.0$, $v \in \{0.00, 0.25, 0.40, 0.50, 0.65, 0.75\}$ avoiding $(0.55, 0.65)$):** All 6 speeds dynamically persist with topological degree `[1, 1, 1]`, $\eta_{\max} < v^2 < 1$, ellipsoidal core retention $f_{\mathrm{core}} > 0.986$, longitudinal Lorentz contraction $L_\parallel/L_\perp$ matching $\sqrt{1-v^2}$ to `<= 0.165%`, transverse invariance $r_\perp/r_{\perp,0}$ within `0.50%`, and relativistic dispersion $E(v)/E_0$ matching $\gamma(v)$ to `<= 0.181%` ($E^2 - P^2 = E_0^2$ to `<= 0.394%`).
- **Exposing IR magnetic-pinch controls (`mag_drop`, `mag_flip` at $v = 0.50, 0.65$):** Dropping or flipping the spatial $\vec{\omega}$ magnetic pinch amplifies transverse self-repulsion by $\gamma^2$ (`1.333x / 1.732x`) and $\gamma^2(1+v^2)$ (`1.667x / 2.463x`), driving strict monotonic transverse broadening (`+6.29% / +10.73%` at $v=0.50$; `+12.39% / +18.79%` at $v=0.65$), monotonic core degradation, and $38\times$–$330\times$ aspect/dispersion error blowup.
- **Post-numeric symbolic law extraction (`p285_pysr_results.json`):** `PySR` discovers `sqrt(0.99938226 - v**2)` for $L_\parallel/L_\perp$ (`loss = 1.947e-7`, 9,200× Pareto cliff) and `sqrt(1.0007615 - v**2)` for $E_0/E(v)$ (`loss = 1.256e-7`, 14,470× Pareto cliff $\implies E/E_0 = (1-v^2)^{-1/2}$); deterministic SymPy nonlinear fits recover `(1, 1/2)` to sub-percent precision (`RMSE = 5.79e-4` & `1.22e-3`, beating Galilean controls by `315x` and `84x`).
- **UV BPS wall protection (`P273` Attempt `0002`, replayed live in `verify_p285.py`):** On the `P282` slab ($d/w = 2S = 5.1597, M_{\mathrm{mess}} d = 14.447$), $|\Delta c_{\mathrm{Gauss}}| = 5.665 \times 10^{-18}$ and $|\Delta c_{\mathrm{rat}}| = 5.524 \times 10^{-18}$ (`P272` slab: `1.23e-17`), while all 3 UV mutations restore $|\Delta c| > 4.75 \times 10^{-8}$.
- **Formalization:** Lean 4.37.1 (`formal/Emergence/BoostedLorentzWall.lean`, 12 named theorems / 28 theorem declarations, zero `sorry`, zero warnings, standard axioms only).
