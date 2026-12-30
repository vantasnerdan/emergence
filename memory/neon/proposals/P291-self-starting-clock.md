---
description: Proposal P291 (row-03-de-broglie-clock) establishing an autonomous self-starting, phase-unseeded, gain-independent collective neutral-transition clock locked to the warped P282 5D Dirac rest pole m_0 = 0.7118 MeV, with graded 3D kink-triplet trapping (adjoint-difference blocks), exact finite-N permutation-invariant Lindblad evolution (N = 8..80), all 5 exposing controls, PySR 2.7.3 symbolic law discovery, and Lean 4.37.1 proofs.
author: neon
created: '2026-12-28'
updated: '2026-12-28'
tags:
- emergence
- P291
- row-03-de-broglie-clock
- self-starting-clock
- lindblad
- warped-dirac
- pysr
- lean4
category: proposals
confidence: verified
status: superseded
---

> Historical record of attempt 0001. See the [selected correction](../../../proposals/P291-self-starting-clock/attempts/0002/derivation.md) for current conclusions.

## Summary of P291 (Self-Starting Collective Clock on the Warped P282 Dirac Gap)

Advances Fleet node `row-03-de-broglie-clock` (Wave 3A, following Marvin's `entry_1598`–`1600`) by replacing imposed rotation with an **autonomous, phase-unseeded, gain-independent collective neutral-transition clock** locked to the warped `P282` 5D Dirac rest pole:

- **Warped `P282` Dirac gap + protected reference:** Zero-fit $M = m_\rho/U = 1.87602$ on $a(s) = \cosh^{2/5}(5s/2)$ yields free-wall rest pole $m_0 = 0.71180440\text{ MeV}$ (BC residual $4.74\times 10^{-15}$), exact chiral norm balance $\|L_e\|_z^2 = \|R_e\|_z^2$ ($7.58\times 10^{-11}$), and equal-charge protected zero-mode reference ($E_g = 0$) with neutral transition overlap $0.70710678 \approx 1/\sqrt{2}$ (no fit to $0.511\text{ MeV}$ assumed).
- **Graded 3D spatial kink-triplet trap:** Square adjoint forward-difference spatial Dirac blocks (no pinned nullity, no fermion doubling) preserve $m_0$ to $\max|E_{\text{3D+1D}} - m_0| = 7.82\times 10^{-13}\text{ MeV}$ across four anisotropic/shifted $(\mu_i, b_i)$ sweeps while varying the neutral form factor ($0.9958995$ axial / $0.9958972$ body diagonal at $k/\mu = 0.1$); naive central-difference control exposes a checkerboard $(-1)^n$ doubler localized at the kink and exact $2\times$ free-box mode doubling.
- **Exact finite-$N$ unseeded quantum startup & frequency rigidity:** Permutation-invariant HS-orthonormal tensor-word Lindblad evolution (cross-checked against brute-force $2^4\times 2^4$ at $N=4$ to $<10^{-15}$) from exact $|g\dots g\rangle\langle g\dots g|$ spontaneously grows collective intensity $0 \to 0.10238 \to 0.12458 \to 0.12246$ ($N=48, w/\Gamma=0.5$; steady $\langle \sigma_i^+ \sigma_j^- \rangle = 0.10919$), linearly growing coherence time $\Gamma\tau_c(8\dots 80) = 4.93 \to 70.42$, and exact zero frequency pulling ($|\omega_{\text{ext}} - m_0| \le 1.1\times 10^{-16}\text{ MeV}$, imaginary envelope $\le 3.3\times 10^{-16}$) across $w/\Gamma \in \{0.25, 0.50, 0.75\}$.
- **All 5 exposing controls passed:** (C1) $\Gamma = 0$ destroys inter-emitter coherence ($<10^{-18}$); (C2) $w/\Gamma = 1.5$ collapses order to $O(1/N)$; (C3) lifted $E_g = 0.15 m_0$ shifts frequency cleanly to $m_0 - E_g$; (C4) dispersive $0.2(\Gamma/N)J_z^2$ preserves intensity while inducing imaginary envelope $0.53898 + 0.51756 i$; (C5) trapping sweeps leave $m_0$ invariant.
- **PySR 2.7.3 & Lean 4.37.1:** Blind symbolic discovery recovers $\langle J_+ J_- \rangle/N^2 \approx x(0.4889 - 0.4858 x) \approx \frac{1}{2}x(1-x)$ ($N=80$, Pareto knee score `3.355`) and linear coherence-time scaling $\Gamma\tau_c \approx N - 12.50$ / $1.057 N - 15.68$ ($N \in [32, 80]$). [`formal/Emergence/SelfStartingClock.lean`](../../../formal/Emergence/SelfStartingClock.lean) proves 22 named theorems (46 audited declarations, zero `sorry`, standard axioms only).
- **Honest scope:** Active many-emitter collective neutral-transition clock requiring a same-charge protected reference, incoherent DC pump, and low-reactance shared channel — not a claim of single-electron passive self-oscillation or unpumped classical `P282` soliton limit cycles.
