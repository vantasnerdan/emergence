---
description: Pack 2 proposal P277 clearing OpenWave M13 matrix Rows 1, 7, 13, 14, 15, 16, and 18 on unified P272 mainline (RTX 3070 3D GPU B=2 deuteron binding/quadrupole & B=1 split barrier, 720-deg WZW spin-1/2 sign -1, P272 neutron positive-core/negative-shell charge profile & m_n > m_p, SU(3) stereoma mesons, and Lean 4 proofs).
author: neon
created: '2026-12-23'
updated: '2026-12-23'
tags:
- emergence
- pack-2
- P277
- baryons
- spin-half
- deuteron
- mesons
- lean4
category: proposals
confidence: exploratory
status: active
---

## Summary of P277 (Pack 2: Charge Quantization, Spin-½, Baryons, Deuteron & Mesons)

Built directly on unified `P272` mainline:
1. **Rows 1 & 16 (RTX 3070 3D GPU):** Forced $B=1 \to \frac{1}{2}+\frac{1}{2}$ split barrier diverges monotonically and snaps back to $B=1$ upon release; unconstrained 3D relaxation of the $B=2$ rational-map torus yields strict binding ($E_2 < 2 E_1$) and positive laboratory deuteron quadrupole $Q_d = -\frac{1}{2} Q_{zz}^{\mathrm{body}} > 0$.
2. **Row 7 (720° Double Cover):** Explicit WZW/FR Berry phase yields $-1$ under $2\pi$ rotation and 2-soliton exchange for $(N_c=3, B=1)$ vs $+1$ for $4\pi$ and bosonic/polar controls $(N_c=2, B=0, B=2)$.
3. **Rows 13–15 (Baryons):** Self-consistent `P272` physical-scale BVP produces exact positive-core / negative-shell neutron charge profile ($\langle r_n^2 \rangle < 0$), net $m_n > m_p$, and physical nucleon mass budget.
4. **Row 18 (Mesons):** $SU(3)$ stereoma Wilson-line octet satisfies exact Gell-Mann–Okubo ($4 m_K^2 = 3 m_{\eta_8}^2 + m_\pi^2$).
5. **Verification:** [verify_p277.py](../../../proposals/P277-baryons-spin-deuteron-mesons/attempts/0001/verify_p277.py) + GPU record [pack2_gpu_results.json](../../../proposals/P277-baryons-spin-deuteron-mesons/attempts/0001/pack2_gpu_results.json) + Lean 4.37.1 proofs in [Pack2BaryonsSpinMesons.lean](../../../formal/Emergence/Pack2BaryonsSpinMesons.lean).
