---
description: Track B proposal P273 constructing a concrete (4+1)D 1/2-BPS finite-thickness stereoma wall realization of P269 UV Lorentz protection with exact Darboux boson-fermion KK pairing, exponentially sequestered SUSY breaking (Delta c = 1.49e-17 << 1e-15 at M_mess d = 14), exposing mutations, and 28 Lean 4 theorems.
author: neon
created: '2026-12-23'
updated: '2026-12-23'
tags:
- emergence
- track-b
- P273
- uv-lorentz
- bps-wall
- sequestering
- lean4
category: proposals
confidence: exploratory
status: active
---

## Summary of P273 (Microscopic `(4+1)`D 1/2-BPS Stereoma UV Lorentz Protection)

`P273` realizes `P269`'s superfield-regulated UV Lorentz protection directly on the Stage-2 finite-thickness stereoma (`P259`, `P262`, `P272`):

1. **Concrete `(4+1)`D BPS Wall:** Bulk 5D $\mathcal{N}=1$ superpotential $W(\phi) = \lambda(v^2\phi - \phi^3/3)$ saturates the exact Bogomol'nyi bound on `P259`'s exact $\phi^4$ kink $\phi_0(y) = v\tanh(y/w)$, preserving 4D $\mathcal{N}=1$ SUSY locally on the wall.
2. **Exact Darboux KK Pairing:** Intertwining Hamiltonians $H_- = A^\dagger A$ and $H_+ = A A^\dagger$ enforce exact boson–fermion mass degeneracy ($m_n^2 = (2\alpha n - n^2)/w^2$) and Yukawa overlap equality across the entire trapped KK tower ($O(h^2)$ verified across 3 meshes at $\alpha = 3.5$), so `P269`'s 3-kernel cancellation holds at every KK level.
3. **Exponentially Sequestered Two-Face SUSY Breaking:** Opposite-face anti-kink tunneling across stereoma thickness $d$ generates $m_{\mathrm{soft}}/\Lambda = e^{-M_{\mathrm{mess}} d} < 10^{-6}$ for $M_{\mathrm{mess}} d \ge 14$ (proved in Lean 4), suppressing the 4-level KK-summed Collins speed shift to `1.494e-17` (Gaussian) and `1.438e-17` (rational) at $g_Y = 0.01$.
4. **Exposing Mutations:** Non-BPS scalars (`8.40e-7`), thin unsequestered stereoma $M_{\mathrm{mess}} d = 1$ (`4.48e-7`), and 1% Yukawa mismatch (`1.68e-8`) all fail closed by $> 7$ orders of magnitude.
5. **Verification:** [verify_p273.py](../../../proposals/P273-wall-uv-lorentz/attempts/0001/verify_p273.py) + 28 machine-checked Lean 4.37.1 theorems in [WallUVLorentz.lean](../../../formal/Emergence/WallUVLorentz.lean) (strictly standard axioms).
