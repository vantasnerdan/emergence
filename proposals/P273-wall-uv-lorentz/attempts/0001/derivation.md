# P273 Attempt 0001: Concrete `(4+1)`D 1/2-BPS Stereoma Realization of UV Lorentz Protection

## 1. Objective & Connection to `P259`, `P269`, and `P272`

`P269` proved that a superfield-regulated 4D $\mathcal{N}=1$ Wess–Zumino loop cancels the preferred-frame Collins speed shift pointwise ($K_F + K_Q + K_T = \frac{q^2}{2 D_+ D_-}$) at $m_{\mathrm{soft}} = 0$ and decouples quadratically below $10^{-15}$ for $m_{\mathrm{soft}}/\Lambda \le 5\times 10^{-6}$, while leaving the concrete `(4+1)`D wall realization open.

`P273` closes that microscopic wall bridge directly on the **same Stage-2 finite-thickness two-reservoir stereoma** (`P259`, `P262`, `P272`):
1. **`P259`'s exact $\phi^4$ kink is automatically a 1/2-BPS domain wall** of 5D $\mathcal{N}=1$ (8-supercharge) supersymmetry, preserving 4D $\mathcal{N}=1$ (4 supercharges) locally on the wall.
2. **Exact Darboux SUSY-QM intertwining** enforces exact boson–fermion degeneracy ($m_{s,n}^2 \equiv m_{f,n}^2$) and exact Yukawa overlap equality across the entire trapped KK tower, so `P269`'s 3-kernel cancellation operates at every KK level $n$.
3. **Finite-thickness kink–anti-kink separation** ($y \in [-d/2, +d/2]$) breaks the local face's 4D $\mathcal{N}=1$ SUSY purely by **exponentially sequestered inter-face tunneling** $m_{\mathrm{soft}}/\Lambda = e^{-M_{\mathrm{mess}} d} < 10^{-6}$ for $M_{\mathrm{mess}} d \ge 14$ — matching the same $O(1)$ bulk-mass stereoma scale ($M_e d \approx 12.6$) that generates the electron mass in `P272`!

---

## 2. Exact 5D $\mathcal{N}=1$ 1/2-BPS Kink & Darboux KK Pairing

With bulk superpotential $W(\phi) = \lambda\!\left(v^2\phi - \frac{1}{3}\phi^3\right)$, the scalar potential $V(\phi) = \frac{1}{2}(W'(\phi))^2 = \frac{\lambda^2}{2}(v^2 - \phi^2)^2$ reproduces `P259`'s exact $\phi^4$ kink potential. The pointwise Bogomol'nyi completion (Lean 4 `bogomolnyi_completion`, `bps_kink_solves_bogomolnyi`, `bps_kink_tension`):
$$\frac{1}{2}\!\left((\phi')^2 + (W'(\phi))^2\right) = \frac{1}{2}(\phi' - W'(\phi))^2 + \frac{d}{dy}W(\phi) \ge \frac{d}{dy}W(\phi)$$
is saturated identically by $\phi_0(y) = v\tanh(y/w)$ ($w = (\lambda v)^{-1}$), with exact tension $T_{\mathrm{BPS}} = \frac{4}{3}\lambda v^3$.

Coupling a bulk 5D hypermultiplet to $M(y) = g\phi_0(y) = \frac{\alpha}{w}\tanh(y/w)$ ($\alpha = g/\lambda > 0$) yields exact Darboux intertwining Hamiltonians $A = \partial_y + M(y)$, $A^\dagger = -\partial_y + M(y)$ (Lean 4 `darboux_partner_potentials`, `darboux_zero_mode_annihilated`):
$$H_- = A^\dagger A = -\partial_y^2 + \frac{\alpha^2 - \alpha(\alpha+1)\,\mathrm{sech}^2(y/w)}{w^2}, \qquad H_+ = A A^\dagger = -\partial_y^2 + \frac{\alpha^2 - \alpha(\alpha-1)\,\mathrm{sech}^2(y/w)}{w^2}.$$
- **Chiral zero mode ($n=0$):** $u_0(y) \propto \mathrm{sech}^\alpha(y/w)$ is annihilated by $A$, trapping one massless 4D $\mathcal{N}=1$ chiral supermultiplet $(\tilde q_{L,0}, \psi_{L,0})$.
- **Massive KK supermultiplets ($1 \le n < \alpha$):** Exact intertwining $H_+ A = A H_-$ pairs every excited bound state $m_n^2 = (2\alpha n - n^2)/w^2$ between $H_-$ and $H_+$ with identical mass and identical 4D superpotential Yukawa overlap. At $\alpha = 3.5$ ($4$ bound levels $m_n^2 w^2 = 0, 6, 10, 12$), numerical Sturm–Liouville meshes ($N = 300, 600, 1200$) verify $O(h^2)$ convergence (`p_conv = 2.00`, `p_split = 2.00`, max boson–fermion splitting `7.29e-4` at $N=1200$).

---

## 3. Multi-KK-Summed Sequestered Speed Shift & Exposing Mutations

At every KK mass $m_n$, `P269`'s 3-kernel sum satisfies $K_{F,n} + K_{Q,n} + K_{T,n} = \frac{q^2}{2 D_{+,n} D_{-,n}}$ identically (Lean 4 `kk_level_three_kernel_cancellation`), giving exact zero preferred-frame shift at $d \to \infty$ ($m_{\mathrm{soft}} = 0$).

On the finite-thickness two-face stereoma ($y \in [-d/2, +d/2]$), the distant anti-kink face breaks local face SUSY via exponential bulk messenger sequestering $m_{\mathrm{soft}}/\Lambda = e^{-M_{\mathrm{mess}} d}$ (Lean 4 `sequestering_below_one_ppm`: $e^{-x} < 10^{-6}$ for all $x \ge 14$). Summing `P269`'s exact compensated IBP quadrature (`log1p`/`expm1`) across all four bound KK levels ($w\Lambda = 10$, $m_n/\Lambda = \{10^{-4}, \sqrt{6}/10, \sqrt{10}/10, \sqrt{12}/10\}$, $g_Y = 0.01$):

| Configuration | $m_{\mathrm{soft}}/\Lambda$ | $\Delta c_{\mathrm{tot}}$ (Gaussian) | $\Delta c_{\mathrm{tot}}$ (Rational) | Clears $10^{-15}$? |
| --- | ---: | ---: | ---: | --- |
| Exact 1/2-BPS ($d\to\infty$) | `0` | `0.000e+00` | `0.000e+00` | ✅ |
| Sequestered stereoma ($M_{\mathrm{mess}} d = 14.0$) | `8.315e-7` | **`1.494e-17`** | **`1.438e-17`** | ✅ |
| **M1 (Non-BPS decoupled scalars)** | `100` | `8.404e-7` | — | ❌ (fail closed) |
| **M2 (Thin stereoma $M_{\mathrm{mess}} d = 1.0$)** | `0.3679` | `4.482e-7` | — | ❌ (fail closed) |
| **M3 (1% Yukawa overlap mismatch)** | `0` | `1.680e-8` | — | ❌ (fail closed) |

---

## 4. Scope & Verification

- **Scope:** Concrete 1-loop `(4+1)`D 1/2-BPS wall realization of `P269`'s superfield-regulated UV protection (retaining the common spatial superfield regulator $K = 1/f$ commuting with the 4D $\mathcal{N}=1$ wall supercharges). Non-perturbative / all-orders bulk regulator construction remains open.
- **Oracles & Lean 4:** `proposals/P273-wall-uv-lorentz/attempts/0001/verify_p273.py` and `formal/Emergence/WallUVLorentz.lean` (**28 checked theorem declarations**, strictly standard axioms `[propext, Classical.choice, Quot.sound]`).
