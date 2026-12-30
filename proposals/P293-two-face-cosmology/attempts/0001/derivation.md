# P293 — Two-Face Discrete Shadow-Scalar Boundary Swap Cosmology (`row-28-cosmology-lambda`)

`P293` advances Fleet node **`row-28-cosmology-lambda`** (eliminating the supplied Hassan–Rosen potential used in `P275`) by implementing, cross-checking, symbolically discovering, and machine-proving Marvin's discrete two-face shadow-scalar boundary swap mechanism (`entry_1618`–`1620`). With **zero supplied cosmological constant $\Lambda$**, **zero bare Einstein–Hilbert term**, and **zero Hassan–Rosen interaction**, swapping the right-face boundary projectors of a single real conformal scalar pair (`RR, DD -> RD, DR`) in a neutral gapped shadow sector on the `P282` warped interval simultaneously induces:
1. A **UV-finite, strictly positive vacuum energy** $V(S) > 0$ (all bulk and local-face UV divergences cancel identically), and
2. A **locally stable constant-$S$ de Sitter radion minimum** satisfying the Einstein-frame stationarity equation $\partial_S \ln(V / D^2) = 0$ (NOT $V' = 0$) with strictly positive curvature $\partial_S^2 \ln(V/D^2)|_{S_*} = +10.51736 > 0$ and non-tachyonic radion mass $m_{\mathrm{rad}}^2 / H^2 = 0.807744$ at $K = 0$.

---

## 1. Geometry, Visible `P292` Transfer Kernel, and Discrete Shadow Boundary Swap

### 1.1 Warped Interval and Shared 4D Metric
We take the `P282` UV-capped 6D $\mathrm{AdS}_6$ soliton antipodal diameter probe with warp factor
$$a(s) = \cosh^{2/5}\!\left(\frac{5s}{2}\right), \qquad s \in [-S, S], \qquad L(S) = \int_{-S}^{S} \frac{ds}{a(s)}, \qquad L'(S) = \frac{2}{a(S)} > 0,$$
promoting the half-separation $S(x)$ to a dynamical 4D radion field while holding the Jordan-frame parameters $U = m_\rho / \sqrt{\lambda_\rho^{\mathrm{P282}}} = 413.246905\ \mathrm{MeV}$ and $M = m_\rho / U = \sqrt{3.5194559625500417} = 1.87602131$ fixed, and varying one shared auxiliary 4D metric $g_{\mu\nu}$ (including its 4D volume). At the `P282` reference separation
$$S_* = \frac{2}{5}\operatorname{asinh}\sqrt{10^5 - 1} = 2.57984297, \qquad L(S_*) = 2.30746108, \qquad L'(S_*) = 0.20000000.$$

### 1.2 Visible Two-Face Transfer Matrix (`P292`, `entry_1608`–`1609`)
The visible positive-norm KK matter package (exact mode-by-mode flat vacuum $a_0$ cancellation and curvature heat-kernel weights $C_R = +2, +2, -2, -2$ on $RR, DD, RD, DR$) propagates $(f, Q f / p)$ via the symmetric transfer ODE
$$\partial_s T = \begin{pmatrix} -M & p/a(s) \\ p/a(s) & M \end{pmatrix} T, \qquad T(-S) = I_2, \qquad T(S) = \begin{pmatrix} A & B \\ C & D_t \end{pmatrix}, \quad \det T = A D_t - B C = 1.$$
Because the generator $G(s)$ is even ($G(-s) = G(s)$) and symmetric, $\partial_S T = G(S) T + T G(S)$ gives the exact off-diagonal endpoint derivative $B' = C' = \frac{p}{a(S)}(A + D_t)$, yielding:
$$F_{\mathrm{vis}}(S) = \int_0^\infty d(p^2)\,\ln\!\left(1 + \frac{1}{BC}\right), \qquad F_{\mathrm{vis}}'(S) = -\int_0^\infty d(p^2)\,\frac{p}{a(S)}(A + D_t)\frac{\frac{1}{B} + \frac{1}{C}}{1 + BC} < 0.$$
Numerical calibration (`verify_p293.py`, 160-point Gauss–Legendre in $\ln p \in [-22, \ln 28]$, `DOP853` at `rtol=1e-11, atol=1e-14`):
- Flat $M = 0$ limit: $F_{\mathrm{vis}}(S_*, M=0) L_*^2 = 2.103599580529$ vs analytic $7\zeta(3)/4 = 2.103599580529$ (relative error `2.34e-14`).
- At $M = m_\rho / U$: $F_{\mathrm{vis}}(S_*) = 4.00376753\times 10^{-5}$, $F_{\mathrm{vis}}'(S_*) = -2.04315029\times 10^{-4}$ (centered FD cross-check relative error `4.26e-8`).

### 1.3 Neutral Shadow Package and Discrete Right-Face Swap
We add one neutral shadow package with the same `P292` spin content on conformal length $L(S)$, with 4D squared masses $U^2[-\partial_z^2 + b^2]$ (constant conformal gap $b > 0$; model assumption). We exchange the **right-face boundary projectors** of **one real conformal scalar pair**:
$$(RR, DD) \longrightarrow (RD, DR).$$
- **Exact UV finiteness:** Each local endpoint still carries one Neumann ($R$) and one Dirichlet ($D$) scalar, so every bulk and local face heat-kernel divergence cancels identically.
- **Unchanged induced Planck weight:** Conformally coupled scalars carry $a_1 = 0$ ($C_R = 0$), so the swap does not alter the induced Einstein–Hilbert coefficient $D(S)$.
- **Exact determinant ratio and odd-winding representation:** With $u = p_E^2 / U^2$ and $q = \sqrt{u + b^2}$, the basis determinants $\det(RR) \propto q\sinh(qL)$, $\det(DD) \propto \sinh(qL)/q$, and $\det(RD) = \det(DR) \propto \cosh(qL)$ give:
  $$\frac{\det(RD)\det(DR)}{\det(RR)\det(DD)} = \frac{\cosh^2(qL)}{\sinh^2(qL)} = \coth^2(qL) = 1 + \frac{1}{\sinh^2(qL)} > 1,$$
  $$g(qL) = \ln\coth^2(qL) = 4 \sum_{k=1,3,5,\dots}^{\infty} \frac{e^{-2 k q L}}{k} > 0.$$
- **Induced vacuum energy $V(S)$ and Planck mass squared $D(S)$:**
  $$F_b(L, b) = \int_0^\infty du\, g(L\sqrt{u+b^2}) = 8\sum_{k\text{ odd}} \frac{e^{-2 k L b}}{k}\left(\frac{b}{2kL} + \frac{1}{(2kL)^2}\right) > 0,$$
  $$J_b(L, b) = \int_0^\infty du\, u\, g(L\sqrt{u+b^2}) = 8\sum_{k\text{ odd}} \frac{e^{-2 k L b}}{k}\left(\frac{2b^2}{(2kL)^2} + \frac{6b}{(2kL)^3} + \frac{6}{(2kL)^4}\right) > 0,$$
  $$V(S) = \frac{U^4}{32\pi^2} J_b(L(S), b) > 0, \qquad D(S) \equiv M_{\mathrm{red}}^2(S) = \frac{U^2}{48\pi^2}\bigl(F_{\mathrm{vis}}(S) + F_b(L(S), b)\bigr) > 0.$$
- **Exact scaling $L$-derivatives** (proved both term-by-term and via general Leibniz rescaling $x = q L$, where the lower-endpoint boundary terms in $J_b$ cancel identically):
  $$\frac{\partial F_b}{\partial L} = -\frac{2 F_b + 2 b^2 g(bL)}{L} < 0, \qquad \frac{\partial J_b}{\partial L} = -\frac{4 J_b + 2 b^2 F_b}{L} < 0.$$

---

## 2. Constant-$S$ de Sitter Stationarity, Curvature, and Numerical Verification

The resulting 4D Jordan-frame effective action (with zero bare $\Lambda$, EH, or Hassan–Rosen) is:
$$S_{\mathrm{eff}}[g_{\mu\nu}, S] = \int d^4x\sqrt{-g}\left[\frac{1}{2} D(S) R - V(S) - \frac{1}{2} K(S)(\partial S)^2\right].$$
On a spatially flat FLRW background at constant radion ($\dot{S} = \ddot{S} = 0$, $\dot{H} = 0$, $R = 12 H^2$), the Friedmann and radion pressure equations are:
$$3 D(S) H^2 = V(S), \qquad 6 D'(S) H^2 = V'(S).$$
Eliminating $H^2 = V / (3 D)$ gives the exact **Einstein-frame stationarity condition**:
$$V'(S) D(S) - 2 V(S) D'(S) = 0 \iff \partial_S\!\left(\frac{V(S)}{D(S)^2}\right) = 0 \iff \partial_S \ln\!\left(\frac{V(S)}{D(S)^2}\right) = \frac{J_b'}{J_b} - 2\frac{F_{\mathrm{vis}}' + F_b'}{F_{\mathrm{vis}} + F_b} = 0.$$
Under the Weyl rescaling $g_{\mu\nu}^E = (D(S)/M_0^2) g_{\mu\nu}$, the Einstein-frame potential is $V_E(S) = M_0^4 V(S)/D(S)^2$ and the radion kinetic coefficient is $K_E(S) = M_0^2[K(S)/D(S) + \frac{3}{2}(D'(S)/D(S))^2]$, giving the canonical radion mass-squared ratio at a stationary point:
$$\frac{m_{\mathrm{rad}}^2}{H^2} = \frac{3\,\partial_S^2 \ln(V / D^2)}{\frac{K}{D} + \frac{3}{2}\left(\frac{D'}{D}\right)^2}.$$

### Verified Numerical Results (`results.json`, runtime `1.74 s`, ZERO cosmological input)
Fixing $S = S_*$ (`P282` wall separation, NOT using measured $H_0$) determines the unique conformal gap $b_*$ on $[5, 60]$:

| Quantity | Value (`verify_p293.py`) | Cross-Check / Precision |
| --- | --- | --- |
| Conformal gap $b_*$ | `25.076400645` ($b_* U = 10.3627\ \mathrm{GeV}$) | `b* L* = 57.862819`; residual `|d/dS ln(V/D^2)| = 0.0` |
| Shadow integrals $F_b, J_b$ | $F_b = 2.41503\times 10^{-49}$, $J_b = 2.67009\times 10^{-48}$ | Direct $q$-quadrature rel err: `1.57e-15` ($F_b$), `8.08e-15` ($J_b$) |
| Vacuum energy $V(S_*)$ | `2.46555e-40 MeV^4` (`> 0`) | Friedmann `3 D H^2 = V` rel err `1.65e-16` |
| Induced Planck $D(S_*) = M_{\mathrm{red}}^2$ | `0.01443268 MeV^2` ($M_{\mathrm{red}} = 0.120136\ \mathrm{MeV}$) | Pressure `6 D' H^2 = V'` rel err `1.30e-16` |
| Induced Hubble rate $H$ | `7.54611e-20 MeV` | `1.06e-19 ×` carrier (`0.712 MeV`), **`5.240e19 ×` observed $H_0$** |
| Slopes $\partial_S\ln(V/D^2)$ at $S_* \pm 10^{-3}$ | `-0.0105226` (below), `+0.0105121` (above) | Strict local Einstein-frame minimum |
| Curvature $\partial_S^2\ln(V/D^2)\big|_{S_*}$ | `+10.51736` (analytic slope) | Second-order FD: `+10.51736` (rel diff `8.66e-8`) |
| Radion mass ratio $m_{\mathrm{rad}}^2 / H^2$ ($K = 0$) | `0.807744` (`> 0`) | $D'/D = -5.10307$, $K_{\mathrm{eff}}(K=0) = 39.0620$ |

---

## 3. Post-Numeric Symbolic Discovery (`PySR 2.7.3`, `p293_pysr_results.json`)

For large $x = b L \gg 1$, the $k = 1$ odd winding yields the exact asymptotic law:
$$\ln\!\left(\frac{J_b L^2}{b^2}\right) = \ln 4 - 2 x + \ln\!\left(1 + \frac{3}{2x} + \frac{3}{4x^2}\right) + O(e^{-4x}) = \ln 4 - 2 x + \frac{3/2}{x + 1/4} + O(x^{-3}).$$
Running **`PySR 2.7.3`** (`precision=64`, deterministic serial search on `conner`, `discover_p293_pysr.py`) blindly on pure direct $q$-quadrature data (zero analytic ansatz supplied) recovers:
1. **Primary window $x = b L \in [10, 60]$ (51 points, spanning `b* L* = 57.86`):**
   - Complexity 5 (affine): `1.50408 - 2.00183 * x` (`RMSE = 1.32e-2`).
   - Complexity 9 ($1/x$ NLO): `-2.000024 * x + 1.388427 + 1.44663 / x` (`RMSE = 7.63e-5`).
   - **Best Pareto law (Complexity 11, `RMSE = 1.65e-6`):**
     $$y(x) = -2 x + 1.3862808 + \frac{1.50091}{x + 0.26105}$$
     recovering **exact slope `-2.0`** (error **`0.0`**!), **intercept `1.3862808` vs $\ln 4 = 1.3862944$** (error **`1.36e-5`** = `0.001%`), and the exact `[1/1]` Padé NLO tail `(3/2)/(x + 1/4)` (`1.5009` vs `1.5`, `0.261` vs `0.25`)!
2. **Asymptotic window $x = b L \in [30, 120]$ (61 points):**
   - Complexity 5 (affine): `1.43534 - 2.000345 * x` (`RMSE = 3.41e-3`).
   - **Best Pareto law (Complexity 11, `RMSE = 1.16e-7`):**
     $$y(x) = -2.000000027\, x + 1.38629943 + \frac{1.49975}{x + 0.24925}$$
     recovering slope `-2` to **`2.73e-8`**, intercept `ln 4` to **`5.07e-6`**, and the Padé NLO pole `1/4` to `7.5e-4`!

---

## 4. Exposing Controls, Critical Falsifiers, and Honest Scope Disclosure

Every exposing control is verified symbolically (SymPy), numerically (`verify_p293.py`), and formally in Lean 4 (`formal/Emergence/TwoFaceCosmology.lean`):

1. **Unswapped control (`RR, DD`, $\theta = 0$):** Determinant ratio $\equiv 1 \implies g \equiv 0 \implies V \equiv 0, H = 0$ (no acceleration).
2. **Reversed-swap control (`RD, DR -> RR, DD` relative sign):** Determinant ratio $\tanh^2(qL) \in (0, 1) \implies g_{\mathrm{rev}} = -g < 0 \implies V_{\mathrm{rev}} = -2.46555\times 10^{-40}\ \mathrm{MeV}^4 < 0$ (AdS collapse, no de Sitter vacuum).
3. **Naive fixed-Planck control ($D' = 0 \implies V' = 0$):** Because $\partial_L J_b = -(4 J_b + 2 b^2 F_b)/L < 0$ and $L'(S) = 2/a(S) > 0$, we have $V'(S) < 0$ strictly everywhere ($V'(S_*) = -2.51638\times 10^{-39}\ \mathrm{MeV}^4$). Constant-$S$ stationarity exists **only** through the interplay between $V(S)$ and the induced Planck scale $D(S)$ ($\partial_S \ln(V/D^2) = 0$).
4. **Continuous-twist instability falsifier ($\theta \in [0, \pi/2]$):** If the right-face parity swap is promoted to a continuous $SO(2)$ rotation angle $\theta$ between the two real conformal scalars, the exact $2\times 2$ boundary determinant ratio is
   $$\frac{\Delta(\theta; qL)}{\Delta(0; qL)} = \frac{\cos^2\theta \sinh^2(qL) + \sin^2\theta \cosh^2(qL)}{\sinh^2(qL)} = 1 + \frac{\sin^2\theta}{\sinh^2(qL)},$$
   which is monotonically increasing on $[0, \pi/2]$, uniquely minimized at $\theta = 0$ ($V = 0$, $\partial_\theta^2 g|_{\theta=0} = +2/\sinh^2(qL) > 0$), and has a **strictly unstable maximum** at the swapped point $\theta = \pi/2$:
   $$\left.\partial_\theta^2 g_\theta(qL)\right|_{\theta=\pi/2} = -\frac{2}{\cosh^2(qL)} < 0 \implies \frac{\partial_\theta^2 V(\pi/2)}{V(\pi/2)} = -2.000000 < 0$$
   (analytic quadrature vs FD relative error `3.33e-7`). Thus the swap **must** be enforced as a discrete $\mathbb{Z}_2$ parity/projector superselection rule, not a freely relaxing boundary modulus.

### Honest Limitations & Remaining Open Obligations
- **Empirical Hubble-scale gap (`5.24e19 × H_0`):** Although $H = 7.546\times 10^{-20}\ \mathrm{MeV}$ is exponentially suppressed (`1.06e-19 ×`) below the `0.712 MeV` carrier scale by $e^{-b_* L_*} \approx e^{-57.86}$, it remains **`5.240 × 10^19` times larger** than observed $H_0 \approx 1.44\times 10^{-39}\ \mathrm{MeV}$, directly tied to the tiny GeV-slab induced Planck scale $M_{\mathrm{red}} = 0.1201\ \mathrm{MeV}$ (which misses observed $M_{\mathrm{Pl,red}} = 2.435\times 10^{21}\ \mathrm{MeV}$ by 20 orders of magnitude, `entry_1609`). `P293` therefore establishes a **structural positive-acceleration and radion-stabilization mechanism**, NOT an empirical prediction of $H_0$ or $S_*$.
- **Unresolved structural hypotheses:** (i) Promoting `P282`'s passive UV faces to a dynamical radion $S(x)$ and deriving $K(S)$ microscopically; (ii) radiative stability of the equal-mass multiplet cancellation beyond leading free determinants; (iii) fifth-force and cosmological perturbation viability of a light radion ($m_{\mathrm{rad}} \sim 0.90 H$ at $K = 0$); and (iv) bulk mass profile ($b$ as constant conformal gap vs constant proper mass).

---

## 5. Machine-Checked Lean 4.37.1 Formalization (`formal/Emergence/TwoFaceCosmology.lean`)

Compiled cleanly under `lake build` with **zero `sorry`**, **zero custom axioms** (`propext`, `Classical.choice`, `Quot.sound` only), and **21 explicit theorems** (62 checked declarations in `Emergence.TwoFaceCosmology`):
- Determinant positivity & sign controls: `det_ratio_coth_sq_eq`, `det_ratio_gt_one`, `log_coth_sq_pos`, `unswapped_log_zero`, `reversed_swap_log_neg`.
- Exact constant-$S$ Einstein-frame stationarity: `constant_S_stationarity_iff_alg`, `hasDerivAt_V_div_D_sq`, `hasDerivAt_log_V_div_D_sq`, `stationarity_equiv_log_deriv_zero`.
- Exact $L$-derivatives and fixed-Planck no-go: `hasDerivAt_winding_F`, `hasDerivAt_winding_J`, `winding_terms_pos_and_L_deriv_neg`, `exact_integral_scaling_dF_dL`, `exact_integral_scaling_dJ_dL`.
- Radion positivity: `radion_mass_sq_ratio_pos`, `radion_mass_sq_ratio_pos_at_zero_K`.
- Continuous-twist instability falsifier: `twist_det_ratio_identity`, `twist_det_ratio_bounds`, `twist_log_bounds`, `twist_first_deriv`, `twist_second_deriv_instability`.
