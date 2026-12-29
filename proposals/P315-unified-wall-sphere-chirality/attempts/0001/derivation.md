# P315 · Unified 7D Wall–Sphere Geometry, Single Handedness, and 3-Generation Monopole Closure

[Verifier](verify_p315.py) · [7D Engine & Benchmarks](geometry7d.py) · [Results](results.json) · [Lean](../../../../formal/Emergence/UnifiedWallSphere.lean)

**Result.** One seven-dimensional warped geometry $M_4 \times [0, L]_y \times S^2$ ($\kappa > 0$) with quantized $U(1)_M$ monopole flux ($n = 3$, or primitive flux $n_0 = 1$ with SM charge $q_M = 3$), [P312](../../../P312-dynamical-gravity-wall/attempts/0001/derivation.md)'s bulk kink scalar, IR-face $SO(3)$ metric-frame pinning ($W_\mu^I|_{y=L} = 0$), and strictly positive-kinetic six-dimensional face terms ($M_{6,\mathrm{UV}}^4 > 0$ Einstein–Hilbert curvature at the outer face and $c_{\mathrm{IR}} > 0$ gauge kinetic term at the inner face) in one consistent **one-sided action convention** matching P312 resolves four structural debts simultaneously:

1. **Tree-level evasion of the 7D anisotropic Einstein obstruction:** Both 7D Einstein gravity and 7D Gauss–Bonnet gravity collapse to exact total derivatives on flat $T^2/\mathbb{Z}_2$ at $H = 0$, excluding any strictly positive net anisotropic stress in that ansatz without negative tensions or beyond-tree corrections. Positive 2D curvature ($\kappa > 0$) bypasses this obstruction classically at tree level for all $r \equiv \hat{F}/\kappa > \frac{1}{2}$, with weak $U(1)_M$ coupling ($\epsilon_M(n=3) < 10^{-4}$).
2. **Full-spectrum constrained 2-scalar stability across all 246 passing walls:** Solving the $(t, y)$ Einstein constraint identically in $(Y, \sigma)$ variables eliminates the discretized gauge/constraint mode completely. Across all **246 / 1,174** passing 7D backreacted walls at $r = 1.50$, the DOP853 7D sum rule holds to $\le 1.05 \times 10^{-11}$ relative error, all five 7D sectional curvatures stay below $M_7^2$ ($\max \le 0.9906$), the full untruncated-interval $[0, S_{\mathrm{tot}}]$ operator $E_{\mathrm{full}}$ (including the UV face $V_{\mathrm{UV}}''(B_{\mathrm{UV}}) < 0$ and dynamical DGP kinetic term) is strictly positive-definite, and the full $2N \times 2N$ reciprocal symmetric pencil has **zero negative eigenvalues** on every passing wall ($m_{\mathrm{rad}} \in [3.67, 387.9]\,\mathrm{TeV}$, lowest $B$-dominated mode $m_B \in [89.0, 5531]\,\mathrm{TeV}$ with measured $B$-participation $\ge 0.793$).
3. **Single handedness, global $\mathrm{Spin}^c$ CP lift, and complete rank-2 6D + 4D anomaly cancellation:** In 7D Clifford algebra $\Gamma^y = \gamma_5 \otimes \sigma_3$, self-adjoint finite-interval orbifold projectors $(1 - s \Gamma^y)\psi|_{0, L} = 0$ remove the unwanted 6D chirality (zero boundary flux $\bar\psi \Gamma^y \psi|_{0,L} = 0$), and the $n = 3$ $S^2$ monopole flux produces three chiral 4D generations ($j = 1$ triplet) with a neutral Higgs ($q_M(H) = 0$). Antipodal $\mathrm{CP}_0 = \mathcal{I} \circ C$, $P = R_y(\pi)$, and $P \cdot \mathrm{CP}_0 = R_2 \circ C$ lift globally on both $\mathrm{Spin}^c$ bundles ($g_{NS}^{(-2)}, g_{NS}^{(-4)}$), verified symbolically on arbitrary function jets $f(\theta, \phi)$ including explicit North/South patch transitions. Adding one opposite-6D-chirality $q_M = 0$ SM spectator set (`anti-SM(q_M = 0)`, Lichnerowicz-gapped at $\ge \sqrt{\kappa} \sim M_7$ with zero 4D massless modes) gives $\mathrm{Grav}^4 = 0$, net 6D $SU(2)_L$ doublets $= 0 \pmod{12}$ (clearing $\pi_6(SU(2)) = \mathbb{Z}_{12}$ identically), and collapses $24 I_8$ to the **rank-2** Green–Schwarz product $48 M_2 (W - 9 Y_2)$, cancelled by a single ordinary non-chiral 6D 2-form $B_2$ whose reduced 4D axion charge matrix $Q_a = (-n/(2\pi), 0)$ on $(U(1)_M, U(1)_Y)$ leaves hypercharge (and the photon) identically massless.
4. **Unified 7D low-energy matching with lifted $SO(3)$ isometry vectors and exact $\ell = 0, 1, 2$ radial inverses:** Pinning the $S^2$ metric frame on the IR face ($W_\mu^I|_{y=L} = 0$, leaving $U(1)_M$ Neumann and the UV face round) lifts all three $S^2$ Kaluza–Klein $SO(3)$ isometry vectors to $m_{1,SO(3)} \in [32.7, 1737]\,\mathrm{TeV}$ (nucleon shift $\le 0.0023\,\mathrm{keV}$). Replacing P313's glued torus and strip by direct banded static radial inverses $C_\ell = I_+ \rho^T K_\ell^{-1} \rho$ on $[0, S_{\mathrm{tot}}]$, exact $j = 1$ flavor tensors $W_\ell^{ij,kl}$ with basis-independent $U(3)$ non-universal color + flavor-returning ceilings, zero $\ell > 0$ Higgs overlap, worst-case $\ell = 1, 2$ $G_\mu$ mismatch, exact radion exchange, and normalized UV-DGP spin-2 exchange keeps all 246 passing walls below $0.667\,\mathrm{keV}$ (average mass, limit $10\,\mathrm{keV}$) and $0.919\,\mathrm{keV}$ ($n-p$, limit $1\,\mathrm{keV}$).

---

## 1. Consistent One-Sided 7D Action, Obstruction, and UV $R_6$ Reduction

All background junctions, Planck-scale normalization, sum-rule face weights, and fluctuation boundary terms come from **one** consistent one-sided 7D $\to$ 5D Einstein-frame action ($ds_7^2 = e^{-4B/3} ds_5^2 + e^{2B} g_{S^2}(\kappa)$, $M_5^3 \equiv M_7^5 \mathrm{Vol}(S^2)$, matching P312 identically as $r \to \frac{1}{2}$):
$$
S = \int_0^L dy \int d^4x \sqrt{-g_5}\Bigl[\frac{M_5^3}{2} R_5 - \frac{b M_5^3}{2}(\partial x)^2 - \frac{5 M_5^3}{3}(\partial B)^2 - M_5^3 V_5(x, B)\Bigr] + S_{\mathrm{GHY}}
+ S_{\mathrm{UV}}\big|_{y=0} + S_{\mathrm{IR}}\big|_{y=L}.
$$
For the 7D warped metric $ds_7^2 = e^{2A(y)}\bar{g}_{\mu\nu}(x; H)\,dx^\mu dx^\nu + dy^2 + e^{2B(y)}\hat{g}_{ab}(z; \kappa)\,dz^a dz^b$ ($w \equiv e^{4A+2B}$), SymPy (`geometry7d.symbolic_identities`) verifies:
$$
G^\theta{}_\theta - G^\mu{}_\mu = \frac{[w(A' - B')]'}{w} - 3 H^2 e^{-2A} + \kappa e^{-2B},
\qquad
w(H^\theta{}_\theta - H^\mu{}_\mu)\Big|_{H=\kappa=0} = \frac{d}{dy}\bigl[-12\,w\,(A' - B')(A' + B')A'\bigr],
$$
with the Gauss–Bonnet tensor benchmarked to $-180 k^4$ on $\mathrm{AdS}_7$. On a flat torus ($\kappa = 0, H = 0$), both integrated anisotropies vanish, excluding any strictly positive net anisotropic stress in this ansatz.

On $S^2$ ($\kappa > 0$), $V_5(x, B) = e^{-4B/3}(\Lambda_7 + \Delta U(x)) - \kappa e^{-10B/3} + \hat{F} e^{-16B/3}$ has stationary point (`s2_stationarity_iff`, `ads5_curvature_and_branch`, `b_modulus_mass_gt_flat_torus_limit`):
$$
\Lambda_7 = \Bigl(\frac{5}{2} - 4r\Bigr)\kappa, \qquad
k_5^2 = \frac{1}{4}\kappa(2r - 1) > 0 \iff r > \frac{1}{2}, \qquad
\frac{m_B^2}{k_5^2} = \frac{8(16r - 5)}{5(2r - 1)} > \frac{64}{5}.
$$
Direct 6D dimensional reduction of the UV Einstein–Hilbert face action $\frac{M_{6,\mathrm{UV}}^4}{2}\sqrt{-g_6} R_6$ in SymPy yields the exact identity (`uv_R6_reduction_residual = 0`, zero divergence remainder):
$$
\sqrt{-g_6}\, R_6 = \sqrt{-g_4}\, e^{2B/3}\Bigl[ R_4 - \frac{10}{3} g_4^{\mu\nu}\partial_\mu B\,\partial_\nu B + 2\kappa e^{-10B/3} \Bigr],
$$
supplying $+m_{6,\mathrm{UV}} M_5^3 e^{2B_{\mathrm{UV}}/3}$ to $M_{\mathrm{red}}^2 = M_5^3(I_{\mathrm{bulk}} + m_{6,\mathrm{UV}} e^{2B_{\mathrm{UV}}/3})$ and a positive-sign 4D kinetic term $-\frac{5}{3} m_{6,\mathrm{UV}} M_5^3 e^{2B_{\mathrm{UV}}/3}(\partial_\mu B)^2$ at $y = 0$. One-sided Israel junctions ($V_{\mathrm{UV}}(0) = +3 k_5$, $V_{\mathrm{IR}}(0) = -3 t k_5$) uniquely fix (`one_sided_uv_face_dgp_positive`, `one_sided_ir_face_gauge_kinetic_bounds`):
$$
m_{6,\mathrm{UV}} k_5 = \frac{2r - 1}{4} > 0, \qquad
0 < \frac{c_{\mathrm{IR}} k_5}{t} = \frac{2r - 1}{8r} < \frac{1}{4}, \qquad
s_{\mathrm{UV}} = -\frac{8}{5}, \qquad s_{\mathrm{IR}} = -\frac{14}{5}.
$$
At $r = 1.50$, $m_{6,\mathrm{UV}} k_5 = \frac{1}{2}$ and $c_{\mathrm{IR}} k_5 / t = \frac{1}{6}$. On stiff-$x$ UV faces where $R_{\mathrm{UV}} \ne 1$, the exact UV junction $V_{\mathrm{UV}} = 3 R_{\mathrm{UV}}$ gives $V_{\mathrm{UV}}'(B_{\mathrm{UV}}) = -2 R_{\mathrm{UV}} + 2 m_{6,\mathrm{UV}}\kappa e^{-8 B_{\mathrm{UV}}/3}$, closing the one-sided 7D anisotropic sum rule $I_{\mathrm{sr}} - m_{6,\mathrm{UV}}\kappa e^{-8B_{\mathrm{UV}}/3} + 2 c_{\mathrm{IR}}\hat{F} e^{-4 S_{\mathrm{tot}} - 14 B_{\mathrm{IR}}/3} = 0$ to $\le 1.05 \times 10^{-11}$.

---

## 2. Constrained $(Y, \sigma)$ Stability, Full-Interval Positivity, and Benchmarks

In 5D Einstein frame, Raychaudhuri enforces NEC $A_5'' = -\frac{1}{3}(b x'^2 + \frac{10}{3} B'^2) \le 0$ (`raychaudhuri_nec`). For the static Robin $B$-modulus energy functional on $\mathrm{AdS}_5 \times S^2$, adding $\frac{d}{dy}(\frac{8}{5} k_5 e^{4A} B^2)$ completes the bulk square with slope $-\frac{8}{5} k_5$, cancelling the negative UV boundary term identically and leaving a strictly positive bulk integrand ($m_B^2 - \frac{224}{25} k_5^2 > \frac{96}{25} k_5^2 > 0$) and positive IR boundary term $+\frac{6}{5} k_5 e^{4A_{\mathrm{IR}}} B_{\mathrm{IR}}^2$ (`complete_square_robin_positivity`).

On the full backreacted $(x(y), B(y))$ background, solving the $(t, y)$ Einstein constraint $\phi_1' \delta\phi_1 + \phi_2' \delta\phi_2 = 3 e^{-2A} Y'$ ($Y \equiv e^{2A} F$) identically alongside the gauge-invariant isocurvature variable $\sigma \equiv (\phi_1' \delta\phi_2 - \phi_2' \delta\phi_1)/v$ ($v = \sqrt{\phi_1'^2 + \phi_2'^2}$, turning rate $\omega = (\phi_1'\phi_2'' - \phi_1''\phi_2')/v^2$) eliminates all spurious constraint modes (`constrained_Y_sigma_bulk_residual = 0`) and yields the symmetric reciprocal generalized eigenvalue problem
$$
\begin{pmatrix} \frac{3}{2} B + \frac{9}{4} D E^{-1} D^T & -\frac{3}{2} D E^{-1} M \\ -\frac{3}{2} M E^{-1} D^T & M E^{-1} M \end{pmatrix}
\begin{pmatrix} Y \\ \sigma \end{pmatrix}
= \frac{1}{\lambda}
\begin{pmatrix} \frac{3}{2} A & 0 \\ 0 & M \end{pmatrix}
\begin{pmatrix} Y \\ \sigma \end{pmatrix},
$$
whose quadratic form $\frac{3}{2} Y^T B Y + (M\sigma - \frac{3}{2} D^T Y)^T E^{-1}(M\sigma - \frac{3}{2} D^T Y)$ is strictly positive whenever $E > 0$ (`block_schur_quadratic_positive`). Three mandatory absolute benchmarks pass before production runs:

| Benchmark | Relative error | Verification |
|---|---|---|
| Pure $\mathrm{AdS}_5$ Euclidean gauge $2\times 2$ Bessel ($p/\mu \in [0.01, 12]$) | $2.11 \times 10^{-12}$ | `DOP853`, `rtol=1e-12` |
| Pure $\mathrm{AdS}_5$ Euclidean Dirac $2\times 2$ Bessel ($c=0.3, p/\mu \in [0.01, 12]$) | $1.64 \times 10^{-11}$ | `DOP853`, `rtol=1e-12` |
| 1-scalar constrained $Y$ FEM ($s_A$-equilibrated) vs P312 `wall.lowest` (#928) | $4.97 \times 10^{-4}$ ($N=301$) $\to 1.24 \times 10^{-4}$ ($N=601$) | $O(h^2)$ ratio `3.996` |

On **all 246** passing 7D walls, $E_{\mathrm{full}}$ is audited strictly positive-definite on the entire untruncated interval $[0, S_{\mathrm{tot}}]$ (including $V_{\mathrm{UV}}''(B_{\mathrm{UV}}) < 0$ and the UV DGP kinetic weight $m_{6,\mathrm{UV}} e^{2B_{\mathrm{UV}}/3} e^{-2 S_{\mathrm{tot}}}$), and the full $2N \times 2N$ reciprocal pencil on $[0, 12]$ (with exact $\mathrm{AdS}_5 \times S^2$ + UV DGP transfer impedance) has **zero negative eigenvalues**. On benchmark wall `#276`, $N = 301 \to 601$ converges cleanly: $m_{\mathrm{rad}}/\mu_5 = 0.68630 \to 0.68651$ ($9.987\,\mathrm{TeV}$), lowest $B$-dominated mode $m_B/\mu_5 = 8.1488 \to 8.1472$ ($118.58\,\mathrm{TeV}$, $B$-participation `0.9970`), $\delta B / F_{\mathrm{IR}} = -5.324 \times 10^{-4} \to -5.296 \times 10^{-4}$, and canonical radion norm $/ \mu_5 = 21.348 \to 21.344$.

---

## 3. Single Handedness, Global $\mathrm{Spin}^c$ Lift, $SO(3)$ Isometry Lifting, and Complete Anomalies

- **Finite-interval chirality selection:** Explicit $8 \times 8$ Gamma matrices verify $\Gamma^y = \gamma_5 \otimes \sigma_3 = \Gamma_{\mathrm{6D}}$. Because $\{\Gamma^0, \Gamma^y\} = 0$, the self-adjoint orbifold boundary projectors $(1 - s \Gamma^y)\psi|_{y=0, L} = 0$ ($s = +1$ for $Q_L, L_L$; $s = -1$ for $u_R, d_R, e_R, \nu_R$) enforce zero boundary flux $\bar\psi \Gamma^y \psi|_{0, L} = 0$ (`finite_interval_boundary_flux_vanishes = true`) and eliminate the unwanted 6D chirality identically on the finite interval. Assigning opposite bulk kink couplings $M_R(y) = -M_L(y)$ (declared input) produces universal IR-localized profiles ($c_{ff,0} = 1.6062$ on `#276`; keeping $M_R = +M_L$ shifts $c_{ff,0}$ to $2.0760$, exported in `results.json`).
- **Global Wu–Yang $\mathrm{Spin}^c$ lift on arbitrary jets:** On the $n = 3$ monopole ($j = 1$ triplet, neutral Higgs $q_M(H) = 0$), regular North/South line bundles $g_{NS}^{(-2)} = e^{-2i\phi}$ and $g_{NS}^{(-4)} = e^{-4i\phi}$ have $+1$ cocycles under $\mathrm{CP}_0 = \mathcal{I}\circ C$, $P = R_y(\pi)$, and $P\cdot\mathrm{CP}_0 = R_2\circ C$ (`spinc_antipodal_cocycle_odd_vs_even`), and SymPy verifies both North$\leftrightarrow$South operator transitions and all six $\mathrm{CP}_0, P, P\cdot\mathrm{CP}_0$ Dirac intertwiners on arbitrary symbolic function jets $f(\theta, \phi) = u(\theta, \phi) + i v(\theta, \phi)$.
- **Lifted $S^2$ $SO(3)$ isometry gauge fields:** 7D Einstein–Maxwell Kaluza–Klein reduction mixes the three $S^2$ Killing metric vectors $g_{\mu a} = K_a^I W_\mu^I$ with the $U(1)_M$ $\ell = 1$ harmonics $a_\mu^I = \frac{n}{2} u_\mu^I$, yielding a heavy mixed partner ($m_{V_-}^2 = 2(1+2r)\kappa = 16 k_5^2$ at $r = 1.50$, `so3_isometry_massive_partner_positive`) and three massless 5D $SO(3)$ gauge modes $W = u$ coupling to fermions via $D_\mu = \partial_\mu - i J^I(\frac{1}{4} W_\mu^I + \frac{3}{4} u_\mu^I)$. Explicit IR-face $SO(3)$ metric-frame pinning ($W_\mu^I|_{y=L} = 0$, leaving $U(1)_M$ Neumann and the UV face round) lifts all three zero modes across all 246 passing walls to $m_{1,SO(3)} \in [32.7, 1737]\,\mathrm{TeV}$ (median $164.3\,\mathrm{TeV}$; $41.09\,\mathrm{TeV}$ and $C_{SO(3)} = 3.55 \times 10^{-12}\,\mathrm{GeV}^{-2}$ on `#276`).
- **Complete rank-2 6D + 4D anomaly cancellation (`s2_anti_sm_6d_anomaly_factorized`, `axion_charge_hypercharge_null`):** Adding one opposite-6D-chirality $U(1)_M$-neutral SM spectator set (`anti-SM(q_M = 0)`, every state Lichnerowicz-gapped at $\ge \sqrt{\kappa} \sim M_7$ on $S^2$ with zero 4D massless modes) yields $\mathrm{Grav}^4 = 0$, net 6D $SU(2)_L$ Weyl doublets $= 4 - 4 = 0 \equiv 0 \pmod{12}$ (clearing standalone 6D $\pi_6(SU(2)) = \mathbb{Z}_{12}$ identically without fractional mod-12 obstructions), and collapses the entire 6D anomaly 8-form to the **rank-2** factorized product
$$
24 I_8 = 48\, F_M^2 \bigl(W - 9 Y_2\bigr),
\qquad W \equiv \tfrac{1}{2}\operatorname{tr}_2 F_w^2,\quad Y_2 \equiv (F_Y/6)^2.
$$
One ordinary non-chiral 6D 2-form $B_2$ (zero gravitational anomaly, signature $(1,1)$) with Bianchi identity $d H_3 = F_M^2/(2\pi)^2$ and coupling $\int B_2 \wedge (\operatorname{tr}_2 F_w^2 - \frac{1}{2} F_Y^2)/(2\pi)^2$ cancels $I_8$ completely. Reducing on $S^2$ ($\int_{S^2} F_M/(2\pi) = n = 3$) gives the 4D axion $a = \int_{S^2} B_2$ with charge matrix $Q_a = (-n/(2\pi), 0)$ on $(U(1)_M, U(1)_Y)$: hypercharge $(0, 1)^T$ is an exact null vector (massless photon), while $U(1)_M$ acquires a heavy Stückelberg mass. In 4D per generation ($T_2 = \frac{1}{2}$, all-LH Weyl), $\sum Y q_M^2 = SU(3)^2 M = M^3 = \mathrm{Grav}^2 M = 0$, $SU(2)^2 M = +2$, $Y^2 M = -2$ (contrast P305's $\sum Y q^2 = +2, SU(3)^2 X = +23/2, SU(3)^3 X = -3$).

---

## 4. 7D Catalog, Exact $\ell = 0, 1, 2$ Non-Universal Matching, and Mutation Controls ($r = 1.50$)

Scanning all 1,174 passing P312 walls in the consistent one-sided 7D action at $r = 1.50$ yields **246** walls clearing all 7D curvature, sum-rule, loop, EW, 7D dark-energy, full-spectrum stability, and unified nucleon-matching gates:

| Quantity (246 passing 7D walls, one-sided $r = 1.50$) | Range / Bound | Gate |
|---|---|---|
| DOP853 7D sum-rule relative residual | $\le 1.05 \times 10^{-11}$ | $< 10^{-9}$ |
| Max of all 5 7D sectional curvatures / $M_7^2$ | $\le 0.9906$ | $< 1.0$ |
| 7D $U(1)_M$ monopole loop factor $\epsilon_M(n=3)$ | $\le 9.77 \times 10^{-5}$ | $< 10^{-3}$ |
| Full-interval $E_{\mathrm{full}} > 0$ & $2N\times 2N$ negative modes | `0` negative modes on all 246 walls | `0` |
| Warped scale $\mu_5$ / Wilson-line $f_{7\mathrm{D}}$ | $11.38\text{–}510.1$ / $6.49\text{–}246.9\,\mathrm{TeV}$ | — |
| 7D gauge KK $m_1(\ell=0, 1, 2)$ / lifted $SO(3)$ $m_{1,SO(3)}$ | $33.6\text{–}2184$ / $49.0\text{–}2960$ / $67.0\text{–}3883$ / $32.7\text{–}1737\,\mathrm{TeV}$ | — |
| Cutoff ratios $m_1(\ell=0)/\Lambda_{7,\mathrm{NDA}}^{\mathrm{IR}}$ and $m_1(\ell=0)/M_7^{\mathrm{IR}}$ | $0.273\text{–}0.611$ (246/246 $< 1$) and $1.023\text{–}2.293$ (0/246 $< 1$) | reported |
| Radion $m_{\mathrm{rad}}$ / lowest $B$-modulus $m_B$ ($B$-frac $\ge 0.793$) | $3.67\text{–}387.9$ / $89.0\text{–}5531\,\mathrm{TeV}$ | $> 1\,\mathrm{TeV}$, $> 5\mu_5$ |
| Exact 7D dark match $M_{\mathrm{de}}/k_5$ ($M^2 e^{-4B/3}$, err $\le 6.9\times 10^{-12}$) | $1.284\text{–}3.150$ ($3V_1/V_0 = 2.3\times 10^{-18}$ on #276) | $[0.1, 10]$ |
| Unified 7D nucleon shift $\Delta M_N$ (exact $\ell=0,1,2$ + $SO(3)$ + radion + DGP spin-2) | $0.0005\text{–}0.667\,\mathrm{keV}$ (med $0.034$) | $< 10\,\mathrm{keV}$ |
| Unified 7D nucleon shift $\Delta(m_n - m_p)$ (non-universal $\ell=1,2$ + $G_\mu$) | $0.0007\text{–}0.919\,\mathrm{keV}$ (med $0.047$) | $< 1\,\mathrm{keV}$ |

Max $n - p$ component breakdown across all 246 walls: $\ell = 0$ universal color $0.022\,\mathrm{keV}$, $\ell = 1, 2$ non-universal color + flavor-returning $0.580\,\mathrm{keV}$, $\ell = 0$ EW $0.254\,\mathrm{keV}$, $\ell = 1, 2$ EW + worst-case $G_\mu$ mismatch $0.063\,\mathrm{keV}$, lifted $SO(3)$ isometry vectors $0.0023\,\mathrm{keV}$, radion $5.9 \times 10^{-10}\,\mathrm{keV}$, and UV-DGP spin-2 gravitons $5.2 \times 10^{-12}\,\mathrm{keV}$.

For benchmark **wall `#276`** ($\mu_5 = 14.552\,\mathrm{TeV}$, $f_{7\mathrm{D}} = 7.613\,\mathrm{TeV}$, $I_{\mathrm{bulk}} = 0.49870$, $I_{\mathrm{face}} = 0.49984$), `results.json` exports Euclidean gauge kernels $(\hat\Pi_0, \hat\Pi_1)$ and Wronskian-preserving Iwasawa $SL(2, \mathbb{R})$ Dirac transfer coordinates $(\theta, u, w)$ plus $(r_{10}, r_{01}, \log T_{00}, \log T_{11}, \log(1 - r_{10} r_{01}))$ up to $p/\mu_5 = 25$ (algebraic Wronskian $|\det T - 1| \le 2.2 \times 10^{-16}$; independent Riccati cross-check $\le 2.2 \times 10^{-10}$).

**Mutation controls (`L5_controls_and_scope`, M3–M4 fed directly from `geometry7d.symbolic_identities`):**
- **M1 ($\kappa = 0$ flat torus):** Bulk anisotropic stress leaves $+1.5$ uncancelled positive integral.
- **M2 (In-branch $r = 1.50$, $k_5^2/\kappa = \frac{1}{2} > 0$, flipped IR $B$-slope):** Exposes a genuine physical tachyon inside the $\mathrm{AdS}_5$ branch (`min_eig_E_full = -0.802`, `n_neg = 1`, $\lambda_{\min} = -209.3$).
- **M3 (P305 vs $S^2$ anomalies):** P305 gives $\sum Y q^2 = +2, SU(3)^3 X = -3$; $S^2$ + `anti-SM(q_M = 0)` gives $0$ and $24 I_8 = 48 M_2 (W - 9 Y_2)$.
- **M4 (Even monopole flux $n = 2$):** Canonical Wu–Yang $\mathrm{Spin}^c$ antipodal cocycle flips to $-1$ (testing this lift's square).

---

## 5. Honest Scope and Remaining Open Points

1. **Tower EFT range vs raw $M_7^{\mathrm{IR}}$:** While all 246 passing walls satisfy $K_{\max}/M_7^2 < 1$ and $m_1(\ell=0)/\Lambda_{7,\mathrm{NDA}}^{\mathrm{IR}} \in [0.273, 0.611] < 1$, none has $m_1(\ell=0)$ below the unenhanced raw redshifted Planck scale $M_7^{\mathrm{IR}}$ ($m_1/M_7^{\mathrm{IR}} \in [1.023, 2.293]$). Non-perturbative UV protection near the faces (where $K(x) = (1-x^2)^2$ also lowers the local color cutoff) remains open.
2. **Flavor hierarchy, $\Delta F = 2$ limits, and strong CP:** Unbroken $S^2$ yields a degenerate $j = 1$ triplet; boundary flavor breaking, Yukawa hierarchies, $\Delta F = 2$ bounds on the IR-pinned $SO(3)$ / $\ell = 1, 2$ gauge modes, and two-loop strong-CP suppression belong to Tracks 1–2 (`v060-strong-cp-angle`, `v060-loop-stable-flavor-higgs`).
3. **Electroweak precision:** The catalog EW screen uses P312's brane-Higgs $W, Y, S, T$ cut; a bulk Wilson-line Higgs (Track 2) requires its own EW precision check on the exported 7D kernels.
4. **Dark fermion $\chi$ under the $S^2$ Lichnerowicz gap:** Bosonic dark energy is re-matched directly with the 7D operator $M^2 e^{-4B/3}$, whereas a smooth $q_M = 0$ bulk 7D spinor $\chi$ is Lichnerowicz-gapped at $\ge \sqrt{\kappa} \sim M_7$. Promoting $\chi$ to a bulk 7D zero mode requires primitive monopole flux ($n_0 = 1$, SM $q_M = 3$, dark Dirac pair $q_M = \pm 1$) and a dedicated relic/portal + $U(1)_M$ thermalization study; P312's 5D Majorana relic claim is not silently inherited.
5. **Formal scope:** `formal/Emergence/UnifiedWallSphere.lean` certifies 14 theorem declarations (zero `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`) covering the exact algebraic stationarity `iff`, curvature/branch, mass lower bound, one-sided face matching, completed-square Robin quadratic positivity, Raychaudhuri NEC, direct and reciprocal block-Schur positivity, $SO(3)$ mixed-vector mass, odd/even $\mathrm{Spin}^c$ cocycle, complete rank-2 6D anomaly factorization, 4D anomalies, and hypercharge null vector; the BVP, FEM, Bessel, and Iwasawa numerics remain in `verify_p315.py`.
