# P315 · Unified 7D Wall–Sphere Geometry, Single Handedness, and 3-Generation Monopole Closure

[Verifier](verify_p315.py) · [7D Engine & Benchmarks](geometry7d.py) · [Results](results.json) · [Lean](../../../../formal/Emergence/UnifiedWallSphere.lean)

**Result.** One seven-dimensional warped geometry $M_4 \times [0, L]_y \times S^2$ ($\kappa > 0$) with quantized $U(1)_M$ monopole flux ($n = 3$, or primitive flux $n_0 = 1$ with SM charge $q_M = 3$), [P312](../../../P312-dynamical-gravity-wall/attempts/0001/derivation.md)'s bulk kink scalar, and strictly positive-kinetic six-dimensional face terms ($M_{6,\mathrm{UV}}^4 > 0$ Einstein–Hilbert curvature at the outer face and $c_{\mathrm{IR}} > 0$ gauge kinetic term at the inner face) resolves four structural debts simultaneously:

1. **Tree-level evasion of the 7D anisotropic Einstein obstruction:** Both 7D Einstein gravity and 7D Gauss–Bonnet gravity collapse to exact total derivatives on flat $T^2/\mathbb{Z}_2$ at $H = 0$, closing every flat-torus bulk-only construction without negative tensions or $O(1)$ loop-vs-tree breakdown. Positive 2D curvature ($\kappa > 0$) bypasses this obstruction classically at tree level for all $r \equiv \hat{F}/\kappa > \frac{1}{2}$, with weak $U(1)_M$ coupling ($\epsilon_M(n=3) < 10^{-4}$).
2. **Coupled 2-scalar + metric stability:** On 236 passing 7D backreacted walls embedded from P312's 1,174-wall catalog at $r = 1.50$, the DOP853 7D integrated sum rule holds to $\le 1.0 \times 10^{-11}$ relative error, all five 7D sectional curvatures stay strictly below $M_7^2$ ($\max \le 0.9906$), and the exact self-adjoint $2 \times 2$ coupled Mukhanov–Sasaki stiffness matrix is strictly positive-definite (zero ghosts, zero tachyons, $m_{\mathrm{rad}} \in [3.0, 8.2]\,\mathrm{TeV}$, $m_B \in [94, 185]\,\mathrm{TeV}$ on the five lowest-$f$ benchmark walls) with a nonzero wall-to-$S^2$ radion response.
3. **Single origin of handedness, global $\mathrm{Spin}^c$ CP lift, and photon-massless anomalies:** In 7D Clifford algebra $\Gamma^y = \gamma_5 \otimes \sigma_3$, so one 7D bulk Dirac operator with the [P258](../../../P258-boson-fermion-common-cone/proposal.yaml)/[P259](../../../P259-smooth-wall-gauge-inflow/proposal.yaml) wall kink projects onto a single 6D Weyl chirality, and the $n = 3$ $S^2$ monopole flux produces three chiral 4D generations ($j = 1$ triplet) with a $U(1)_M$-neutral Higgs ($q_M(H) = 0$). Antipodal $\mathrm{CP}_0 = \mathcal{I} \circ C$, $P = R_y(\pi)$, and $P \cdot \mathrm{CP}_0 = R_2 \circ C$ lift globally on both $\mathrm{Spin}^c$ line bundles ($g_{NS}^{(-2)}, g_{NS}^{(-4)}$) with exact Dirac intertwiners and all nine $\ell = 0, 1, 2$ harmonic covariances. Universal $q_M$ eliminates [P305](../../../P305-v040-higgs-axis-selection/attempts/0003/derivation.md)'s hypercharge–Green–Schwarz mixing ($\sum Y q_M^2 = 0$, keeping the photon massless) and 6D cubic color-flux anomaly ($SU(3)^3 M = 0$, requiring no mirror quarks).
4. **Unified 7D low-energy matching without glued torus or strip:** On all 236 passing 7D walls, including all $\ell = 0, 1, 2$ $S^2$ gluon and electroweak KK modes under [P313](../../../P313-qcd-matching/attempts/0001/derivation.md)'s G2b ceilings, the tree-level remainder stays below $0.68\,\mathrm{keV}$ (average nucleon mass, limit $10\,\mathrm{keV}$) and $0.54\,\mathrm{keV}$ ($n-p$, limit $1\,\mathrm{keV}$), eliminating P313's $0.47\,\mathrm{keV}$ glued mixed-tower contribution and super-cutoff $10.8\,\mathrm{PeV}$ torus levels.

---

## 1. Exact 7D Anisotropic Obstruction and Tree-Level $S^2$ Evasion

For the 7D warped metric
$$
ds_7^2 = e^{2A(y)}\bar{g}_{\mu\nu}(x; H)\,dx^\mu dx^\nu + dy^2 + e^{2B(y)}\hat{g}_{ab}(z; \kappa)\,dz^a dz^b,
\qquad w \equiv e^{4A + 2B},
$$
with 4D Hubble rate $H$ and 2D constant Gaussian curvature $\kappa$, exact SymPy calculation (`geometry7d.symbolic_identities`) verifies:
$$
G^\theta{}_\theta - G^\mu{}_\mu
= \frac{\bigl[w(A' - B')\bigr]'}{w} - 3 H^2 e^{-2A} + \kappa e^{-2B}
= \frac{T^\theta{}_\theta - T^\mu{}_\mu}{M_7^5},
$$
and for 7D Lovelock–Gauss–Bonnet gravity $H^M{}_N$ (benchmarked on pure $\mathrm{AdS}_7$ to exact $-180 k^4$):
$$
w\bigl(H^\theta{}_\theta - H^\mu{}_\mu\bigr)\Big|_{H=0,\kappa=0}
= \frac{d}{dy}\Bigl[-12\,w\,(A' - B')(A' + B')A'\Bigr].
$$
On a doubled flat interval $S^1/\mathbb{Z}_2$ with $H = \kappa = 0$, both Einstein and Gauss–Bonnet anisotropies integrate to zero. Because every positive-kinetic bulk field—the kink scalar $\phi(y)$ ($0$), magnetic flux $F_{56}$ ($+B_0^2 e^{-4B}$), 4-form ($+f_4^2$), 3-form ($+h_3^2$), winding scalar ($+\frac{1}{2}(\partial_a\chi)^2$), $\Lambda_7$ ($0$), isotropic 6-branes ($0$), and positive fixed-point 4-branes ($+\tau_4$)—has $T^\theta{}_\theta - T^\mu{}_\mu \ge 0$, flat-torus stabilization cannot succeed classically without negative tensions or $O(1)$ loop corrections.

Setting $\kappa > 0$ ($S^2$) balances magnetic flux classically. Reducing $ds_7^2 = e^{-4B/3} ds_5^2 + e^{2B} g_{S^2}(\kappa)$ to 5D Einstein frame ($M_5^3 = M_7^5 \mathrm{Vol}(S^2) = 1$) gives exact diagonal positive-definite kinetic terms $-\frac{b}{2}(\partial x)^2 - \frac{5}{3}(\partial B)^2$ and
$$
V_5(x, B) = e^{-4B/3}\bigl(\Lambda_7 + \Delta U(x)\bigr) - \kappa e^{-10B/3} + \hat{F} e^{-16B/3},
\qquad \Delta U(x) \equiv U_{\mathrm{P312}}(x) + 6,
$$
where $r \equiv \hat{F}/\kappa > \frac{1}{2}$ fixes $\Lambda_7 = (\frac{5}{2} - 4r)\kappa$ and $k_5^2 = \frac{1}{4}\kappa(2r - 1) > 0$. At $x = -1, B = 0$:
$$
\frac{m_B^2}{k_5^2} = \frac{8(16r - 5)}{5(2r - 1)} > \frac{64}{5} \qquad \forall\, r > \frac{1}{2},
$$
recovering the exact flat-torus limit $64/5$ as $r \to \infty$ (proved in Lean as `b_modulus_mass_gt_flat_torus_limit`).

On the UV and IR 6-branes, covariant positive-kinetic terms $S_{\mathrm{UV}} \supset \int \sqrt{-g_6}\,\frac{M_{6,\mathrm{UV}}^4}{2} R_6$ and $S_{\mathrm{IR}} \supset -\int \sqrt{-g_6}\,\frac{c_{\mathrm{IR}}}{4 g_7^2} F_{ab} F^{ab}$ reduce to
$$
V_{\mathrm{UV}}(B) = t_{\mathrm{UV}} e^{-2B/3} - m_{6,\mathrm{UV}}\kappa e^{-8B/3},
\qquad
V_{\mathrm{IR}}(B) = t_{\mathrm{IR}} e^{-2B/3} + c_{\mathrm{IR}}\hat{F} e^{-14B/3},
$$
with exact $B = 0$ matching $m_{6,\mathrm{UV}} k_5 = r - \frac{1}{2} > 0$ and $0 < c_{\mathrm{IR}} k_5 = \frac{2r - 1}{4r} < \frac{1}{2}$ (`uv_face_dgp_positive`, `ir_face_gauge_kinetic_bounds`). The UV 6D Einstein–Hilbert term adds $+m_{6,\mathrm{UV}} e^{2B_{\mathrm{UV}}/3} M_5^3 > 0$ to $M_{\mathrm{red}}^2$.

---

## 2. Exact Coupled 2-Scalar Stability and Closed-Form Benchmarks

In 5D Einstein frame, the Raychaudhuri equation $A_5'' = -\frac{1}{3}(b x'^2 + \frac{10}{3} B'^2) \le 0$ (`raychaudhuri_nec`) enforces the Null Energy Condition everywhere. On pure $\mathrm{AdS}_5 \times S^2$, the Robin boundary slopes for $\delta B$ are $s_{\mathrm{UV}} = -\frac{8}{5}$ and $s_{\mathrm{IR}} = -\frac{14}{5}$. Because $\nu = \sqrt{4 + m_B^2/k_5^2} > \sqrt{84/5} > \frac{18}{5}$ for every $r > \frac{1}{2}$, both tachyon-free inequalities $2 - \nu < s_{\mathrm{UV}}$ and $s_{\mathrm{IR}} < 2 + \nu$ hold unconditionally (`robin_bc_tachyon_free`).

On the full backreacted $(x(y), B(y))$ background, SymPy verifies the exact gauge-invariant 2-scalar Mukhanov–Sasaki system with coupling coefficient $c_{\mathrm{ms}} = +\frac{2}{3}$ and exact algebraic symmetry of the stiff-$x$, dynamical-$B$ boundary matrices (`mukhanov_sasaki_bc_symmetric`). Three closed-form absolute benchmarks pass before production runs:

| Benchmark | Relative error | Verification |
|---|---|---|
| Pure $\mathrm{AdS}_5$ Euclidean gauge Bessel ($p/\mu \in [0.01, 12]$) | $2.11 \times 10^{-12}$ | `DOP853`, `rtol=1e-12` |
| Pure $\mathrm{AdS}_5$ Euclidean Dirac Bessel ($c=0.3, p/\mu \in [0.01, 12]$) | $1.64 \times 10^{-11}$ | `DOP853`, `rtol=1e-12` |
| 1-scalar Mukhanov–Sasaki FEM vs P312 `wall.lowest` (wall #928) | $7.22 \times 10^{-3}$ ($N=301$) $\to 1.81 \times 10^{-3}$ ($N=601$) | $O(h^2)$ ratio `3.985` |

On the five lowest-$f$ passing 7D benchmark walls (`#276, #470, #423, #815, #1165` at $r = 1.50$), boundary self-adjointness holds to $\le 2.8 \times 10^{-17}$, the coupled stiffness matrix is strictly positive-definite ($\lambda_{\min}(K) \in [7.9, 9.3] \times 10^{-5} > 0$), $m_{\mathrm{rad}} \in [3.01, 8.20]\,\mathrm{TeV}$, $m_B \in [94.1, 184.6]\,\mathrm{TeV}$ ($7.1\text{–}8.2\,\mu_5$), and the radion eigenvector carries a nonzero geometric $S^2$ response $\delta B / F_{\mathrm{IR}} \in [-4.5 \times 10^{-4}, -5.7 \times 10^{-5}]$ while staying far beyond short-range gravity bounds ($m_{\mathrm{rad}}^{-1} < 10^{-19}\,\mathrm{m}$).

---

## 3. Single Handedness, Global $\mathrm{Spin}^c$ CP Lift, and Anomaly Cancellation

In 7D mostly-plus signature, explicit $8 \times 8$ Gamma matrices verify $\Gamma^y = \gamma_5 \otimes \sigma_3$—identical to 6D Weyl chirality—commuting with the 2D rotation operator. One 7D bulk Dirac operator with kink mass $M_\psi(y)$ selects $\Gamma^y = +1$ for $(Q_L, L_L)$ and $\Gamma^y = -1$ for $(u_R, d_R, e_R, \nu_R)$. Quantized $U(1)_M$ monopole flux $n = 3$ on $S^2$ (universal $q_M = +1$, or primitive flux $n_0 = 1$ with SM $q_M = 3$) then produces three chiral 4D generations ($j = 1$ $SO(3)$ triplet) with a neutral Higgs ($q_M(H) = 0$).

- **Global Wu–Yang $\mathrm{Spin}^c$ lift:** Regular North/South patch potentials $A_{\mathrm{tot}}^{N} = -(1-\cos\theta)\,d\phi$ and $A_{\mathrm{tot}}^{S} = +(1+\cos\theta)\,d\phi$ have transition function $g_{NS}^{(-2)}(\phi) = e^{-2i\phi}$ (and complementary chirality line $g_{NS}^{(-4)}(\phi) = e^{-4i\phi}$). Under $\mathrm{CP}_0 = \mathcal{I} \circ C$, $P = R_y(\pi)$, and $P \cdot \mathrm{CP}_0 = R_2 \circ C$, all six cocycle ratios equal $+1$ strictly for odd $n = 2k+1$ (`spinc_antipodal_cocycle_odd_vs_even`), the off-diagonal 2D Dirac operators $D_{+-}, D_{-+}$ intertwine to exact zero residual with Clifford actions $(I_2, \sigma_3, \sigma_3)$, and all nine $\ell = 0, 1, 2$ spherical-harmonic coupling matrices obey exact covariance in the Cartesian triplet basis $u = (e_2, -e_1, i e_3)$.
- **Anomalies (`s2_universal_4d_anomalies`, `p305_vs_s2_anomaly_separation`):**
  - **6D irreducible bulk:** $\mathrm{Grav}^4 = 0$, $SU(3)_c^3 U(1)_M = 0$ (contrast P305's $-3$).
  - **4D per generation ($T_2 = \frac{1}{2}$):** $\sum Y q_M^2 = 0$ (contrast P305's $+2$), $SU(3)_c^2 U(1)_M = 0$, $U(1)_M^3 = 0$, $\mathrm{Grav}^2 U(1)_M = 0$, $SU(2)_L^2 U(1)_M = +2$, $U(1)_Y^2 U(1)_M = -2$. A single Green–Schwarz 2-form $B_2$ shifting only under $U(1)_M$ cancels $SU(2)_L^2 M$ and $Y^2 M$ and gives $U(1)_M$ a heavy Stückelberg mass while keeping $U(1)_Y$ (and the photon) unmixed and massless. (Note: $\sum Y q_M^2 = 0$ is necessary for photon decoupling; full axion charge-matrix orthogonality remains an explicit condition in any UV Green–Schwarz completion.)
  - **Global $SU(2)$ anomalies:** In 4D, $4$ doublets per generation ($12$ total) is even ($\pi_4(SU(2)) = \mathbb{Z}_2$ satisfied). Because the IR face carries $4 \not\equiv 0 \pmod 6$ standalone 6D Weyl doublets, clearing standalone 6D $\pi_6(SU(2)) = \mathbb{Z}_{12}$ requires adding two $U(1)_M$-neutral ($q_M = 0, Y = 0$) 6D Weyl $SU(2)_L$ doublets at $\Gamma^y = +1$ plus four neutral singlets at $\Gamma^y = -1$ (giving $N_+ - N_- = 6 \equiv 0 \pmod 6$ and $\mathrm{Grav}^4 = 0$). By Lichnerowicz's theorem on positively curved $S^2$, all $q_M = 0$ bulk spinors are gapped at $\lambda \ge \sqrt{\kappa} \sim M_7$ with zero 4D massless modes. If an IR face preserves genuine $SO(4)$ rather than $\mathrm{Spin}(4) \subset \mathrm{Spin}(5)$, a $(2, 2)$ bidoublet contributes $+2$ to both $SU(2)_L$ and $SU(2)_R$ with $Y = \pm \frac{1}{2}$, requiring explicit mixed/GS tracking.

---

## 4. 7D Wall Catalog, Unified Matching, and Mutation Controls ($r = 1.50$)

Scanning all 1,174 passing P312 walls in 7D at $r = 1.50$ ($\kappa = 2 k_5^2$, $\hat{F} = 3 k_5^2$, $\Lambda_7 = -7 k_5^2$, $m_{6,\mathrm{UV}} = 1$, $c_{\mathrm{IR}} = t_{\mathrm{IR}}/3$) yields **236** walls simultaneously clearing all 7D cuts:

| Quantity (236 passing 7D walls, $r = 1.50$) | Range / Bound | Gate |
|---|---|---|
| DOP853 7D anisotropic sum-rule rel. residual | $\le 1.00 \times 10^{-11}$ | $< 10^{-9}$ |
| Max of all 5 7D sectional curvatures / $M_7^2$ | $\le 0.9906$ | $< 1.0$ |
| 7D $U(1)_M$ monopole loop factor $\epsilon_M(n=3)$ | $\le 9.77 \times 10^{-5}$ | $< 10^{-3}$ |
| Warped scale $\mu_5$ / Wilson-line $f_{7\mathrm{D}}$ | $11.80\text{–}411.1\,\mathrm{TeV}$ / $6.20\text{–}198.7\,\mathrm{TeV}$ | — |
| 7D gauge KK modes $m_1(\ell=0, 1, 2)$ | $35.9\text{–}1760$ / $52.3\text{–}2385$ / $71.2\text{–}3128\,\mathrm{TeV}$ | — |
| Bosonic dark-energy swap mass $M_{\mathrm{de}}/k_5$ | $1.407\text{–}3.349$ | $[0.1, 10]$ |
| Unified 7D nucleon shift $\Delta M_N$ (G2b, $\ell=0,1,2$) | $0.0007\text{–}0.678\,\mathrm{keV}$ (med $0.046$) | $< 10\,\mathrm{keV}$ |
| Unified 7D nucleon shift $\Delta(m_n - m_p)$ (G2b, $\ell=0,1,2$) | $0.0006\text{–}0.533\,\mathrm{keV}$ (med $0.038$) | $< 1\,\mathrm{keV}$ |

The lowest-$f$ passing 7D benchmark wall is **wall `#276`** ($\mu_5 = 11.879\,\mathrm{TeV}$, $\mu_5 L = 0.8565$, $f_{7\mathrm{D}} = 6.204\,\mathrm{TeV}$, $k_5 I_+ = 16.835$, $\mu_5^2 I_- / k_5 = 1.0220$, $m_{\mathrm{rad}} = 8.200\,\mathrm{TeV}$, $m_B = 96.86\,\mathrm{TeV}$); its exact Euclidean gauge $(\hat\Pi_0, \hat\Pi_1)$ and Dirac transfer kernels are exported in `results.json` for Track 2.

**Mutation controls (`L5_controls_and_scope`):**
- **M1 ($\kappa = 0$ flat torus):** Bulk anisotropic stress leaves $+1.5$ uncancelled positive integral.
- **M2 ($r = 0.25 < \frac{5}{16}$):** Bulk $B$-modulus curvature flips negative ($V_5''(0)/\kappa = -\frac{4}{3} < 0$, tachyonic; `subcritical_r_tachyonic`).
- **M3 (P305 fluxes vs universal $S^2$):** $(5, 6, 7, 6, 6)$ gives $\sum Y q^2 = +2$ and $SU(3)^3 X = -3$, versus $0$ and $0$ on $S^2$.
- **M4 (Even monopole flux $n = 2$):** Global $\mathrm{Spin}^c$ antipodal cocycle flips to $-1$.

---

## 5. Honest Scope and Remaining Open Points

1. **Flavor hierarchy:** On an unbroken round $S^2$, the three zero modes form a degenerate $SO(3)$ triplet. Hierarchical quark/lepton masses, CKM mixing, and loop-stable Higgs/strong-CP protection are not derived here; they belong to boundary flavor breaking on this shared 7D wall (Track 2, `v060-loop-stable-flavor-higgs`) and strong-CP completion (`v060-strong-cp-angle`).
2. **Electroweak precision:** The EW cut applied across the 236 walls uses P312's brane-Higgs $W, Y, S, T$ screen; a bulk Wilson-line Higgs (Track 2) requires its own EW precision evaluation on the exported 7D kernels.
3. **Dark fermion $\chi$ under the $S^2$ Lichnerowicz gap:** P312's bosonic dark-energy scalar quartet survives as an $\ell = 0$ zero mode on $S^2$, whereas a smooth bulk 7D spinor $\chi$ with $q_M = 0$ is gapped at $\ge \sqrt{\kappa} \sim M_7$. Promoting $\chi$ to a bulk 7D zero mode requires primitive monopole flux ($n_0 = 1$, SM $q_M = 3$, dark Dirac pair $q_M = \pm 1 \implies j = 0$ singlets) and a dedicated Dirac/portal relic calculation (including checking $U(1)_M$ exchange thermalization limits); P312's 5D Majorana relic claim is not silently inherited here.
4. **Local color cutoff:** As inherited from P312, the gauge kinetic factor $K(x) = (1 - x^2)^2$ lowers the local 5D/7D color cutoff near the faces; non-perturbative UV protection across the wall remains open.
5. **Formal scope:** `formal/Emergence/UnifiedWallSphere.lean` certifies 13 source theorems (29 compiler-audited declarations) covering the exact algebraic stationarity, curvature, mass lower bound, positive face couplings, Robin-BC tachyon freedom, Raychaudhuri NEC, Mukhanov–Sasaki boundary self-adjointness, odd-$n$ $\mathrm{Spin}^c$ cocycle, and anomaly cancellation identities; the BVP, FEM, and Bessel numerics remain in `verify_p315.py`.
