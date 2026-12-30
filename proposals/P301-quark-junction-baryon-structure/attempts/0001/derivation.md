# P301 (Wave 5B): Quark CS-Junction & Y-Geometry (`row-12-quarks`) and Exact $20\times 20$ Unitary Baryon Intertwiner, Signed $d$-Flavor Density & Fixed-$I_3 = 1/2$ Stability (`row-13-baryons-bound-state`)

**Background:** `P282` NEC-exact UV-capped 6D $\mathrm{AdS}_6$ stereoma ($r_{\mathrm{UV}} = 10$, $S = 2.579843$, $a(s) = \cosh^{2/5}(5s/2)$, $U = 413.2464\text{ MeV}$, $g_\omega = 8.688335$, $f_\pi = 92.4\text{ MeV}$, $m_\pi = 139.57\text{ MeV}$, $m_V = 775.26\text{ MeV}$) and `P298` KSRF-II resolution ($\kappa_{4,\mathrm{new}} = 0.0289952565$, $\Delta - N = 307.66\text{ MeV}$, $g_A = 0.952327$).
**Audit scope:** Implements and independently audits Marvin entries `1693`–`1695`, `1700`, `1702`–`1704`.

---

## Epistemic Discipline & Scope Boundary

Two structural distinctions are enforced throughout this derivation:
1. **Minimal string completion (`a_J` Gauss law) is an explicit UV structural hypothesis**, *not* logically entailed by pure 5D Yang–Mills alone. Where introduced, the junction $U(1)_J$ worldvolume coupling **replaces** the bulk central charge rather than adding $+3$ on top of it, enforcing $N_w - N_{\bar{w}} = N_c B$.
2. **The exact $20\times 20$ unitary map $\mathrm{Sym}^3(2_f \otimes 2_s) \xrightarrow{\sim} \mathcal{H}_{1/2} \oplus \mathcal{H}_{3/2} \subset L^2(SU(2))$ is a representation-theoretic isomorphism of collective spin–isospin quantum numbers**, *not* observation of three spatially localized positive constituent quark blobs. The local signed $d$-flavor density explicitly falsifies three non-negative density blobs by turning strictly negative in the outer pion cloud.

---

## 1. Row 12 (`row-12-quarks`): CS $N_c B = 3$ Junction, $\mathbb{Z}_3$ Triality-Charge Quantization & Exact Y-Junction Geometry

### 1.1 Chern–Simons Central Charge, Invariance Under `P298`, Anomaly Cancellation & $\mathbb{Z}_3$ Closure (`entry_1693`)

On `P282`, varying the 5D Chern–Simons term with respect to the quark-number gauge field $A_q$ yields the exact topological current
$$\frac{\delta S_{\mathrm{CS}}}{\delta A_q} = \frac{N_c}{8\pi^2} \operatorname{tr}(F \wedge F), \qquad Q_q = \int d^3x\,ds\,\frac{\delta S_{\mathrm{CS}}}{\delta A_{q,0}} = N_c B \int_0^1 6h(1-h)\,dh = N_c B = 3 \quad (N_c = 3, B = 1).$$
Because `P298`'s gauge-covariant tangential curvature shift $F_{\mu\nu} \to \mathcal{F}_{\mu\nu} = F_{\mu\nu} + i a^2 c(s)[F_{\mu s}, F_{\nu s}]$ modifies only the 4D Yang–Mills square $\operatorname{tr}(\mathcal{F}_{\mu\nu}^2)$ and leaves the topological CS 5-form untouched, $Q_q = N_c B = 3$ is **strictly invariant**.

Under the **minimal string completion hypothesis** (introducing a junction gauge field $a_J$ whose Gauss law $N_w - N_{\bar{w}} = N_c B$ replaces the bulk central charge), each fundamental string endpoint carries baryon number $B_q = 1/N_c = 1/3$. Requiring cancellation of the one-generation $SU(2)_L^2 U(1)_Y$ mixed anomaly $N_c Y_Q + Y_L = 0$ with $Y_L = -1/2$ fixes
$$Y_Q = \frac{1}{2 N_c} = \frac{1}{6}, \qquad Q = T_3 + \frac{N_q}{2 N_c} \implies Q_u = +\frac{2}{3}, \quad Q_d = -\frac{1}{3}.$$
With $Y_{u_R} = Y_Q + \frac{1}{2}$, $Y_{d_R} = Y_Q - \frac{1}{2}$, $Y_{e_R} = -1$, SymPy and Lean 4 (`sm_one_generation_anomaly_cancellation`) verify that **all four** gauge and gravitational anomalies ($SU(2)_L^2 U(1)_Y$, $SU(3)_c^2 U(1)_Y$, gravitational $\operatorname{tr} Y$, and cubic $U(1)_Y^3$) vanish identically for general $N_c \neq 0$.

- **Even-$N_c$ Witten $SU(2)_L$ global anomaly control:** One generation contains $N_W = N_c + 1$ left-handed $SU(2)_L$ Weyl doublets. Witten's global anomaly requires $2 \mid (N_c + 1) \iff N_c$ odd (`witten_su2_global_anomaly_parity`): $N_c = 3$ ($N_W = 4$, fermionic baryons) passes, whereas even-$N_c$ controls $N_c = 2$ ($N_W = 3$) and $N_c = 4$ ($N_W = 5$) are **globally anomalous** (and produce bosonic baryons).
- **Exact $(SU(3)_c \times U(1)_{3Q})/\mathbb{Z}_3$ triality-charge quantization:** Assigning triality $t(q) = +1$, $t(\bar{q}) = 2 \pmod 3$ and rescaled charge $k = 3Q$ ($k_u = +2, k_d = -1, k_{\bar{u}} = -2, k_{\bar{d}} = +1$), every elementary state satisfies $t + 3Q \equiv 0 \pmod 3$. Consequently:
  - Every color-singlet $q\bar{q}$ meson ($u\bar{u}, u\bar{d}, d\bar{u}, d\bar{d}$) has $t \equiv 0$ and integer $Q \in \{0, +1, -1\}$ (`z3_triality_charge_closure_qqbar`).
  - Every color-singlet $qqq$ baryon ($uuu, uud, udd, ddd$) has $t \equiv 0$ and integer $Q \in \{+2, +1, 0, -1\}$ (`z3_triality_charge_closure_qqq`).
  - **Exposing wrong-triality control:** Any $qq$ diquark ($uu, ud, dd$) has $t \equiv 2 \not\equiv 0 \pmod 3$ and fractional charge $Q \in \{+4/3, +1/3, -2/3\} \notin \mathbb{Z}$, failing $\mathbb{Z}_3$ closure (`z3_diquark_fails_closure`) and requiring unscreened triality flux.

### 1.2 Exact 3-Body Y-Junction Steiner Law, Out-of-Tip $\sqrt{5} U$ Gap & Finite-Arm Modes (`entry_1694`)

For three quark endpoints $P_1, P_2, P_3 \in \mathbb{R}^2$ (side lengths $a, b, c$, area $A$), minimizing the three-arm Y-junction length $L(X) = \sum_{i=1}^3 |X - P_i|$ gives the exact Fermat–Torricelli piecewise law:
$$L_Y = \begin{cases} \sqrt{\frac{1}{2}\left(a^2 + b^2 + c^2 + 4\sqrt{3}\,A\right)}, & \max(\theta_1,\theta_2,\theta_3) < 120^\circ, \\ \text{sum of the two edges adjacent to the obtuse vertex}, & \max(\theta_1,\theta_2,\theta_3) \ge 120^\circ. \end{cases}$$
For isosceles triangles with unit legs $b = c = 1$ and apex angle $\theta$:
$$L_Y(\theta) = \begin{cases} \cos(\theta/2) + \sqrt{3}\sin(\theta/2) = 2\sin(\theta/2 + \pi/6), & 0 < \theta < 120^\circ, \\ 2, & 120^\circ \le \theta < 180^\circ. \end{cases}$$
- **Angle sweep (`verify_p301.py`):** Numerical 2D minimization across $\theta \in [30^\circ, 160^\circ]$ matches the exact piecewise law to **`2.22e-16`**, with the junction-to-apex distance decreasing monotonically to $0$ at $\theta = 120^\circ$ where $L_Y$ switches continuously ($C^1$, discontinuous second derivative) to the two-edge V-junction $L_Y \equiv 2$.
- **Equilateral comparison ($\theta = 60^\circ$, side $R$):** $L_Y / R = \sqrt{3} = 1.732051$, strictly distinguishing Y-junction confinement from naive half-tension $\Delta$-law ($\frac{3}{2} R$, ratio $2/\sqrt{3} = 1.1547$) and full-tension $\Delta$-law ($3 R$, ratio $1/\sqrt{3} = 0.5774$).
- **Out-of-tip transverse string mass gap on `P282`:** Expanding `P282`'s exact warp factor $a(Us)^2 = \cosh^{4/5}(5Us/2) = 1 + \frac{5}{2} U^2 s^2 + \frac{25}{48} U^4 s^4 + \cdots$ inside the Nambu–Goto action $\mathcal{L}_{\mathrm{NG}} = -T_s \sqrt{-\det h}$ gives
  $$\sqrt{-\det h} = 1 + \frac{1}{2}(y_x^2 - y_t^2) + \frac{1}{2}(s_x^2 - s_t^2 + 5 U^2 s^2) + O(\text{quartic}).$$
  Thus in-plane transverse modes $y_\perp$ are **gapless** ($m_y = 0$) on an infinite arm, while the out-of-tip radial mode $s$ acquires the exact mass gap
  $$m_s = \sqrt{5}\,U = 924.047\text{ MeV} \approx 924.05\text{ MeV}.$$
  **Exposing unwarped control ($a \equiv 1$):** Drops $m_s \to 0$ identically while preserving the Euclidean Y-junction length $L_Y$.
- **Finite-arm ($l$) massless-junction eigenmodes:** On a 3-arm star graph with Dirichlet ends $u_i(l) = 0$, continuity $u_i(0) = u_0$, and massless-junction force balance $\sum_{i=1}^3 u_i'(0) = 0$, the spectrum splits into one symmetric branch $k_n^{\mathrm{sym}} = (n + \frac{1}{2})\pi/l$ ($n \ge 0$) and two degenerate antisymmetric branches $k_n^{\mathrm{anti}} = n\pi/l$ ($n \ge 1$). Richardson-extrapolated finite-element eigenvalues on the 3-arm star graph match $[0.5, 1.0, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0]\,\pi/l$ to max error **`2.36e-7`**.

---

## 2. Row 13 (`row-13-baryons-bound-state`): $20\times 20$ Intertwiner, Signed $d$-Flavor Density & Fixed-$I_3 = 1/2$ Stability

### 2.1 Exact $20\times 20$ Unitary $\mathrm{Sym}^3(2_f \otimes 2_s) \to L^2(SU(2))$ Intertwiner & $4/5$ Discriminator (`entries 1695, 1700`)

Arranging the four spin–flavor variables $(a,b,c,d) = (u\uparrow, u\downarrow, d\uparrow, d\downarrow)$ into the $2\times 2$ matrix $W = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$ and restricting to $W = A\epsilon \in SU(2)$ (where $\epsilon = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}$ so $P = ad - bc = \det W = 1$ on $SU(2)$), all 20 orthonormal Fock states of $\mathrm{Sym}^3(2_f \otimes 2_s)$ split into $4$ nucleon states ($I = J = 1/2$, proportional to $P W$) and $16$ $\Delta$ states ($I = J = 3/2$).

Evaluating all 20 states on $SU(2)$ using exact $10\times 12\times 12$ Euler Gauss–Legendre Haar quadrature (`verify_p301.py`):
- **Raw $L^2(SU(2))$ norms:** Exact `1/6` on all 4 $N$ states (max err `8.33e-17`) and exact `1/24` on all 16 $\Delta$ states (max err `2.08e-17`).
- **Unitary Gram matrix:** Rescaling by $(\sqrt{6}, \sqrt{24})$ yields $\|G - I_{20}\|_{\max} = \mathbf{1.55\times 10^{-15}}$.
- **Fermionic spin–statistics:** Under $A \to -A$, every one of the 20 states picks up exact $-1$ (max err `0.00e+00`).
- **Exact $4/5$ additive-vs-collective axial $N \to \Delta$ discriminator:**
  - Additive one-body $G_{33} = \sum_{k=1}^3 \tau_3^{(k)}\sigma_3^{(k)}$: $\langle p\uparrow|G_{33}|p\uparrow\rangle = 5/3$, $|\langle \Delta^+\uparrow|G_{33}|p\uparrow\rangle| = 4\sqrt{2}/3$.
  - Collective rotor $-D_{33}(A) = |z_2|^2 - |z_1|^2$: $\langle p\uparrow|-D_{33}|p\uparrow\rangle = 1/3$, $|\langle \Delta^+\uparrow|-D_{33}|p\uparrow\rangle| = \sqrt{2}/3$.
  - At fixed diagonal `P298` $g_A = 0.952327$, the predicted transition coupling is **`1.07744`** (additive) vs **`1.34679`** (collective rotor) — an exact **`4/5 = 0.800000`** discriminator.
  - Across **all $20\times 20 = 400$ matrix elements**, the projector-completed operator $G_{\mathrm{eff}} = G_{\mathrm{add}} + \frac{1}{4}(P_\Delta G_{\mathrm{add}} P_N + P_N G_{\mathrm{add}} P_\Delta)$ with $P_\Delta = (J^2 - 3/4)/3$ equals $5(-D_{33})$ to **`2.89e-15`**!

### 2.2 Signed Local $d$-Flavor Density Test (`entry_1703`)

Using `P283`'s exact toroidal **source** weight $w_{\mathrm{src}}(r) = -\frac{4 g_\omega}{3\pi} \psi(r) F'(r) \sin^2 F(r)$ (not energy density), we form the radial baryon density $b(r) = 4\pi r^2 B^0(r)$, full isovector charge density $i(r) = (4\pi r^2 \lambda_{\pi+E_4} + w_{\mathrm{src}})/\Lambda_{\mathrm{tot}}$, and signed local proton flavor densities
$$u(r) = \frac{3 b(r) + i(r)}{2}, \qquad d(r) = \frac{3 b(r) - i(r)}{2}, \qquad \int_0^\infty u(r)\,dr = 2, \quad \int_0^\infty d(r)\,dr = 1.$$
Because $b(r) \sim e^{-3 m_\pi r}$ decays strictly faster than $i(r) \sim e^{-2 m_\pi r}$, $d(r)$ necessarily crosses zero at a finite radius $r_0$ and remains **strictly negative** for all $r > r_0$:

| Model | $\kappa_4$ | $r_0$ (fm) | $N_{d,-} = \frac{1}{2}\int\max(i-3b,0)\,dr$ | $r_p$ (fm) | $\langle r_n^2\rangle$ ($\mathrm{fm}^2$) | $\langle r_d^2\rangle = r_p^2 + 2\langle r_n^2\rangle$ ($\mathrm{fm}^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P282` (minimal)** | `0.018927` | **`0.8868`** | **`0.07179`** | `0.6961` | `-0.24761` | **`-0.01073`** ($< 0$!) |
| **`P298` (shifted)** | `0.028995` | **`0.9515`** | **`0.06504`** | `0.7233` | `-0.25567` | **`+0.01183`** (near-zero core/tail cancellation) |

On `P282` even the global second moment $\langle r_d^2\rangle = -0.01073\text{ fm}^2$ is strictly negative (impossible for any non-negative density!); on `P298`, the wider core lifts the global moment slightly to $+0.01183\text{ fm}^2$ (just $2.3\%$ of $r_p^2 = 0.523\text{ fm}^2$), while $d(r)$ still turns strictly negative for all $r > 0.9515\text{ fm}$ with $N_{d,-} = 0.06504 > 0$. Both models prove three net topological ends plus a polarized pion-cloud sea, **not** three positive density blobs.

### 2.3 Fixed-Charge $q = |I_3| = 1/2$ Variational Ceiling, Proper Fixed-$q$ Hessian & Unforced Real-Time Symplectic Stability (`entry_1702`)

1. **Continuum 1D ceiling & finite escape inequality (`P298`):** With $f_\pi \Lambda_0 = 0.45050$ ($\Delta - N = 307.66\text{ MeV}$), the static-seed upper bound gives $\Omega_q \le \Omega_0 = q/\Lambda_0 = 102.55\text{ MeV} < m_\pi = 139.57\text{ MeV}$, implying charged-pion decay gap $\sqrt{m_\pi^2 - \Omega_q^2} \ge 94.67\text{ MeV}$ (decay length $\le 2.084\text{ fm}$). For all $0 < \delta \le 1/2$, the finite escape inequality $E(q) - E(q-\delta) \le \frac{q^2 - (q-\delta)^2}{2\Lambda_0} < m_\pi \delta$ holds with large positive margins (`+2.11` to `+44.15 MeV`).
2. **Exact 2-profile axisymmetric relaxation with toroidal $\vec{\omega}$:** Using the singularity-free exponential-map axisymmetric representation $\vec{n}(r,\theta,t) = (\cos W, \operatorname{sinc}(W) u_\perp(r,t)\sin\theta, \operatorname{sinc}(W) u_3(r,t)\cos\theta)$ with $W = \sqrt{u_\perp^2\sin^2\theta + u_3^2\cos^2\theta}$, 6-point Gauss–Legendre angular quadrature, and exact coupled $\ell = 0,2$ ($w_0$) and $\ell = 1,3$ (toroidal $\omega_\varphi$) elliptic solves ($R_{\max} = 8.4/f_\pi$, $N_r = 105$):
   - Static $q = 0$: $B = 0.99956$, $E_0 = 1497.68\text{ MeV}$, $f_\pi \Lambda_0 = 0.45169$ ($\Lambda_\pi = 0.38355, \Lambda_{\mathrm{tor}} = 0.06815$), exact spherical symmetry $\max|u_\perp - u_3| < 10^{-6}$.
   - Relaxed $q = 1/2$ ($\phi_q$): $B = 0.99966$, $E_0[\phi_q] = 1498.60 > E_0[\phi_0]$, **$f_\pi \Lambda_q = 0.48618 > f_\pi \Lambda_0 = 0.45169$**, **$\Omega_q = 95.03\text{ MeV} < \Omega_0 = 102.28\text{ MeV} < m_\pi$**, and **$E_q[\phi_q] = 1522.35 < E_q[\phi_0] = 1523.25\text{ MeV}$** (`-0.901 MeV` lowering).
   - **Far-field Yukawa tail slopes ($r \in [3.0, 5.4]/f_\pi$):** Charged pion $u_\perp$ measures **`102.33 MeV`** vs exact $\sqrt{m_\pi^2 - \Omega_q^2} = 102.22\text{ MeV}$ (**`0.102%` error**, decay length `1.928 fm`); neutral pion $u_3$ measures **`139.76 MeV`** vs exact $m_\pi = 139.57\text{ MeV}$ (**`0.134%` error**).
3. **Proper fixed-$q$ radial+axial Hessian:** Directly computing $H_q = \nabla^2 E_q$ and $H_\Omega = \nabla^2(E_0 - \frac{1}{2}\Omega^2 \Lambda)$ confirms the exact rank-1 Legendre identity $H_q = H_\Omega + \frac{\Omega^2}{\Lambda}\nabla\Lambda \otimes \nabla\Lambda$ to relative error **`1.61e-13`**. All physical normal-mode frequencies are strictly positive, starting at $\omega_{q,\min} = \mathbf{113.78\text{ MeV}} > \omega_{\Omega,\min} = 113.53\text{ MeV} > \sqrt{m_\pi^2 - \Omega_q^2} = 102.22\text{ MeV}$ (discretized box continuum).
4. **Unforced real-time symplectic Verlet evolution (NO artificial damping!, $T = 6.0/f_\pi = 12.81\text{ fm}/c$, pre-reflection before $R_{\max} = 8.4/f_\pi$):**

| Run | $E$ rel drift | $\max|\Delta B|$ | $\Omega(t)$ (MeV) | Far-shell ($r\in[3.8,7.0]$) $E$ gain (MeV) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MAIN: fixed-$q=1/2$, relaxed $\phi_q$ + pert** | **`5.96e-8`** | **`8.03e-5`** | **`94.97 +/- 0.90`** | **`+0.144`** | Bound, sub-threshold, stable! |
| **CTRL 1: imposed $\Omega = 1.15 m_\pi = 160.5$ MeV** | `7.14e-6` | `4.25e-4` | `160.51` | **`+1432.43`** (`9975x`!) | Supercritical charged-pion radiation! |
| **CTRL 2: missing toroidal $\vec{\omega}$ ($\tilde\omega_\varphi \equiv 0$)** | `6.30e-8` | `7.35e-5` | **`106.72 +/- 1.16`** | `+0.169` | $\Lambda$ drops $-11.0\%$, $\Omega$ shifts **`+11.8 MeV`**! |
| **CTRL 3: static-seed unrelaxed $\phi_0$ (no extra pert)** | `5.18e-7` | `3.14e-4` | `94.84 +/- 2.05` | **`+0.965`** (`6.7x`!) | Excess breathing & transient shedding! |

---

## 3. Blind Post-Numeric Symbolic Discovery (`PySR 2.7.3` on `conner`)

Executed in `discover_p301_pysr.py` (receipt: `p301_pysr_results.json`):
1. **Isosceles Y-junction Steiner law ($\theta \in [10^\circ, 115^\circ]$ from blind 2D minimization):**
   - Best equation (complexity 14, MSE `1.725e-11`, held-out max abs err `9.11e-6`):
     `sin((sin(0.5235908) * theta) + 0.5235908) + sin((theta * 0.50002396) + 0.5235908)`
     (and complexity 13: `2 * sin(0.500024 * theta + 0.523591)`), blindly recovering $2\sin(\theta/2 + \pi/6) \equiv \cos(\theta/2) + \sqrt{3}\sin(\theta/2)$ (with $\sin(\pi/6) = 0.5$ and $\pi/6 = 0.5235988$ to `0.0015%`), switching cleanly to $L_Y = 2.0$ (`max_dev = 2.22e-16`) for $\theta \in [120^\circ, 160^\circ]$.
2. **Charged-pion far-field decay rate $\kappa(\Omega)/m_\pi$ vs $w = \Omega/m_\pi$ (16 axisymmetric soliton relaxations):**
   - Sharpest Pareto cliff at complexity 5 (**10,000× MSE drop**, `1.23e-3 -> 1.306e-7`):
     `sqrt(1.0016718 - square(w))`, blindly recovering $\kappa(\Omega) = \sqrt{m_\pi^2 - \Omega^2}$ (`0.08%` constant accuracy, held-out test error `1.32e-3`).

---

## 4. Formal Verification (Lean 4.37.1)

All **18 named theorems** in `formal/Emergence/QuarkJunctionAndBaryonStructure.lean` (20 theorem declarations audited by `formal/Emergence.lean`) compile with zero `sorry`, zero warnings, and standard axioms `[propext, Classical.choice, Quot.sound]` only:
- Row 12: `cs_quark_number_invariant_under_tangential_shift`, `anomaly_hypercharge_and_fractional_charges`, `sm_one_generation_anomaly_cancellation`, `witten_su2_global_anomaly_parity`, `z3_triality_charge_closure_qqq`, `z3_triality_charge_closure_qqbar`, `z3_diquark_fails_closure`, `baryon_and_meson_integer_charges`, `equilateral_y_junction_steiner_law`, `isosceles_y_junction_identity`, `out_of_tip_warp_mass_gap`.
- Row 13: `sym3_multiplet_dimension_and_norms`, `axial_additive_vs_rotor_four_fifths_ratio`, `signed_flavor_decomposition_and_negative_tail`, `fixed_q_variational_ceiling`, `fixed_q_finite_escape_stability`, `subthreshold_pion_gap_positive`, `fixed_q_hessian_rank1_stabilization`.
