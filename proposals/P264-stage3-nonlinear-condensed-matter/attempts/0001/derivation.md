# P264 — Stage 3 Nonlinear Condensed Matter on the Unified Finite-Thickness `stereoma` Wall (Attempt `0001`)

## 1. Typed Problem Deconstruction & Clean-Slate Scope

* **Parent objective (`#252`, Stage 2 $\to$ Stage 3):** Construct a nonlinear, finite-energy, spatially stable (Derrick-evading and shear-stable) 3D condensed matter excitation living on the unified Stage 1–2 finite-thickness `stereoma` wall (`P258` common IR cone $v_F$ + wall tension, `P259` dynamical $\phi^4$ kink + localized 4D $U(1)$ gauge boson + KK mass gap $m_1 = \sqrt{3}/w$, `P261` anomaly-free chiral wall, `P262` two active gapped bulk reservoirs with gap $m_{\mathrm{bulk}}$), inheriting universal $c = v_F$ on a flat isolated boosted branch, maintaining non-radiative wall confinement, and supplying a conserved stress-energy tensor $T^{\mu\nu}$ compatible with Stage 4 clocks/emitters and `P265`'s Stage-5 gravity consumer.
* **Clean-slate director steering (`entry_93`):** Strictly ungated by prior `substrate-framework` claims or ansätze; zero registry, pinned-release, or canonical-source edits (`claims_proposed: []`).
* **Septuagint heuristic (`entry_206`):** Used strictly as a structural framing lens (Stage 2 establishes the finite-thickness dividing `stereoma` between two reservoirs; Stage 3 condenses distinct, boundary-bearing, shape-stable bodies inside that medium), never as proof authority.
* **Competing candidate routes (preregistered structural criteria: finite energy, Derrick stability, volume-preserving shear stability, zero tachyonic radial mode, non-radiative bulk confinement, conserved $T^{\mu\nu}$, universal $c=v_F$ boost):**
  1. **Route C (baseline obstruction):** Static real 3D scalar lump on the wall.
  2. **Route A (non-topological charge-stabilized):** Global and gauged `(3+1)`D wall-localized $U(1)$ Q-ball coupled to `P259`'s massless 4D $U(1)$ gauge field.
  3. **Route B (topological chiral wall soliton):** Standard Skyrme comparator (`Route B1`, $E_2 + E_4$) vs. ghost-free 2-derivative Adkins–Nappi massive-vector-stabilized $B=1$ soliton (`Route B2`, $E_2 + E_\omega$ using a massive wall/KK vector mode such as `P259`'s $m_1 = \sqrt{3}/w$), accompanied by a first-principles 1-loop fermion-determinant $O(\partial^4)$ sign audit (exposing the truncated NJL instability) and finite-thickness `stereoma` wall backreaction.

---

## 2. Analytic-Closure Receipt

All five structural equations below are proved symbolically in `verify_p264.py` (Part 1, SymPy, zero discretization error):

1. **Route C (exact Derrick refutation):** Under $\Phi_\lambda(\mathbf{x}) = \Phi(\lambda\mathbf{x})$, $E(\lambda) = \lambda^{-1} T_2 + \lambda^{-3} V_0 \implies \left.dE/d\lambda\right|_{\lambda=1} = -T_2 - 3 V_0 < 0$. Combined with the strictly non-negative $\phi^4$ kink normal spectrum ($0, 3/w^2, \ge 4/w^2$ from `P259`), no static real wall-scalar lump exists.
2. **Route A (exact Q-ball virial, shear, and flat-branch relativistic clock):** For $\Psi(\mathbf{x}, t) = \frac{1}{\sqrt{2}} f(r) e^{i\omega t}$ at fixed conserved Noether charge $Q = \omega I[f]$ ($I = \int f^2 d^3x$, nondegenerate Legendre map $\omega = Q/I > 0$), the fixed-$Q$ Routhian $E_Q(\lambda) = \lambda^{-1} T_2 + \lambda^{-3} V_0 + \lambda^3 Q^2/(2I)$ gives exact virial stationarity $T_2 = 3(\frac{1}{2}\omega^2 I - V_0)$, positive isotropic scaling curvature, and exact spherical volume-preserving shear curvature $\left.d^2 E_Q / dt^2\right|_{t=0} = \frac{8}{3} T_2 > 0$. On an isolated flat wall branch with universal cone $v_F$, Lorentz boosting yields exact dispersion $E(P)^2 - P^2 v_F^2 = M^2 v_F^4$ and exact comoving clock dilation $\omega_{\mathrm{lab}} = \omega / \gamma = \omega\sqrt{1 - v^2/v_F^2}$.
3. **First-principles 1-loop fermion $O(\partial^4)$ sign obstruction (exposing NJL mutation):** Evaluating the exact $8\times 8$ Euclidean Clifford + $SU(2)$ Pauli traces of $X = -m\gamma_\mu(P_R \partial_\mu U + P_L \partial_\mu U^\dagger)$ on an orthogonal hedgehog frame $L_1 = i a \sigma_1, L_2 = i b \sigma_2, L_3 = i c \sigma_3$ yields $\operatorname{Tr}(X^2) = 8 S_2$, $\operatorname{Tr}(X^4) = 8 S_2^2 + 32\mathrm{Skyrme}_{\mathrm{inv}}$, and $\operatorname{Tr}((\partial_\mu X^\dagger)(\partial_\mu X)) = 8 S_2^2$ (at $\partial_\mu L_\nu = 0$, where $S_2 = a^2+b^2+c^2$ and $\mathrm{Skyrme}_{\mathrm{inv}} = a^2b^2+b^2c^2+c^2a^2$). Combining the $O(X^4)$ and $O(p^2 X^2)$ heat-kernel terms gives the exact Aitchison–Fraser static $O(\partial^4)$ energy density:
   $$\mathcal{E}_4^{\text{1-loop}} = \frac{N_c}{96\pi^2}\left(4\,\mathrm{Skyrme}_{\mathrm{inv}} - S_2^2\right).$$
   Although positive on an isotropic point ($a=b=c=1 \implies +3$), it becomes **strictly negative** under steep radial compression ($a=3, b=c=1 \implies -45$) and 1D compression ($a=1, b=c=0 \implies -1$). Truncating the 1-loop fermion gradient expansion at $O(\partial^4)$ is therefore unbounded below; healthy Stage-3 stabilization requires either all-orders fermion dynamics or a **ghost-free 2-derivative massive vector boson** (`Route B2`).
4. **Route B2 (ghost-free 2-derivative Adkins–Nappi massive-vector-stabilized $B=1$ soliton):** Coupling the chiral sigma model $U \in SU(2)$ (inheriting $v_F$ from `P258`/`P261`) to a massive wall vector $\omega_\mu$ (mass $m_V > 0$, e.g. `P259`'s first KK mode $m_1 = \sqrt{3}/w$) via the conserved topological baryon current $B^\mu = -\frac{1}{24\pi^2}\epsilon^{\mu\nu\rho\sigma}\operatorname{tr}(L_\nu L_\rho L_\sigma)$ produces the exact static radial Euler–Lagrange equations ($f_\pi = 1$, $c = g_\omega/(2\pi^2)$):
   $$F'' + \frac{2}{r}F' - \frac{\sin(2F)}{r^2} - c\,\frac{\omega_0'\sin^2 F}{r^2} = 0, \qquad \omega_0'' + \frac{2}{r}\omega_0' - m_V^2 \omega_0 - c\,\frac{F'\sin^2 F}{r^2} = 0.$$
   * **Exact virial & Gauss-law identities:** $E_{\mathrm{int}} = 2(E_{\mathrm{grad},\omega} + E_{\mathrm{mass},\omega})$ and $\boxed{E_2 = E_{\mathrm{grad},\omega} + 3 E_{\mathrm{mass},\omega}}$, interpolating smoothly between Coulomb ($E_2 = E_{\mathrm{grad},\omega}$, $m_V\to 0$) and sextic BPS Skyrme ($E_2 = 3 E_6$, $m_V\to\infty$).
   * **Exact local stress conservation & von Laue balance:** Because $\sqrt{g} B^0$ is strictly metric-independent, $T_{rr} = \frac{1}{2}F'^2 - \frac{\sin^2 F}{r^2} - \frac{1}{2}\omega_0'^2 + \frac{1}{2}m_V^2\omega_0^2$ and $T_{\theta\theta} = -\frac{1}{2}F'^2 + \frac{1}{2}\omega_0'^2 + \frac{1}{2}m_V^2\omega_0^2$ satisfy $\frac{d T_{rr}}{dr} + \frac{2}{r}(T_{rr}-T_{\theta\theta}) = 0$ **identically** on the Euler–Lagrange equations (verified symbolically), and $\int_{\mathbb{R}^3} 3 p(r)\,d^3x = -E_2 + E_{\mathrm{grad},\omega} + 3 E_{\mathrm{mass},\omega} = 0$.
   * **Universal pointwise-positive Fourier shear-stability theorem:** Under volume-preserving shear $\mathbf{x} \mapsto (e^t x, e^{-t} y, z)$ with exact electrostatic relaxation of $\omega_0$, $\left.d^2 E_2 / dt^2\right|_0 = \frac{8}{3} E_2 = \int \frac{d^3k}{(2\pi)^3}(\frac{4}{3}k^2 + 4 m_V^2)|\hat\omega_0(k)|^2$ and $\left.d^2 H_{\mathrm{rep}} / dt^2\right|_0 = \int \frac{d^3k}{(2\pi)^3}(-\frac{4}{3}k^2 + \frac{16}{15}\frac{k^4}{k^2+m_V^2})|\hat\omega_0(k)|^2$. The $\pm\frac{4}{3} k^2$ terms cancel identically, yielding:
     $$\left.\frac{d^2 H_{\mathrm{B2}}}{dt^2}\right|_{t=0} = \int \frac{d^3k}{(2\pi)^3} \frac{16 k^4 + 60 k^2 m_V^2 + 60 m_V^4}{15(k^2 + m_V^2)} |\hat\omega_0(k)|^2 > 2 E_2 > 0$$
     strictly for **all** $m_V \ge 0$ and $g_\omega > 0$ (since the difference from $2 E_2 = \int (k^2+3m_V^2)|\hat\omega_0|^2$ has strictly positive kernel $\frac{k^4 + 15 m_V^4}{15(k^2+m_V^2)} > 0$). This definitively resolves `P256`/`P260`'s volume-preserving shear obstruction using a strictly 2-derivative wall field theory without ad hoc BV surface tension.
5. **Finite-thickness `stereoma` wall backreaction & pinching threshold:** Coupling the soliton core density $\rho_S(0)$ to the `P259` $\phi^4$ kink surface tension $\sigma_{\mathrm{kink}}(w) = \frac{\sigma_0}{2}(w_0/w + w/w_0)$ via a barrier-lowering term $-\kappa\rho_S(w/w_0)$ gives exact equilibrium wall swelling $w_{\mathrm{eq}} = w_0 / \sqrt{1 - 2\kappa\rho_S/\sigma_0}$ with positive stiffness $\sigma_0 (1 - 2\kappa\rho_S/\sigma_0)^{3/2}/w_0^2 > 0$ for $2\kappa\rho_S(0)/\sigma_0 < 1$, and exact local kink barrier collapse (pinching rupture) at $2\kappa\rho_S(0)/\sigma_0 \ge 1$.

---

## 3. Numerical Verification, Crossed Convergence & Error Budget

Executed `verify_p264.py` (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, float64 with compensated `math.fsum` quadrature, `scipy.integrate.solve_bvp` with exact asymptotic Robin dipole/Yukawa BCs): **exit `0`, elapsed `7.775 s`**.

### 3.1 Route B2 Primary Soliton ($m_V = \sqrt{3}$ matching `P259`'s $m_1 = \sqrt{3}/w$, $g_\omega = 15.0$)

| Box $R_{\max}$ | Baryon charge $B$ ($|B-1|$) | Total energy $E_{\mathrm{corr}}$ | Virial residual | Gauss-law residual | von Laue residual (corr / raw) | Shear stiffness $d^2H/dt^2$ (FD diff) |
| --- | --- | --- | --- | --- | --- | --- |
| `12.0` | `0.9999999896` (`1.04e-08`) | `25.48946489` | `2.73e-10` | `1.39e-08` | `5.65e-11` (`1.13e-05`) | `35.162882` (`1.96e-05`) |
| `18.0` | `0.9999999896` (`1.04e-08`) | `25.48946489` | `1.86e-10` | `1.39e-08` | `3.84e-11` (`3.34e-06`) | `35.162882` (`2.64e-05`) |
| `24.0` | `0.9999999896` (`1.04e-08`) | `25.48946489` | `1.89e-10` | `1.39e-08` | `3.91e-11` (`1.41e-06`) | `35.162882` (`3.76e-05`) |

* Secondary parameter check (`mV = 1.0, g_w = 10.0, R_max = 20.0`): $B = 0.9999999720$, $E = 20.26452871$, virial `1.05e-08`, shear `24.720720 > 2 E_2`.
* **Physical pressure profile:** Non-monotonic sign-changing von Laue profile (`p_max = +0.1164` repulsive vector shell at $r \approx 0.6$–$1.4$, balanced by negative pion tension `p_min = -0.8706`, integrating to zero at `3.91e-11`).
* **Error budget:** Box drift in $E$ across $R = 18 \to 24$ is `< 1e-9`; raw finite-box von Laue residual scales cleanly as $R^{-3}$ (`1.13e-5 -> 3.34e-6 -> 1.41e-6`), and removing the analytic $1/R^3$ dipole tail brings it to `3.91e-11`, matching the topological charge error (`1.04e-08`) and virial error (`1.89e-10`).

### 3.2 Route B2 Schur-Reduced Radial Breathing Spectrum (Crossed $h \times R$ Check)

Eliminating the positive-definite electrostatic perturbation $\delta\omega_0$ yields a strictly symmetric Sturm–Liouville operator $H_u = D_2 + V_{\mathrm{loc}} + B_{\mathrm{op}}^\top (D_2 + m_V^2)^{-1} B_{\mathrm{op}}$ (`||H - H^T||/||H|| < 1e-14`, eigenpair residual `<= 6.94e-17`):

| $R_{\mathrm{box}}$ | $N$ ($h$) | $\lambda_{\min}$ | $\lambda_2$ | $\lambda_{\min}/\lambda_2$ | Exact $l=1$ Bessel floor $(z_{1,1}/R)^2$ | $\lambda_{\min}/\text{floor}$ |
| --- | --- | --- | --- | --- | --- | --- |
| `12.0` | `199` (`0.060`) | `0.13955669` | `0.40907497` | `0.3412` | `0.140213` | `0.9953` |
| `12.0` | `399` (`0.030`) | `0.13956519` | `0.40915630` | `0.3411` | `0.140213` | `0.9954` |
| `12.0` | `799` (`0.015`) | `0.13956696` | `0.40917331` | `0.3411` | `0.140213` | `0.9954` |
| `16.0` | `199` (`0.080`) | `0.07870884` | `0.23178981` | `0.3396` | `0.078870` | `0.9980` |
| `16.0` | `399` (`0.040`) | `0.07871317` | `0.23183083` | `0.3395` | `0.078870` | `0.9980` |
| `16.0` | `799` (`0.020`) | `0.07871405` | `0.23183928` | `0.3395` | `0.078870` | `0.9980` |

* Observed mesh convergence order at $R_{\mathrm{box}} = 16$ (exact $h$-halving): $p = 2.296$.
* **Crucial continuum distinction (`small-ratio-numerics`):** Because pions are massless ($m_\pi = 0$), $\lambda_{\min}$ scales strictly as $1/R_{\mathrm{box}}^2$ matching the $l=1$ spherical Bessel Dirichlet zero $(4.493409/R_{\mathrm{box}})^2$ (`0.9954 -> 0.9980` as $R$ grows). This proves **Morse index $= 0$** (zero negative or tachyonic radial modes) while honestly identifying $\lambda_{\min}$ as a box-quantized $l=1$ scattering state rather than a gapped breathing bound state.

### 3.3 Route B1 Comparator & Route A Global/Gauged Q-Ball Exposing Boundaries

* **Route B1 (standard Skyrme $E_2+E_4$, $R_{\max}=20$):** $B = 0.9999999983$ (`err = 1.72e-09`), $E/(6\pi^2) = 1.231446$ (exact Faddeev–Bogomolny ratio in $1/2$-prefactor units), virial `1.01e-10`, exact shear stiffness $\frac{16}{3} E_2 = 194.462$.
* **Route A (global wall Q-ball, $U(f) = \frac{1}{2}f^2 - \frac{1}{2}f^4 + \frac{1}{6}f^6$, $\omega_{\min} = 0.5$):** Virial residuals `1.42e-11` to `3.09e-07`. Cleanly exposes the **Vakhitov–Kolokolov stability cusp**: bound/stable branch at $\omega \in [0.60, 0.85]$ ($dQ/d\omega = -1966.6 < 0$, $E/(mQ) = 0.652$–$0.982 < 1$) vs. unstable/unbound cusp at $\omega \in [0.95, 0.97]$ ($dQ/d\omega = +208.5 > 0$, $E/(mQ) = 1.021 > 1$).
* **Route A gauged Coulomb destabilization (`P259` massless $U(1)$ gauge field $e_4$ at $\omega = 0.80$):** Raising $e_4$ from `0.00` to `0.12` drives $\omega_{\mathrm{eff}}(0) = \omega - e_4 A_0(0)$ down from `0.8000` to `0.7222` while $E_{\mathrm{elec}}$ grows from `0` to `4.480` ($Q$: `95.2 -> 156.5`), and at **`e_4 = 0.13`** the gauged Q-ball branch **terminates completely** (Coulomb fission fold).
* **Wall backreaction & radiation separation:** Route B2 at $\epsilon = 2\kappa\rho_S(0)/\sigma_0 = 0.20$ yields smooth finite swelling $w_{\mathrm{eq}}/w_0 = 1.11803$ with positive stiffness ratio `0.71554`; supercritical mutation $\epsilon = 1.15 > 1$ triggers local kink barrier rupture. Static Route B2 has $\omega = 0$, strictly below BOTH the 5D bulk-reservoir leakage threshold $m_{\mathrm{bulk}}$ (`m_1 = sqrt(3)/w`) AND any massive relative spin-2 radiation threshold $m_{\mathrm{FP}}$ from `P265`, whereas Route A requires $\omega < \min(m_{\mathrm{bulk}}, m_{\mathrm{FP}})$ (and $3\omega < m_{\mathrm{bulk}}$ for cubic bulk couplings).

---

## 4. Stage 4 & Stage 5 (`P265`) Consumer Contract

Aligned directly with Marvin's `P265` consumer interface (`entry_276`, `entry_279`):

1. **Single-metric coupling:** On any conditional bimetric / two-frame branch (`P262`/`P265`), the complete interacting Stage-3 matter + gauge + massive-vector sector couples strictly to **one** physical wall metric $g_{\mu\nu}$ (no ghost-inducing universal double coupling to both frames).
2. **Conserved stress tensor vs. bulk flux:** Because static Route B2 has $\omega = 0 < m_{\mathrm{bulk}}$, 5D bulk-reservoir momentum flux vanishes identically and 4D $\partial_\mu T^{\mu\nu} = 0$ holds autonomously on the flat wall (`div T = 0` algebraically, `vonLaue = 3.91e-11`). In the far zone ($r \gg R_*$), von Laue cancellation ($\int T^{ii} d^3x = 0$) sets $X = M^2, Y = M^2$, reproducing `P265`'s exact point-source Yukawa enhancement ratio $(X - Y/3)/(X - Y/2) = 4/3$, while at finite separation ($r \lesssim 1/m_{\mathrm{FP}}$) the full non-monotonic radial pressure $p(r)$ enters $T^\mu_\mu = \rho(r) - 3 p(r)$. Whenever wall-to-reservoir radiation turns on (e.g. Route A with $\omega > m_{\mathrm{bulk}}$), full bulk reservoir flux must enter the Ward identity.
3. **Flat-branch dispersion & Stage-4 clocks:** Exact Poincaré dispersion $E(P) = \sqrt{M^2 v_F^4 + P^2 v_F^2}$ applies to isolated boosted solitons on a flat branch (not a generic curved saddle). Stage 4 (`stage4-compact-emitters-clocks`) now has two complementary compact wall clock candidates: (i) an isospinning / breathing Route B2 topological soliton (requiring fixed-$J$ Routhian minimization and $m_\pi > 0$ or sub-threshold collective frequency $\omega_{\mathrm{iso}} < \min(m_\pi, m_{\mathrm{FP}}, m_{\mathrm{bulk}})$), and (ii) a sub-threshold Route A Q-ball ($\omega < \min(m_\Psi, m_{\mathrm{FP}}, m_{\mathrm{bulk}})$, $e_4 < e_{4,\max}$) with exact internal clock dilation $\omega_{\mathrm{lab}} = \omega / \gamma$.
