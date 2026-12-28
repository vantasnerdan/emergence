# P285 — 3D Boosted `P282` Soliton Lorentz Covariance, Magnetic-Pinch Controls & `P273` 5D $\mathcal{N}=1$ BPS Wall UV Protection

*(Advances Fleet node `row-21-lorentz-covariance` on pinned `v0.2.1` `P282` parameters with zero fitted baryon parameters: $f_\pi = 92.4\ \mathrm{MeV}$, $m_\pi/f_\pi = 1.510498$, $m_V/f_\pi = 8.390260$, $\kappa_4 = 0.0189270$, $g_\omega = 8.68840$.)*

---

## 1. Exact Relativistic Boost Covariance of the 3D `P282` ($\pi + E_4 + \omega$) Soliton

On the `P282` bulk-NEC-exact stereoma, the 4D effective hadronic action for the $S^3$ chiral field $\Phi = (\phi_0, \vec{\phi}) \in S^3 \subset \mathbb{R}^4$ ($\Phi \cdot \Phi = 1$) coupled to the massive isoscalar vector meson $\omega_\mu = (\omega_0, -\vec{\omega})$ via the 5D Chern–Simons baryon current $B^\mu$ is manifestly $\mathrm{SO}(1,3)$-invariant:
$$\mathcal{L}_{3+1} = \frac{1}{2} \partial_\mu \Phi \cdot \partial^\mu \Phi - m_\pi^2 (1 - \phi_0) + \frac{\kappa_4}{4} \Big[ (\partial_\mu \Phi \cdot \partial^\mu \Phi)^2 - (\partial_\mu \Phi \cdot \partial_\nu \Phi)(\partial^\mu \Phi \cdot \partial^\nu \Phi) \Big] - \frac{1}{4} \omega_{\mu\nu}\omega^{\mu\nu} + \frac{1}{2} m_V^2 \omega_\mu \omega^\mu - g_\omega \omega_\mu B^\mu,$$
with topological baryon current
$$B^\mu = -\frac{1}{2\pi^2} \frac{1}{3!} \epsilon^{\mu\nu\rho\sigma} \epsilon_{abcd}\,\Phi^a \partial_\nu \Phi^b \partial_\rho \Phi^c \partial_\sigma \Phi^d, \qquad \partial_\mu B^\mu \equiv 0, \qquad B = \int d^3x\,B^0 = 1.$$

### 1.1 Exact Boosted Soliton Profile, Contraction, and Relativistic Dispersion

Let $(\Phi_{\mathrm{stat}}(\mathbf{r}), \omega_{0,\mathrm{stat}}(\mathbf{r}), \vec{\omega}_{\mathrm{stat}} = 0)$ be the static $B=1$ hedgehog equilibrium of `P282` with rest energy $E_0 = M_0 = 14.559515\,f_\pi$ and static baryon RMS radius $r_0 = 0.227905\,f_\pi^{-1}$ (spherical widths $L_{x,0} = L_{y,0} = L_{z,0} = L_0 = r_0/\sqrt{3}$).

Applying a Lorentz boost of velocity $\mathbf{v} = v\hat{z}$ ($|v| < 1$, $\gamma(v) = (1 - v^2)^{-1/2}$), the comoving coordinates are $(x', y', z') = (x, y, \gamma(z - vt))$, and the exact traveling solution is:
$$\Phi(\mathbf{x}, t) = \Phi_{\mathrm{stat}}(x, y, \gamma(z - vt)), \qquad \omega_0(\mathbf{x}, t) = \gamma\,\omega_{0,\mathrm{stat}}(x, y, \gamma(z - vt)), \qquad \vec{\omega}(\mathbf{x}, t) = \gamma v\,\omega_{0,\mathrm{stat}}(x, y, \gamma(z - vt))\,\hat{z}.$$

Because $B^\mu$ transforms as a Lorentz 4-vector, $B^0(\mathbf{x}, t) = \gamma B^0_{\mathrm{stat}}(x, y, \gamma(z - vt))$ and $\vec{B}(\mathbf{x}, t) = v B^0(\mathbf{x}, t)\,\hat{z}$. Changing integration variable $z' = \gamma(z - vt)$ ($dz = dz'/\gamma$) immediately yields:
1. **Conserved baryon number:** $\int d^3x\,B^0(\mathbf{x}, t) = \int d^3x'\,B^0_{\mathrm{stat}}(\mathbf{x}') = 1$.
2. **Longitudinal Lorentz contraction & transverse invariance:**
   $$L_\perp(v) = \sqrt{\langle x^2 \rangle_{B^0}} = L_0, \qquad L_\parallel(v) = \sqrt{\langle (z - vt)^2 \rangle_{B^0}} = \frac{L_0}{\gamma(v)} = L_0\sqrt{1 - v^2}, \qquad \frac{L_\parallel(v)}{L_\perp(v)} = \frac{1}{\gamma(v)} = \sqrt{1 - v^2}.$$
3. **Exact relativistic dispersion:** Because the static equilibrium satisfies Derrick's virial theorem $\int d^3x'\,T^{ij}_{\mathrm{stat}} = 0$ ($i,j \in \{x,y,z\}$), transforming the Belinfante energy–momentum tensor $T^{\mu\nu}$ gives
   $$E(v) = \int d^3x\,T^{00} = \gamma(v)\,E_0, \qquad P_z(v) = \int d^3x\,T^{0z} = \gamma(v)\,v\,E_0,$$
   whence
   $$\frac{P_z(v)}{E(v)} = v, \qquad E(v)^2 - P_z(v)^2 = \gamma(v)^2 (1 - v^2) E_0^2 = E_0^2.$$

### 1.2 Transverse Magnetic-Pinch Cancellation & Exposing Controls (`mag_drop`, `mag_flip`)

In the static rest frame, the Proca scalar potential $\omega_0(r)$ produces a purely outward radial Proca electric field $\vec{E}_0 = -\nabla\omega_0$ that repels the $B^0 > 0$ baryon core against the attractive chiral $\pi$-gradient tension, with zero magnetic field ($\vec{B}_0 = 0$).

Under a boost $\mathbf{v} = v\hat{z}$, the spatial baryon current $\vec{B}_{\mathrm{baryon}} = v B^0 \hat{z}$ sources a nonzero azimuthal Proca magnetic field $\vec{B}_\omega = \nabla \times \vec{\omega}$:
$$E_{\omega,\perp} = \gamma E_{0,\perp}, \qquad B_{\omega,\perp} = \gamma v E_{0,\perp}, \qquad E_{\omega,\perp}^2 - B_{\omega,\perp}^2 = \gamma^2(1 - v^2) E_{0,\perp}^2 = E_{0,\perp}^2.$$
The transverse Lorentz force per unit baryon charge on a comoving core element is
$$F_\perp(\sigma) = E_{\omega,\perp} - \sigma\,v\,B_{\omega,\perp} = \gamma(1 - \sigma v^2) E_{0,\perp}, \qquad \sigma \in \{+1, 0, -1\},$$
where $\sigma$ is the `mag_sign` multiplier acting solely on the spatial magnetic force $\vec{F}_B$ in the constrained $\Phi$-momentum equation:
- **Covariant nominal ($\sigma = +1$):** $F_\perp(+1) = \gamma(1 - v^2) E_{0,\perp} = E_{0,\perp}/\gamma(v)$ — exact relativistic transverse force reduction maintaining $L_\perp(v) = L_0$!
- **Exposing control `mag_drop` ($\sigma = 0$):** dropping $\vec{v} \times \vec{B}_\omega$ amplifies the outward transverse self-repulsion by the exact factor
  $$\frac{F_\perp(0)}{F_\perp(+1)} = \gamma(v)^2 = \frac{1}{1 - v^2} > 1 \qquad (\text{e.g., } 1.333\times \text{ at } v=0.50,\; 1.732\times \text{ at } v=0.65).$$
- **Exposing control `mag_flip` ($\sigma = -1$):** flipping the sign of $\vec{F}_B$ turns the inward magnetic pinch into an additional outward repulsion, amplifying transverse self-repulsion by
  $$\frac{F_\perp(-1)}{F_\perp(+1)} = \gamma(v)^2 (1 + v^2) = \frac{1 + v^2}{1 - v^2} > \gamma(v)^2 > 1 \qquad (\text{e.g., } 1.667\times \text{ at } v=0.50,\; 2.463\times \text{ at } v=0.65).$$

Hence any non-covariant omission or sign error in the spatial Proca magnetic sector immediately produces strict monotonic transverse broadening $r_\perp(\text{nom}) < r_\perp(\text{mag\_drop}) < r_\perp(\text{mag\_flip})$ and degraded ellipsoidal core retention $f_{\mathrm{core}}$.

### 1.3 Exact All-Direction Skyrme Hyperbolicity Invariant $\eta(x) < v^2 < 1$

Because the quartic Skyrme term $E_4$ modifies the principal symbol via the tangent-space metric $M(\Phi, \nabla\Phi)$, the PDE remains strictly hyperbolic everywhere iff the all-direction invariant
$$\eta(x) = \kappa_4\,\mathbf{v}_T^\top (I_4 + \kappa_4 X X^\top)^{-1} \mathbf{v}_T = \kappa_4 |\mathbf{v}_T|^2 - \kappa_4^2 (X^\top \mathbf{v}_T)^\top (I_3 + \kappa_4 X^\top X)^{-1} (X^\top \mathbf{v}_T) < 1.$$
For an exact Lorentz boost along $z$, $\mathbf{v}_T = -v X_z$, so $b = (0,0,v)$ yields $\eta(x) \le v^2 < 1$ strictly below the light cone for every subluminal speed $|v| < 1$.

---

## 2. `P273` Attempt `0002`: 5D $\mathcal{N}=1$ BPS Wall UV Lorentz Sequestering on the `P282` Slab

While Section 1 proves **IR** dynamical Lorentz covariance of composite matter solitons, **UV** quantum loops from finite-thickness wall microphysics could in principle generate $\mathcal{O}(g^2 / 6\pi^2)$ Collins speed shifts $\Delta c/c$ unless protected by wall supersymmetry and sequestering (`P273` Attempt `0002`):
1. **4D $\mathcal{N}=1$ wall superspace coupling identity:** Embedding matter in 4D $\mathcal{N}=1$ chiral superfield pairs $(H, H_c)$ with superpotential $W = H_c(\partial_y + M(y))H + \frac{1}{2} y_5 \Phi H^2$ assigns the scalar $\phi_n$ and Weyl fermion $\psi_n$ inside each multiplet $H_n$ the **identical** $H_- = A^\dagger A$ eigenprofile $u_n(y)$, enforcing identical Yukawa overlaps $y_{0nn} = y_5 \int u_0(y) u_n(y)^2\,dy$ (avoiding the opposite-chirality $5/8 \ne 5/6$ mismatch of $u_1$ vs $v_1$).
2. **Compatible adjoint finite-interval discretization:** Discretizing $A = \partial_y + M(y)$ as a staggered primal-to-dual operator $D : \mathbb{R}^{N+1} \to \mathbb{R}^N$ yields $H_- = D^T D$ and $H_+ = D D^T$ with exact zero mode $|\lambda_0| = 1.45 \times 10^{-13}$, exact nonzero $H_-/H_+$ pairing ($2.09 \times 10^{-13}$ splitting), and $O(h^2)$ convergence ($p_{\mathrm{conv}} = 2.0056$ from $N=300 \to 600$).
3. **Exponential sequestering on `P282` and `P272` slabs:** On the `P282` UV-capped 6D $\mathrm{AdS}_6$ slab ($d/w = 2S = 5.159686$, $M_{\mathrm{mess}} w = 2.8 \implies M_{\mathrm{mess}} d = 14.4471 > 14$), the soft SUSY-breaking scale is exponentially sequestered to $m_{\mathrm{soft}}/\Lambda = e^{-M_{\mathrm{mess}} d} = 5.317 \times 10^{-7} < 10^{-6}$, suppressing the compensated IBP 4-level KK Collins speed shift to:
   - **`P282` slab ($d/w = 5.1597$):** $|\Delta c_{\mathrm{Gauss}}| = 5.665 \times 10^{-18}$, $|\Delta c_{\mathrm{rat}}| = 5.524 \times 10^{-18}$.
   - **`P272` slab ($d/w = 5.0209$):** $|\Delta c_{\mathrm{Gauss}}| = 1.232 \times 10^{-17}$, $|\Delta c_{\mathrm{rat}}| = 1.202 \times 10^{-17}$.
4. **Three exposing UV mutations** (each restores $|\Delta c| \gg 10^{-8}$):
   - Opposite-chirality $5/8$ vs $5/6$ overlap mismatch: $|\Delta c| = 2.274 \times 10^{-7}$.
   - Thin unsequestered slab ($M_{\mathrm{mess}} d = 1.0$): $|\Delta c| = 2.679 \times 10^{-7}$.
   - Non-BPS soft scalar mass ($m_{\mathrm{soft}} = 0.10\,\Lambda$): $|\Delta c| = 4.755 \times 10^{-8}$.

*(Scope note preserved transparently: bulk continuum modes above $\alpha/w = 0.35\Lambda$ remain outside the regulated 4-bound-mode sum and belong to a full 5D bulk-continuum UV completion.)*

---

## 3. 3D RTX 3070 GPU Dynamical Boost Sweep & Magnetic-Pinch Controls

Executed via `run_p285_gpu.py` on `conner` RTX 3070 (fused CUDA RawKernel 4th-order periodic D4 + classical RK4 + exact $3\times 3$ Woodbury tangent solve + exact Proca $(\omega^0, \vec{\omega}, \vec{E}_\omega)$ solver on $96^3$, $L = 4.0$, $T = 6.0$, $\mathrm{CFL} = 0.20$; archived in `p285_gpu_results.json`).

**Pre-execution G1 unit tests (all passed):**
- Semidiscrete energy conservation: $|\dot{H}|/H = 7.36 \times 10^{-18} < 10^{-11}$.
- Discrete Belinfante vs Noether momentum identity: $0.00 \times 10^{0} < 10^{-11}$.
- Fused CUDA RawKernel vs Python reference RHS max discrepancy: $4.04 \times 10^{-14} < 10^{-13}$.
- Boost hyperbolicity invariant $\eta < v^2$ verified at $v \in \{0.25, 0.50, 0.75\}$.

### 3.1 Primary 6-Speed Relativistic Boost Sweep ($\sigma = +1$, $v \notin (0.55, 0.65)$)

| Arm | $v_{\mathrm{init}}$ | $v_{\mathrm{fit}}$ | $L_\parallel/L_\perp$ | $\sqrt{1-v^2}$ | Aspect err | $r_\perp / r_{\perp,0}$ | $E/E_0$ | $\gamma(v)$ | $E$ err | $P_z/E$ | $\Delta M_{\mathrm{disp}}/E_0$ | $\eta_{\max}$ | $f_{\mathrm{core}}^{\min}$ | $\deg$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v00` | `0.00` | `0.00000` | `1.00000` | `1.00000` | `0.000%` | `1.0000` | `1.00000` | `1.00000` | `0.000%` | `0.00000` | `0.000%` | `0.0000` | `0.9865` | `[1,1,1]` |
| `v25` | `0.25` | `0.24920` | `0.96815` | `0.96825` | `0.010%` | `1.0000` | `1.03274` | `1.03280` | `0.006%` | `0.24962` | `0.004%` | `0.0356` | `0.9863` | `[1,1,1]` |
| `v40` | `0.40` | `0.39892` | `0.91619` | `0.91652` | `0.036%` | `0.9998` | `1.09089` | `1.09109` | `0.018%` | `0.39967` | `0.002%` | `0.0945` | `0.9863` | `[1,1,1]` |
| `v50` | `0.50` | `0.49851` | `0.86547` | `0.86603` | `0.064%` | `0.9995` | `1.15431` | `1.15470` | `0.033%` | `0.49964` | `0.010%` | `0.1546` | `0.9863` | `[1,1,1]` |
| `v65` | `0.65` | `0.64697` | `0.75868` | `0.75993` | `0.165%` | `0.9982` | `1.31478` | `1.31590` | `0.085%` | `0.64943` | `0.021%` | `0.2902` | `0.9862` | `[1,1,1]` |
| `v75` | `0.75` | `0.74268` | `0.66148` | `0.66144` | `0.006%` | `0.9950` | `1.50912` | `1.51186` | `0.181%` | `0.74662` | `0.394%` | `0.4277` | `0.9863` | `[1,1,1]` |

Across all 6 speeds spanning $0$ to $0.75c$ (with the $v = 0.75$ soliton traversing $> 1.1$ full periodic box lengths, $\approx 19.7\,r_0$), topological degree remains strictly `[1, 1, 1]` with zero ambiguous simplices, $\eta_{\max} < v^2 < 1$, ellipsoidal core retention stays $f_{\mathrm{core}} > 0.986$, Lorentz contraction matches $\sqrt{1 - v^2}$ within `0.165%`, transverse width $r_\perp$ remains invariant within `0.50%`, and relativistic energy $E(v)/E_0$ matches $\gamma(v)$ within `0.181%`.

### 3.2 Exposing IR Magnetic-Pinch Broadening Controls (`mag_drop` & `mag_flip`)

| Arm | $\sigma$ | Analytic $F_\perp/F_{\perp,\mathrm{nom}}$ | $r_\perp$ | Broadening vs nominal | $L_\parallel/L_\perp$ | Aspect err | $v_{\mathrm{fit}}$ | $\Delta M_{\mathrm{disp}}/E_0$ | $f_{\mathrm{core}}^{\min}$ |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v50` (nominal) | `+1` | `1.000x` | `0.13122` | `0.00%` | `0.86547` | `0.064%` | `0.49851` | `0.010%` | `0.9863` |
| `v50_mag_drop` | `0` | `1.333x` | `0.13947` | **`+6.29%`** | `0.82847` | `4.337%` (`68x`) | `0.48931` | `0.598%` (`61x`) | `0.9794` |
| `v50_mag_flip` | `-1` | `1.667x` | `0.14530` | **`+10.73%`** | `0.81326` | `6.092%` (`95x`) | `0.46766` | `1.985%` (`204x`) | `0.9716` |
| `v65` (nominal) | `+1` | `1.000x` | `0.13105` | `0.00%` | `0.75868` | `0.165%` | `0.64697` | `0.021%` | `0.9862` |
| `v65_mag_drop` | `0` | `1.732x` | `0.14730` | **`+12.39%`** | `0.70936` | `6.655%` (`40x`) | `0.62522` | `2.460%` (`116x`) | `0.9690` |
| `v65_mag_flip` | `-1` | `2.463x` | `0.15567` | **`+18.79%`** | `0.71197` | `6.311%` (`38x`) | `0.58302` | `7.010%` (`330x`) | `0.9495` |

Both velocities exhibit strict monotonic transverse broadening $r_\perp(\text{nom}) < r_\perp(\text{mag\_drop}) < r_\perp(\text{mag\_flip})$, strict monotonic core degradation $f_{\mathrm{core}}(\text{nom}) > f_{\mathrm{core}}(\text{mag\_drop}) > f_{\mathrm{core}}(\text{mag\_flip})$, and $38\times$–$330\times$ blowups in aspect and dispersion errors — dynamically proving the necessity and exact sign of the spatial $\vec{\omega}$ magnetic pinch.

---

## 4. Post-Numeric Symbolic Law Extraction (`p285_pysr_results.json`)

Running `PySR` symbolic regression (`run_pysr_law.py`, generic operators `{+, -, *, /, sqrt, square, inv}`) directly on the 6-speed 3D PDE observables yields massive Pareto cliffs at complexity 5:
- **Contraction law ($L_\parallel / L_\perp$):** `PySR` discovers **`sqrt(0.99938226 - v**2)`** at complexity 5 with `loss = 1.947e-7` (`9,200x` loss drop from complexity 4's `1.793e-3`; `RMSE = 4.41e-4`, `max_rel_err = 0.112%`).
- **Inverse-gamma energy law ($E_0 / E(v)$):** `PySR` discovers **`sqrt(1.0007615 - v**2)`** at complexity 5 with `loss = 1.256e-7` (`14,470x` loss drop from complexity 4's `1.818e-3`) — and at complexity 7 discovers **`sqrt(0.9998882 - (0.9985544 * v)**2)`** (`loss = 3.023e-9`, `RMSE = 5.50e-5`, resolving the $96^3$ discrete lattice phase speed $c_{\mathrm{lat}} = 0.9986$!) — directly inverting to **$E(v)/E_0 = (1 - v^2)^{-1/2}$**.
- **Deterministic SymPy / nonlinear model selection (replayed in `verify_p285.py`):**
  - Contraction $(1 - c v^2)^p$: fitted $c = 0.98551, p = 0.51168 \to (1, 1/2) \implies \sqrt{1 - v^2}$ (`RMSE = 5.79e-4`, $R^2 = 0.999976$), falsifying Galilean rigid $L_\parallel/L_\perp = 1$ (`RMSE = 0.1821`, **`315x` worse**) and quadratic $1 - \frac{1}{2}v^2$ (`RMSE = 0.0267`, **`46.2x` worse**).
  - Dispersion $(1 - c v^2)^{-p}$: fitted $c = 0.99456, p = 0.50205 \to (1, 1/2) \implies (1 - v^2)^{-1/2}$ (`RMSE = 1.22e-3`, $R^2 = 0.999953$), falsifying Newtonian $1 + \frac{1}{2}v^2$ (`RMSE = 0.1030`, **`84.4x` worse**).
  - Exact SymPy algebraic closure: `simplify(sqrt(1 - v**2) * (1 / sqrt(1 - v**2))) == 1`.

---

## 5. Lean 4.37.1 Formal Verification (`formal/Emergence/BoostedLorentzWall.lean`)

Twelve named theorems (28 compiled theorem declarations, zero `sorry`, zero warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only) formally verify:
- `lorentzGamma_pos`, `lorentzGamma_sq_mul_one_sub_sq`, `lorentzGamma_gt_one`: positivity, $\gamma(v)^2(1-v^2)=1$, and $\gamma(v) > 1$ for $0 < |v| < 1$.
- `relativistic_dispersion_exact`, `momentum_over_energy_eq_v`: exact $E(v)^2 - P(v)^2 = E_0^2$ and $P(v)/E(v) = v$.
- `strict_longitudinal_contraction`, `boosted_aspect_ratio_eq_sqrt`: $0 < L_0/\gamma(v) < L_0$ and $(L_0/\gamma(v))/L_0 = \sqrt{1 - v^2}$.
- `magnetic_pinch_cancellation_and_controls`, `magnetic_pinch_controls_strict_ordering`: $E_\perp^2 - B_\perp^2 = E_0^2$, nominal $F_\perp(+1) = E_0/\gamma(v)$, `mag_drop` amplification $\gamma^2$, `mag_flip` amplification $\gamma^2(1+v^2)$, and strict ordering $F_\perp(+1) < F_\perp(0) < F_\perp(-1)$.
- `subluminal_skyrme_hyperbolicity_margin`: $\eta < v^2 \implies \eta < 1$ for $|v| < 1$.
- `bps_wall_exponential_sequestering`, `p282_slab_sequestering_below_one_ppm`: $M_{\mathrm{mess}} d \ge 14 \implies e^{-M_{\mathrm{mess}} d} < 10^{-6}$, instantiated concretely on the `P282` slab ($2.8 \times 5.159685 \ge 14$).
