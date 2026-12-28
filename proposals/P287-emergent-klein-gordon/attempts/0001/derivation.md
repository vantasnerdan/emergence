# P287 Derivation: Emergent Klein–Gordon Dispersion & Nonlinear Self-Coupling Discriminator from One Nonlinear $\phi^4$ Wall Field

**Target:** Fleet node `row-30-klein-gordon` (incorporating Marvin's exact analytic handoffs `entry_1544`, `entry_1545`, and `entry_1557`).  
**Formal proof:** `formal/Emergence/EmergentKleinGordon.lean` (Lean 4.37.1, 14 explicit theorems / 30 theorem declarations, zero `sorry`, standard axioms only).  
**Reproducible code & evidence:**
- Full 4+1D nonlinear PDE suite: `run_p287_nonlinear_wall.py` $\to$ `p287_nonlinear_wall_results.json`
- Post-numeric blind symbolic discovery: `discover_p287_pysr.py` $\to$ `p287_pysr_results.json`
- Fast deterministic CPU verifier (`4.19s`): `verify_p287.py` $\to$ `results.json`

---

## 1. Parent 4+1D Nonlinear Wall Field & Dimensionality

We start from a **single 4+1D real nonlinear scalar field** $f(t, \vec{x}, y)$ living on 3 periodic tangential spatial dimensions $\vec{x} = (x_1, x_2, x_3) \in [0, L)^3$, 1 normal dimension $y \in [-Y, Y]$, and time $t$ (4+1D parent field; the projected wall-localized branches $\omega_0(\vec{k}), \omega_1(\vec{k})$ live in **3+1D**; per Marvin `entry_1557`, our main numerical suite evolves the full 4+1D grid directly with no symmetry reduction, while our fast CI oracle explicitly labels its `1+1D` $k=0$ normal-direction reduction):

$$\ddot{f} = c_\parallel^2 \Delta_a f + c_y^2 \partial_y^2 f + \frac{2 c_y^2}{w^2} f (1 - f^2) = c_\parallel^2 \Delta_a f + \Omega_*^2 \bigl[f_{uu} + 2 f (1 - f^2)\bigr],$$

where $u = y / w$, $w^2 = K_y / (g v^2)$ ($K_y = c_y^2$), and $\Omega_* = c_y / w$.

**No installed 4D Klein–Gordon mass:** Neither the linearized Pöschl–Teller operator $L$ nor any 4D shape mass $m_1$ is supplied anywhere in the evolution equation. The parent double-well curvature $g v^2$ and normal stiffness $K_y = c_y^2$ set the wall width $w$ and frequency scale $\Omega_* = c_y/w$; from this single nonlinear potential $V(f) = \frac{1}{2}(1-f^2)^2$ (tachyonic at $f=0$, $V''(0) = -2$), the localized 3+1D massive Klein–Gordon branch emerges dynamically with a zero-parameter mass ratio relative to the bulk vacuum phase.

---

## 2. Exact Static Kink & Darboux-Factored Pöschl–Teller Operator

The tangentially uniform static kink $f_0(u) = \tanh u$ satisfies the first-order Bogomol'nyi equation and second-order static Euler–Lagrange equation:

$$f_0'(u) = \operatorname{sech}^2 u = 1 - f_0(u)^2, \qquad f_0''(u) = -2 f_0(u)(1 - f_0(u)^2).$$

Expanding $f(t, \vec{x}, u) = f_0(u) + \eta(t, \vec{x}, u)$ yields the exact nonlinear perturbation equation (no truncation):

$$\ddot{\eta} - c_\parallel^2 \Delta_a \eta + \Omega_*^2 L \eta = \Omega_*^2 \bigl(-6 f_0(u)\eta^2 - 2\eta^3\bigr),$$

where $-(2 - 6\tanh^2 u) = 4 - 6\operatorname{sech}^2 u$ gives the reflectionless $n=2$ Pöschl–Teller operator:

$$L = -\partial_u^2 + 4 - 6\operatorname{sech}^2 u.$$

Introducing the first-order Darboux ladder operators $D_n = \partial_u + n\tanh u$ and $D_n^\dagger = -\partial_u + n\tanh u$ gives the exact intertwining factorizations (formally proven via `HasDerivAt` in `EmergentKleinGordon.darboux_intertwining_poschl_teller`):

$$D_2^\dagger D_2 = -\partial_u^2 + 4 - 6\operatorname{sech}^2 u = L, \qquad D_2 D_2^\dagger = -\partial_u^2 + 4 - 2\operatorname{sech}^2 u = D_1^\dagger D_1 + 3.$$

### Exact Spectrum & Three Zero-Parameter Predictions

1. **Gapless Goldstone translation branch ($n = 0$):** $D_2 h_0 = 0 \implies h_0(u) = \operatorname{sech}^2 u$, $L h_0 = 0$, $\langle h_0, h_0 \rangle = \frac{4}{3}$,
   $$\omega_0^2(\vec{k}) = c_\parallel^2 \hat{k}^2,$$
   dynamically measuring $c_\parallel$ and the exact lattice wavevector $\hat{k}(\vec{n})$ directly from the wall dynamics.
2. **Emergent massive 3+1D Klein–Gordon shape branch ($n = 1$):** Since $D_1 \operatorname{sech} u = 0$, intertwining with $D_2^\dagger$ generates
   $$h_1(u) = \frac{1}{3} D_2^\dagger (\operatorname{sech} u) = \operatorname{sech} u \tanh u, \qquad L h_1 = 3 h_1, \qquad \langle h_1, h_1 \rangle = \frac{2}{3},$$
   yielding the emergent Klein–Gordon dispersion relation and inverse-width scaling:
   $$\omega_1^2(\vec{k}) = c_\parallel^2 \hat{k}^2 + 3\Omega_*^2 = \omega_0^2(\vec{k}) + \frac{3 c_y^2}{w^2} \implies m_1 = \sqrt{3}\,\Omega_* = \frac{\sqrt{3}\,c_y}{w}.$$
3. **Zero-parameter bulk vacuum ratio:** In the uniform bulk vacuum phases $f = \pm 1$, $V''(\pm 1) = 4$, giving $\omega_{\text{bulk}}^2(0) = 4\Omega_*^2$, so independently of all parent couplings:
   $$\frac{\omega_1^2(0)}{\omega_{\text{bulk}}^2(0)} = \frac{3}{4}, \qquad \frac{m_1}{m_{\text{bulk}}} = \frac{\sqrt{3}}{2}.$$

---

## 3. Exact Nonlinear Self-Coupling Discriminator (`entry_1545` & `entry_1557`)

Any linear Klein–Gordon operator with an installed mass $m_1 = \sqrt{3}\Omega_*$ reproduces the linear dispersion $\omega_1^2 = c_\parallel^2 \hat{k}^2 + 3\Omega_*^2$. To discriminate genuine nonlinear $\phi^4$ wall emergence from an installed linear KG equation, initialize the $k = 0$ nonlinear wall at zero velocity with amplitude $\pm\varepsilon$ along $h_1$:

$$f(0, u) = f_*(u) + \varepsilon h_1(u), \qquad \dot{f}(0, u) = 0, \qquad a(\tau) = \frac{\langle h_1, f(\tau) - f_* \rangle}{\langle h_1, h_1 \rangle}, \quad \tau = \Omega_* t.$$

### Exact $z = \tanh u$ Integrals ($dz = \operatorname{sech}^2 u\,du$, $\operatorname{sech} u = \sqrt{1-z^2}$)

- Norm: $\langle h_1, h_1 \rangle = \int_{-1}^1 z^2\,dz = \frac{2}{3}$.
- Quadratic self-coupling:
  $$c_2 = \frac{\langle h_1, 6 f_0 h_1^2 \rangle}{\langle h_1, h_1 \rangle} = \frac{6 \int_{-1}^1 z^4 \sqrt{1-z^2}\,dz}{2/3} = \frac{6 (\pi/16)}{2/3} = \frac{9\pi}{16} \approx 1.76714587.$$
- Cubic self-coupling at the initial pure-shape kick:
  $$c_3 = \frac{\langle h_1, 2 h_1^3 \rangle}{\langle h_1, h_1 \rangle} = \frac{2 \int_{-1}^1 z^4 (1-z^2)\,dz}{2/3} = \frac{8/35}{2/3} = \frac{12}{35} \approx 0.34285714.$$

Hence at $\tau = 0$ the exact initial acceleration is:
$$a''(0) = -3\varepsilon - \frac{9\pi}{16}\varepsilon^2 - \frac{12}{35}\varepsilon^3.$$

### Exact $\mathcal{O}(\varepsilon^2)$ Sign-Even Second-Harmonic Transient

Expanding $\eta(\tau, u) = \varepsilon \eta_1 + \varepsilon^2 \eta_2 + \mathcal{O}(\varepsilon^3)$ with $\eta_1(\tau, u) = h_1(u)\cos(\sqrt{3}\tau)$, the $\mathcal{O}(\varepsilon^2)$ PDE is:

$$\partial_\tau^2 \eta_2 + L \eta_2 = -6 f_0(u) h_1(u)^2 \cos^2(\sqrt{3}\tau).$$

Because $L$ is self-adjoint and $L h_1 = 3 h_1$, projecting onto $h_1$ gives $\langle h_1, L \eta_2 \rangle = \langle L h_1, \eta_2 \rangle = 3 \langle h_1, \eta_2 \rangle$, **decoupling $a_2(\tau)$ exactly from all orthogonal continuum modes at $\mathcal{O}(\varepsilon^2)$!** Thus $a_2(\tau)$ obeys the exact inhomogeneous ODE:

$$a_2''(\tau) + 3 a_2(\tau) = -\frac{9\pi}{16}\cos^2(\sqrt{3}\tau) = -\frac{9\pi}{32}\bigl(1 + \cos(2\sqrt{3}\tau)\bigr), \qquad a_2(0) = a_2'(0) = 0,$$

whose unique solution (machine-checked via `HasDerivAt` in `EmergentKleinGordon.second_harmonic_discriminator_ode`) is:

$$a_2(\tau) = \frac{\pi}{32}\bigl[\cos(2\sqrt{3}\tau) + 2\cos(\sqrt{3}\tau) - 3\bigr].$$

Forming the sign-even $\pm\varepsilon$ combination cancels all odd powers ($\varepsilon, \varepsilon^3, \dots$) identically:

$$g_\varepsilon(\tau) \equiv \frac{a(+\varepsilon, \tau) + a(-\varepsilon, \tau)}{2\varepsilon^2} \xrightarrow{\varepsilon \to 0} \frac{\pi}{32}\bigl[\cos(2\sqrt{3}\tau) + 2\cos(\sqrt{3}\tau) - 3\bigr],$$

whereas any linear Klein–Gordon update satisfies $a_{\text{lin}}(+\varepsilon, \tau) + a_{\text{lin}}(-\varepsilon, \tau) \equiv 0$ identically!

### Exact Orthogonal Continuum Leakage at $\mathcal{O}(\varepsilon^2) \to \mathcal{O}(\varepsilon^3)$ (`entry_1557`)

While $a_2(\tau)$ is exact, the quadratic source $-6 f_0 h_1^2$ is not purely proportional to $h_1$:

$$\|6 f_0 h_1^2\|^2 = 36 \int_{-1}^1 z^6(1-z^2)\,dz = \frac{16}{7}, \qquad \frac{\langle h_1, 6 f_0 h_1^2\rangle^2}{\langle h_1, h_1\rangle} = \frac{27\pi^2}{128}.$$

The bound fraction is $\frac{189\pi^2}{2048} \approx 91.08\%$, leaving a strictly positive orthogonal residual $\frac{16}{7} - \frac{27\pi^2}{128} > 0$ ($8.92\%$ of the squared norm, proven formally in `orthogonal_continuum_leakage_strictly_positive`) that drives odd continuum modes $\eta_{2,\perp}$ at $\mathcal{O}(\varepsilon^2)$. Those driven continuum modes feed back into $a''(\tau)$ at $\mathcal{O}(\varepsilon^3)$ via $-12 f_0 h_1 \eta_{2,\perp}$, so $12/35$ is exact at the initial pure-shape kick ($\tau = 0$), **not** a closed 1-mode cubic ODE for arbitrary $\tau > 0$.

---

## 4. Full 4+1D Nonlinear Wall PDE Evolution Results

Using a C99 symplectic velocity-Verlet kernel cross-checked against pure NumPy to `3.82e-17`, we ran 100 full 4+1D evolutions ($N_x = 16$, $L = 8\pi$, $Y = 12w$, $\Delta u = 0.05$, $N_y = 481$, relaxed odd static wall $f_*$ with residual $< 10^{-13}$) with continuous Variable Projection (VarPro) frequency extraction:

| Width $w$ | Mode $\vec{n}$ | Split | $\hat{k}_{\text{exact}}$ | $\omega_0$ (Goldstone) | $\omega_1$ (Shape) | $\omega_1^2 - \omega_0^2$ | Rel. Err vs $3/w^2$ |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1.0 | $(0,0,0)$ | train | 0.000000 | 0.000000 | 1.731972 | 2.999726 | `9.13e-05` |
| 1.0 | $(1,0,0)$ | train | 0.248397 | 0.248397 | 1.749696 | 2.999735 | `8.82e-05` |
| 1.0 | $(2,0,0)$ | train | 0.487248 | 0.487247 | 1.799211 | 2.999750 | `8.33e-05` |
| 1.0 | $(1,2,0)$ | train | 0.546911 | 0.546910 | 1.816278 | 2.999756 | `8.13e-05` |
| 1.0 | $(2,2,2)$ | train | 0.843938 | 0.843923 | 1.926662 | 2.999819 | `6.03e-05` |
| 1.0 | $(4,0,0)$ | train | 0.900316 | 0.900346 | 1.952017 | 2.999748 | `8.41e-05` |
| 1.0 | $(3,1,2)$ | **held-out oblique** | 0.894142 | 0.894172 | 1.949177 | 2.999748 | `8.40e-05` |
| 1.5 | $(0,0,0),(2,0,0),(2,2,2)$ | train width | $0 \dots 0.8439$ | $0 \dots 0.8439$ | $1.1546 \dots 1.4302$ | $1.33321 \dots 1.33327$ | $\le 9.13\times 10^{-5}$ |
| 0.5 | $(0,0,0),(2,0,0),(2,2,2),(3,1,2)$ | **held-out width** | $0 \dots 0.8941$ | $0 \dots 0.8941$ | $3.4639 \dots 3.5775$ | $11.99891 \dots 11.99899$ | $\le 9.13\times 10^{-5}$ |

- **Zero-parameter bulk vacuum ratio:** $\omega_1^2(0)/\omega_{\text{bulk}}^2(0) = 0.749921$ (exact $3/4 = 0.75$, rel. err `1.06e-04`) at BOTH $w = 1.0$ and $w = 0.5$.
- **Inverse-width scaling:** $\omega_1^2(w=0.5)/\omega_1^2(w=1.0) = 4.000000$ (exact $4$).
- **Domain convergence ($Y = 16w$ vs $Y = 12w$):** $\max|\Delta\omega_1| = 2.05\times 10^{-7}$; static Hessian $\mathcal{O}(\Delta u^2)$ convergence ratios `(4.018, 4.005)` with bound states invariant to $< 10^{-7}$ while the continuum box floor drops from `4.0222` to `4.0116`.
- **Exact $\pm\varepsilon$ nonlinear discriminator ($\tau \in [0, 15]$):**
  - $\varepsilon = \pm 0.005$: relative RMS error vs $\frac{\pi}{32}[\cos(2\sqrt{3}\tau) + 2\cos(\sqrt{3}\tau) - 3]$ is **`3.555e-04`** (`0.036%`).
  - $\varepsilon = \pm 0.010$: relative RMS error is **`4.919e-04`**.
  - **Exposing linear KG control:** $\max|g_{\text{lin}}(\tau)| = \mathbf{0.000\times 10^0}$ (identically zero).

---

## 5. Blind Post-Numeric Symbolic Discovery (PySR 2.7.3 & PySINDy 2.1.0)

### 5.1 PySR 2.7.3 Blind Dispersion Discovery (Strict Zero-Leakage Holdout)

Using ONLY the dynamically measured Goldstone frequency $k_{\text{eff}} = \omega_0(\vec{n})$ (no analytic $\hat{k}$ formula):

1. **1D Dispersion at $w = 1.0$** (trained on 6 modes; oblique `(3,1,2)` strictly held out):
   - Discovered: $\omega_1 = \sqrt{k_{\text{eff}}^2 + 2.999754}$ (and $\omega_1^2 = k_{\text{eff}}^2 + 2.999756$).
   - **Blind held-out `(3,1,2)`:** predicted `1.949179` vs measured `1.949177` (**rel. err = `7.81e-07`**).
2. **2D Dispersion & Wall-Width Scaling** (trained on 6 modes at $w = 1.0$ + 3 modes at $w = 1.5$; BOTH oblique `(3,1,2)` and the ENTIRE width $w = 0.5$ where $m_1 = 2\sqrt{3}$ strictly held out):
   - Discovered:
     $$\omega_1(k_{\text{eff}}, w) = \sqrt{k_{\text{eff}}^2 + \frac{2.999758}{w^2}}.$$
   - **Blind held-out `(3,1,2)` at $w = 1.0$:** **rel. err = `1.29e-06`**.
   - **Blind held-out OOD width $w = 0.5$ (all 4 modes):** **max rel. err = `5.29e-06`**.

### 5.2 PySINDy 2.1.0 Nonlinear Oscillator & Continuum-Feedback Discovery

1. **Exact sign-even $\pm\varepsilon$ transient ODE ($\tau \in [0, 15]$):**
   - Discovered: $\ddot{g} = -2.99989\,g - 1.76725\cos^2(\sqrt{3}\tau)$.
   - $c_1 = 2.99989$ (exact $3$, rel. err `3.67e-05`), $c_2 = 1.76725$ (exact $9\pi/16 = 1.76715$, rel. err **`6.08e-05`**).
   - **Exposing linear KG control:** $c_2 = \mathbf{0.00\times 10^0}$.
2. **Exact initial-kick polynomial ($\varepsilon$-sweep at $\tau = 0$):**
   - Discovered: $a''(0) = -2.99991\,a - 1.76719\,a^2 - 0.34286\,a^3$, matching $(3,\; 9\pi/16 = 1.76715,\; 12/35 = 0.34286)$ to $< 3.2\times 10^{-5}$.
3. **Multi-amplitude finite-time 4+1D PDE trajectories ($\varepsilon \in \{\pm 0.01, \pm 0.02, \pm 0.04\}$):**
   - Early window ($\tau \le 4$): $\ddot{a} = -2.99972\,a - 1.76717\,a^2 - 0.32843\,a^3$ ($c_2$ err `1.31e-05`).
   - Full window ($\tau \le 15$): $\ddot{a} = -2.99971\,a - 1.76729\,a^2 - 0.32612\,a^3$ ($c_2$ err `8.32e-05`).
   - As predicted analytically by `entry_1557` and our Lean theorem `orthogonal_continuum_leakage_strictly_positive`, $c_1 \approx 3$ and $c_2 \approx 9\pi/16$ remain intact, while $c_3^{\text{eff}} = 0.3261$ shifts cleanly below bare $12/35 = 0.3429$ due to $\mathcal{O}(\varepsilon^2)$ driven odd continuum modes feeding back at $\mathcal{O}(\varepsilon^3)$.
