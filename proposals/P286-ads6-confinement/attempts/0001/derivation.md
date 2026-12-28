# P286 — Row 22 Strong Confinement: 6D $\mathrm{AdS}_6$ Holographic Wilson Loop, ANO Bogomol'nyi Flux Tube & Post-Numeric Symbolic Laws

Building directly on `P282`'s bulk-NEC-exact UV-capped vacuum 6D Einstein $\mathrm{AdS}_6$ soliton cigar ($r \in [r_0, r_{\mathrm{UV}}]$, $r_{\mathrm{UV}}/r_0 = 10$, proper half-length $S = \frac{2}{5}\operatorname{asinh}\sqrt{10^5 - 1} = 2.5798429652$, warp factor $a(s) = \cosh^{2/5}(5s/2)$), `P286` derives and verifies **linear quark confinement** via two complementary, mutually consistent mechanisms on the exact same `P282` geometry and scale:
1. **Holographic Nambu–Goto Wilson loop** on the 6D $\mathrm{AdS}_6$ soliton cigar: proving that the smooth IR cigar cap $a(0) = 1 > 0$ strictly enforces an IR area law $\lim_{L\to\infty} V_{\mathrm{reg}}(L)/L = T_s a(0)^2 = T_s$ with exact glueball mass-gap screening exponent $\kappa_{\mathrm{IR}} = \sqrt{5}$ and UV conformal Coulombic crossover $-c_{\mathrm{AdS}} T_s / L$, contrasted against deconfined pure-$\mathrm{AdS}$ ($a_{\min} = 0$) and unwarped flat-slab ($a(s) \equiv 1$) controls.
2. **Dual-superconductor Abrikosov–Nielsen–Olesen (ANO) Bogomol'nyi flux tube**: solving the singularity-free log-radius radial BVP at the BPS critical point $\tilde{\lambda} = 1/2$ ($\kappa_{\mathrm{GL}} = m_H/m_V = 1$) to `6.14e-11` Bogomol'nyi precision, verifying Type-I ($\tilde{\lambda} = 0.25$, attractive) and Type-II ($\tilde{\lambda} = 1.0$, repulsive) controls, and matching `P282`'s vector scale $m_V = m_\rho = 775.26\ \mathrm{MeV}$ to obtain $\sigma = 0.9451\ \mathrm{GeV/fm}$ (`0.18649 GeV^2`).
3. **Deterministic post-numeric symbolic law extraction & formal Lean 4.37.1 proof closure** (`formal/Emergence/AdS6Confinement.lean`, zero `sorry`, standard axioms only).

---

## 1. 6D $\mathrm{AdS}_6$ Holographic Wilson Loop on `P282`

### 1.1 Induced Worldsheet Action, Beltrami First Integral & $s$-Gauge ODE

On `P282`'s 5D antipodal diameter probe ($\theta \in \{0, 2\pi/5\}$, $L_{\mathrm{AdS}} = r_0 = 1$), the induced metric in proper distance $s \in [0, S]$ is
$$ds_5^2 = a(s)^2 (-dt^2 + dx^2 + dy^2 + dz^2) + ds^2, \qquad a(s) = \cosh^{2/5}\!\left(\frac{5s}{2}\right) = r(s), \qquad ds = \frac{dr}{r\sqrt{f(r)}}, \quad f(r) = 1 - r^{-5}.$$
Consider a static quark–antiquark pair separated by distance $L$ along $x \in [-L/2, L/2]$ anchored at the UV boundary $s(\pm L/2) = S$ ($r = r_{\mathrm{UV}} = 10$), with symmetric hanging profile $s(x) = s(-x)$ reaching a smooth turning point $s(0) = s_0 \in (0, S)$ ($s'(0) = 0$, $r_* = a(s_0) \in (1, r_{\mathrm{UV}})$). In static gauge $(\tau, \sigma) = (t, x)$, the induced worldsheet metric has $h_{tt} = -a(s)^2$ and $h_{xx} = a(s)^2 + (s')^2$, yielding the Nambu–Goto action
$$S_{\mathrm{NG}} = -T_s \int dt \int_{-L/2}^{L/2} dx \, \mathcal{L}(s, s'), \qquad \mathcal{L}(s, s') = a(s)\sqrt{a(s)^2 + (s')^2} = \sqrt{r^4 + \frac{(r')^2}{f(r)}}.$$
Since $\partial \mathcal{L}/\partial x = 0$, the **exact Beltrami first integral** is conserved along the worldsheet:
$$H \equiv \mathcal{L} - s' \frac{\partial \mathcal{L}}{\partial s'} = \frac{a(s)^3}{\sqrt{a(s)^2 + (s')^2}} = a(s_0)^2 = r_*^2.$$
The Euler–Lagrange equation $\frac{d}{dx}(\partial \mathcal{L}/\partial s') - \partial \mathcal{L}/\partial s = 0$ simplifies identically (verified symbolically in `SymPy`) to the second-order $s$-gauge ODE
$$s''(x) = 2 a(s)\,a'(s) + 3 \frac{a'(s)}{a(s)}\,(s'(x))^2, \qquad \frac{dH}{dx}\Big|_{\text{on-shell}} \equiv 0.$$

### 1.2 Turning-Point Integrals, UV Regularization & Exact Force Identity

Solving the Beltrami identity for $s'(x) > 0$ on $x \in (0, L/2]$ gives
$$(s')^2 = \frac{a(s)^2\big(a(s)^4 - a(s_0)^4\big)}{a(s_0)^4},$$
from which the boundary separation $L(s_0)$ and UV-regulated static potential $V_{\mathrm{reg}}(L)$ (subtracting the self-energy $2 T_s \int_0^S a(s)\,ds = 2 T_s \int_1^{r_{\mathrm{UV}}} \frac{dr}{\sqrt{f(r)}}$ of two straight disconnected strings hanging down to the cigar tip $s = 0$) take the exact, algebraically cancellation-free form:
$$L(r_*) = 2 \int_{r_*}^{r_{\mathrm{UV}}} \frac{r_*^2}{r^2\sqrt{f(r)}\sqrt{r^4 - r_*^4}}\,dr,$$
$$\frac{V_{\mathrm{reg}}(r_*)}{T_s} = 2 \int_{r_*}^{r_{\mathrm{UV}}} \frac{1}{\sqrt{f(r)}}\!\left(\frac{r^2}{\sqrt{r^4 - r_*^4}} - 1\right) dr - 2 \int_1^{r_*} \frac{dr}{\sqrt{f(r)}} = 2 \int_{r_*}^{r_{\mathrm{UV}}} \frac{r_*^4\,dr}{\sqrt{f(r)}\sqrt{r^4 - r_*^4}\,(r^2 + \sqrt{r^4 - r_*^4})} - 2 \int_1^{r_*} \frac{dr}{\sqrt{f(r)}}.$$
By the Hamilton–Jacobi / Legendre relation on the action functional $V_{\mathrm{reg}}(L) = \min_{s(\cdot)} \big[T_s \int_{-L/2}^{L/2} \mathcal{L}\,dx - V_{\mathrm{self}}\big]$, the instantaneous quark–antiquark confining force is given **exactly** by the Beltrami constant:
$$F(L) \equiv \frac{dV_{\mathrm{reg}}}{dL} = T_s\, H = T_s\, a(s_0)^2 = T_s\, r_*^2.$$

### 1.3 Exact IR Area-Law Theorem & Glueball Mass-Gap Exponent ($\kappa_{\mathrm{IR}} = \sqrt{5}$)

Because `P282`'s 6D $\mathrm{AdS}_6$ soliton cigar terminates smoothly at $s = 0$ with strictly positive warp floor $a(s) = \cosh^{2/5}(5s/2) \ge a(0) = 1 > 0$:
1. **Universal bare lower bound:** For every hanging profile $s(x)$, $\mathcal{L}(s, s') = a\sqrt{a^2 + (s')^2} \ge a^2 \ge a(0)^2 = 1$, forcing $V_{\mathrm{bare}}(L) \ge T_s a(0)^2 L = T_s L$ (formalized in `Emergence.AdS6Confinement.nambu_goto_ir_area_law_lower_bound`).
2. **Exact IR linear slope & intercept:** Setting $r_* = 1 + \epsilon$ ($\epsilon \to 0^+$), the tip neighborhood $f(r) = 5(r-1) + O((r-1)^2)$ and $r^4 - r_*^4 = 4(r - r_*) + O((r - r_*)^2)$ produces a logarithmic divergence in separation:
   $$L(\epsilon) = \frac{1}{\sqrt{5}}\ln\!\left(\frac{1}{\epsilon}\right) + O(1) \xrightarrow{\epsilon \to 0^+} \infty,$$
   while the force approaches $T_s a(0)^2 = T_s$ exponentially from above:
   $$F(L) = T_s (1 + \epsilon)^2 = T_s\big(1 + A\, e^{-\sqrt{5}\,L} + O(e^{-2\sqrt{5}\,L})\big) \implies \lim_{L\to\infty} \frac{V_{\mathrm{reg}}(L)}{L} = T_s\, a(0)^2 = T_s.$$
   The exact IR intercept $C_{\mathrm{IR}}(r_{\mathrm{UV}}) = \lim_{L\to\infty}(V_{\mathrm{reg}}(L)/T_s - L)$ is the finite integral
   $$C_{\mathrm{IR}}(r_{\mathrm{UV}}) = 2 \int_1^{r_{\mathrm{UV}}} \frac{1}{\sqrt{1 - r^{-5}}}\!\left(\frac{\sqrt{r^4 - 1}}{r^2} - 1\right) dr = -0.7380132412 \quad (r_{\mathrm{UV}} = 10; \quad -0.7383465787 \text{ at } r_{\mathrm{UV}} \to \infty).$$
3. **Exact UV conformal Coulombic limit ($r_* \gg 1$, $r_{\mathrm{UV}} \gg r_*$):** Since $f(r) = 1 - r^{-5} \to 1$, the cigar smoothly reduces to Maldacena's pure-$\mathrm{AdS}$ conformal Coulomb law:
   $$L_{\mathrm{AdS}}(r_*) = \frac{2 I_0}{r_*}, \qquad \frac{V_{\mathrm{AdS}}(r_*)}{T_s} = -2 r_* I_0 \implies V_{\mathrm{AdS}}(L) = -\frac{c_{\mathrm{AdS}}\, T_s}{L}, \qquad c_{\mathrm{AdS}} = 4 I_0^2 = \frac{8\pi^3}{\Gamma(1/4)^4} \approx 1.4355400221,$$
   where $I_0 = \int_1^\infty \frac{dy}{y^2\sqrt{y^4 - 1}} = \frac{\sqrt{2}\pi^{3/2}}{\Gamma(1/4)^2}$.

### 1.4 Exposing Controls

- **Pure-$\mathrm{AdS}$ control ($f(r) \equiv 1$, $a(s) = e^s$, $\inf a = 0$, no IR cap):** Scale invariance forces $V_{\mathrm{AdS}}(L) \cdot L = -c_{\mathrm{AdS}} T_s$ identically and $F_{\mathrm{AdS}}(L) = c_{\mathrm{AdS}} T_s / L^2 \to 0$ as $L \to \infty$ (**deconfined**, $\sigma_{\mathrm{IR}} = 0$). Numerically at $L = 6.456$, $F_{\mathrm{AdS}} = 0.0344 \ll 1.0000 = F_{\mathrm{cigar}}$, while $V_{\mathrm{AdS}} \cdot L = -1.435540022$ matches $-c_{\mathrm{AdS}}$ to `2.79e-13`.
- **Unwarped flat-slab control ($a(s) \equiv 1$ on $[-S, S]$):** $s'(x) \equiv 0$, yielding pure linear $V_{\mathrm{flat}}(L) = T_s L$ with **zero UV Coulombic singularity** ($\alpha_{\mathrm{UV}} = 0$).

---

## 2. Dual-Superconductor ANO Bogomol'nyi Flux Tube & `P282` Scale Match

### 2.1 Action, Exact Bogomol'nyi Completion & First-Order BPS Equations

In the dual-superconductor description of chromoelectric flux confinement, a condensed magnetic Higgs field $\Phi$ (vacuum $|\Phi| = v/\sqrt{2}$) coupled to a dual Abelian gauge field $C_\mu$ (magnetic coupling $g_m$, field strength $B = \partial_1 C_2 - \partial_2 C_1$) has 2D transverse energy functional per unit flux-tube length:
$$\mathcal{E}_{2\mathrm{D}} = \int d^2 x \left[\frac{1}{2} B^2 + |D_i \Phi|^2 + \frac{\lambda}{2}\!\left(|\Phi|^2 - \frac{v^2}{2}\right)^2\right], \qquad D_i = \partial_i - i g_m C_i.$$
Small fluctuations yield exact vector and Higgs masses $m_V = g_m v$ and $m_H = \sqrt{\lambda}\,v$, with Ginzburg–Landau ratio $\kappa_{\mathrm{GL}} \equiv m_H / m_V = \sqrt{\lambda}/g_m$ and dimensionless quartic coupling $\tilde{\lambda} \equiv \frac{1}{2}\kappa_{\mathrm{GL}}^2 = \frac{\lambda}{2 g_m^2}$. For an axially symmetric winding-$n$ flux tube $\Phi = \frac{v}{\sqrt{2}} f(\tilde{r}) e^{i n\theta}$, $C_\theta = \frac{a(\tilde{r})}{g_m r}$ in dimensionless radius $\tilde{r} = m_V r = g_m v r$, the radial Euler–Lagrange equations and energy per unit length are:
$$f'' + \frac{f'}{\tilde{r}} - \frac{(n - a)^2}{\tilde{r}^2} f - \tilde{\lambda}(f^2 - 1) f = 0, \qquad a'' - \frac{a'}{\tilde{r}} + (n - a) f^2 = 0,$$
$$T_n = 2\pi v^2 \int_0^\infty \tilde{r}\,d\tilde{r} \left[\frac{1}{2}\!\left(\frac{a'}{\tilde{r}}\right)^2 + \frac{1}{2}(f')^2 + \frac{1}{2}\frac{(n-a)^2 f^2}{\tilde{r}^2} + \frac{\tilde{\lambda}}{4}(f^2 - 1)^2\right].$$
At the **Bogomol'nyi critical point** $\tilde{\lambda} = 1/2$ ($\kappa_{\mathrm{GL}} = 1 \iff m_H = m_V$), completing the square gives the exact identity (verified both in `SymPy` and machine-checked in Lean 4):
$$\mathcal{E}_{\mathrm{BPS}}(\tilde{r}) = \frac{1}{2}\!\left(\frac{a'}{\tilde{r}} \mp \frac{1 - f^2}{2}\right)^2 + \frac{1}{2}\!\left(f' \mp \frac{(n-a) f}{\tilde{r}}\right)^2 \pm \frac{1}{2\tilde{r}}\frac{d}{d\tilde{r}}\!\big[(n - a)(f^2 - 1)\big].$$
Integrating $2\pi \tilde{r}\,\mathcal{E}_{\mathrm{BPS}}$ with boundary conditions $f(0) = a(0) = 0$, $f(\infty) = 1$, $a(\infty) = n$ yields the exact topological lower bound and quantized flux:
$$T_n \ge \pi |n| v^2, \qquad \Phi_B = \int B\,d^2 x = \frac{2\pi}{g_m}\int_0^\infty a'(\tilde{r})\,d\tilde{r} = \frac{2\pi n}{g_m},$$
saturated if and only if the first-order BPS equations $a'/\tilde{r} = \operatorname{sgn}(n)(1 - f^2)/2$ and $f' = \operatorname{sgn}(n)(n-a)f/\tilde{r}$ hold identically.

### 2.2 Singularity-Free Log-Radius Solver & Non-BPS Type-I / Type-II Controls

Changing variables to $x = \ln \tilde{r} \in [\ln 10^{-5}, \ln 20]$ eliminates the $1/\tilde{r}$ coordinate singularity completely ($f_{xx} = (n-a)^2 f + \tilde{\lambda} e^{2x}(f^2-1)f$, $a_{xx} = 2 a_x - e^{2x}(n-a)f^2$, with exact regular inner Robin BCs $f_x = |n| f$, $a_x = 2 a$). Solving via `scipy.integrate.solve_bvp` (`tol=1e-10`) and 40-panel 32-pt Gauss–Legendre integration gives:

| Regime | $\tilde{\lambda}$ | $\kappa_{\mathrm{GL}}$ | $T_1 / (\pi v^2)$ | $|\Phi_1 g_m / (2\pi) - 1|$ | $T_2 - 2 T_1$ ($v^2$) | Inter-vortex force |
|---|---:|---:|---:|---:|---:|---|
| Type I control | `0.25` | `0.7071` | `0.867910290` | `2.03e-11` | `-0.231471` | Attractive |
| **BPS critical** | **`0.50`** | **`1.0000`** | **`0.999999999939`** (`err 6.14e-11`) | **`2.50e-11`** | **`+3.07e-10`** | **Zero force (BPS)** |
| Type II control | `1.00` | `1.4142` | `1.156760941` | `3.08e-11` | `+0.331858` | Repulsive |

At the BPS point, the integrated squared first-order BPS residual is `2.48e-16` (machine precision), and $n = 2$ satisfies $|T_2/(2\pi v^2) - 1| = 1.25 \times 10^{-11}$.

### 2.3 Matching to `P282` Physical Scale & Charmonium Verification

Anchoring the dual vector mass to `P282`'s $\rho$-meson scale $m_V = m_\rho = 0.77526\ \mathrm{GeV}$ with canonical magnetic coupling $g_m = \sqrt{2}\, g_{\mathrm{dual}} = 3.18198$ ($g_{\mathrm{dual}} = 2.25$ in the `P279`/`M13.12` convention, equivalently Dirac-dual strong coupling $\alpha_s = \pi/g_m^2 = 0.3103$ from $g_m g_s = 2\pi$) gives:
$$v_{\mathrm{dual}} = \frac{m_V}{g_m} = 0.24364\ \mathrm{GeV} \implies \sigma = T_1 = \pi v_{\mathrm{dual}}^2 = 0.18649\ \mathrm{GeV}^2 = 0.9451\ \mathrm{GeV/fm},$$
squarely inside the Lattice QCD window `0.90–1.00 GeV/fm`! Setting the fundamental holographic string tension $T_s = \sigma = 0.9451\ \mathrm{GeV/fm}$ unifies the holographic IR area law with the dual-superconductor BPS flux tube. Solving the radial charmonium Schrödinger equation ($m_c = 1.32\ \mathrm{GeV}$, $\alpha_s = 0.36$) in $V_{\mathrm{Cornell}}(r) = -\frac{4\alpha_s}{3r} + \sigma r$ gives $\Delta E_{2S\text{--}1S} = 619.4\ \mathrm{MeV}$ (within `+5.1%` of PDG $\psi(2S) - J/\psi = 589.2\ \mathrm{MeV}$), whereas the exposing unconfined mutation ($\sigma = 0$) collapses to `82.2 MeV` (failing by `7.2x`).

---

## 3. Deterministic Post-Numeric Symbolic Law Extraction

Running on the verified 30-point 6D $\mathrm{AdS}_6$ Wilson-loop sweep ($\hat{L} \in [0.423, 6.456]$, `Q24 -> Q48` convergence `2.00e-15`, DOP853 Beltrami conservation `5.37e-14`, central-FD force agreement `1.04e-7`):
1. **Exact asymptotic rational/analytic extraction (`SymPy nsimplify`):**
   - Deepest IR force $F(\hat{L}_{\max}) = 1.0000020 \xrightarrow{\mathrm{nsimplify}} 1 = a(0)^2$.
   - IR exponential mass-gap decay $-\frac{d}{d\hat{L}}\ln(F(\hat{L}) - 1) = 2.23655 \implies \kappa_{\mathrm{IR}}^2 = 5.00215 \xrightarrow{\mathrm{nsimplify}} 5$ (recovering the exact bulk dimension $d = 5$ in $f(r) = 1 - r^{-5}$!).
   - Free-exponent nonlinear Yukawa–Cornell fit independently discovers $\mu = 2.236056$ vs. $\sqrt{5} = 2.236068$ (`5.19e-6` relative error!).
2. **Exhaustive sparse BIC symbolic model selection** over the 7-function basis library $\{1/\hat{L}, e^{-\sqrt{5}\hat{L}}/\hat{L}, \ln\hat{L}, 1, e^{-\sqrt{5}\hat{L}}, \hat{L}, \hat{L}^2\}$:
   - **6D $\mathrm{AdS}_6$ soliton cigar (full 30-point sweep):** Uniquely selects the **glueball-screened holographic Cornell law** (`BIC = -389.26` vs. `-150.77` for unscreened 3-term Cornell, $\Delta\mathrm{BIC} = 238.5$):
     $$\hat{V}(\hat{L}) = -\frac{1.4970}{\hat{L}} e^{-\sqrt{5}\hat{L}} + 1.00051\,\hat{L} - 0.74062 - 0.77673\,e^{-\sqrt{5}\hat{L}}, \qquad \text{rel.\ RMS} = 4.81 \times 10^{-4} < 10^{-3},$$
     recovering $\hat{\sigma} = 1.00051$ (`0.05%` of exact $1$) and $\hat{C} = -0.74062$ (`0.35%` of exact $C_{\mathrm{IR}} = -0.73801$). The baseline unscreened 3-term Cornell fit has `2.71%` global RMS on the full 15× holographic sweep specifically because the bulk cigar's glueball mass gap $\mu = \sqrt{5}$ exponentially screens the $-1/\hat{L}$ Coulomb tail in the IR.
   - **Dual-superconductor + OGE Cornell potential** $V_{\mathrm{Cornell}}(r) = -\frac{4\alpha_s}{3r} + \sigma_{\mathrm{BPS}} r + C_0$: Uniquely selects exact 3-term Cornell $-\alpha/r + \sigma r + C_0$ with `rel. RMS = 2.20e-16` (`BIC = -2164.86`).
   - **Controls:** On pure-$\mathrm{AdS}$, uniquely selects 1-term conformal Coulomb $-1.435540/\hat{L}$ (`rel. RMS = 5.94e-14`); on the unwarped flat slab, uniquely selects 1-term pure linear $\hat{V} = \hat{L}$ (`rel. RMS = 0.0`).

---

## 4. Machine-Checked Formal Verification (Lean 4.37.1)

Module `formal/Emergence/AdS6Confinement.lean` (imported and axiom-audited in `formal/Emergence.lean`, zero `sorry`, zero warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only) formally proves all four structural pillars:
1. Beltrami positivity, turning-point saturation, exact algebraic identity, and IR area-law lower bound whenever $a(s) \ge a_0 > 0$ (plus `ads6_cigar_cosh_floor`: $\cosh(5s/2) \ge 1$).
2. Scale invariance of pure-$\mathrm{AdS}$ Coulomb scaling ($V \cdot L = -c T_s$) and strict non-existence of any positive IR string tension when $a_{\min} = 0$.
3. Exact Bogomol'nyi completion of squares for both vortex/antivortex signs at $\tilde{\lambda} = 1/2$, pointwise lower bound $\mathcal{E}_{\mathrm{BPS}} \ge |J_{\mathrm{top}}|$, exact saturation iff both first-order BPS equations hold, integrated bound $T_n \ge \pi |n| v^2$, and Type-I vs. Type-II quartic coupling shift.
4. Cornell force positivity $F(L) = \alpha/L^2 + \sigma > \sigma > 0$, strict potential monotonicity and Bachas midpoint concavity ($V''(L) = -2\alpha/L^3 < 0$), strict force decrease and midpoint convexity ($F''(L) = 6\alpha/L^4 > 0$), and the asymptotic slope–force sandwich $(V(L) - C)/L < \sigma < F(L)$.
