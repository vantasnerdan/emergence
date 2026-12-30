# P298 (`row-18-mesons`): Exact Tangential Curvature Shift, KSRF-II Resolution, Parseval Closure, Joined Baryon Audit, $SU(3)$ Meson Octet, and Separate Weak $\Lambda^0 \to p\pi^-$

## 1. Executive Summary

Minimal 5D Yang–Mills reduction on any smooth positive warp factor $a(s)$ satisfies the universal tower sum rule $\sum_{n\text{ even}} g_n^2 / m_n^2 = 1/(3 f_\pi^2)$, which enforces the lower bound $\text{KSRF-II} = m_\rho^2 / (2 g_{\rho\pi\pi}^2 f_\pi^2) \ge 3/2$ (`P280`/`P282`: $\text{KSRF-II}_0 = 1.5013$, $\Gamma_0(\rho \to \pi\pi) = 97.87\text{ MeV}$ vs PDG $147.4 \pm 0.8\text{ MeV}$).

Implementing and independently auditing Marvin's exact derivation (`entries 1653, 1657, 1658, 1659, 1660`) on the `P282` NEC-exact UV-capped 6D $\mathrm{AdS}_6$ soliton 5D antipodal diameter probe ($r_{\text{UV}}/r_0 = 10$, $a(s) = \cosh^{2/5}(5s/2)$, $S = 2.5798429652$), we replace **only** the tangential Yang–Mills curvature square $\operatorname{tr}(F_{\mu\nu}^2) \to \operatorname{tr}(\mathcal{F}_{\mu\nu}^2)$, where
$$\mathcal{F}_{\mu\nu} = F_{\mu\nu} + i a(s)^2 c(s) [F_{\mu s}, F_{\nu s}], \qquad c(s) = \bar{c}\,\frac{B(s)}{P(s)} = \frac{3}{2}\,\bar{c}\,X(s).$$

Fixing the single dimensionless coupling $\bar{c}$ exclusively from **one independent radiative-pion input**—the PIBETA axial form factor $F_A(0) = 0.0119$ (constrained) or $0.0117$ (unconstrained), with **zero fit to $\rho \to \pi\pi$**—resolves the KSRF-II deficit while preserving every quadratic meson mass ($m_\rho, m_{a_1} = 1302.6\text{ MeV}, m_{\rho'} = 1846.0\text{ MeV}$), $f_\pi$, $L_{10}$, and $g_\omega = 8.6883$, and closes the exact spectral-vs-local Parseval sum rule to $4.91 \times 10^{-15}$ across 60 Sturm–Liouville KK modes.

---

## 2. Exact Analytic Closure on the `P282` Background

### 2.1 Background Geometry and Profiles

On the UV-capped `P282` probe ($r_{\text{UV}} = 10$, $u_{\max} = \sqrt{r_{\text{UV}}^5 - 1}$, $S = \frac{2}{5}\operatorname{asinh}(u_{\max}) = 2.5798429652$, $a(s) = \cosh^{2/5}(5s/2)$):
$$v(s) = \int_0^s \frac{ds'}{a(s')^2}, \quad V = v(S) = 0.7308187889, \quad h(s) = \frac{1 + v(s)/V}{2}, \quad P(s) = h'(s) = \frac{1}{2 V a(s)^2},$$
$$X(s) = 4 h(s)(1 - h(s)) = 1 - \left(\frac{v(s)}{V}\right)^2, \qquad B(s) = 6 h(s)(1 - h(s)) h'(s) = \frac{3}{2} X(s) P(s).$$
Both $X(s)$ and $B(s)$ are strictly even on $[-S, S]$ and vanish at $s = \pm S$, with exact unit baryon transgression normalization $\int_{-S}^S B(s)\,ds = \left[3 h^2 - 2 h^3\right]_0^1 = 1$.

The 5D bulk action with shifted tangential curvature is
$$S_{5\text{D}} = -\frac{1}{2 g_5^2} \int d^4x \int_{-S}^S ds\,\operatorname{tr}\!\left(\mathcal{F}_{\mu\nu}\mathcal{F}^{\mu\nu} + 2 U^2 a(s)^2 F_{\mu s} F^{\mu}{}_{s}\right), \qquad \operatorname{tr}(T^a T^b) = \frac{1}{2}\delta^{ab}.$$
Because $[F_{\mu s}, F_{\nu s}] = \mathcal{O}(A^2)$, the shift contributes **zero** quadratic $\mathcal{O}(A^2)$ terms to $\operatorname{tr}(\mathcal{F}_{\mu\nu}^2)$. Hence:
- The Dirichlet Sturm–Liouville problem $-\partial_s(a^2 \partial_s \psi_n) = \lambda_n \psi_n$, $\psi_n(\pm S) = 0$, $\int_{-S}^S \psi_n^2\,ds = 1$ is completely invariant: $\lambda_\rho = 3.519464$, $U = m_\rho/\sqrt{\lambda_\rho} = 413.2464\text{ MeV}$, $m_{a_1} = 1302.58\text{ MeV}$, $m_{\rho'} = 1845.99\text{ MeV}$.
- The pion decay constant $f_\pi^2 = \frac{2 U^2}{g_5^2 V}$ ($g_5 = 7.398561$), $L_{10} = -\frac{1}{4g_5^2}\int_{-S}^S X\,ds = -0.0072449$, the photon bulk norm $2S/g_5^2$, and the topological 5D Chern–Simons coupling $g_\omega = \frac{N_c}{2} g_5 \langle \psi_\rho, B\rangle = 8.688335$ are identically unchanged.

### 2.2 Exact Equivalence of All Three Extraction Routes

#### Route (a): External-Source Axial-Gauge Functional
In axial gauge $A_s = 0$ with $A_\mu(x,s) = (1 - h(s)) l_\mu(x) + h(s) r_\mu(x)$ and $\Delta_\mu = r_\mu - l_\mu$:
$$F_{\mu s} = -P(s)\Delta_\mu, \qquad F_{\mu\nu} = (1-h) F_{\mu\nu}^L + h F_{\mu\nu}^R + \frac{i}{4} X(s) [\Delta_\mu, \Delta_\nu].$$
Adding $+i a^2 c(s) [F_{\mu s}, F_{\nu s}] = +i a^2 c(s) P(s)^2 [\Delta_\mu, \Delta_\nu]$ replaces $X(s)$ everywhere in $\mathcal{F}_{\mu\nu}$ by
$$Y(s) = X(s) + 4 a(s)^2 c(s) P(s)^2 = X(s) + \frac{2}{V} c(s) P(s) = X(s) + \frac{2\bar{c}}{V} B(s).$$
Expanding $-\frac{1}{2 g_5^2}\int_{-S}^S \operatorname{tr}(\mathcal{F}_{\mu\nu}^2)\,ds$ and matching to Gasser–Leutwyler $\mathcal{L}_4$:
$$L_9 = \frac{1}{4 g_5^2} \int_{-S}^S Y(s)\,ds, \qquad L_{10} = -\frac{1}{4 g_5^2} \int_{-S}^S X(s)\,ds,$$
$$\Delta L_9 = L_9 + L_{10} = \frac{1}{4 g_5^2}\int_{-S}^S (Y - X)\,ds = \frac{\bar{c}}{2 g_5^2 V} = \frac{f_\pi^2 \bar{c}}{4 U^2}.$$
The radiative pion axial form factor fixes $\bar{c}$ uniquely without touching $\rho \to \pi\pi$:
$$F_A(0) = \frac{4\sqrt{2}\,m_\pi (L_9 + L_{10})}{f_\pi} \implies \bar{c} = 2 g_5^2 V (L_9 + L_{10}).$$
Numerical extraction from the source integral reproduces $F_A(0)$ to relative error $8.64 \times 10^{-10}$.

#### Route (b): On-Shell Transverse $\rho \leftrightarrow \pi\pi$ Third Variation
In the symmetric chiral frame $A_\mu = v_\mu + (h - 1/2)\Delta_\mu + g_5 \sum_n \psi_n(s) V_\mu^{(n)}(x)$ with $v_\mu = \frac{i}{2f_\pi^2}[\pi, \partial_\mu \pi] + \mathcal{O}(\pi^4)$ and $\Delta_\mu = -\frac{2}{f_\pi}\partial_\mu\pi + \mathcal{O}(\pi^3)$, $F_{\mu s}$ contains no $\mathcal{O}(\pi^2)$ piece, so the entire $\mathcal{O}(V \pi^2)$ interaction comes from the single tangential cross term:
$$\mathcal{L}_{V\pi\pi} = -\frac{i}{4 g_5} \langle \psi_n, Y\rangle \operatorname{tr}\!\left(V_{\mu\nu}^{(n)} [\Delta^\mu, \Delta^\nu]\right) \;\stackrel{\text{on-shell}}{=}\; \left(\frac{g_5 \lambda_n V}{4} \langle \psi_n, Y\rangle\right) \epsilon^{abc} V_\nu^{(n)a} \pi^b \partial^\nu \pi^c.$$
For the lowest vector mode ($n=0$, $\rho$), substituting $Y = X + \frac{2\bar{c}}{V} B$ and $g_\omega = \frac{N_c}{2} g_5 \langle \psi_\rho, B\rangle$ gives the exact shift
$$g_{\rho\pi\pi} = \frac{g_5 \lambda_\rho V}{4}\langle \psi_\rho, Y\rangle = g_0 + d \left(\frac{2 g_\omega}{N_c}\right), \qquad d \equiv \frac{\lambda_\rho \bar{c}}{2}.$$
Direct inner-product overlap and the analytic shift agree to $1.49 \times 10^{-16}$. The tree-level pion charge radius shift is identically
$$\Delta \langle r_\pi^2 \rangle = \frac{12 \Delta L_9}{f_\pi^2} (\hbar c)^2 = 6 d \left(\frac{\hbar c}{m_\rho}\right)^2 = +0.076219\text{ fm}^2.$$
Full tree-level $12 L_9 (\hbar c/f_\pi)^2 = 0.4727\text{ fm}^2$ (vs minimal $0.3965\text{ fm}^2$, PDG $0.434 \pm 0.005\text{ fm}^2$); we explicitly flag that tree-level $12 L_9 / f_\pi^2$ omits NLO 1-loop chiral logarithms ($\Delta_{\text{1-loop}}(\mu=m_\rho) \approx +0.0702\text{ fm}^2$) and renormalization-scale dependence of $L_9^r(\mu)$, whereas the shift $\Delta\langle r_\pi^2\rangle$ is scale-independent at tree level.

#### Route (c): Exact Spectral-vs-Local Parseval Sum Rule (`entry_1659`)
From completeness of the orthonormal Sturm–Liouville basis $\{\psi_n\}$ on $L^2([-S, S])$ (with $Y$ even and $Y(\pm S) = 0$, so all odd modes have $\langle \psi_{\text{odd}}, Y\rangle = 0$):
$$\kappa_{4,\text{new}} = \frac{1}{g_5^2}\int_{-S}^S Y(s)^2\,ds = \frac{1}{g_5^2}\sum_{n\text{ even}} \langle \psi_n, Y\rangle^2 = 4 f_\pi^4 \sum_{n\text{ even}} \frac{(g_n^{\text{new}})^2}{m_n^4},$$
using $\langle \psi_n, Y\rangle = 4 g_n^{\text{new}}/(g_5 \lambda_n V)$ and $16/(g_5^4 V^2 \lambda_n^2) = 4 f_\pi^4 / m_n^4$. Across 60 KK modes (30 even vector modes), the spectral sum matches the local integral $\kappa_{4,\text{new}} = 0.0289952565$ to relative error **$4.91 \times 10^{-15}$**, with $\rho$-pole saturation **$99.48\%$** ($4 f_\pi^4 g_\rho^2 / m_\rho^4 = 0.02884318$).

Because the single $\rho$-pole Bessel lower bound $0.028843$ already exceeds the minimal `P282` value $\kappa_4 = 0.018927$ by $+52.4\%$, any inconsistent port pairing shifted $g_{\rho\pi\pi} = 5.9778$ with old $\kappa_4 = 0.018927$ violates the Parseval sum rule by **$34.72\%$**.

---

## 3. Numerical Summary & Exposing Mutation Controls

| Case | $F_A(0)$ | $\bar{c}$ | $d$ | $g_{\rho\pi\pi}$ | $\text{KSRF-II}$ | $\Gamma(\rho\to\pi\pi)$ [MeV] | $\kappa_{4,\text{new}}$ | Parseval Rel. Err. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PIBETA constrained (primary)** | $+0.0119$ | $+0.11143$ | $+0.19608$ | $5.9778$ | **$0.9850$** | **$149.17$** | $0.028995$ | $4.91 \times 10^{-15}$ |
| **PIBETA unconstrained** | $+0.0117$ | $+0.10955$ | $+0.19278$ | $5.9587$ | **$0.9913$** | **$148.22$** | $0.028807$ | $6.86 \times 10^{-15}$ |
| Control 1: $c = 0$ (minimal `P282`) | $0.0000$ | $0.00000$ | $0.00000$ | $4.8421$ | $1.5013$ | $97.87$ | $0.018927$ | $9.52 \times 10^{-13}$ |
| Control 2: $c(s) = \bar{c}$ constant | $+0.0119$ | $+0.11143$ | $+0.19608$ | $5.7915$ | $1.0494$ | $140.02$ | $0.027086$ | profile-dependent |
| Control 3: Reversed sign $c \to -c$ | $-0.0119$ | $-0.11143$ | $-0.19608$ | $3.7063$ | $2.5623$ | $57.34$ | $0.011169$ | $5.90 \times 10^{-12}$ |
| Control 4: Inconsistent old-$\kappa_4$ port | $+0.0119$ | $+0.11143$ | $+0.19608$ | $5.9778$ | $0.9850$ | $149.17$ | $0.018927$ (old!) | **FAILS by $34.72\%$** |

*PDG benchmark:* $\Gamma(\rho \to \pi\pi) = 147.4 \pm 0.8\text{ MeV}$, $\text{KSRF-II} \approx 1.00$.

---

## 4. Honest Joined-Model 1D `P282` Baryon BVP Audit

Consistent propagation of $\kappa_{4,\text{new}} = 0.028995$ (with unchanged $g_\omega = 8.68833$) into the exact 1D `P282` $B=1$ hedgehog + $\omega$ + toroidal inertia BVP (`P281`/`P283` formulation) produces genuine coupled shifts—old baryon outputs are **not** silently inherited:

| Observable | Minimal `P282` ($\kappa_4 = 0.018927$) | Shifted `P298` ($\kappa_{4,\text{new}} = 0.028995$) | Shift ($\Delta$, %) | PDG Reference |
|---|---:|---:|---:|---:|
| $M_{\text{cl}}$ [MeV] | $1345.30$ | $1497.29$ | $+151.99$ ($+11.30\%$) | — (needs Casimir) |
| $M_N$ [MeV] | $1443.37$ | $1574.20$ | $+130.83$ ($+9.06\%$) | $938.9$ |
| $\Delta - N$ [MeV] | $392.31$ | **$307.66$** | $-84.65$ ($-21.58\%$) | $293.7$ |
| $r_B$ [fm] | $0.4867$ | $0.5172$ | $+0.0305$ ($+6.26\%$) | $\sim 0.5$ |
| $r_p$ [fm] | $0.6961$ | **$0.7233$** | $+0.0272$ ($+3.91\%$) | $0.841$ |
| $\langle r_n^2\rangle$ [$\text{fm}^2$] | $-0.2476$ | $-0.2557$ | $-0.0081$ ($-3.25\%$) | $-0.1161$ |
| $g_A$ (PCAC/Noether) | $0.8209$ | **$0.9523$** | $+0.1314$ ($+16.01\%$) | $1.2754$ |
| $\mu_p/\mu_n$ (min. gauged) | $-1.4431$ | $-1.2998$ | $+0.1433$ ($+9.93\%$) | $-1.4599$ |

Thus $\Delta - N$ (within $4.75\%$ of PDG!), $g_A$, and $r_p$ improve substantially, while $M_{\text{cl}}$ increases by $+11.3\%$ and minimally gauged $\mu_p/\mu_n$ shifts away from PDG ($1.15\% \to 11.0\%$).

---

## 5. $SU(3)$ Pseudoscalar Octet and Separate Weak $\Delta S = 1$ Decay ($\Lambda^0 \to p\pi^-$)

1. **Strong $SU(3)$ pseudoscalar octet ($\pi, K, \eta_8$):** Introducing explicit chiral symmetry breaking $M_q = \mathrm{diag}(\hat{m}, \hat{m}, m_s)$ gives GMOR masses $m_\pi^2 = 2 B_0 \hat{m}$, $m_K^2 = B_0(\hat{m} + m_s)$, $m_{\eta_8}^2 = \frac{2}{3} B_0(\hat{m} + 2 m_s)$, satisfying exact Gell-Mann–Okubo $4 m_K^2 = 3 m_{\eta_8}^2 + m_\pi^2$ ($m_{\eta_8} = 566.81\text{ MeV}$, within $3.46\%$ of PDG $547.86\text{ MeV}$ prior to $\eta$–$\eta'$ mixing) and Dashen/GMOR ratio $m_s/\hat{m} = 2 m_K^2/m_\pi^2 - 1 = 25.07$.
2. **Honest vector-octet degeneracy disclosure (`entry_1659`):** In the pure flavor-symmetric 5D YM + tangential curvature shift action, the vector octet $(\rho, K^*, \omega/\phi)$ remains degenerate at $m_\rho = 775.26\text{ MeV}$; splitting $K^*$ from $\rho$ requires explicit bulk strange-quark mass deformation.
3. **Strong strangeness conservation ($\Delta S = 0$) vs separate weak $\Delta S = 1$ $\Lambda^0 \to p\pi^-$:** Because $\mathcal{F}_{\mu\nu}$ transforms in the adjoint of $SU(3)_V$, $\operatorname{tr}(\mathcal{F}_{\mu\nu}^2)$ commutes with strangeness ($\Delta S = 0$) and cannot induce $\Lambda^0 \to p\pi^-$. The decay is mediated strictly by the separate weak charged-current insertion $\mathcal{L}_{\text{eff}}^{\Delta S = 1} \propto (G_F/\sqrt{2}) V_{us} V_{ud}^* \mathcal{O}_{\Delta S = 1}$:
   - Exact 2-body kinematics: $Q = 37.84\text{ MeV}$, $p^*_{p\pi^-} = 100.58\text{ MeV}$ ($p^*_{n\pi^0} = 103.98\text{ MeV}$).
   - Parity-violating $S$-wave ($A$) and parity-conserving $P$-wave ($B$) structure with Lee–Yang asymmetry $\alpha_\Lambda = 2\operatorname{Re}(s^* p)/(|s|^2 + |p|^2)$ ($|\alpha_\Lambda| \le 1$; PDG $\alpha_- = +0.747 \implies |p/s| \approx 0.449$).
   - Exact $\Delta I = 1/2$ Clebsch–Gordan ratio $\Gamma(\Lambda^0 \to p\pi^-)/\Gamma(\Lambda^0 \to n\pi^0) = 2.0$ in the isospin limit ($1.935$ with physical phase space, vs PDG $64.1\%/35.8\% = 1.791$).

---

## 6. Blind `PySR 2.7.3` Symbolic Recovery & Lean 4.37.1 Formal Proofs

1. **Blind `PySR 2.7.3` symbolic discovery** (`pysr_p298_receipt.json`, executed remotely on `conner`):
   - $g_{\rho\pi\pi}(F_A)$: blindly recovered $4.842076 + 95.440125\,F_A$ ($\text{RMSE} = 4.30 \times 10^{-8}$, exact slope $95.440126$, intercept $4.842076$).
   - $\kappa_{4,\text{new}}(F_A)$: blindly recovered $0.0189270 + 0.748936\,F_A + 8.15928\,F_A^2$ ($\text{RMSE} = 4.25 \times 10^{-7}$, exact $0.0189272 + 0.749005\,F_A + 8.15580\,F_A^2$).
   - Two-body decay phase space $\Gamma(r)/(g^2 m_\rho/48\pi)$ vs $r = m_\pi/m_\rho$: blindly recovered $(1.0000014 - 4.000026\,r^2)^{3/2}$ ($\text{RMSE} = 1.70 \times 10^{-6}$).
2. **Formal Lean 4.37.1 verification** (`formal/Emergence/MesonSpectrumAndKSRF.lean`, imported in `formal/Emergence.lean`):
   - 17 substantive theorems (39 checked Lean theorem declarations), zero `sorry`, zero warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only, covering parity/boundary vanishing of $X, Y$, unit baryon transgression norm, exact $\Delta L_9$ & $\Delta \langle r_\pi^2\rangle$, $F_A$ sign locking, exact on-shell vertex shift, strict KSRF-II monotonicity & crossing below $3/2$, Parseval $\rho$-pole lower bound & quadratic $\kappa_4$ increase, $SU(3)$ GMOR/GMO, $\Delta S \ne 0$ separation, Källén $p^* > 0$, $\rho \to \pi\pi$ phase space, and $\Delta I = 1/2$ ratio $2:1$ + Lee–Yang $|\alpha_\Lambda| \le 1$.
