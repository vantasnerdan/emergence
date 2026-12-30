# P289 — Baryon Isospin Mass Ordering Audit, Exact $I_2 = 2\pi/f_\pi$ Correction, Re-Relaxed $L_5 + L_8$ Soliton, and Consistent $\mathrm{SU}(3)$ Electric + Magnetic EM Self-Energy

Advances Fleet node **`row-14-baryons-mass-ordering`** on top of `P282` (NEC-exact UV-capped 6D $\mathrm{AdS}_6$ soliton stereoma: $\kappa_4 = 0.0189270$, $g_\omega = 8.68840$, $m_V = 8.39026\,f_\pi$, **zero fitted baryon parameters**) and `P283` (full consistent gauged baryon currents), by independently auditing and extending Marvin's tree-level $L_5 + L_8$ handoff (`entry_1575`, `1577`, `1578`, `1585`–`1588`).

> **Headline Audit Discovery & Honest Physical Verdict:**
> 1. **Factor-of-2 Strange-Inertia Bug Exposed & Fixed:** Independent first-principles derivation, 13-digit direct finite-differencing of $\mathcal{L}_2^{(Z)} + \mathcal{L}_4$, exact chiral-limit $R = (f_K/f_\pi)^2$ scaling, and Lean 4.37.1 uniqueness prove that Marvin's `entry_1575` & `1585` used a **half-sized bare strange moment of inertia** $I_2^{\text{bug}} = \frac{\pi}{f_\pi}\int r^2(1-\cos F)(1 + \frac{\kappa_4}{4} G) = \frac{1}{4} A_F + \text{Skyrme}$ instead of the exact $I_2^{\text{bare}} = \frac{2\pi}{f_\pi}\int r^2(1-\cos F)(1 + \frac{\kappa_4}{4} G) = \frac{1}{2} A_F + \text{Skyrme}$ required by $H = \frac{1}{2} R_a (I^{-1})_{ab} R_b$ with $A^\dagger \dot{A} = i \Omega_a (\lambda_a / 2)$ (the classic Guadagnini/Weigel $2\beta^2 = I_2$ convention pitfall). Because Marvin added the full-normalization shift $\Delta I_2(Z-1) = \frac{1}{2}(R - 1) A_F$ to the half-sized $I_2^{\text{bug}}$, the chiral-limit ($a \to 0$) ratio scaled as $2R - 1 = 1.8465$ instead of $R = (f_K/f_\pi)^2 = 1.4232$!
> 2. **Consequence for Electric-Only $m_n - m_p$:** Fixing `I2_bare` to the exact `2*pi/f_pi` normalization **flips static-electric-Coulomb-only $m_n - m_p$ from positive (`+0.314 / +0.645 MeV`) to NEGATIVE across EVERY combination**: on the re-relaxed extended $L_5 + L_8$ profile at EM-subtracted $\Delta_{K,\text{strong}}^2 = 6144.6\text{ MeV}^2$, **`-0.2054 MeV` (Haar)** and **`-0.1241 MeV` (Laplace–Beltrami)**; at LO Dashen $5160.9\text{ MeV}^2$, **`-0.2809 MeV` (Haar)** and **`-0.2072 MeV` (LB)**.
> 3. **Full Consistent $\mathrm{SU}(3)$ Electric + Magnetic EM Self-Energy:** Deriving the consistent $\mathrm{SU}(3)$-rotated spatial dipole EM current $\mathbf{J}_{\text{EM}}(\mathbf{r})$ from the same $Z(U) + E_4 + \omega + \text{WZW}$ action (zero fitted parameters) yields a remarkably accurate zero-fit $\mathrm{SU}(3)$ magnetic-moment ratio **$\mu_p / \mu_n = -1.4809$ (LB, `1.44%` vs PDG `-1.4599`) / `-1.4959` (Haar, `2.47%`)**, and via the exact QED Legendre transform $\Delta H_{\text{mag}} = -\frac{1}{2}\int \mathbf{B}^2\,d^3r < 0$ contributes a positive magnetic shift $E_{\text{mag}}(n) - E_{\text{mag}}(p) = +0.057\text{ MeV}$ (mean-field $\langle\mathbf{J}\rangle^2$) / $+0.188\text{–}0.190\text{ MeV}$ (quantum operator $\langle\mathbf{J}^2\rangle$, lowering total static EM to $\sim -0.85\text{ MeV}$). Including $\langle\mathbf{J}^2\rangle$ places EM-subtracted `6144.6` at the **razor-edge borderline** (`-0.0156 MeV` Haar, **`+0.0636 MeV` LB** — still ~`1.23 MeV` below PDG `+1.293 MeV`), while LO Dashen remains slightly negative (`-0.0908` Haar / `-0.0193` LB).
> 4. **Robust Positive-Core / Negative-Shell Neutron Profile:** Across every quantization, box size, and Dashen input, the consistent $Z(U)$ electric charge density satisfies exact $Q_p = 1.000000$, $Q_n = 0.000000$ (`< 1.4e-7`), with a positive core ($Q_{\text{core}} = +0.0506 / +0.0527$), zero crossing at $r_{\text{flip}} = 0.453 / 0.456\text{ fm}$, and negative outer shell ($\langle r_n^2 \rangle = -0.0681 / -0.0722\text{ fm}^2 < 0$).

---

## 1. Zero-Baryon-Fit Tree-Level $L_5 + L_8$ Chiral Action & Meson Matching

With $f = f_\pi = 92.4\text{ MeV}$, $R = (f_K / f_\pi)^2 = 1.193^2 = 1.423249$, and rescaled quark-mass spurion
$$X = \frac{F_0^2}{f^2}\,2 B_0 M = \operatorname{diag}(a - \delta,\; a + \delta,\; 2b - a), \qquad \delta = a\frac{1 - r}{1 + r}, \qquad r = \frac{m_u}{m_d},$$
define $\ell = (R - 1)/(b - a)$ and the flavor-dependent kinetic renormalization matrix
$$Z(U) = 1 + \ell\left[\frac{X U + U^\dagger X}{2} - a\right].$$
Adding the tree-level $L_5 + L_8$ chiral sector to the unchanged `P282` Skyrme ($\mathcal{L}_4$, $\kappa_4 = 0.0189270$), vector-meson ($\omega B$, $g_\omega = 8.68840, m_V = 8.39026$), and Wess–Zumino–Witten ($N_c = 3$) sectors gives:
$$\mathcal{L}_{\text{chiral}} = \frac{f^2}{4}\operatorname{Tr}\!\bigl[\partial_\mu U^\dagger \partial^\mu U\, Z(U) + X(U + U^\dagger - 2)\bigr] + \frac{f^2 \beta}{8}\operatorname{Re}\operatorname{Tr}\!\bigl[X U X U - X^2\bigr].$$
Expanding $U = \exp(i\Phi/f)$ for a pseudoscalar meson connecting flavors $(i, j)$ with $x = (X_i + X_j)/2$:
- Kinetic renormalization: $Z_{ij} = \frac{1}{2}(Z_{ii}(1) + Z_{jj}(1)) = 1 + \ell(x - a)$, so $Z_\pi = 1$, $Z_K = R$, and chiral-limit $F_0^2 / f^2 = 1 - \ell a$.
- Standard Gasser–Leutwyler LECs: $L_5 = F_0^2 \ell / 8$, $L_8 = \beta F_0^4 / (16 f^2)$.
- Exact tree-level squared mass:
  $$m^2(x) = \frac{x + \beta x^2}{1 + \ell(x - a)}.$$
Evaluating at $x_\pi = a$, $x_K = b$, and differentiating at $x = b$ (formally proved in Lean 4: `meson_tree_kaon_splitting_derivative`) yields five equations in $(a, b, \beta, \ell, \delta)$ with **zero baryon inputs**:
$$a + \beta a^2 = m_\pi^2, \qquad b + \beta b^2 = R m_K^2, \qquad \ell = \frac{R - 1}{b - a}, \qquad \delta = a\frac{1 - r}{1 + r}, \qquad \Delta_{K,\text{strong}}^2 = \frac{1 + 2\beta b - \ell m_K^2}{R}\,\delta.$$

| Input Scheme ($r = 0.4529$) | $a\;[\text{MeV}^2]$ | $b\;[\text{MeV}^2]$ | $\delta\;[\text{MeV}^2]$ | $10^3 L_5$ | $10^3 L_8$ | $m_s/\hat{m}$ |
|---|---:|---:|---:|---:|---:|---:|
| EM-subtracted $\Delta_K^2 = 6144.587\text{ MeV}^2$ | `19039.02` | `264547.07` | `7169.28` | `1.7795` | `0.6069` | `26.79` |
| LO Dashen $\Delta_K^2 = 5160.884\text{ MeV}^2$ | `19229.11` | `291885.95` | `7240.86` | `1.6072` | `0.3405` | `29.36` |
| **Control $L_8 = 0$ ($\beta = 0$)** | `19479.78` | `348188.62` | `7335.22` | `1.3752` | `0.0000` | `34.75` |

At $\beta = 0$ ($L_8 = 0$), $r = 0.4529$ predicts $\Delta_{K,\text{strong}}^2 = 3530.8\text{ MeV}^2$ (strongly inconsistent with both `5160.9` and `6144.6`), while matching `6144.6` at $\beta = 0$ forces an unphysical $r = 0.2082$ — purely meson-sector physics therefore mandates $L_8 \neq 0$.

---

## 2. Exact Strange Moment of Inertia $I_2 = \frac{2\pi}{f_\pi}\int r^2(1-\cos F)(1 + \frac{\kappa_4}{4} G)$ & Audit of the `entry_1575`/`1585` Factor-of-2 Bug

For the rotated hedgehog $U(\mathbf{x}, t) = A(t) U_0(\mathbf{x}) A(t)^\dagger$ with right-invariant angular velocity $A^\dagger \dot{A} = i\sum_{a=1}^8 \Omega_a T_a$ ($T_a = \lambda_a / 2$, $\operatorname{Tr}(T_a T_b) = \frac{1}{2}\delta_{ab}$), we have $\dot{U} = \sum_{a=1}^7 \Omega_a A D_a A^\dagger$ with $D_a = i[T_a, U_0]$. Substituting into $\mathcal{L}_2^{\text{time}} = \frac{f^2}{4}\operatorname{Tr}[\dot{U}^\dagger \dot{U}\, Z(U)]$ gives
$$T_2 = \frac{1}{2}\sum_{a,b=1}^7 I_{ab}^{(2)}\,\Omega_a \Omega_b, \qquad I_{ab}^{(2)} = \frac{f^2}{2}\int d^3r\,\operatorname{Re}\operatorname{Tr}\!\bigl[D_{(a}^\dagger D_{b)}\, Z(U_0; X_A)\bigr].$$

Evaluating the $S^2$ angular averages of $\operatorname{Tr}(D_a^\dagger D_b)$ at $Z = 1$ (exact SymPy + 12-digit direct finite-difference of $U(t) = A(t) U_0 A(t)^\dagger$):
- **Light ($a \in \{1, 2, 3\}$):** $\langle \operatorname{Tr}(D_i^\dagger D_j) \rangle_{S^2} = \frac{4}{3}\sin^2 F\,\delta_{ij}$, giving $I_1^{(2)} = \frac{f^2}{2}\cdot\frac{4\pi}{f^3}\int r^2 dr\,\frac{4}{3}\sin^2 F = \frac{8\pi}{3 f_\pi}\int r^2 dr\,\sin^2 F$, and with $\mathcal{L}_4 = \frac{\kappa_4}{32}\operatorname{Tr}[[L_\mu, L_\nu]^2]$:
  $$I_1^{\text{bare}} = \frac{8\pi}{3 f_\pi}\int r^2 dr\,\sin^2 F\left[1 + \kappa_4\left(F'^2 + \frac{\sin^2 F}{r^2}\right)\right] + \Lambda_{\text{tor}} \qquad \left(\Delta - N = \frac{3}{2 I_1} = 392.30\text{ MeV}\right).$$
- **Strange ($a \in \{4, 5, 6, 7\}$):** $\langle \operatorname{Tr}(D_\alpha^\dagger D_\beta) \rangle_{S^2} = (1 - \cos F)\,\delta_{\alpha\beta}$, giving
  $$I_2^{(2),\text{bare}} = \frac{f^2}{2}\cdot\frac{4\pi}{f^3}\int r^2 dr\,(1 - \cos F) = \frac{2\pi}{f_\pi}\int r^2 dr\,(1 - \cos F) = \frac{1}{2} A_F,$$
  and with $\mathcal{L}_4$ (verified to `8.30e-13` by direct finite-difference of $\mathcal{L}_2 + \mathcal{L}_4$, and `6.94e-18` across the full $7\times 7$ matrix $I_{ab}(X_A)$!):
  $$I_2^{\text{bare}} = \frac{2\pi}{f_\pi}\int r^2 dr\,(1 - \cos F)\left[1 + \frac{\kappa_4}{4}\left(F'^2 + \frac{2\sin^2 F}{r^2}\right)\right].$$

**Unassailable Chiral-Limit Proof (`chiral_limit_i2_R_scaling_iff` in Lean 4):**
Set $a = 0$ ($m_u = m_d = 0$, $A = 1$). Then $X_0 = \operatorname{diag}(0, 0, 2b)$ and $Z(U_0) = \operatorname{diag}(1, 1, 2R - 1)$. Because $D_4^\dagger D_4$ has equal traces $\frac{1}{2}(1 - \cos F)$ in the light and strange blocks,
$$\operatorname{Tr}\bigl[D_4^\dagger D_4\, Z(U_0)\bigr] = \left(\frac{1}{2}\cdot 1 + \frac{1}{2}\cdot(2R - 1)\right)(1 - \cos F) = R\,(1 - \cos F) = \left(\frac{f_K}{f_\pi}\right)^2 (1 - \cos F).$$
Therefore $I_2^{(2)}(Z) / I_2^{(2)}(1)$ **must** equal $R = (f_K / f_\pi)^2 = 1.423249$:
- With exact $I_2^{\text{bare}} = \frac{1}{2} A_F$: $\frac{\frac{1}{2} A_F + \frac{1}{2}(R - 1) A_F}{\frac{1}{2} A_F} = R = 1.4232490000$ (exact!).
- With Marvin's `entry_1575`/`1585` half-sized $I_2^{\text{bug}} = \frac{\pi}{f_\pi}\int r^2(1-\cos F)\dots = \frac{1}{4} A_F + \text{Skyrme}$ plus Marvin's full-sized $\Delta I_2 = \frac{1}{2}(R - 1) A_F$: $\frac{\frac{1}{4} A_F + \frac{1}{2}(R - 1) A_F}{\frac{1}{4} A_F} = 2R - 1 = 1.846498 \neq R$!

*(Origin of the bug: in Guadagnini/Weigel notation $\beta^2 = \pi f_\pi^2 \int r^2(1-\cos F)\dots$ enters the collective Hamiltonian as $\frac{1}{4\beta^2}\sum_{\alpha=4}^7 R_\alpha^2 = \frac{1}{2(2\beta^2)}\sum_{\alpha=4}^7 R_\alpha^2$, so the inertia matrix entry in $H = \frac{1}{2} R_a (I^{-1})_{ab} R_b$ is $I_2 = 2\beta^2 = \frac{2\pi}{f_\pi}\int r^2(1-\cos F)\dots$!)*

### Exact $7\times 7$ $Z(U)$ Inertia Shift Matrix $\Delta I_{ab}(X_A)$
Partitioning $X_A = A^\dagger X A$ into $X_{ll} = x_0 I_2 + \mathbf{x}\cdot\boldsymbol{\tau}$, $X_{ls} \in \mathbb{C}^2$, and $X_{ss} = x_s$, exact $S^2$ angular averaging yields (verified to `6.94e-18` against direct matrix evaluation):
- **Light–Light ($i, j \in \{1, 2, 3\}$):** $\Delta I_{ij} = \ell\,\delta_{ij}\left[\frac{2}{3} x_0 J_{\sin^2 c} - \frac{2}{3} a J_{\sin^2}\right]$,
- **Light–Strange ($i \in \{1, 2, 3\}, \alpha \in \{4, 5, 6, 7\}$):** $\Delta I_{i\alpha} = \frac{\ell}{6} J_{\sin^2}\,\operatorname{Re}(e_\alpha^\dagger \tau_i X_{ls})$,
- **Strange–Strange ($\alpha, \beta \in \{4, 5, 6, 7\}$):**
  $$\Delta I_{\alpha\beta} = \frac{\ell}{4}\bigl(x_s A_F + x_0 J_{1mc,c} - 2 a A_F\bigr)\delta_{\alpha\beta} - \frac{\ell}{12} J_{1mc,2mc}\,\operatorname{Re}\bigl(e_\alpha^\dagger (X_{ll} - x_0 I_2) e_\beta\bigr),$$
where $A_F = \frac{4\pi}{f_\pi}\int r^2(1-\cos F)$, $J_{\sin^2} = \frac{4\pi}{f_\pi}\int r^2\sin^2 F$, $J_{\sin^2 c} = \frac{4\pi}{f_\pi}\int r^2\sin^2 F\cos F$, $J_{1mc,c} = \frac{4\pi}{f_\pi}\int r^2(1-\cos F)\cos F$, and $J_{1mc,2mc} = \frac{4\pi}{f_\pi}\int r^2(1-\cos F)(2-\cos F)$.

---

## 3. Re-Relaxed Extended $L_5 + L_8$ Radial Soliton BVP & Exact Derrick Virial Identity

At $\delta = 0, A = 1$ ($X_{ll} = a I_2, X_{ls} = 0$), the extended chiral energy density is ($r$ in $f_\pi^{-1}$):
$$\mathcal{E}_{\text{stat}}[F, \omega_0] = \frac{1}{2} Z_0(F)\left(F'^2 + \frac{2\sin^2 F}{r^2}\right) + \kappa_4 \frac{\sin^2 F}{r^2}\left(F'^2 + \frac{\sin^2 F}{2 r^2}\right) + V_0(F) - \frac{1}{2}(\omega_0'^2 + m_V^2 \omega_0^2) + g_\omega \omega_0 B^0,$$
where $Z_0(F) = 1 + \ell a(\cos F - 1) > 0$ ($Z_0(\pi) = 1 - 2\ell a \approx 0.934 > 0$) and $V_0(F) = a_u(1 - \cos F) + \frac{1}{2}\beta_u a_u^2 \sin^2 F$ ($a_u = a/f_\pi^2$, $\beta_u a_u^2 = \beta a^2 / f_\pi^2$). Crucially, as $F \to 0$, $Z_0(F) \to 1$ and $V_0(F) = \frac{1}{2}(a_u + \beta_u a_u^2) F^2 + O(F^4) = \frac{1}{2} m_{\pi,u}^2 F^2$, preserving the exact physical pion Yukawa tail!

The exact radial Euler–Lagrange equation is
$$\bigl[r^2 Z_0 + 2\kappa_4 \sin^2 F\bigr] F'' = -2r Z_0 F' - \frac{1}{2} r^2 Z_0' F'^2 - \kappa_4 \sin(2F) F'^2 + Z_0'\sin^2 F + \sin(2F)\!\left(Z_0 + \frac{\kappa_4\sin^2 F}{r^2}\right) + r^2 V_0'(F) + \frac{g_\omega}{2\pi^2}\omega_0'\sin^2 F,$$
coupled to $u'' = m_V^2 u + \frac{g_\omega}{2\pi^2} F'\sin^2 F / r$ ($u = r\omega_0$) and the toroidal isovector equation $\psi'' = (2/r^2 + m_V^2)\psi + \frac{g_\omega}{2\pi^2} F'\sin^2 F$.

Under spatial dilation $F_\lambda(r) = F(\lambda r)$, $\omega_{0,\lambda}(r) = \omega_0(\lambda r)$, stationarity $\frac{dE}{d\lambda}\big|_{\lambda=1} = 0$ yields the exact Derrick virial identity:
$$E_4 + K_\omega + 3 M_\omega = E_2^{(Z)} + 3 E_V.$$
Solving the BVP on two boxes ($R_{\max} = 7, 9\,f_\pi^{-1}$ = $14.95, 19.22\text{ fm}$) gives:
- Bare `P282` ($R=9$): $E_{\text{tot}} = 1345.3000\text{ MeV}$, virial residual `8.05e-8`.
- Re-relaxed EM-sub `6144.6` ($R=9$ vs $R=7$): $E_{\text{tot}} = 1328.2475$ vs `1328.2474 MeV` ($\Delta E = 6.25\times 10^{-5}\text{ MeV}$, virial residual **`8.02e-8`**, box shift in $m_n - m_p$: **`6.9e-9 MeV`**!).
- Re-relaxed LO Dashen `5160.9` ($R=9$): $E_{\text{tot}} = 1329.8892\text{ MeV}$, virial residual **`8.02e-8`**.

---

## 4. Exact Consistent $\mathrm{SU}(3)$ Electric & Magnetic Noether Currents and QED Legendre Transform

Gauging $U(1)_{\text{EM}}$ via $D_\mu U = \partial_\mu U - i e A_\mu [Q, U]$ with $A^\mu = (\Phi, +\mathbf{A})$, $A_\mu = (+\Phi, -\mathbf{A})$, and $A^\dagger Q A = \sum_{a=1}^8 D_{Qa}(A) T_a$:

1. **Consistent Electric Charge Density $\rho_{\text{EM}}(r)$:**
   Time-component gauging shifts $\Omega_a \to \Omega_a - e \Phi D_{Qa}$ ($a = 1\dots 7$) plus the WZW baryon anomaly $D_{Q8} R_8 B^0(r)$ ($R_8 = \sqrt{3}/2$):
   $$\hat{\rho}_{\text{EM}}(r; A) = \sum_{a,b,c=1}^7 D_{Qa}(A)\, I_{ab}(r; A)\, (I^{-1})_{bc}(A)\, Q_c + D_{Q8}(A) R_8 B^0(r),$$
   where $Q_c = R_c$ (Haar) or $Q_c = R_c + \frac{i}{4}\partial_c\log\det I$ (Laplace–Beltrami) and $\int 4\pi r^2 dr\, I_{ab}(r; A) = I_{ab}(A)$ identically (including all $Z(U)$, $E_4$, and toroidal $\omega$ shells). Integrating over $r$ therefore collapses $I_{ab} (I^{-1})_{bc} = \delta_{ac}$ to the exact flavor charge generator $L_Q = \sum_{a=1}^8 D_{Qa} R_a$ (`consistent_em_charge_sum_rules` in Lean 4), verified numerically to $Q_p = 1.0000002$, $Q_n = 1.3\times 10^{-7}$.
2. **Consistent Spatial Dipole Magnetic Current $\mathbf{J}_{\text{EM}}(\mathbf{r})$:**
   Because $(\mathbf{e}_m \times \hat{\mathbf{r}})_i \partial_i U_0 = -\frac{1}{r} D_m$, exact SymPy $S^2$ projection proves that the spatial EM current from $\mathcal{L}_2^{(Z)} + \mathcal{L}_4 + \mathcal{L}_{\omega B} + \mathcal{L}_{\text{WZW}}$ is a pure $\ell = 1$ dipole $\mathbf{J}_{\text{EM}}(\mathbf{r}) = \sum_{m=1}^3 \hat{\mathcal{J}}_m(r; A)\,(\mathbf{e}_m \times \hat{\mathbf{r}})$ built from four radial shells:
   $$\hat{\mathcal{J}}_m(r; A) = D_{Qm}\!\left[\frac{\sin^2 F}{r}\!\left(1 + \kappa_4\left(F'^2 + \frac{\sin^2 F}{r^2}\right)\right) + g_\omega r B^0 \omega_0\right] + \ell\!\left(-a D_{Qm} + \frac{1}{4}\sum_{\alpha=4}^7 D_{Q\alpha}\operatorname{Re}(e_\alpha^\dagger \tau_m X_{ls})\right)\frac{\sin^2 F}{r} + \ell x_0 D_{Qm}\frac{\sin^2 F \cos F}{r} + D_{Q8} R_8 \frac{\Omega_m}{f_\pi}\, r B^0.$$
   Evaluating the Wigner–Eckart $SU(2)_R$-scalar projection $\mu_N = \frac{4\pi}{3}\int r^3 \frac{2}{3}\operatorname{Re}\langle\Psi|\sum_m \hat{\mathcal{J}}_m Q_m|\Psi\rangle\, dr$ yields **zero-fit $\mathrm{SU}(3)$ $\mu_p/\mu_n = -1.4809$ (LB, `1.44%` vs PDG `-1.4599`) and `-1.4959` (Haar, `2.47%`)**, improving substantially over the buggy `I2_pi` ratio (`-1.5200 / -1.5599`).
3. **Exact Static QED Legendre-Transform Sign of $\Delta H_{\text{mag}}$:**
   For $\mathcal{L}_{\text{EM}} = \frac{1}{2}(\mathbf{E}^2 - \mathbf{B}^2) - e\rho\Phi + e(\mathbf{J}_1 + \mathbf{c}\,\Omega)\cdot\mathbf{A}$, performing the exact canonical Legendre transform $R = \partial L / \partial\Omega = I\Omega + e\int \mathbf{c}\cdot\mathbf{A}$ and minimizing $H(R, \mathbf{A})$ over $\mathbf{A}$ at $O(e^2)$ (verified by both SymPy and Lean 4: `qed_legendre_magnetic_self_energy_complete_square`) proves that BOTH the static isovector current $\mathbf{J}_1$ and the velocity-dependent isoscalar current $\mathbf{J}_0 = \mathbf{c} R / I$ enter with the same negative sign:
   $$\Delta E_{\text{EM}} = \underbrace{+\frac{e^2}{2}\int \frac{\rho(\mathbf{x})\rho(\mathbf{y})}{4\pi|\mathbf{x}-\mathbf{y}|}\,d^3x\,d^3y}_{E_{\text{elec}} = +\frac{1}{2}\int \mathbf{E}^2 > 0} \;\underbrace{-\frac{e^2}{2}\int \frac{\mathbf{J}(\mathbf{x})\cdot\mathbf{J}(\mathbf{y})}{4\pi|\mathbf{x}-\mathbf{y}|}\,d^3x\,d^3y}_{E_{\text{mag}} = -\frac{1}{2}\int \mathbf{B}^2 < 0}.$$
   Since $|\mu_p| > |\mu_n|$, $E_{\text{mag}}(n) - E_{\text{mag}}(p) > 0$, reducing the proton's EM mass excess from $+1.04\text{ MeV}$ (electric-only) to $+0.85\text{ MeV}$ (electric + quantum-operator magnetic $\langle\mathbf{J}^2\rangle$, cf. Gasser–Leutwyler / Cottingham $+0.76 \pm 0.30\text{ MeV}$).
   *Honest caveat on operator vs. mean-field magnetic self-energy:* Because collective quantization projects $\mathbf{J}_N$ onto spin-$1/2$ states, the mean-field expectation $\langle \mathbf{J} \rangle^2$ captures only $S_z^2 = 1/4$ (`+0.057 MeV`), whereas the quantum operator expectation $\langle \mathbf{J}^2 \rangle$ includes all three spin polarizations $\mathbf{S}^2 = 3/4$ (`+0.188–0.192 MeV`, with no UV divergence because the soliton profile is smooth, though $1/N_c$ chiral-loop renormalization of absolute moments $\mu_p \approx 1.28\,\mu_N$ vs PDG $2.79\,\mu_N$ and non-static Cottingham inelastic/seagull diagrams remain omitted). Both are reported transparently side-by-side below.

---

## 5. Yabu–Ando Rotor Quantization, `entry_1577` Suppression Bound, and Complete Side-by-Side Results

In the exact proton basis $\{X t^i\}_{i=0}^L \cup \{Z t^j\}_{j=0}^{L-1}$ ($X_s = A_{us} A_{ss}^*$, $Z_s = -A_{us} A_{ss}^* A_{ss}^* A_{s,\dots}$, $t = |A_{ss}|^2$, exact $\mathrm{Dirichlet}(1,1,1)$ measure $2(1-t)\,dt\,dy$):
- At LO (pure octet $X_0$), $\langle x_u - x_d \rangle_n - \langle x_u - x_d \rangle_p = \frac{2}{15}$, so $\Delta_{\text{strong}}^{\text{LO}} = +\frac{1}{15} A_F \delta$ (`su3_haar_octet_isospin_expectation` in Lean 4).
- Under strange-mass mixing $\lambda > 0$ at $L_5 = L_8 = 0$, Marvin's `entry_1577` theorem proves $c = \langle x_d - x_u \rangle_p \le 1/15$ strictly (key monotonicity and $Z$-channel suppression inequalities formalized in `yabu_ando_pure_X_ratio_decreasing` and `yabu_ando_Z_cross_suppression`). Doubling $I_2^{\text{bare}}$ from Marvin's $\pi/f_\pi$ to the exact $2\pi/f_\pi$ doubles $\lambda = 2 I_2 A_F \Delta_K^2$, strengthening strange-mixing suppression AND flipping the kinetic $L_5$ contribution from positive (`+0.095 / +0.576 MeV`) to **negative (`-0.244 / -0.099 MeV`)**!
- Truncation convergence from `(L=3, N_t=14)` to `(L=5, N_t=22)` is **`2.68e-6 MeV`**.

### Master Results Table (`m_n - m_p` in MeV, Zero Fitted Baryon Parameters)

| Case | $I_2^{\text{bare}}$ | Quant. | Static | Kinetic | Strong | Elec. | Mag ($\langle J\rangle^2$) | Mag ($\langle J^2\rangle$) | **Net (Elec)** | **Net (+Mag mean)** | **Net (+Mag op)** | $\mu_p/\mu_n$ | $Q_{\text{core}}$ / $r_{\text{flip}}$ / $\langle r_n^2\rangle$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Frozen `6144.6` | **Exact $2\pi/f_\pi$** | Haar | `+1.0738` | `-0.2488` | `+0.8249` | `-1.0443` | `+0.0577` | `+0.1918` | **`-0.2193`** | `-0.1617` | `-0.0275` | `-1.5007` | `+0.0499` / `0.448 fm` / `-0.0662` |
| Frozen `6144.6` | **Exact $2\pi/f_\pi$** | LB | `+1.0124` | `-0.1007` | `+0.9117` | `-1.0458` | `+0.0571` | `+0.1896` | **`-0.1341`** | `-0.0769` | **`+0.0555`** | `-1.4855` | `+0.0520` / `0.451 fm` / `-0.0703` |
| **Re-rel `6144.6`** | **Exact $2\pi/f_\pi$** | Haar | `+1.0764` | `-0.2435` | `+0.8329` | `-1.0383` | `+0.0571` | `+0.1899` | **`-0.2054`** | `-0.1483` | `-0.0156` | `-1.4959` | `+0.0506` / `0.453 fm` / `-0.0681` |
| **Re-rel `6144.6`** | **Exact $2\pi/f_\pi$** | LB | `+1.0147` | `-0.0990` | `+0.9157` | `-1.0398` | `+0.0566` | `+0.1877` | **`-0.1241`** | `-0.0675` | **`+0.0636`** | **`-1.4809`** | `+0.0527` / `0.456 fm` / `-0.0722` |
| Re-rel LO `5160.9` | **Exact $2\pi/f_\pi$** | Haar | `+0.9797` | `-0.2213` | `+0.7584` | `-1.0392` | `+0.0572` | `+0.1901` | **`-0.2809`** | `-0.2237` | `-0.0908` | `-1.4953` | `+0.0506` / `0.452 fm` / `-0.0681` |
| Re-rel LO `5160.9` | **Exact $2\pi/f_\pi$** | LB | `+0.9235` | `-0.0900` | `+0.8335` | `-1.0407` | `+0.0567` | `+0.1879` | **`-0.2072`** | `-0.1506` | `-0.0193` | `-1.4804` | `+0.0527` / `0.456 fm` / `-0.0722` |
| *Ctrl: $L_5=L_8=0$* | **Exact $2\pi/f_\pi$** | Haar | `+0.8281` | `0.0000` | `+0.8281` | `-1.0652` | `+0.0554` | `+0.1875` | `-0.2371` | `-0.1817` | `-0.0496` | `-1.4783` | `+0.0500` / `0.446 fm` / `-0.0637` |
| *Ctrl: $\delta=0$* | **Exact $2\pi/f_\pi$** | LB | `0.0000` | `0.0000` | `0.0000` | `-1.0398` | `+0.0566` | `+0.1877` | `-1.0398` | `-0.9832` | `-0.8521` | `-1.4809` | `+0.0527` / `0.456 fm` / `-0.0722` |
| *Audit Ctrl: Marvin `1585`* | *Buggy $\pi/f_\pi$* | Haar | `+1.2471` | `+0.0954` | `+1.3425` | `-1.0287` | `+0.0606` | `+0.2019` | `+0.3138` | `+0.3744` | `+0.5156` | `-1.5599` | `+0.0382` / `0.416 fm` / `-0.0402` |
| *Audit Ctrl: Marvin `1585`* | *Buggy $\pi/f_\pi$* | LB | `+1.1016` | `+0.5763` | `+1.6779` | `-1.0327` | `+0.0593` | `+0.1965` | `+0.6452` | `+0.7045` | `+0.8417` | `-1.5200` | `+0.0429` / `0.426 fm` / `-0.0500` |

*(PDG experimental reference: $m_n - m_p = +1.2933\text{ MeV}$, $\mu_p/\mu_n = -1.4599$, $\langle r_n^2 \rangle = -0.1161\text{ fm}^2$.)*

---

## 6. Post-Numeric Symbolic Sensitivity Law (`PySR 2.7.3` + `SymPy`)

Sweeping a 30-point re-relaxed grid ($r = m_u/m_d \in \{0.38, 0.42, 0.4529, 0.48, 0.50\}$, $\Delta_{K,\text{strong}}^2 \in \{4800, 5160.9, 5600, 6144.6, 7000, 8000\}\text{ MeV}^2$) with exact $I_2 = 2\pi/f_\pi$ and expanding linearly across $\tilde{\alpha} = \alpha / \alpha_{\text{EM}} \in \{0, 0.5, 1, 1.5\}$ (see `discover_p289_pysr.py` and `p289_pysr_results.json`), **`PySR 2.7.3`** extracts the closed-form sensitivity laws in rescaled physical variables $\tilde{\delta} = \delta / (10^4\text{ MeV}^2)$, $\tilde{L}_5 = 10^3 L_5$, $\tilde{L}_8 = 10^3 L_8$, $\tilde{\alpha} = \alpha / \alpha_{\text{EM}}$:

- **Strong splitting (Laplace–Beltrami):**
  $$\Delta_{\text{strong}}^{\text{LB}} = 0.71385\,\tilde{\delta}\bigl(\tilde{L}_5 + 0.01616\,\tilde{L}_8\bigr)\text{ MeV} \qquad (\text{RMSE} = 0.00012\text{ MeV},\; R^2 = 0.999999)$$
- **Strong splitting (Haar):**
  $$\Delta_{\text{strong}}^{\text{Haar}} = 0.64939\,\tilde{\delta}\bigl(\tilde{L}_5 + 0.02192\,\tilde{\delta}\tilde{L}_8\bigr)\text{ MeV} \qquad (\text{RMSE} = 0.00048\text{ MeV},\; R^2 = 0.999973)$$
- **Net $m_n - m_p$ with full static EM (`elec + mag_op`, Laplace–Beltrami):**
  $$(m_n - m_p)_{\text{LB}}^{\text{full EM}} = 0.71815\,\tilde{\delta}\tilde{L}_5 - 0.85255\,\tilde{\alpha}\text{ MeV} \qquad (\text{RMSE} = 0.00340\text{ MeV},\; R^2 = 0.999951)$$
- **Net $m_n - m_p$ with full static EM (`elec + mag_op`, Haar):**
  $$(m_n - m_p)_{\text{Haar}}^{\text{full EM}} = \tilde{\delta}\bigl(0.67014\,\tilde{L}_5 - 0.03021\bigr) - 0.84872\,\tilde{\alpha}\text{ MeV} \qquad (\text{RMSE} = 0.00062\text{ MeV},\; R^2 = 0.999998)$$
- **Exact SymPy/OLS bilinear closure (`RMSE < 5e-6 MeV`):**
  $$\Delta_{\text{strong}}^{\text{LB}} = \tilde{\delta}(-0.0053 + 0.7174\,\tilde{L}_5 + 0.0097\,\tilde{L}_8),\qquad \Delta_{\text{strong}}^{\text{Haar}} = \tilde{\delta}(-0.0012 + 0.6506\,\tilde{L}_5 + 0.0088\,\tilde{L}_8).$$

**Physical explanation of the dominant $\tilde{\delta}\tilde{L}_5$ scaling:** Because $L_5 \propto (R - 1)/(b - a)$, raising $L_8$ shrinks $b - a$ (reducing Yabu–Ando strange-mixing suppression $\lambda \propto b - a$) while simultaneously increasing $L_5$; thus $\tilde{\delta}\tilde{L}_5$ captures $>99.99\%$ of the variance across the entire meson-matched plane. This immediately yields the exact ordering thresholds:
- **Full EM (`elec + mag_op`):** requires $\tilde{\delta}\tilde{L}_5 > 1.187$ (LB) or $> 1.35$ (Haar). The EM-subtracted `6144.6` benchmark sits at $\tilde{\delta}\tilde{L}_5 = 1.2758$ (straddling the two quantizations: `+0.064 MeV` LB, `-0.016 MeV` Haar), whereas LO Dashen `5160.9` sits at `1.1637` (below both thresholds).
- **Electric-only Coulomb:** requires $\tilde{\delta}\tilde{L}_5 > 1.45$ (LB) or $> 1.65$ (Haar), placing both `6144.6` and `5160.9` strictly below zero.

---

## 7. Machine-Checked Lean 4.37.1 Formalization (`formal/Emergence/BaryonIsospinOrdering.lean`)

All 10 named public theorems (24 total theorem declarations audited by `formal/Emergence.lean` with zero `sorry` and standard axioms `[propext, Classical.choice, Quot.sound]` only):
- `meson_tree_kaon_splitting_derivative`
- `chiral_limit_i2_R_scaling_iff`
- `buggy_half_i2_violates_R_scaling`
- `su3_haar_octet_isospin_expectation`
- `yabu_ando_pure_X_ratio_decreasing`
- `yabu_ando_Z_cross_suppression`
- `consistent_em_charge_sum_rules`
- `qed_legendre_magnetic_self_energy_complete_square`
- `magnetic_self_energy_favors_neutron_heavier`
- `mass_ordering_positivity_iff`
