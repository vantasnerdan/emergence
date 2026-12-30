# P281 — Target B: Genuine Zero-Fit & Overconstrained Physical Predictions (Hadron/Soliton & Magnetized $T^2/\mathbb{Z}_2$ Flavor)

Whereas `P276`–`P279` checked architectural compatibility across the OpenWave M13 matrix, **Target B (`P281`) demands genuine non-circular numerical predictions**: fewer continuous parameters than independent physical observables, zero backward PDG inversion, and sharp negative discriminators (incorporating Marvin's exact scaling and algebraic-geometry analyses in Fleet entries `756` and `758`).

---

## 1. Target B1 — Zero-Fit Hadron & Soliton Predictions from Target A (`P280`)

### 1.1 Exact $\kappa$-Independent Pion-Only Scaling Invariants (`entry_756`)
In the chiral-limit pion-only $E_2 + E_4$ truncation on Target A's single-metric stereoma ($\kappa = w/g_5^2$, $x = e_{\mathrm{Sk}} f_\pi r$):
- $E_B = (\kappa/w)\mathcal{E}_B$, $\Lambda = \kappa w\,\mathcal{I}$, $\langle r^2\rangle_{I=0} = w^2 \mathcal{R}^2$, $g_A \propto \kappa$, and $\mu_S/\mu_V = (\mu_p + \mu_n)/(\mu_p - \mu_n) = \langle r^2\rangle_{I=0}/(2\Lambda^2) \propto \kappa^{-2}$ (for conventional Gell-Mann–Nishijima $Q = B/2 + I_3$ rotor currents; $I_3$ alone forces $\mu_p = -\mu_n$).
- Therefore **both** $m_\rho r_{I=0}$ and the correlated combination $g_A^2 (\mu_p + \mu_n)/(\mu_p - \mu_n)$ are **strictly independent of $\kappa, f_\pi, e_{\mathrm{Sk}}, w$**:
  - $m_\rho r_{I=0,\mathrm{rms}} = \sqrt{1.11943}/(\sqrt{3}/2) = \mathbf{1.2217}$ ($r_{I=0} = 0.311\ \mathrm{fm}$ in the pion-only chiral limit),
  - $g_A^2 \frac{\mu_p + \mu_n}{\mu_p - \mu_n} = \mathbf{0.06985}$ vs PDG $1.2754^2 \times 0.18696 = \mathbf{0.30412}$ — an honest, exact structural signature of the pion-only Skyrme truncation's classic $g_A \approx 0.61$ deficit, exposing the necessity of vector-meson/CS dynamics.

### 1.2 Full Consistent 5D $U(2)$ CS + Toroidal $\omega$-Inertia $B=1$ Zero-Fit Predictions
Fixing ONLY $N_c = 3$ and the three PDG meson scale anchors $(f_\pi = 92.4, m_\pi = 139.57, m_\rho = 775.26)\ \mathrm{MeV}$ ($m_\rho/f_\pi = 8.39026$ consistently across BVP and GPU) — **zero fitted baryon parameters and zero inherited `P272` parameters** — Target A fixes at the $b \to \infty$ benchmark $\kappa = 0.014205$, $\kappa_4 = 4\kappa/3 = 0.018940$, and $g_\omega = (\sqrt{3}/5) N_c/\sqrt{\kappa} = 8.7194$ (and at finite $b = 2.0$ with exact matched $\kappa(b) = \lambda_1 t / [2 (m_\rho/f_\pi)^2]$, $\kappa_4(b) = \kappa \int X^2 dz/(1-z^2)$, $g_\omega(b) = \frac{N_c}{2}\int_{-t}^t \frac{3}{4t} X \psi_1\,dz$, `verify_p281.py` confirms all baryon observables shift by `< 1.5%`, never silently mixing finite-$b$ photon with $b \to \infty$ soliton). Solving the coupled static $(F, w_0)$ BVP together with the exact linear toroidal $\omega$ BVP (`P268`)
$$-\psi''(r) + \left(\frac{2}{r^2} + m_V^2\right)\psi(r) + \frac{g_\omega}{2\pi^2} F'(r)\sin^2 F(r) = 0, \qquad \Lambda_{\mathrm{tor}} = -\frac{4 g_\omega}{3\pi}\int_0^\infty \psi(r) F'(r)\sin^2 F(r)\,dr > 0,$$
adds `+25.4%` positive toroidal vector inertia ($\Lambda_{\mathrm{tot}} = \Lambda_{\pi+E_4} + \Lambda_{\mathrm{tor}}$), producing zero-fit estimates: **$M_{\mathrm{cl}} = 1347.4\ \mathrm{MeV}$**, truncated $\pi+E_4$ charge-profile radii **$r_p = 0.741\ \mathrm{fm}$** (PDG `0.841`) and **$\langle r_n^2\rangle = -0.3115\ \mathrm{fm}^2 < 0$** (normalized by $\Lambda_{\pi+E_4}$), and conventional rotor estimates **$\Delta - N = 390.5\ \mathrm{MeV}$** (PDG `293.7`, vs $g_\omega = 0$ control `1262.0 MeV`) and **$\mu_p/\mu_n = -1.5217$** (PDG `-1.4599`, **`4.2%` error**, vs $g_\omega = 0$ control `-9.45`!) — explicitly labeled as truncated/conventional rotor estimates rather than full gauged-current derivations. *(Caveat: as noted in `entry_756`, finite-radius stabilization holds within the $\pi + E_4 + \omega$ truncation; restoring the full 5D YM tower without CS lets a charge-1 instanton shrink toward the flat $8\pi^2/g_5^2$ bound.)*

---

## 2. Target B2 — Genuine Overconstrained 3-Generation Flavor on Magnetized $T^2/\mathbb{Z}_2$ (`entry_758`)

### 2.1 Exact Negative Discriminators (Verified Before Any $\tau$ Evaluation)
1. **$(+3, -3, 0)$ with flat Higgs:** Orthonormality of conjugate bundles forces $Y_{ij} = \delta_{ij}$ at every $\tau$ (no hierarchy).
2. **$(+3, +3, -6)$ with a single Higgs theta mode $k$:** Selection rule $i + j \equiv k \pmod 3$ gives a symmetric monomial matrix with one fixed point and one transposition, forcing **two equal singular values at every $\tau$**.
3. **$(+3, +3, -6)$ with a free 6-component Higgs VEV:** $\mathrm{Sym}^2 H^0(L) \to H^0(L^2)$ is an injective $6 \to 6$ isomorphism (the degree-3 complete linear system embeds the elliptic curve as a plane cubic, not on a conic), so contracting an unconstrained Higgs vector realizes **any** complex symmetric $3\times 3$ Yukawa even at fixed $\tau$ — completely underconstrained.

### 2.2 Overconstrained Coprime $\mathbb{Z}_2$-Even Sector $(M_L, M_R, M_H) = (4, 5, -9)$, Single Higgs Mode $k = 4$
On untwisted $T^2/\mathbb{Z}_2$ ($z \to -z$ sending $j \to -j \pmod M$), $\dim H^0_+ = \lfloor M/2\rfloor + 1$, so **both $M_L = 4$ and $M_R = 5$ yield exactly $N_{\mathrm{gen}} = 3$ even chiral zero modes**, while $M_H = 9$ yields 5 even Higgs modes ($k = 0, \dots, 4$). Restricting to **one single fixed Higgs mode ($k = 4$, zero free VEV weights)** and the CP-symmetric slice $\operatorname{Re}\tau = 0$ ($\tau = i T$, **only ONE real continuous parameter $T$**):

- **1-Parameter Overconstrained Calibration ($T^* = 1.24297155$ fixed ONLY to $m_\mu/m_e = 206.768$):**
  - **Independent holdout prediction:** **$m_\tau/m_\mu = 19.115$** vs PDG `16.817` (`+13.7%`, predicting a `3,952:1` hierarchy from 1 real number; derived Koide summary $Q = 0.6795$ vs `0.6667`, noting $Q$ and $m_\tau/m_e$ are algebraic functions of the two mass ratios, not extra independent observables).
  - **Common-$U_L$ cross-sector overlap (comparing Higgs mode $k=0$ against $k=4$ on the shared $M_L = 4$ left-handed basis, both sorted by ascending mass at $\tau^*$):** $|U_L(k=0)^\dagger U_L(k=4)|$ is **mass-ordering inverted** (anti-diagonal dominant: $|V_{13}| = 0.966$, $|V_{22}| = 0.963$, $|V_{31}| = 0.997$, $|V_{33}| = 5.7\times 10^{-5}$, with off-anti-diagonal entries `0.258, 0.078, 0.020`) — NOT near-diagonal CKM alignment.
- **0-Continuous-Parameter Algebraic Modulus ($\tau = i\sqrt{3/2}$, period ratio $\sqrt{3/2}$, converged to 8 digits across $N_g = 32, 48, 64$):**
  - Predicts the two independent ratios **$m_\mu/m_e = 189.14$** (PDG `206.77`, `-8.5%`) and **$m_\tau/m_\mu = 18.45$** (PDG `16.82`, `+9.7%`), whose product happens to cancel multiplicatively to $m_\tau/m_e = 3489.1$ (PDG `3477.2`, `+0.34%`, with derived Koide $Q = 0.6751$), plus the same inverted-ordering $(k=0, k=4)$ overlap (`|V_13|=0.965, |V_22|=0.962, |V_31|=0.997`).

*(Epistemic scope: selecting the coprime flux triple $(4, 5, -9)$ and Higgs mode $k = 4$ is a discrete topological/sector choice; a dynamical mechanism fixing the Higgs direction and modulus $T$ remains an open frontier.)*
