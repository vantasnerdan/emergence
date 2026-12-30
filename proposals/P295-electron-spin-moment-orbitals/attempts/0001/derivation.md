# P295 (Wave 4B): Warped `P290` Electron Magnetic Moment, Finite-Width Belinfante Spin, and All-KK Flux-Primitive Hydrogen Contact-Shift Diagnostic

**Fleet nodes advanced:** `row-05-magnetic-moment-g2`, `row-06-angular-momentum-spin`, `row-31-orbital-quantization`
**Carrier geometry:** `P282` UV-capped 6D Einstein $\mathrm{AdS}_6$ soliton 5D antipodal diameter probe ($r_{\mathrm{UV}}/r_0 = 10$, $S = 2.57984297$, $a(s) = \cosh^{2/5}(5s/2)$, $U = 413.246905\ \mathrm{MeV}$, **zero `P259` dielectric**) hosting the actual `P290` warped 5D Dirac electron mode.
**Analytic basis:** Marvin `entry_1638`, `entry_1639`, `entry_1640`, `entry_1641`, and `entry_1649`.
**Machine-checked proofs:** `formal/Emergence/ElectronSpinMomentOrbitals.lean` (Lean 4.37.1, 19 explicit theorems / 36 checked theorem declarations, zero `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only).
**Executable oracles:** `verify_p295.py` (`2.46 s`, single-thread BLAS) $\to$ `results.json`; `discover_p295_pysr.py` (`PySR 2.7.3`, `31.8 s`) $\to$ `p295_pysr_results.json`.

---

## 1. Warped `P290` 5D Dirac Mode, Exact Chiral Current Cancellation, and Tree-Level Rest $g = 2$ (`row-05-magnetic-moment-g2`)

### 1.1 Exact Mode Reduction and Integrated Vector/Axial Charges
On the `P282` warped 5D metric $ds_5^2 = a(s)^2 \eta_{\mu\nu} dx^\mu dx^\nu + ds^2$ with conformal coordinate $dz = ds / a(s)$ and constant bulk mass $M > 0$, the 5D Dirac electron mode decomposes as
$$\Psi(x, s) = a(s)^{-2}\big[L(z) P_L + R(z) P_R\big]\psi(x), \qquad Q L = m_0 R, \qquad Q^\dagger R = m_0 L,$$
with opposite chiral boundary conditions $R(-S) = L(+S) = 0$ and physical 4D rest mass $m = U m_0$. At the zero-fit hadronic bulk mass $M = m_\rho / U = 1.87602131$, the exact Prüfer ODE $\theta_s = m_0 / a(s) + M \sin(2\theta)$ yields $m_0 = 0.00172247 \implies m = 0.7118044\ \mathrm{MeV}$.

Integration by parts of the coupled first-order system $L_s + M L = -(m_0/a) R$, $R_s - M R = +(m_0/a) L$ yields the exact chiral norm balance identity
$$m_0 \int_{-S}^S \frac{|L|^2 - |R|^2}{a(s)}\,ds = [L R]_{-S}^{+S} = 0 \implies \int dz\,|L|^2 = \int dz\,|R|^2 \quad (\forall m_0 \neq 0).$$
Normalizing **each** chirality to unity ($\int p_L\,ds = \int p_R\,ds = 1$ with $p_{L,R}(s) = |L,R(s)|^2 / a(s)$), the $\sqrt{-g} = a^4$ and inverse vielbein $e^\mu_{\hat\mu} = a^{-1}\delta^\mu_{\hat\mu}$ factors cancel the $a^{-2}$ spinor warp down to $ds / a(s) = dz$, yielding the 5D current density
$$J^\mu(x, s) = \rho_V(s)\,\bar\psi\gamma^\mu\psi + \rho_A(s)\,\bar\psi\gamma^\mu\gamma_5\psi, \qquad \rho_V = \frac{p_L + p_R}{2}, \qquad \rho_A = \frac{p_R - p_L}{2}.$$
For the constant massless 4D photon zero mode $\varphi_0(s) = e_4$, integration over $s \in [-S, S]$ gives
$$\int_{-S}^S \rho_V(s)\,ds = 1, \qquad \int_{-S}^S \rho_A(s)\,ds = 0$$
**identically**, independent of unequal face kinetic weights $\tau_\pm$ and even if the warp factor $a(s)$ itself is broken asymmetrically! Verified numerically via adaptive DOP853 IVP quadrature:
- Symmetric `P290` mode: raw norm relative difference `5.85e-10`, BC residual $|L(+S)|/\max|L| = 3.66\times 10^{-14}$, $\int\rho_V\,ds = 1.000000000000$, $\int\rho_A\,ds = -5.55\times 10^{-17}$, parity errors $\max|\rho_V(s)-\rho_V(-s)| = \max|\rho_A(s)+\rho_A(-s)| = 3.10\times 10^{-13}$.
- **Exposing asymmetric-warp control** ($a_{\mathrm{asym}}(s) = a(s)(1 + 0.15 s/S)$, where $\rho_V$ is no longer even, $\max|\rho_V(s)-\rho_V(-s)| = 0.0589$): raw chiral norm balance STILL holds to `6.67e-10`, giving $\int\rho_V\,ds = 1.000000000000$ and $\int\rho_A\,ds = +5.55\times 10^{-17}$.

### 1.2 Breit-Frame Static Form Factors, Weak-Field Larmor Precession, and $g = 2$ vs. $|\mu|$
Because the 5D coupling is strictly minimal with no independent bulk Pauli term and $\int \rho_A\,ds = 0$, integrating the 5D matrix element in the genuinely static equal-energy Breit frame ($\mathbf{p} = -\mathbf{q}/2$, $\mathbf{p}' = +\mathbf{q}/2$, $q^0 = 0$) yields $G_E(q^2) = 1$, $G_M(q^2) = 1$, hence on-shell Dirac/Pauli form factors
$$F_1(0) = 1, \qquad F_2(0) = 0, \qquad g = 2 G_M(0) = 2$$
verified to `< 2.3e-16` across $q/m \in [10^{-4}, 2.0]$.

Independently of any input point dipole, weak uniform magnetic-field dynamics ($H_{\mathrm{spin}} = -(q/m)\mathbf{S}\cdot\mathbf{B}$ with $q = -e_4$) gives exact unitary precession $d\mathbf{S}/dt = (q/m)\mathbf{S}\times\mathbf{B}$ with $|\Omega_{\mathrm{spin}}| = |q|B/m = 2\Omega_{\mathrm{orb}}$ (time-domain evolution max error `4.44e-16`, fitted $|\Omega_{\mathrm{spin}}|/\Omega_{\mathrm{orb}} = 2.000000000000$), cross-checked against the exact relativistic Dirac Landau spectrum $E_{n, s_z} = \sqrt{m^2 + |q|B(2n + 1 + 2s_z)}$ which exhibits exact degeneracy $E_{0, +1/2} = E_{1, -1/2}$ (`err = 0.0`, weak-$B$ ratio $1.999990$).

**Crucial distinction ($g$ vs. absolute $|\mu|$):** Dimensionless $g = 2$ holds identically at tree level regardless of mass, whereas the absolute magnetic moment at `P290`'s zero-fit mass $m_0 = 0.7118044\ \mathrm{MeV}$ is
$$\frac{|\mu|}{\mu_B} = \frac{m_e^{\mathrm{phys}}}{m_0} = \frac{0.51099895}{0.71180440} = 0.717892\ \mu_B$$
(reaching $1.000000\ \mu_B$ at the electron-matched bulk mass $M_e$).

---

## 2. 5D Hilbert Stress-Energy Tensor and Exact Finite-Width Belinfante Spin vs. Magnetic Moment (`row-06-angular-momentum-spin`, `row-05`)

### 2.1 Exact Spin-Connection Cancellation and 4D Belinfante Reduction
In the symmetrized 5D Hilbert stress-energy tensor
$$T_{MN} = \frac{i}{4}\bar\Psi\big(\Gamma_M \overleftrightarrow{\nabla}_N + \Gamma_N \overleftrightarrow{\nabla}_M\big)\Psi,$$
the tangential spin connection $\Omega_\mu = \frac{1}{2} a'(s)\gamma_{\hat\mu}\gamma_{\hat 5}$ enters $T_{0i}$ through $\{\gamma_0, \gamma_i\gamma_5\} + \{\gamma_i, \gamma_0\gamma_5\} = ([\gamma_0, \gamma_i] + [\gamma_i, \gamma_0])\gamma_5 = 0$. Exact $4\times 4$ SymPy verification confirms this cancellation identically for all $i \in \{1, 2, 3\}$. Integrating $\sqrt{-g}\,T^0{}_i$ over $s \in [-S, S]$ with $\int p_L = \int p_R = 1$ (zero $\xi^s$ component and vanishing boundary spin flux at $R(-S) = L(+S) = 0$) recovers the exact 4D symmetric Belinfante momentum density on the actual `P290` mode:
$$T^{0i}_{\mathrm{Bel}} = \operatorname{Re}\big(\psi^\dagger (-i\partial_i)\psi\big) + \frac{1}{4}\big(\nabla\times(\psi^\dagger\boldsymbol{\Sigma}\psi)\big)_i.$$
Since $\int (\mathbf{x}\times(\nabla\times\mathbf{X}))\,d^3x = 2\int \mathbf{X}\,d^3x$, the Killing angular momentum charge $J_z = \int (\mathbf{x}\times\mathbf{T}^0_{\mathrm{Bel}})_z\,d^3x$ decomposes cleanly as $J_z = L_z + S_z$ with no additional canonical spin atop Belinfante.

### 2.2 Exact Finite-Width Predictions and Direct 3D Cartesian FFT Verification
For any normalized positive-energy radial wavepacket with dynamical phase $e^{-i E t}$,
$$u(\mathbf{p}) = f(|\mathbf{p}|) e^{-i E t}\sqrt{\frac{E+m}{2E}}\begin{pmatrix} \chi_\uparrow \\ \frac{\boldsymbol{\sigma}\cdot\mathbf{p}}{E+m}\chi_\uparrow \end{pmatrix}, \qquad E = \sqrt{p^2 + m^2}, \qquad \int |f(p)|^2\,d^3p = 1,$$
the lower-component probability is $P_{\mathrm{low}} = \langle (1 - m/E)/2 \rangle$, and the down-spin lower component carries azimuthal winding $e^{i\phi}$ with angular average $\langle\sin^2\theta\rangle_{S^2} = 2/3$, yielding:
$$L_z = \frac{2}{3} P_{\mathrm{low}}, \qquad S_z = \frac{1}{2} - \frac{2}{3} P_{\mathrm{low}}, \qquad J_z = L_z + S_z = \frac{1}{2} \quad (\text{EXACT FOR EVERY WIDTH!}).$$
In contrast, evaluating $\mu_z = \frac{1}{2}\int (\mathbf{x}\times\mathbf{j})_z\,d^3x = \frac{q}{2}\operatorname{Re}\int d^3p\,u^\dagger i(\alpha_y\partial_{p_x} - \alpha_x\partial_{p_y}) u$ (where radial phase derivatives including $e^{-i E t}$ have zero cross product) yields the exact finite-width suppression law (confirmed symbolically in SymPy):
$$\frac{\mu_z}{q / (2 m)} = \left\langle \frac{m(2 + m/E)}{3 E} \right\rangle = 1 - \frac{2}{3}\frac{\langle p^2\rangle}{m^2} + \frac{7}{12}\frac{\langle p^4\rangle}{m^4} - \cdots \xrightarrow{p/m \to 0} 1 \quad (g = 2).$$

**Direct 3D Cartesian FFT position-space verification** (`verify_p295.py`, integrating the full 5D $s$-resolved current and Belinfante curl on $48^3$–$72^3$ grids):

| Wavepacket ($\sigma_p/m$, $t m$, spin) | $P_{\mathrm{low}}$ | $L_z$ (3D FFT) | $S_z^{\mathrm{imp}}$ (3D FFT) | $J_z^{\mathrm{Bel}}$ (3D FFT) | $|J_z - \frac{1}{2}|$ | $\mu_z/(q/2m)$ (3D FFT) | Analytic Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| $\sigma_p/m = 0.02$, $t=0$, $\uparrow$ | `0.000300` | `0.000200` | `0.499800` | `0.500000` | `6.11e-16` | `0.999201` | `7.77e-16` |
| $\sigma_p/m = 0.10$, $t=0$, $\uparrow$ | `0.007234` | `0.004823` | `0.495177` | `0.500000` | `8.33e-16` | `0.980823` | `7.77e-16` |
| $\sigma_p/m = 0.30$, $t=0$, $\uparrow$ | `0.052005` | `0.034670` | `0.465330` | `0.500000` | `2.78e-16` | `0.866476` | `4.44e-16` |
| $\sigma_p/m = 0.30$, $t=0.5$, $\uparrow$ | `0.052005` | `0.034670` | `0.465330` | `0.500000` | `2.78e-16` | `0.866476` | `4.44e-16` |
| $\sigma_p/m = 0.70$, $t=0$, $\uparrow$ | `0.157911` | `0.105274` | `0.394726` | `0.500000` | `1.26e-13` | `0.618956` | `4.46e-12` |
| $\sigma_p/m = 1.50$, $t=0$, $\uparrow$ | `0.284682` | `0.189788` | `0.310212` | `0.500000` | `2.29e-10` | `0.357174` | `5.52e-11` |
| **Control:** $\sigma_p/m = 0.70$, $\downarrow$ | `0.157911` | `-0.105274` | `-0.394726` | `-0.500000` | `1.26e-13` | `-0.618956` | `4.46e-12` |

- **Exposing control (a) — drop Belinfante improvement:** Removing $\frac{1}{4}\nabla\times(\psi^\dagger\boldsymbol{\Sigma}\psi)$ collapses $J_z$ to $L_z$ (`0.000200` at $\sigma_p/m = 0.02$; `0.105274` at $\sigma_p/m = 0.70$; `0.189788` at $\sigma_p/m = 1.50$), failing $J_z = 1/2$ across every width.
- **Exposing control (b) — spin reversal ($\chi_\uparrow \to \chi_\downarrow$):** All four observables $(L_z, S_z, J_z, \mu_z)$ flip sign to `< 1e-11`.
- **Thin momentum-shell benchmark ($E/m \in \{1.01, 1.05, 1.2, 1.5, 2.0, 3.0, 4.0\}$):** At $E = 2m$, direct 2D $S^2$ quadrature of $u(\mathbf{p})$ gives $P_{\mathrm{low}} = 1/4$, $L_z = 1/6 = 0.166667$, $S_z = 1/3 = 0.333333$, $J_z = 1/2 = 0.500000$, and $\mu_z/(q/2m) = 0.416666666671$ vs exact $5/12 = 0.416666666667$ (`err = 4.11e-12`). Small-$p$ linear extrapolation gives intercept `0.99999992` ($g = 1.99999984$) and slope `-0.6661` vs exact `-2/3`.

---

## 3. Exact All-KK 1D Flux-Primitive Hydrogen Contact Shift & Face-Asymmetry Diagnostic (`row-31-orbital-quantization`)

### 3.1 Exact 1D Flux-Primitive Formula and Profile-Independent $\eta^2$ Theorem
On the `P282` interval $s \in [-S, S]$ with positive photon kinetic measure
$$dW(s) = \frac{ds}{g_5^2} + \tau_- \delta_{-S} + \tau_+ \delta_{+S}, \qquad Z = \int_{-S}^S dW = \frac{1}{e_4^2} = 10.904978, \qquad dP = \frac{dW}{Z},$$
bulk fraction $d = 2S / (g_5^2 Z) = 0.00864376$, face asymmetry $\eta = (\tau_+ - \tau_-)/(\tau_+ + \tau_-) \in [-1, 1]$, and warp integral $V_s = \int_0^S a(s)^{-2}\,ds = 0.73081879$ (with `P282` $g_5 = 7.398570$), the static 5D photon quadratic form
$$\mathcal{Q}_k[\varphi, \psi] = \frac{U^2}{g_5^2}\int_{-S}^S a(s)^2 \varphi'\psi'\,ds + k^2 \int_{-S}^S \varphi\psi\,dW$$
induces mixed eigenvalue-dependent endpoint BCs for massive modes $n > 0$ (not pure Neumann). Expanding the opposite-charge electron–proton potential in physical 3-momentum gives $\tilde{V}(k) = -e_4^2 / k^2 - C_{ep} + O(k^2)$, where removing the constant zero-mode pole and integrating the 1D flux equation once yields the **exact all-KK flux primitive**:
$$C_{ep} = \sum_{n>0} \frac{g_{en} g_{pn}}{m_n^2} = \frac{g_5^2}{U^2}\int_{-S}^S \big[F_e(s) - F_P(s)\big]\big[F_p(s) - F_P(s)\big]\,\frac{ds}{a(s)^2},$$
with cumulative distribution $F_P(s; \eta) = \frac{1}{2} + \frac{d}{2S}s - \frac{\eta(1-d)}{2}$ on $(-S, S)$.

Writing $D_i(s) = F_i(s) - F_P(s; 0)$, expanding $[D_e + \frac{\eta(1-d)}{2}][D_p + \frac{\eta(1-d)}{2}]$, and using $\int_{-S}^S a(s)^{-2}\,ds = 2 V_s$ proves:
$$C_{ep}(\eta) = C_{ep}(0) + L_{ep}\,\eta + K\,\eta^2, \qquad K = \frac{g_5^2 V_s (1 - d)^2}{2 U^2} = 1.151107 \times 10^{-4}\ \mathrm{MeV}^{-2}.$$
- **Even-profile invariance:** Whenever $\rho_e$ and $\rho_p$ are both even, $D_e, D_p$ are odd while $a^{-2}$ is even, so $L_{ep} = 0$ identically and $C_{ep}(\eta) - C_{ep}(0) = K \eta^2$ is **100% independent of both profile shapes**, while $C_{ep}(0)$ itself is generally nonzero and profile-dependent.
- **Even nonnegative source lower bound:** On $s \in (0, S)$, $-d/2 \le D_i(s) \le 1/2$, so $C_{ep}(0) \ge -K d/(1-d)^2$ and $C_{ep}(1) \ge K[1 - d/(1-d)^2] = 0.991205\,K > 0$.
- **Asymmetric-source second-difference identity:** Even when $L_{ep} \neq 0$, $C_{ep}(\eta) + C_{ep}(-\eta) - 2 C_{ep}(0) = 2 K \eta^2$ holds identically.
- **Exact Poincaré KK mass-gap lower bound:** Popoviciu variance + Cauchy-Schwarz gives $\int \varphi^2 dW \le \frac{Z V_s}{2}\int a^2 \varphi'^2 ds$, hence
  $$m_1^2 \ge \frac{2 U^2}{g_5^2 Z V_s} \implies m_1 \ge 27.9808\ \mathrm{MeV} \gg \mu\alpha_4 \approx 0.0037\text{–}0.0052\ \mathrm{MeV},$$
  rigorously justifying the zero-momentum contact expansion ($m_1 / (\mu\alpha_4) > 5300$).

### 3.2 Independent $W$-Weighted FEM Cross-Check & Profile-Independence Verification
Solving the $W$-weighted P1 FEM generalized eigenproblem $A v = m_n^2 B v$ (`N = 240` elements, exact mixed endpoint atoms $\tau_\pm$) independently confirms the flux primitive and Poincaré bound:

| $\eta$ | FEM $m_1$ (MeV) | Poincaré Bound | KK Sum ($N=40$) | KK Sum ($N=120$) | Exact Flux Primitive $C_{ep}$ ($\mathrm{MeV}^{-2}$) | Rel. Err ($N=120$) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | `28.019` | `27.981` | `1.47137e-6` | `1.47137e-6` | `1.47127e-6` | `6.53e-5` |
| `0.5` | `32.275` | `27.981` | `3.02466e-5` | `3.02466e-5` | `3.02489e-5` | `7.78e-5` |
| `1.0` | `228.032` | `27.981` | `1.16572e-4` | `1.16572e-4` | `1.16582e-4` | `8.32e-5` |

Across 4 distinct even profile pairs (`p290_rhoV_vs_p282_rhoB`, `p290_rhoV_vs_uniform`, `gaussian_vs_sech2`, `p290_rhoV_vs_narrow_center`), the symmetric baseline $C_{ep}(0)$ varies by $>34\times$ (from `1.082e-6` to `3.718e-5` $\mathrm{MeV}^{-2}$), yet $C_{ep}(\eta) - C_{ep}(0) = K\eta^2$ agrees identically across all 4 pairs to **`< 5.4e-18`**! Under the **asymmetric proton control** (Gaussian centered at $s = +0.8$), a large linear term $L_{ep} = -7.669 \times 10^{-5}\ \mathrm{MeV}^{-2}$ appears, while the second difference $C(\eta) + C(-\eta) - 2 C(0) = 2 K \eta^2$ holds to **`6.13e-18`**.

### 3.3 Spectral Radial Hydrogen Spectrum & Face-Asymmetry Tolerance Diagnostic (`entry_1649`)
Direct even-Chebyshev spectral solution of the radial Schrödinger equation $-\frac{u''}{2\mu} + [\frac{\ell(\ell+1)}{2\mu r^2} - \frac{\alpha_4}{r}] u = E u$ (`n = 1..6`, $\ell = 0, 1, 2$, $\rho = y^2$, $N = 80$, energy relative error `< 1e-13`, $|\psi_{nS}(0)|^2$ error `< 4e-5`) gives:
- **Zero-fit `P290` mass ($m_0 = 0.7118044\ \mathrm{MeV}$, $\mu = 0.7112648\ \mathrm{MeV}$):** $a_0 = 38018.0\ \mathrm{fm}$, $E_1 = -18.9379\ \mathrm{eV}$, Lyman-$\alpha$ ($2\to 1$) $= 14.2034\ \mathrm{eV}$; leading-vector-exchange face-asymmetry turn $\Delta E_{1S}^{\mathrm{turn}} = -5.1234\ \mu\mathrm{eV}\cdot\eta^2$, $\Delta\nu_{\mathrm{turn}}(2S - 2P) = -154.85\ \mathrm{MHz}\cdot\eta^2$ (on top of the symmetric `P290`/`P282` baseline $\Delta\nu_{\mathrm{base}}(2S - 2P) = -1.98\ \mathrm{MHz}$).
- **Matched electron mass ($m_e = 0.51099895\ \mathrm{MeV}$, $\mu = 0.5107208\ \mathrm{MeV}$):** $a_0 = 52946.5\ \mathrm{fm}$, $E_1 = -13.5983\ \mathrm{eV}$, Lyman-$\alpha$ ($2\to 1$) $= 10.1987\ \mathrm{eV}$; leading-vector-exchange face-asymmetry turn $\Delta E_{1S}^{\mathrm{turn}} = -1.8968\ \mu\mathrm{eV}\cdot\eta^2$, $\Delta\nu_{\mathrm{turn}}(2S - 2P) = -57.33\ \mathrm{MHz}\cdot\eta^2$ (on top of the symmetric `P290`/`P282` baseline $\Delta\nu_{\mathrm{base}}(2S - 2P) = -0.733\ \mathrm{MHz}$), with zero first-Born contact shift for all $\ell > 0$.
- **Equivalent contact radius-squared turn at $\eta = 1$:** $\Delta\langle r^2 \rangle = -6 K (\hbar c)^2 / e_4^2 = -293.27\ \mathrm{fm}^2$.
- **Exposing zero-face-term control ($\tau_+ = \tau_- = 0$):** Pure bulk normalization at `P282`'s $g_5 = 7.39857$ yields $\alpha_{\mathrm{bulk}} = 0.84423$, invalidating the non-relativistic Schrödinger approximation.
- **Precise phenomenological statement (`entry_1649`):** The $-57.33\ \mathrm{MHz}\cdot\eta^2$ shift measures the leading-vector-exchange turn obtained by redistributing the *same* total face kinetic term between the two faces at fixed profiles; it is **not** an unconditional proof that $\tau_+ = \tau_-$, because the symmetric baseline $\eta = 0$ carries its own nonzero $C_{ep}(0)$ (e.g., $-0.733\ \mathrm{MHz}$ for `P290`/`P282`) and higher-order/axial/form-factor contributions enter separately. After independent matching and subtraction of the symmetric baseline and other contributions, a remaining tolerance $\sigma$ (in MHz) implies the quantitative face-asymmetry bound
  $$|\eta| \le \sqrt{\frac{\sigma}{57.33\ \mathrm{MHz}}}$$
  (e.g., $|\eta| \le 0.132$ for $\sigma = 1\ \mathrm{MHz}$, $|\eta| \le 0.0418$ for $\sigma = 0.1\ \mathrm{MHz}$, $|\eta| \le 0.0132$ for $\sigma = 0.01\ \mathrm{MHz}$).

---

## 4. Blind Post-Numeric Symbolic Discovery (`PySR 2.7.3`)

Running `discover_p295_pysr.py` (`PySR 2.7.3`, serial deterministic mode, `31.8 s` on `conner`) directly on numerical outputs without encoding the analytic formulas blindly rediscovers all three exact laws:

| Experiment | Numerical Training Data | Blindly Discovered PySR Law (Pareto / Best) | Exact Analytic Law | Accuracy |
|---|---|---|---|---|
| **(a) Finite-width moment** | 35 thin-shell 4-spinor points $x = E/m \in [1.01, 4.0]$ | Pareto-7 (score `9.15`): `((0.333335/x) + 0.666665)/x`; Best-9: `((x + 0.49999976)/(x*x)) * 0.66666675` | $(2 + 1/x)/(3x)$ | Held-out test $R^2 = 1.000000000000$, max err `3.06e-8`, pred($2$) = `0.41666668` |
| **(b) Face-asymmetry $\eta^2$** | 21 FEM ($N_{\mathrm{KK}}=120$) points $\eta \in [-1, 1]$ (8 held-out test $\eta$) | Pareto-5 (score `14.99`): `(eta * 1.1509324) * eta` ($\times 10^{-4}\ \mathrm{MeV}^{-2}$) | $K \eta^2$, $K = 1.151107\times 10^{-4}$ | Held-out test $R^2 = 1.000000000000$, $K_{\mathrm{PySR}} = 1.150932\times 10^{-4}$ (`rel err 1.51e-4`) |
| **(c) Hydrogen $nS$ shifts** | 6 Chebyshev spectral $nS$ shifts ($n = 1..6$, matched $m_e$, $\mu\mathrm{eV}$) | Pareto-7 (score `9.21`): `(-1.896831 / (n * n)) / n` | $-c / n^3$, $c = 1.896760\ \mu\mathrm{eV}$ | Train $R^2 = 0.999999999997$, unseen $n = 7, 8$ extrap max rel err `1.50e-4` |

---

## 5. Formal Verification (`Lean 4.37.1`) & Honest Scope Disclosures

`formal/Emergence/ElectronSpinMomentOrbitals.lean` compiles cleanly under Lean `v4.37.1` with **19 explicit theorems** (`36` checked theorem declarations in `Emergence.lean`), zero `sorry`, and standard axioms `[propext, Classical.choice, Quot.sound]` only:
- Chiral current normalization (`chiral_norm_balance`, `vector_axial_integrated_charges`), tree-level Breit-frame `g = 2` (`tree_level_breit_g_factor_two`), Larmor precession (`larmor_spin_twice_orbital`), and zero-fit Bohr-magneton ratio (`bohr_magneton_ratio_below_one`).
- Width-independent Belinfante spin (`belinfante_total_Jz_half`, `drop_belinfante_improvement_fails`, `spin_reversal_flips_all`) and finite-width magnetic-moment ratio (`finite_width_mu_ratio_bounds_and_rest`, `finite_width_mu_ratio_strict_anti`, `thin_shell_benchmark_E_eq_2m`).
- Exact all-KK flux-primitive decomposition (`flux_primitive_integrand_split`, `flux_primitive_universal_K_identity`, `contact_shift_quadratic_and_second_diff`, `single_face_positivity_lower_bound`, `poincare_kk_gap_lower_bound`).
- Hydrogen scaling and tolerance bound (`hydrogen_bohr_spectrum_and_lyman_alpha`, `hydrogen_s_wave_contact_shift_scaling`, `equivalent_contact_radius_sq_neg`, `face_asymmetry_tolerance_bound`).

### Honest Scope Boundaries
1. **QED radiative corrections (`row-05`):** Minimal zero-mode coupling gives exact tree-level $g = 2$; adding the ordinary 4D zero-mode QED loop gives $a_e = \alpha_4/(2\pi) + \cdots$, which is **not** a full regulator-independent 5D bulk-plus-KK loop calculation.
2. **Spin representation origin (`row-06`):** The Belinfante calculation establishes the exact field-carried Noether value $J_z = 1/2$ given a 5D/4D Dirac representation; it does not explain why microscopic matter carries a Dirac spinor representation, and dynamical EM dressing requires total matter-plus-field angular momentum.
3. **Hydrogen contact-shift scope (`row-31`, `entry_1649`):** The $-57.33\ \mathrm{MHz}\cdot\eta^2$ shift is leading first-order vector KK exchange at fixed profiles and fixed $(\alpha_4, m)$; it is not a full Lamb shift (spin-dependent/axial KK exchange, short-distance matching, proton form factors, and the nonzero symmetric baseline $C_{ep}(0)$ require separate treatment), and a purely 4D induced photon without a `P282` bulk extension does not automatically carry this KK tower.
