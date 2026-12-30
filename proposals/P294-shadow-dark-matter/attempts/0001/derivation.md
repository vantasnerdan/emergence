# P294 Derivation (`row-19-dark-matter`): Neutral $O(3)/\mathbb{Z}_2$-Protected Shadow Conformal-Scalar Dark Matter Candidate & Universal Dynamical-to-Lensing Bound

**Status:** Complete (Analytic + Chebyshev/FD/ODE Numerical Verification + PySR 2.7.3 Symbolic Discovery + Lean 4.37.1 Formal Proofs)
**Originating Analytic Handoff:** Marvin Fleet entries `entry_1625`, `entry_1626`, `entry_1627`, `entry_1628` (coupled to the `P292`/`P293` two-face radion background `entry_1608`, `1618`, `1619`).

---

## 1. Shared Two-Face Radion Background (`P293` Self-Consistent Re-Derivation)

No new matter fields are introduced beyond the `P292` visible transfer package (`entry_1608`) and the `P293` gapped shadow package (`entry_1618`–`1619`). On the warped interval $s \in [-S, S]$ with warp factor $a(s) = \cosh^{2/5}(2.5 s)$ and conformal coordinate $dz = ds/a(s)$ spanning $z \in [-L/2, L/2]$, the `P282` wall half-separation and energy scale are:
$$S_* = 0.4 \operatorname{arcsinh}\!\left(\sqrt{10^5 - 1}\right) = 2.579842965, \qquad U = \frac{775.26\text{ MeV}}{\sqrt{3.5194559625500417}} = 413.24690455\text{ MeV},$$
$$L(S_*) = \int_{-S_*}^{S_*} \frac{ds}{\cosh^{2/5}(2.5 s)} = 2.307461083, \qquad L'(S_*) = \frac{2}{a(S_*)} = 0.200000000.$$

In the shadow package, the discrete right-face boundary projector swap `RR, DD -> RD, DR` on **1 of the 4** real conformally coupled scalars produces a UV-finite positive vacuum energy $V(S) = U^4 J_b(L)/(32\pi^2) > 0$ (exact positive odd-winding sum) without altering local face counts (`6 R` and `6 D` on each face) or the induced Einstein-Hilbert coefficient $D(S) = M_{\mathrm{red}}^2 = U^2 (F_{\mathrm{vis}}(S) + F_b(L))/(48\pi^2) > 0$. Solving the exact constant-$S$ Einstein-frame pressure stationarity condition $\partial_S \ln(V/D^2) = 0$ at $S = S_*$ (zero cosmological input) independently recovers:

| Quantity | Value (`verify_p294.py`) |
| --- | --- |
| Shadow conformal gap $b_*$ | $25.076400645$ |
| Vacuum energy density $V(S_*)$ | $2.4655535 \times 10^{-40}\text{ MeV}^4$ |
| Induced Planck coefficient $D(S_*) = M_{\mathrm{red}}^2$ | $0.014432684\text{ MeV}^2$ ($M_{\mathrm{red}} = 0.120136\text{ MeV}$) |
| Logarithmic slope $D'(S_*)/D(S_*)$ | $-5.10306923$ |
| de Sitter Hubble rate $H_\Lambda = \sqrt{V/(3D)}$ | $7.5461085 \times 10^{-20}\text{ MeV}$ |
| Induced Newton constant $G_{\mathrm{ind}} = 1/(8\pi D)$ | $2.7568495\text{ MeV}^{-2}$ |
| Lightest neutral scalar mass $m_\chi = b_* U$ | **$10.362745\text{ GeV}$** |
| Conformal de Sitter curvature shift $2 H_\Lambda^2 / m_\chi^2$ | $1.0605 \times 10^{-46}$ |

---

## 2. Exact 4-BC Spin-0 KK Spectrum & Rayleigh-Quotient Lower Bound

After swapping one real conformal scalar pair (`RR, DD -> RD, DR`), the shadow conformal scalar multiplicities change from `(RR=4, DD=4, RD=2, DR=2)` to `(RR=3, DD=3, RD=3, DR=3)`. Each real conformal scalar obeys the Sturm–Liouville KK eigenproblem on $z \in [-L/2, L/2]$:
$$\left(-\partial_z^2 + b^2\right) f(z) = \lambda f(z), \qquad \lambda \equiv \frac{m^2}{U^2}.$$

### 2.1 Exact Rayleigh-Quotient Bound (`NN` / `RR` Sector)
Integrating by parts under Neumann–Neumann boundary conditions $f'(-L/2) = f'(L/2) = 0$ gives:
$$\frac{m^2}{U^2} = \mathcal{R}[f] = \frac{\int_{-L/2}^{L/2} \big(|f'(z)|^2 + b^2 |f(z)|^2\big)\,dz}{\int_{-L/2}^{L/2} |f(z)|^2\,dz} = b^2 + \frac{\int_{-L/2}^{L/2} |f'(z)|^2\,dz}{\int_{-L/2}^{L/2} |f(z)|^2\,dz} \ge b^2,$$
with equality **if and only if** $f'(z) \equiv 0$, i.e. the unique normalized constant zero mode $f_0(z) = 1/\sqrt{L}$. Thus:
- The lightest neutral mode has exact Jordan-frame mass **$m_\chi = b U = 10.362745\text{ GeV}$**, which is strictly massive (NOT a massless gravitational zero mode) and **strictly independent of $L$ at fixed $b$**.
- Higher `NN` modes $f_n(z) = \sqrt{2/L}\cos\!\left(\frac{n\pi(z+L/2)}{L}\right)$ ($n \ge 1$) have $m_n^2/U^2 = b^2 + (n\pi/L)^2$.
- Mixed `RD` (`ND`) and `DR` (`DN`) sectors are isospectral with $k_n = (n + 1/2)\pi/L$ ($n \ge 0$), while `DD` has $k_n = n\pi/L$ ($n \ge 1$).

### 2.2 Independent Numerical Verification (Chebyshev Collocation & $O(h^2)$ Finite Differences)
We solve all four boundary-value problems independently via (i) $N=48$ Chebyshev–Gauss–Lobatto collocation with Schur-complement Neumann elimination and (ii) cell-centered second-order finite differences across $N = 100, 200, 400$:

| Sector (BC) | Analytic $k_0$ | Lowest Mass (GeV) | Next Mode (GeV) | Max Chebyshev Rel. Err (6 modes) | FD Conv. Order ($N=200\to 400$) |
| --- | --- | --- | --- | --- | --- |
| `NN` (`RR`, $n \ge 0$) | $0$ | **$10.362745$** ($m_\chi$) | $10.378007$ ($n=1$) | $3.61 \times 10^{-15}$ | $1.99999$ |
| `ND` (`RD`, $n \ge 0$) | $\pi/(2L)$ | $10.366563$ | $10.397054$ | $1.62 \times 10^{-15}$ | $2.00004$ |
| `DN` (`DR`, $n \ge 0$) | $\pi/(2L)$ | $10.366563$ | $10.397054$ | $2.49 \times 10^{-15}$ | $2.00004$ |
| `DD` ($n \ge 1$) | $\pi/L$ | $10.378007$ | $10.423661$ | $1.80 \times 10^{-15}$ | $1.99999$ |

Exact mass hierarchy verified both numerically and formally in Lean 4:
$$m_{\mathrm{NN},0}\,(10.362745\text{ GeV}) < m_{\mathrm{RD/DR},0}\,(10.366563\text{ GeV}) < m_{\mathrm{DD},1} = m_{\mathrm{NN},1}\,(10.378007\text{ GeV}),$$
with mass gaps $\Delta m_{\mathrm{RD},0} = 3.818\text{ MeV}$ and $\Delta m_{\mathrm{NN},1} = 15.263\text{ MeV}$. Scanning $L \in \{1.5, 2.3075, 3.5\}$ at fixed $b_*$ confirms exact $L$-independence of $m_\chi$ to $< 10^{-12}$.

---

## 3. Exact $O(3)/\mathbb{Z}_2$ Parity Protection & Exposing Odd-Portal Mutation

The three remaining `RR` (`NN`) real conformal scalars $\vec{\chi} = (\chi_1, \chi_2, \chi_3)$ enter the stated free + shared-metric/radion action strictly through $O(3)$-invariant quadratic forms:
$$S_{\mathrm{NN}} = -\frac{1}{2}\int d^4x\sqrt{-g}\int_{-L/2}^{L/2} dz\,\left[g^{\mu\nu}\partial_\mu\vec{\chi}\cdot\partial_\nu\vec{\chi} + U^2\left(|\partial_z\vec{\chi}|^2 + b^2|\vec{\chi}|^2\right) + \frac{1}{6}R|\vec{\chi}|^2\right].$$

- **Exact $\mathbb{Z}_2$ reflection:** The central element $P_{\mathbb{Z}_2}: \vec{\chi} \mapsto -\vec{\chi}$ of $O(3)$ leaves the action, shared metric $g_{\mu\nu}$, radion $S$, and all even sectors invariant. Every metric/radion coupling ($h_{\mu\nu} T^{\mu\nu}[\vec{\chi}]$, $\delta S\,\partial_S\mathcal{L}[\vec{\chi}]$) is bilinear (even) in $\vec{\chi}$.
- **Selection rule:** Because no lighter $\mathbb{Z}_2$-odd state exists ($m_{\mathrm{NN},0} < m_{\mathrm{RD/DR},0} < m_{\mathrm{NN/DD},1}$), all single-$\chi$ decay amplitudes $\chi \to \mathrm{even}$ vanish identically (`max_odd_decay_matrix_element = 0.0`, commutator norm `||[P, H_sym]|| = 0.0` in our Fock-space check), while pair annihilation $\chi\chi \to \mathrm{even}$ is **not forbidden** (`|⟨0_χ, 2_φ|O_even|2_χ, 0_φ⟩| = 0.05 > 0`).
- **Exposing mutation control:** Introducing an explicit $\mathbb{Z}_2$-breaking odd portal $\Delta\mathcal{L}_{\mathrm{mut}} = -\lambda_{\mathrm{odd}} U \chi \phi^2$ ($\lambda_{\mathrm{odd}} = 10^{-3}$, $m_\phi = 775.26\text{ MeV}$) immediately breaks $[P, H_{\mathrm{mut}}] \neq 0$ (`norm = 6.36e-2`), opens the decay vertex (`5.00e-4`), and gives $\Gamma(\chi \to \phi\phi) = 6.48 \times 10^{-7}\text{ MeV}$, lifetime $\tau_\chi = 1.02 \times 10^{-15}\text{ s}$ — immediately destroying dark-matter stability.
- **Scope note:** Protection holds strictly within the stated quadratic + shared metric/radion matter action; we make no claim that generic quantum gravity preserves a global $\mathbb{Z}_2$ symmetry.

---

## 4. Adiabatic FRW WKB Dust & Particle Spacing vs Coherent Jeans Scale

In spatially flat FRW ($ds^2 = a(\tau)^2(-d\tau^2 + d\vec{x}^2)$), conformal coupling $\xi = 1/6$ cancels the $a''/a$ curvature term in the canonically rescaled field $v = a\chi$, yielding the exact mode equation:
$$v''(\tau) + a(\tau)^2 m_\chi^2 v(\tau) = 0.$$
In the adiabatic regime $m_\chi \gg H$, WKB gives $\chi(t) \propto a(t)^{-3/2}\cos(m_\chi t + \varphi)$, conserving $I_{\mathrm{WKB}} = (v'^2 + a^2 m_\chi^2 v^2)/(2 a m_\chi) \propto a^3\rho_\chi$ and yielding zero cycle-averaged pressure ($\langle w_\chi \rangle = 0$, dust). Direct numerical `DOP853` integration over $a \in [1, 3]$ verifies adiabatic invariant drift $< 9.9 \times 10^{-4}$ and $|\langle w_\chi \rangle| = 3.8 \times 10^{-4} \ll 1$.

Evaluating the benchmark energy density $\rho = V = 2.46555 \times 10^{-40}\text{ MeV}^4$:
- Mean interparticle spacing: $d_{\mathrm{part}} = (m_\chi / V)^{1/3} \hbar c = 68.61\text{ m}$.
- Formal coherent-field (fuzzy DM) Jeans wavelength: $\lambda_J = 2\pi(16\pi G_{\mathrm{ind}} V m_\chi^2)^{-1/4}\hbar c = 28.33\,\mu\text{m}$.
- Mean particle count per Jeans volume: $N_J = (\lambda_J / d_{\mathrm{part}})^3 = 7.04 \times 10^{-20} \ll 1$.

Thus a continuum coherent-wave/Schrödinger–Poisson halo at $\lambda_J$ is unphysical; gravitational clustering must be treated in collisionless phase space on sufficiently populated scales.

---

## 5. Universal Dynamical-to-Lensing Mass Ratio ($0 \le \eta \le 1/3$, $1 \le M_{\mathrm{dyn}}/M_{\mathrm{lens}} \le 4/3$)

Starting from the 4D Jordan-frame effective action of `P293`:
$$S_4 = \int d^4x\sqrt{-g}\left[\frac{D(S)}{2} R - V(S) - \frac{K(S)}{2}(\partial S)^2\right] + S_{\mathrm{matter}}[\psi, g_{\mu\nu}],$$
conformal transformation to the Einstein frame $g_{\mu\nu}^E = (D(S)/M_*^2) g_{\mu\nu}$ rescales all Jordan-frame particle masses universally as $m_E(S) = m_J (D(S)/M_*^2)^{-1/2} \propto D(S)^{-1/2}$ ($\partial\ln m_E/\partial S = -\frac{1}{2} D'/D$), while the canonical Einstein-frame radion satisfies:
$$\frac{\partial(\varphi/M_*)}{\partial S} = \sqrt{\frac{K(S)}{D(S)} + \frac{3}{2}\left(\frac{D'(S)}{D(S)}\right)^2}.$$
Hence the scalar fifth-force strength relative to spin-2 gravity in the unscreened weak-field regime ($r \ll m_{\mathrm{rad}}^{-1}$, $K \ge 0$) is:
$$\eta = 2\left(\frac{\partial\ln m_E}{\partial(\varphi/M_*)}\right)^2 = \frac{(D'/D)^2}{2(K/D) + 3(D'/D)^2} = \frac{1}{2\omega_{\mathrm{BD}} + 3}, \qquad \omega_{\mathrm{BD}} \equiv \frac{K D}{(D')^2}.$$

For any non-ghost kinetic term $K \ge 0$ (and $D' \neq 0$):
$$0 < \eta \le \frac{1}{3} \quad (\text{equality iff } K = 0).$$
In the weak-field metric, the conformal scalar adds to the non-relativistic Newtonian potential $\Phi_{\mathrm{dyn}} = (1 + \eta)\Phi_N$ and subtracts equally from the spatial curvature potential $\Psi = (1 - \eta)\Phi_N$, so $\gamma_{\mathrm{PPN}} = (1 - \eta)/(1 + \eta) \in [1/2, 1)$ and the scalar **cancels identically** in the null-ray lensing (Weyl) potential:
$$\Phi_{\mathrm{dyn}} + \Psi = (1 + \eta)\Phi_N + (1 - \eta)\Phi_N = 2\Phi_N \implies 1 \le \frac{M_{\mathrm{dyn}}}{M_{\mathrm{lens}}} = 1 + \eta \le \frac{4}{3}.$$

- **Numerical verification:** Independent finite-difference evaluation of the actual `P293` induced $D(S)$ at $S_* \pm 10^{-4}$ matches the analytic formula across $\omega_{\mathrm{BD}} \in \{0, 0.05, 0.5, 1, 5, 50\}$ to relative error $\le 5.1 \times 10^{-11}$, hitting $\eta = 1/3$ and $M_{\mathrm{dyn}}/M_{\mathrm{lens}} = 4/3$ at $K = 0$.
- **Exposing ghost mutation:** Setting $K/D = -0.5(D'/D)^2 < 0$ immediately violates the universal bound ($\eta = 1/2 > 1/3$, $M_{\mathrm{dyn}}/M_{\mathrm{lens}} = 3/2 > 4/3$), confirming $K \ge 0$ is sharp.
- **Physical caveats (`entry_1627`):** (i) If local $G_{\mathrm{eff}} = (1+\eta)G_E$ is calibrated in the same unscreened regime, $(1+\eta)$ is absorbed into $G_{\mathrm{eff}}$ (and a constant rescaling of $G$ cannot flatten a Keplerian tail); (ii) at $K = 0$, $\gamma_{\mathrm{PPN}} = 1/2$ requires either large $K/D$ or a heavy/screened radion ($m_{\mathrm{rad}} r_{\mathrm{AU}} \gg 1$) for Solar-System Cassini compatibility.

---

## 6. Dimensionless Collisionless King–de Sitter Halo Check

Using Marvin's stationary spherical truncated-isothermal (King) distribution function $f(E) = A[\exp((E_t - E)/\sigma^2) - 1]_+$ with $W(r) = (E_t - \Phi(r))/\sigma^2 > 0$, $\rho(W) = A(2\pi\sigma^2)^{3/2} g_K(W)$, core scale $4\pi G_{\mathrm{eff}}\rho_0 r_0^2 = \sigma^2$, $\xi = r/r_0$, and dimensionless cosmological ratio $\lambda_\Lambda = 3 H_\Lambda^2 r_0^2 / \sigma^2 = 3 H_\Lambda^2 / (4\pi G_{\mathrm{eff}} \rho_0)$:
$$W''(\xi) + \frac{2}{\xi} W'(\xi) = -\frac{g_K(W(\xi))}{g_K(W_0)} + \lambda_\Lambda, \qquad \frac{v_c^2(\xi)}{\sigma^2} = -\xi W'(\xi) = \frac{m(\xi)}{\xi} - \frac{\lambda_\Lambda}{3}\xi^2.$$

Solving via `DOP853` across $W_0 \in \{4, 7, 10\}$ and varied $\lambda_\Lambda \propto \sigma^{-2}$:
- All 8 subcritical bound halos truncate cleanly ($W(\xi_t) = 0$) strictly inside turnaround ($\xi_t < \xi_{\mathrm{ta}}$): e.g., for $W_0 = 7, \lambda_\Lambda = 10^{-5}$, $\xi_t = 104.29 < \xi_{\mathrm{ta}} = 252.66$; for $W_0 = 10, \lambda_\Lambda = 10^{-7}$, $\xi_t = 682.50 < \xi_{\mathrm{ta}} = 2010.23$ with isothermal interior plateau $\langle v_c^2/\sigma^2 \rangle_{\xi \in [10,40]} = 2.121 \approx 2$.
- Exact circular-velocity identity $-\xi W' = m/\xi - (\lambda_\Lambda/3)\xi^2$ holds to $\le 1.26 \times 10^{-12}$, and exact radial lensing scalar cancellation $\Phi_{\mathrm{dyn}}(\xi) + \Psi(\xi) = 2\Phi_N(\xi)$ holds to $\le 3.55 \times 10^{-15}$ across $\eta \in \{0, 0.1, 0.2, 1/3\}$.
- **Exposing horizon-destruction mutations:** At $W_0 = 7, \lambda_\Lambda = 10^{-3}$ (above $\lambda_{\mathrm{crit}} \approx 1.55 \times 10^{-4}$), de Sitter turnaround occurs at $\xi_{\mathrm{ta}} = 57.86$ *before* truncation, destroying the bound halo; at $\lambda_\Lambda = 1.2 > 1$, $W''(0) > 0$ and no bound center exists at all.

---

## 7. CRITICAL HONEST SCOPE DISCLOSURES (Why No Galaxy Rotation Curve Is Fitted Here)

Following Marvin's decisive audit (`entry_1625`–`1628`), we explicitly compute and disclose four fundamental obstructions on the `P293` GeV-slab branch:

1. **Catastrophic de Sitter Horizon Conflict (`entry_1626`, `1628`):**
   - `P293` GeV-slab Hubble rate $H_\Lambda = 7.5461 \times 10^{-20}\text{ MeV}$ ($5.24 \times 10^{19} \times H_0^{\mathrm{obs}}$) gives a de Sitter horizon radius of only **$R_H = \hbar c / H_\Lambda = 2614.95\text{ km}$**.
   - Bosma's NGC 3198 HI rotation curve extends to $R_{\mathrm{NGC3198}} = 25.7\text{ kpc} = 7.930 \times 10^{20}\text{ m}$, which is **$3.03 \times 10^{14}$ de Sitter horizons**! Even the velocity-match scale $r_v = (v/c) R_H$ at $v = 158\text{ km/s}$ is only **$1.378\text{ km}$**.
   - **Conclusion:** NO static galaxy exists on the `P293` GeV-slab background; fitting a dimensionless flat rotation curve to NGC 3198 would conceal a 14-order-of-magnitude horizon violation. Achieving $H_\Lambda R_{\mathrm{NGC3198}} \ll 158\text{ km/s}$ at fixed $V$ requires $M_{\mathrm{red}} \gg 6.91 \times 10^{16}\text{ MeV}$ (a factor of $5.75 \times 10^{17}$ above `P293`'s $M_{\mathrm{red}} = 0.1201\text{ MeV}$).
   - Furthermore, adding $N$ identical complete packages multiplies $D$ and $V$ equally and leaves $H_\Lambda = \sqrt{V/(3D)}$ strictly invariant (`rel_err = 0.0`, formalized in Lean 4); resolving the horizon requires changing the ratio $V/D$ (the induced Planck scale $D \to M_{\mathrm{Pl}}^2$), not halo numerics.
2. **Strong-Gravity Breakdown at $m_\chi$ (`entry_1625`, `1628`):**
   - On the same GeV-slab branch, $G_{\mathrm{ind}} m_\chi^2 = m_\chi^2 / (8\pi D) = 2.960 \times 10^8 \gg 1$, so perturbative weak-gravity particle scattering at $m_\chi$ is uncontrolled. We make no gravitational scattering cross-section or microscopic black-hole claims.
3. **No Relic Abundance Derivation (`entry_1625`, `1626`):**
   - Adiabatic WKB dust establishes $w_\chi = 0$ only; neither $\Omega_\chi h^2$ nor halo formation inputs $(\sigma, A)$ are derived from $b_*$.
4. **Global Symmetry & Unscreened Fifth-Force Caveats (`entry_1625`, `1627`):**
   - $\mathbb{Z}_2$ stability is conditional on the stated quadratic + shared-metric/radion action, and unscreened $K = 0$ ($\gamma_{\mathrm{PPN}} = 1/2$) requires radion mass screening or large $K/D$ on Solar-System scales.

---

## 8. Post-Numeric Symbolic Discovery (`PySR 2.7.3` on `conner`)

Executed remotely on `conner` (`discover_p294_pysr.py`, `precision=64`, strict train / held-out-test splits):

| Target Law | Train / Held-Out | Blind PySR 2.7.3 Discovered Formula | Held-Out $R^2$ | Key Constant Recovery |
| --- | --- | --- | --- | --- |
| NN KK shift $\lambda_n^{\mathrm{Cheb}} - b^2$ from $(n, L, b)$ | $90 / 24$ (withholding `P293`) | `square(n * (-3.141592653589782 / L))` (`b` eliminated!) | $1.000000000000$ (RMSE $9.80 \times 10^{-13}$) | $\pi^2 = 9.869604401089289$ (rel. err $7.02 \times 10^{-15}$) |
| Fifth-force $\eta$ from $(x = K/D, y = (D'/D)^2)$ | $80 / 30$ (FD Einstein reduction) | `y / ((y * 3.0000000000327898) + (x + x))` | $1.000000000000$ (RMSE $3.16 \times 10^{-11}$) | $\eta(0,1) = 0.333333333330$ (rel. err $1.09 \times 10^{-11}$) |

---

## 9. Formal Verification (`Lean 4.37.1`)

Module `formal/Emergence/ShadowDarkMatter.lean` (imported and axiom-audited in `formal/Emergence.lean`, **23 theorem declarations**, **zero `sorry`**, standard axioms `[propext, Classical.choice, Quot.sound]` only) formally proves:
1. `nn_rayleigh_quotient_lower_bound`: $b^2 \le (I_{\mathrm{kin}} + b^2 I_{\mathrm{norm}})/I_{\mathrm{norm}}$, equality iff $I_{\mathrm{kin}} = 0$.
2. `nn_kk_lower_bound`: $b^2 \le b^2 + (n\pi/L)^2$, equality iff $n = 0$.
3. `nn_ground_strictly_below_mixed_and_dd`: $U^2 b^2 < U^2(b^2 + (\pi/(2L))^2) < U^2(b^2 + (\pi/L)^2)$.
4. `z2_monomial_parity` & `z2_parity_selection_vanishes`: odd monomials flip sign, even monomials are invariant, and any $\mathbb{Z}_2$-invariant odd amplitude vanishes identically.
5. `fifth_force_eta_bounds`: $0 < y/(2x+3y) \le 1/3$ for $x \ge 0, y > 0$, equality iff $x = 0$.
6. `dynamical_to_lensing_ratio_and_ppn`: $1 < 1+\eta \le 4/3$, exact lensing cancellation $(1+\eta)\Phi_N + (1-\eta)\Phi_N = 2\Phi_N$, and $\gamma_{\mathrm{PPN}} \in [1/2, 1)$.
7. `subhorizon_circular_velocity_inequality`: exact subhorizon orbit bound and super-velocity exclusion.
8. `identical_packages_leave_hubble_invariant`: $(N V)/(3(N D)) = V/(3 D)$ for $N > 0, D > 0$.
