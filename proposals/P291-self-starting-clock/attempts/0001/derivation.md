# P291 Derivation: Self-Starting, Phase-Unseeded, Gain-Independent Collective Clock Locked to the Warped P282 5D Dirac Rest Pole

- **Proposal:** `P291` (`proposals/P291-self-starting-clock`)
- **Fleet node:** `row-03-de-broglie-clock` (Wave 3A)
- **Baseline:** `emergence@5f40992` (`P282` UV-capped 6D $\mathrm{AdS}_6$ soliton 5D antipodal diameter probe; Marvin analytic handoff `entry_1598`–`1600`)
- **Verification scripts:** [`verify_p291.py`](verify_p291.py) (`results.json`), [`discover_p291_pysr.py`](discover_p291_pysr.py) (`p291_pysr_results.json`)
- **Formal verification:** [`formal/Emergence/SelfStartingClock.lean`](../../../../formal/Emergence/SelfStartingClock.lean) (Lean 4.37.1, 22 named theorems / 46 audited declarations, zero `sorry`, standard axioms only)

---

## 0. Honest Scope Disclosure

This derivation establishes an **active many-emitter collective neutral-transition clock** operating on the warped `P282` 5D Dirac rest pole $m_0 = 0.71180440\text{ MeV}$. It explicitly introduces two physical ingredients beyond the passive single-fermion `P282` slab:

1. a **same-charge protected zero-mode reference flavor** $g$ ($E_g = 0$; a complete chiral gauge theory requires anomaly cancellation for the full multi-flavor spectrum); and
2. **nonequilibrium DC reservoirs**: an incoherent DC inversion pump $w$ (supplying energy with zero phase/frequency reference) and a shared low-reactance neutral decay channel $\Gamma/N$ (with small reactive/dispersive exchange).

In addition, 3D spatial localization uses an independent static kink-triplet background ($\mu_i > m_0$) that localizes the *internal* transition gap $m_0$ equal to the free carrier rest pole, **not** the entire rest mass of the trapping defect or of the $N$-emitter ensemble.

Accordingly, `P291` is **explicitly NOT** a claim that:
- a single passive isolated ground-state electron self-oscillates with an observable expectation value; or
- an unpumped classical `P282` soliton autonomously attracts a limit cycle; or
- $m_0 = 0.7118\text{ MeV}$ is fit to $0.511\text{ MeV}$ (zero fit is assumed; $M = m_\rho / U$ is carried untouched from `P282`).

---

## 1. Warped `P282` Dirac Rest Pole & Same-Charge Protected Zero-Mode Reference

### 1.1 Exact 1D Conformal Dirac System on the `P282` Warp

From `P282`, the 5D antipodal diameter probe of the UV-capped 6D $\mathrm{AdS}_6$ soliton ($r_{\mathrm{UV}}/r_0 = 10$) has proper coordinate $s \in [-S, S]$ and warp factor
$$a(s) = \cosh^{2/5}\!\left(\frac{5s}{2}\right), \qquad S = \frac{2}{5}\operatorname{asinh}\sqrt{10^5 - 1} = 2.57984297,$$
with zero-fit scale fixed by the `P282` Dirichlet $\rho$-meson eigenvalue $\lambda_\rho = 3.5194559625500417$:
$$U = \frac{m_\rho}{\sqrt{\lambda_\rho}} = \frac{775.26}{\sqrt{3.5194559625500417}} = 413.246905\text{ MeV}, \qquad M = \frac{m_\rho}{U} = \sqrt{\lambda_\rho} = 1.87602131.$$

In conformal coordinate $dz = ds / a(s)$ ($\partial_z = a(s)\partial_s$), the 1D bulk Dirac operator is
$$d_z = \begin{pmatrix} 0 & Q^\dagger \\ Q & 0 \end{pmatrix}, \qquad Q = \partial_z + M a(z), \qquad Q^\dagger = -\partial_z + M a(z),$$
acting on the chiral spinor $\psi = (L, R)^T$ so that $d_z \psi = m \psi$ reads in proper coordinate $s$:
$$\partial_s L = -M L + \frac{m}{a(s)} R, \qquad \partial_s R = M R - \frac{m}{a(s)} L.$$
Setting $L = \rho \cos\theta$, $R = -\rho \sin\theta$ converts the boundary-value problem into the exact first-order Prüfer angle ODE:
$$\frac{d\theta}{ds} = \frac{m}{a(s)} + M \sin(2\theta), \qquad \theta(-S) = 0.$$

### 1.2 Opposite-Chiral Carrier Flavor $e$ vs. Protected Reference Flavor $g$

- **Why a single charged eigenstate or rotor fails:** A single charged eigenstate $|\psi_e\rangle$ has an unobservable global phase $e^{-i m_0 t}$; particle–antiparticle $\pm m_0$ interference has gap $2 m_0$ rather than $m_0$; and a pure `P271` rotor obeys $Q = \Lambda \Omega$, so $Q = 0 \implies \Omega = 0$ cannot select $\Omega \neq 0$ autonomously.
- **Carrier flavor $e$** obeys opposite chiral boundary conditions $R_e(-S) = L_e(+S) = 0$ ($\theta(+S) = \pi(n + 1/2)$). Shooting with `DOP853` (`rtol=1e-13, atol=1e-15`) gives the free-wall rest pole:
  $$m_0 = 0.71180440\text{ MeV} \quad (m_0 / U = 1.7224676 \times 10^{-3}), \qquad m_1 = 1077.66\text{ MeV},$$
  with boundary residual $|L_e(+S)| = 4.74 \times 10^{-15}$.
- **Exact chiral norm balance:** Integrating by parts in conformal $z$,
  $$m_0 \int_{-Z}^{Z} dz\, |R_e|^2 = \int_{-Z}^{Z} dz\, R_e^* (Q L_e) = \bigl[R_e^* L_e\bigr]_{-Z}^{Z} + \int_{-Z}^{Z} dz\, (Q^\dagger R_e)^* L_e = 0 + m_0 \int_{-Z}^{Z} dz\, |L_e|^2,$$
  because $R_e(-S) = 0$ and $L_e(+S) = 0$ annihilate the boundary term identically. Hence $\|L_e\|_z^2 = \|R_e\|_z^2 = \frac{1}{2}\|\psi_e\|_z^2$ (proved in Lean: `opposite_chiral_norm_balance`; verified numerically to relative error $7.58 \times 10^{-11}$).
- **Protected reference flavor $g$** carries the **same $U(1)$ charge $q$** as flavor $e$ and obeys $R_g(-S) = R_g(+S) = 0$. Setting $m = 0$ yields the exact normalizable chiral zero mode
  $$R_g(s) \equiv 0, \qquad L_g(s) = e^{-M(s+S)}, \qquad E_g = 0.$$
- **Gauge-invariant neutral bilinear and exact overlap:** Under a $U(1)$ transformation $c_e \to e^{iq\alpha} c_e$, $c_g \to e^{iq\alpha} c_g$, the transition operator $\sigma^- = c_g^\dagger c_e$ transforms by $e^{-iq\alpha} e^{iq\alpha} = 1$ (proved in Lean: `equal_charge_bilinear_u1_invariant`) and carries exact transition energy $\Delta E = m_0 - E_g = m_0$. Filling the negative Dirac sea and placing one active fermion per emitter in $\{|g\rangle, |e\rangle\}$ gives the conformal transition overlap
  $$\frac{\langle L_g | L_e \rangle_z}{\|L_g\|_z \|\psi_e\|_z} = \frac{1}{\sqrt{2}} \frac{\langle L_g | L_e \rangle_z}{\|L_g\|_z \|L_e\|_z} = \frac{1}{\sqrt{2}} \times 0.9999999943 = 0.7071067772 \approx \frac{1}{\sqrt{2}}.$$

---

## 2. Graded 3D Spatial Kink-Triplet Trap (Zero Pole Shift, Zero Fermion Doubling)

To localize each emitter in 3D space $(x_1, x_2, x_3) = (x, y, w)$ without shifting $m_0$, we form the Clifford-graded sum
$$D = d_z \otimes I \otimes I \otimes I + \sigma_3 \otimes d_x \otimes I \otimes I + \sigma_3 \otimes \sigma_3 \otimes d_y \otimes I + \sigma_3 \otimes \sigma_3 \otimes \sigma_3 \otimes d_w,$$
where each spatial block $d_i = \begin{pmatrix} 0 & Q_i^\dagger \\ Q_i & 0 \end{pmatrix}$ has
$$Q_i = \partial_{x_i} + \mu_i \tanh[\mu_i (x_i - b_i)], \qquad \mu_i > m_0.$$

Because every off-diagonal block anticommutes with $\sigma_3$ ($\{d_\alpha, \sigma_3\} = 0$, $\sigma_3^2 = I$), the four summands pairwise anticommute and satisfy the exact sum of squares (proved in Lean: `dirac_block_anticommutes_sigma3`, `graded_sum_four_squares`):
$$D^2 = d_z^2 \otimes I + I \otimes d_x^2 + I \otimes d_y^2 + I \otimes d_w^2.$$
Each spatial block annihilates the exact normalizable upper-chirality zero mode (proved via `HasDerivAt` in Lean: `kink_zero_mode_annihilated`, `kink_partner_potentials`):
$$u_0^{(i)}(x_i) = \sqrt{\frac{\mu_i}{2}}\operatorname{sech}[\mu_i(x_i - b_i)], \qquad Q_i u_0^{(i)} = 0,$$
with reflectionless Pöschl–Teller upper partner $Q_i^\dagger Q_i = -\partial_i^2 + \mu_i^2(1 - 2\operatorname{sech}^2[\mu_i(x_i - b_i)])$ and flat lower partner $Q_i Q_i^\dagger = -\partial_i^2 + \mu_i^2 \ge \mu_i^2$ (strictly forbidding any lower-chirality zero mode; continuum starts at $\mu_i > m_0$). Consequently, the product state $\Psi_{e/g} = \psi_{e/g}(z) \otimes \bigotimes_{i=1}^3 (u_0^{(i)}, 0)^T$ satisfies $D \Psi_e = m_0 \Psi_e$, $D \Psi_g = 0$ with **strict invariance of $m_0$** under arbitrary width $\mu_i$ and position $b_i$ sweeps (`graded_gap_invariance`).

Meanwhile, the neutral spatial transition density $\rho(\mathbf{x}) = \prod_{i=1}^3 \frac{\mu_i}{2}\operatorname{sech}^2[\mu_i(x_i - b_i)]$ has exact Fourier form factor
$$F(\mathbf{k}) = e^{i\mathbf{k}\cdot\mathbf{b}} \prod_{i=1}^3 \frac{\pi k_i / (2\mu_i)}{\sinh(\pi k_i / (2\mu_i))},$$
yielding $0.9958995$ (axial) and $0.9958972$ (body diagonal) at $k/\mu = 0.1$, and $0.682569$ / $0.669976$ at $k/\mu = 1.0$.

### 2.1 Square Adjoint-Difference Discretization vs. Naive Central-Difference Control

On a finite 1D box $[-L, L]$ ($N_x = 400$, $L = 14.0\text{ MeV}^{-1}$, $h = 2L/N_x$), we discretize $Q_i$ using the **square $N_x \times N_x$ midpoint-weighted forward difference** (with its exact transpose $Q_i^T$ as the adjoint backward difference):
$$(Q_{\text{adj}} u)_n = \frac{u_{n+1} - u_n}{h} + W_{n+1/2}\frac{u_{n+1} + u_n}{2}, \qquad W_{n+1/2} = \mu\tanh[\mu(x_{n+1/2} - b)],$$
with open Dirichlet condition $u_{N_x} = 0$ so $Q_{\text{adj}}$ is strictly square and **never pins any eigenvalue to zero**. Exact tridiagonal eigensolves of $Q_{\text{adj}}^T Q_{\text{adj}}$ and $Q_{\text{adj}} Q_{\text{adj}}^T$ verify:

- **Exponential box-size convergence (unpinned zero mode):** At $\mu = 1.5\text{ MeV}$, $\sigma_0(Q_{\text{adj}})$ decays exponentially across $L = 4, 6, 8, 10, 12$ as $7.04\times 10^{-3} \to 3.50\times 10^{-4} \to 1.74\times 10^{-5} \to 9.02\times 10^{-7} \to 1.34\times 10^{-7}$.
- **Control 5 (3D width & position sweep):** Across four anisotropic/shifted configurations ($\mu_i \in [1.2, 4.0]\text{ MeV}$, $b_i \in [-1.5, +1.8]\text{ MeV}^{-1}$), the overlap with exact $\sqrt{\mu_i/2}\operatorname{sech}[\mu_i(x_i - b_i)]$ exceeds $0.999996$, every continuum threshold $\sigma_1(Q_i)$ lies cleanly above $\mu_i$ (zero doublers), and the full 3D+1D graded gap $E_{\text{3D+1D}} = \sqrt{m_0^2 + \sum_i \sigma_0(Q_i)^2}$ agrees with $m_0$ to **$\max |E_{\text{3D+1D}} - m_0| = 7.82 \times 10^{-13}\text{ MeV}$**, while the neutral form factor at $k_x = 0.25\text{ MeV}$ varies cleanly from $0.9824$ to $0.9959$.
- **Naive central-difference failure control:** Replacing $Q_{\text{adj}}$ with the naive central difference $(u_{n+1}-u_{n-1})/(2h) + W_n u_n$ produces a **spurious checkerboard $(-1)^n$ lower-chirality doubler** (`159/159` alternating sign flips localized right at the kink $x = 0.4375 \approx b = 0.5$, whereas the adjoint lower singular vector is pushed to the far box boundary $x = +9.94$), and doubles the free-box ($W=0$) mode count below $k = 1.0$ from `6` to `12`.

---

## 3. Autonomous Self-Starting Collective Clock (`entry_1599`)

### 3.1 Master Equation, Exact Energy Ledger, and Mean-Field Stability

For $N$ localized emitters sharing a common low-reactance neutral decay channel $\Gamma/N$ and driven solely by an incoherent DC inversion pump $w$ ($\hbar = c = 1$):
$$\dot\rho = \mathcal{L}(\rho) = -i [m_0 J_z, \rho] + w \sum_{i=1}^N \mathcal{D}[\sigma_i^+]\rho + \frac{\Gamma}{N} \mathcal{D}[J_-]\rho, \qquad \mathcal{D}[L]\rho = L\rho L^\dagger - \frac{1}{2}\{L^\dagger L, \rho\},$$
with $J_\pm = \sum_{i=1}^N \sigma_i^\pm$, $J_z = \frac{1}{2}\sum_{i=1}^N \sigma_i^z$, and Hamiltonian $H = m_0 J_z$.

1. **Exact finite-$N$ energy ledger (`lindblad_energy_ledger`):** Using $\mathcal{D}^\dagger[\sigma_i^+](J_z) = (1 - \sigma_i^z)/2$ and $\mathcal{D}^\dagger[J_-](J_z) = -J_+ J_-$,
   $$\frac{d\langle H \rangle}{dt} = m_0 \left[ w \left(\frac{N}{2} - \langle J_z \rangle\right) - \frac{\Gamma}{N} \langle J_+ J_- \rangle \right].$$
   The DC pump injects energy without supplying any phase or frequency reference; steady state enforces $w(N/2 - \langle J_z \rangle_{\text{ss}}) = (\Gamma/N)\langle J_+ J_- \rangle_{\text{ss}}$.
2. **Mean-field phase/amplitude split and Routh–Hurwitz stability (`mean_field_polar_split`, `superradiant_fixed_point`, `routh_hurwitz_stability`):** Defining $s = \langle J_- \rangle / N = r e^{i\phi}$ and $z = 2\langle J_z \rangle / N$,
   $$\dot s = \left(-i m_0 + \frac{\Gamma z - w}{2}\right) s, \qquad \dot z = w(1 - z) - 2\Gamma |s|^2.$$
   Separating amplitude and phase gives $\dot r = \frac{\Gamma z - w}{2} r$ and **$\dot\phi = -m_0$ identically**, completely independent of pump gain $w$ and collective rate $\Gamma$. For $0 < w < \Gamma$:
   - the inverted zero-coherence state $(r=0, z=1)$ is linearly unstable ($\dot r = \frac{\Gamma - w}{2} r > 0$);
   - the nontrivial superradiant fixed point is
     $$z_* = \frac{w}{\Gamma}, \qquad r_*^2 = |s_*|^2 = \frac{w}{2\Gamma}\left(1 - \frac{w}{\Gamma}\right) \in \left(0, \frac{1}{8}\right];$$
   - linearizing $(r, z)$ about $(r_*, z_*)$ yields the exact characteristic polynomial
     $$\lambda^2 + w\lambda + w(\Gamma - w) = 0,$$
     whose every complex root satisfies $\operatorname{Re}\lambda < 0$ (proved in Lean over $\mathbb{C}$).
   - Above threshold ($w \ge \Gamma$), no positive superradiant fixed point exists (`above_threshold_no_superradiant_fp`).

### 3.2 Exact Finite-$N$ Quantum Startup from Unseeded $|g\dots g\rangle\langle g\dots g|$

Because the classical ODE leaves $s(0) = 0$ immobilized forever, autonomous self-starting **must** be demonstrated in the exact finite-$N$ quantum density matrix starting from the strictly phase-unseeded, zero-excitation, zero-coherence state $\rho(0) = |g\dots g\rangle\langle g\dots g|$ with **zero classical seed and zero semiclassical noise**.

We expand $\rho$ in the Hilbert–Schmidt orthonormal permutation-invariant tensor-word basis $E(n_e, n_g, n_p, n_m) = S(\mathbf{n})/\sqrt{M(\mathbf{n})}$, which block-diagonalizes $\mathcal{L}$ exactly by the $U(1)$ superoperator charge $q = n_p - n_m$:
- $q = 0$ sector ($n_p = n_m$, dimension $d_0(80) = 1681$): governs startup from $|g\dots g\rangle\langle g\dots g|$ and steady state $\rho_{\text{ss}}$;
- $q = -1$ sector ($n_m = n_p + 1$, dimension $d_{-1}(80) = 1640$): governs the two-time first-order correlation function $g^{(1)}(\tau) = \operatorname{Tr}[J_+ e^{\mathcal{L}\tau}(J_- \rho_{\text{ss}})]$.

**Exact brute-force cross-check ($N = 4$):** Against full $2^4 \times 2^4$ Hilbert-space evolution, our permutation-invariant engine matches $\langle J_+ J_- \rangle / N^2$ at $\Gamma t = 8$ to $4.44 \times 10^{-16}$, steady intensity to $8.33 \times 10^{-17}$, and rotating-frame $g^{(1)}(8)/g^{(1)}(0)$ to $5.62 \times 10^{-17}$.

**Spontaneous startup at $N = 48$, $w/\Gamma = 0.5$ from $|g\dots g\rangle\langle g\dots g|$:**

| $\Gamma t$ | $\langle J_+ J_- \rangle / N^2$ | $\langle \sigma_i^+ \sigma_j^- \rangle$ ($i \neq j$) | $z = 2\langle J_z \rangle/N$ | Energy-ledger error |
|---:|---:|---:|---:|---:|
| $0$ | $0.00000$ | $0.00000$ | $-1.00000$ | $6.4 \times 10^{-12}$ |
| $4$ | $0.03265$ | $0.01565$ | $+0.66352$ | $4.4 \times 10^{-15}$ |
| $8$ | $0.10238$ | $0.08664$ | $+0.68464$ | $1.6 \times 10^{-14}$ |
| $12$ | $0.13065$ | $0.11724$ | $+0.52184$ | $1.3 \times 10^{-13}$ |
| $16$ | $0.12458$ | $0.11132$ | $+0.49613$ | $3.4 \times 10^{-13}$ |
| $24$ | $0.12246$ | $0.10899$ | $+0.51064$ | $3.2 \times 10^{-13}$ |
| $\infty$ (ss) | $0.12264$ | $0.10919$ | $+0.50945$ | $5.3 \times 10^{-14}$ |

**Exact finite-$N$ coherence-time scaling at $w/\Gamma = 0.5$:**
On the $q = -1$ sector, $\mathcal{L}|_{q=-1} = +i m_0 I + \mathcal{L}_{\text{diss}, q=-1}$ where $\mathcal{L}_{\text{diss}, q=-1}$ is **strictly real**, so $g^{(1)}(\tau) = e^{+i m_0 \tau} E(\tau)$ has a strictly real envelope $E(\tau) \in \mathbb{R}$, exact frequency-reflection symmetry $S(m_0 + \delta) = S(m_0 - \delta)$, and **exact zero frequency pulling** (proved in Lean: `real_rotating_envelope_zero_imag`, `real_envelope_zero_frequency_pulling`). Its integrated rotating-frame coherence time $\Gamma\tau_c(N) = \Gamma \int_0^\infty e^{-i m_0 \tau} [g^{(1)}(\tau)/g^{(1)}(0)]\,d\tau$ grows linearly with $N$:

| $N$ | $\Gamma \tau_c(N)$ | $\langle J_+ J_- \rangle / N^2$ | $\langle \sigma_i^+ \sigma_j^- \rangle$ | $z_{\text{ss}}$ | $\mathcal{L}\rho_{\text{ss}}$ residual |
|---:|---:|---:|---:|---:|---:|
| $8$ | $4.9274$ | $0.15927$ | $0.08467$ | $0.36292$ | $8.4 \times 10^{-16}$ |
| $16$ | $9.1746$ | $0.13651$ | $0.09715$ | $0.45395$ | $2.8 \times 10^{-15}$ |
| $24$ | $14.1206$ | $0.12861$ | $0.10191$ | $0.48556$ | $3.8 \times 10^{-15}$ |
| $32$ | $19.8875$ | $0.12511$ | $0.10495$ | $0.49958$ | $1.3 \times 10^{-13}$ |
| $40$ | $26.5051$ | $0.12343$ | $0.10729$ | $0.50627$ | $2.3 \times 10^{-13}$ |
| $48$ | $33.9506$ | $0.12264$ | $0.10919$ | $0.50945$ | $1.7 \times 10^{-13}$ |
| $56$ | $42.1619$ | $0.12230$ | $0.11079$ | $0.51081$ | $6.0 \times 10^{-12}$ |
| $64$ | $51.0489$ | $0.12220$ | $0.11215$ | $0.51120$ | $1.2 \times 10^{-11}$ |
| $72$ | $60.5052$ | $0.12223$ | $0.11331$ | $0.51109$ | $5.1 \times 10^{-12}$ |
| $80$ | $70.4198$ | $0.12232$ | $0.11431$ | $0.51071$ | $4.5 \times 10^{-11}$ |

**Pump-gain frequency rigidity ($N = 48$, $\Gamma\tau = 8$):** Across $w/\Gamma \in \{0.25, 0.50, 0.75\}$, the demodulated rotating-frame envelope $e^{-i m_0 \tau} g^{(1)}(\tau)/g^{(1)}(0)$ is strictly real (`0.79945`, `0.76044`, `0.59215`; imaginary parts $\le 3.3 \times 10^{-16}$) and the lab-frame extracted clock frequency equals $m_0 = 0.71180440\text{ MeV}$ with $|\omega_{\text{ext}} - m_0| \le 1.1 \times 10^{-16}\text{ MeV}$.

---

## 4. All Five Exposing Controls (`entry_1600`)

| Control | Perturbation | Quantitative Result | Physical Verdict |
|---|---|---|---|
| **C1: No common decay** | $\Gamma = 0$, independent decay $\gamma_{\text{ind}} = 1$, $w = 0.5$ | $\langle \sigma_i^+ \sigma_j^- \rangle = 0$ ($< 10^{-18}$ at $N=48$), $\langle J_+ J_- \rangle / N^2 = 1/(3N)$ | **PASS:** zero inter-emitter synchronization without shared channel |
| **C2: Above threshold** | $w/\Gamma = 1.5 > 1$ ($N = 8 \to 80$) | $\langle J_+ J_- \rangle / N^2$ collapses $0.1770 \to 0.0312$ ($O(1/N)$, $N I \to 2.50 < 3$) | **PASS:** superradiant $O(N^2)$ order collapses to $O(N)$ ASE residual |
| **C3: Lifted spectator** | $E_g = 0.15 m_0 = 0.10677\text{ MeV}$ ($N = 48$) | Extracted lab-frame $\omega = 0.60503374\text{ MeV} = m_0 - E_g$ (err $1.1\times 10^{-16}$) | **PASS:** clock locks to carrier–reference difference, not hardcoded $m_0$ |
| **C4: Dispersive exchange** | $H_{\text{disp}} = 0.2 (\Gamma/N) J_z^2$ ($N = 48$, $w/\Gamma = 0.5$) | Intensity strictly unchanged ($0.12264$), rotating envelope $= 0.53898 + 0.51756 i$ | **PASS:** exposes reactive frequency pulling ($\Delta\omega/\Gamma = +0.0984$) |
| **C5: 3D trap sweep** | 4 anisotropic/shifted $(\mu_i, b_i)$ traps + naive kernel control | $\max|E_{\text{3D+1D}} - m_0| = 7.82\times 10^{-13}\text{ MeV}$; naive kernel doubles modes (`12` vs `6`) | **PASS:** trapping geometry alters form factor only, leaving $m_0$ invariant |

Notice the algebraic reason behind Control 4 (proved in Lean: `dispersive_commutator_sector_split`): on any tensor word $(n_e, n_g, n_p, n_m)$, $[J_z^2, W] = q(n_e - n_g) W$, which vanishes identically on $q = 0$ (leaving $\rho_{\text{ss}}$ and intensity strictly invariant) while injecting a purely imaginary inversion-dependent shift $+i \chi (\Gamma/N)(n_e - n_g)$ on $q = -1$.

---

## 5. Post-Numeric Symbolic Law Discovery (`PySR 2.7.3`)

Running deterministic single-thread `PySR 2.7.3` (`discover_p291_pysr.py`, `random_state=291`) blindly on raw finite-$N$ exact Lindblad data in `results.json` discovers:

1. **Parabolic superradiant intensity law (Task A, exact $N = 80$ data on ordered window $x = w/\Gamma \in [0.05, 0.70]$, 14 points):**
   - **Pareto knee (complexity 7, highest score `3.3547`):**
     $$\frac{\langle J_+ J_- \rangle}{N^2} = x\,(0.48886 - 0.48584\, x) \approx 0.489\,x(1 - 0.994\,x), \qquad \text{MSE} = 3.62 \times 10^{-7},$$
     blindly recovering the exact analytic thermodynamic law $\frac{1}{2}x(1 - x)$ with finite-$N$ amplitude shift $-2.2\%$ at $N = 80$ and zero-root ratio $0.9938$ (0.6% from $1$).
   - **Min-loss quadratic (complexity 9, $R^2 = 0.999753$):** $x(0.48179 - 0.47771\,x) + 0.001285$ (RMSE $4.76\times 10^{-4}$ vs $N = 80$ data, $1.73\times 10^{-3}$ vs thermodynamic mean field).
2. **Linear superradiant coherence-time scaling (Task B, exact $N \in [8, 80]$ at $w/\Gamma = 0.5$):**
   - **Superradiant regime $N \in [32, 80]$ (Task B2):** Highest-score Pareto knee (complexity 3, score `2.1494`) selects unit-slope linear scaling $\Gamma\tau_c(N) \approx N - 12.503$ ($R^2 = 0.9925$), refined at complexity 5 to the exact OLS linear law $\Gamma\tau_c(N) \approx 1.0567\,N - 15.677$ ($R^2 = 0.9954$).
   - **Full crossover $N \in [8, 80]$ (Task B1):** Linear complexity-5 law gives $0.9149\,(N - 7.635)$, while complexity 7 (`n_emit * (0.46015 + 0.005250 * n_emit)`, $R^2 = 0.999715$) transparently captures the finite-size crossover curvature as the local slope $d(\Gamma\tau_c)/dN$ increases monotonically from $0.53$ ($N=8\to 16$) to $1.24$ ($N=72\to 80$).

---

## 6. Lean 4.37.1 Formalization Summary

[`formal/Emergence/SelfStartingClock.lean`](../../../../formal/Emergence/SelfStartingClock.lean) machine-checks **22 named theorems** (46 audited declarations in `Emergence.lean`, zero `sorry`, strictly `[propext, Classical.choice, Quot.sound]`) across all six analytic targets:

1. **Graded Clifford-sum squares:** `sigma3_sq`, `dirac_block_anticommutes_sigma3`, `dirac_block_sq`, `graded_sum_four_squares`, `graded_gap_invariance`.
2. **First-order kink kernel zero mode:** `kink_zero_mode_hasDerivAt`, `kink_zero_mode_annihilated`, `kink_normalized_zero_mode_annihilated`, `kink_partner_potentials`.
3. **Equal-charge neutral bilinear & gap:** `equal_charge_bilinear_u1_invariant`, `opposite_chiral_norm_balance`, `neutral_transition_gap_and_shift`.
4. **Exact finite-$N$ Lindblad energy ledger:** `lindblad_energy_ledger`, `collective_intensity_pair_decomposition`.
5. **Mean-field polar split & Routh–Hurwitz stability:** `mean_field_polar_split`, `inverted_zero_coherence_unstable`, `superradiant_fixed_point`, `above_threshold_no_superradiant_fp`, `routh_hurwitz_stability`.
6. **Real rotating-frame regression & dispersive pulling:** `real_rotating_envelope_zero_imag`, `real_envelope_zero_frequency_pulling`, `dispersive_commutator_sector_split`.

---

## 7. Remaining Open Physics

The main open problem carried forward from `P291` is deriving from the same underlying substrate: (i) an anomaly-free chiral completion hosting the same-charge protected zero-mode reference $g$, (ii) a microscopic DC nonequilibrium inversion mechanism, and (iii) a shared neutral output bath whose reactive/dispersive exchange remains parametrically small compared to $\Gamma$.
