# P296 — Antimatter, 5D Warped Charge Conjugation & Annihilation on `P282` + `P290` (`row-08-antimatter`)

Closes Fleet node **`row-08-antimatter`** cleanly and debt-free directly on `P282`'s bulk-NEC-exact UV-capped 6D $\mathrm{AdS}_6$ soliton background ($a(s) = \cosh^{2/5}(5s/2)$, $\kappa_4 = 0.0189270$, $g_\omega = 8.68840$, $m_V = 8.39026$, $m_\pi = 1.51050$) and `P290`'s warped 5D Dirac electron background ($S = 2.579843$, $U = 413.2469\ \mathrm{MeV}$, $M_\rho = m_\rho/U = 1.876021$, $m_e = 0.711804\ \mathrm{MeV}$), combining:
1. **Pillar 1:** Full 3D GPU hadronic soliton–antisoliton annihilation ($B = +1/-1 \to 0$ pion+Proca radiation vs. $B = +1/+1$ elastic rebound and isolated $B = -1$ mirror control) on `conner`'s RTX 3070 (`p296_gpu_results.json`),
2. **Pillar 2:** Exact 5D warped Dirac charge conjugation $\mathcal{C}_5$, positron mass/charge/magnetic-moment/parity identities, positronium $C$-parity & Landau–Yang $2\gamma/3\gamma$ selection rules, exact Dirac $e^+e^- \to 2\gamma$ differential and total cross-sections, and UV-finite `P282` KK-tower bounds (`verify_p296.py`, `results.json`),
3. **Pillar 3:** Blind post-numeric symbolic law discovery via `PySR 2.7.3` (`discover_p296_pysr.py`, `p296_pysr_results.json`), and
4. **Formal Verification:** 20 named machine-checked Lean 4.37.1 theorems (`33` compiled theorem declarations) in `formal/Emergence/AntimatterAnnihilation.lean` (zero `sorry`, zero warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only).

---

## 1. Pillar 1 — 3D Hadronic Soliton–Antisoliton Annihilation on `P282` ($\pi + E_4 + \omega$)

### 1.1 Exact Hadronic Charge-Conjugation Involution $\mathcal{C}_B$

On `P282`'s derived 4D hadronic effective action ($f_\pi = 92.4\ \mathrm{MeV} = 1$, $\kappa_4 = 0.0189270$, $g_\omega = 8.68840$, $m_V = 8.39026$, $m_\pi = 1.51050$), the chiral $SU(2) \cong S^3$ field $U = \Phi_0 + i\boldsymbol{\tau}\cdot\boldsymbol{\Phi}$ couples to the $\omega_\mu$ vector meson through the topological baryon current $B^\mu = -\frac{1}{2\pi^2}\epsilon^{\mu\nu\rho\sigma}\epsilon_{abcd}\Phi^a\partial_\nu\Phi^b\partial_\rho\Phi^c\partial_\sigma\Phi^d$:
$$\mathcal{L}_{\mathrm{P282}} = \frac{1}{2}(\partial_\mu\Phi)^2 + \frac{\kappa_4}{4}\bigl[(\partial_\mu\Phi\cdot\partial_\nu\Phi)^2 - (\partial_\mu\Phi)^4\bigr] - m_\pi^2(1 - \Phi_0) - \frac{1}{4}\omega_{\mu\nu}\omega^{\mu\nu} + \frac{1}{2}m_V^2\omega_\mu\omega^\mu - g_\omega \omega_\mu B^\mu.$$
Under the hadronic antimatter involution $\mathcal{C}_B$:
$$\Phi_0 \mapsto \Phi_0, \qquad \boldsymbol{\Phi} \mapsto -\boldsymbol{\Phi} \quad (U \mapsto U^\dagger), \qquad \omega_\mu \mapsto -\omega_\mu, \qquad E_\omega \mapsto -E_\omega,$$
the baryon current flips sign ($B^\mu \mapsto -B^\mu$), so the Chern–Simons–Proca coupling $g_\omega \omega_\mu B^\mu \mapsto g_\omega(-\omega_\mu)(-B^\mu) = +g_\omega\omega_\mu B^\mu$ and EVERY kinetic/mass/Skyrme term are **strictly invariant**. Consequently, an isolated antisoliton ($B = -1$) has identically equal rest mass $M(\bar{B}) = M(B)$ and strictly opposite baryon density $\rho_{\bar{B}}(\mathbf{x}) = -\rho_B(\mathbf{x})$ and vector potential $\omega_0^{(\bar{B})}(\mathbf{x}) = -\omega_0^{(B)}(\mathbf{x})$.

### 1.2 RTX 3070 GPU Verification (`run_p296_gpu.py`, `p296_gpu_results.json`)

Starting from `P282`'s exact 1D static BVP ($M_{\mathrm{BVP}} = 14.559514\,f_\pi = 1345.30\ \mathrm{MeV}$, $B_{\mathrm{BVP}} = 0.99999992$, $r_{\mathrm{rms}} = 0.4867\ \mathrm{fm}$), all 3D real-time evolutions were executed on `conner`'s RTX 3070 (`L = 5.0`, sponge outside $r > 0.375 L = 1.875$, concentric sponge-free commutator detector shells $S_1: r \in [1.00, 1.30], R_1 = 1.15$ and $S_2: r \in [1.30, 1.60], R_2 = 1.45$, exact conforming 6-tetrahedra-per-cell simplicial $S^3$ degree):

| Run | Grid & Setup | $H_0$ ($f_\pi$) | $H_{\mathrm{core}}(T)/H_0$ | Outgoing $W_2(T)/H_0$ | $B_L(0) \to B_L(T)$ | $B_{\mathrm{tot}}(T)$ | Simplicial $\deg$ | Parseval $R_2$ Propagating |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Mirror G64` | $64^3$, static $B=\pm 1$ | `14.3186` | — | — | $\Delta M/M = \mathbf{0.0}$ | $\pm 0.9784$ | $[+1]/[-1]$ | $\max|\rho_B+\rho_{\bar{B}}| = \mathbf{0.0}$ |
| `Mirror G80` | $80^3$, static $B=\pm 1$ | `14.4575` | — | — | $\Delta M/M = \mathbf{0.0}$ | $\pm 0.9908$ | $[+1]/[-1]$ | $\max|\rho_B+\rho_{\bar{B}}| = \mathbf{0.0}$ |
| `G64_S_minus` | $64^3$, $B=-1$, $T=2.0$ | `14.3186` | `0.9964` | `0.0009` | `-0.4892 -> -0.4871` | `-0.9742` | `[-1,-1,-1]` | Stable (`ledger 2.19e-7`) |
| **`G64_A_ann`** | **$64^3$, $B=+1/-1$, $T=10$** | **`29.5296`** | **`0.0118` (`1.18%`)** | **`0.9815` (`98.15%`)** | **`+0.9775 -> -3.75e-8`** | **`-1.00e-23`** | **`[0,0,0]`** | **`99.931%`** (`err 1.39e-16`) |
| **`G64_A_ann_dt2`** | **$64^3$, $\Delta t/2$, $T=5$** | **`29.5296`** | **`0.0441`** | **`0.9168`** | **`+0.9775 -> +1.13e-5`** | **`-1.96e-21`** | **`[0,0,0]`** | **`99.662%`** (`ledger 9.70e-5`) |
| **`G80_A_ann`** | **$80^3$, $B=+1/-1$, $T=10$** | **`29.8256`** | **`0.0096` (`0.96%`)** | **`0.9844` (`98.44%`)** | **`+0.9904 -> -5.75e-8`** | **`+5.27e-24`** | **`[0,0,0]`** | **`99.932%`** (`err 2.49e-16`) |
| `G64_C_rebound` | $64^3$, $B=+1/+1$, $T=6$ | `29.5980` | Rebounded out | `0.1022` | `+0.9774 -> +0.9728` | `+1.9457` | **`[+2,+2,+2]`** | `22.2%` (`E_abs/H0 = 0.17%`) |
| `G80_C_rebound` | $80^3$, $B=+1/+1$, $T=6$ | `29.8970` | Rebounded out | `0.1294` | `+0.9903 -> +0.9896` | `+1.9793` | **`[+2,+2,+2]`** | `18.9%` (`E_abs/H0 = 0.07%`) |

Key Pillar 1 findings:
- **Complete topological baryon annihilation:** On both `64^3` and `80^3`, $B_{\mathrm{tot}} = 0$ identically throughout (`deg = [0,0,0]`), while the left/right half-space baryon charges collapse by $> 1.7 \times 10^7\times$ (`+0.9904 -> -5.75e-8` on `80^3`).
- **Radiative energy release & spectral verification:** Core energy inside $R_1 = 1.15$ collapses to **`0.96%`** of $H_0$ (`1.18%` on `64^3`, well below `< 2%`), while exact commutator shell work delivers **`98.44%`** of $H_0$ (`98.15%` on `64^3`, well above `> 95%`) into outgoing waves. Fixed-shell Lebedev-26 Parseval cross-power decomposition at $R_2 = 1.45$ confirms `W_pars = 28.520` (`W_pi = 19.546` + `W_omega = 8.974`), with **`99.932%`** in propagating pion ($\omega \ge m_\pi$) and Proca vector ($\omega \ge m_V$) bands (Parseval identity error `2.49e-16`).
- **Time-step and grid convergence:** Halving $\Delta t$ on `64^3` (`CFL = 0.10` vs `0.20`) reduces the energy ledger drift `45×` (`4.41e-3 -> 9.70e-5`) with matched-time $L^2$ relative field differences `7.20e-6` ($t=1$), `2.08e-5` ($t=2$), `9.04e-4` ($t=3$), `2.02e-3` ($t=4$), and `5.12e-3` ($t=5$). Refining `64^3 -> 80^3` tightens core collapse from `1.18%` to `0.96%` and outgoing radiation from `98.15%` to `98.44%`.
- **Exposing control (`C_rebound`, $B = +1/+1$ at identical $d_0 = 1.20, v_0 = 0.25$):** Simplicial degree stays strictly `[+2,+2,+2]` at every checkpoint ($t = 0, 2, 4, 6$), $B_{\mathrm{tot}}$ stays preserved (`+1.981 -> +1.979` on `80^3`), centroid separation rebounds elastically ($d_0 = 1.200 \to d_{\min} = 0.536 \to d(6) = 2.501$), and absorbed radiation is negligible (`E_abs / H_0 = 0.068%`, `max_eta = 0.085 << 1`).
- **Honest Scope Note on 4D Skyrme Hyperbolicity ($\eta$):** In the 4D effective $\mathcal{L}_2 + \kappa_4 \mathcal{L}_4 + \omega$ truncation, the quartic time-derivative Skyrme metric transiently crosses $\eta_{\max} > 1$ (`3.56` on `64^3`, `2.87` on `80^3`) during violent $B=+1/-1$ core overlap ($t \approx 2.0$), whereas `C_rebound` remains strictly hyperbolic ($\eta_{\max} = 0.085 \ll 1$). Although the 3D RK4 evolution remains smooth, finite, and converged under both $\Delta t/2$ and $64^3 \to 80^3$, this transient $\eta$ crossing is a known artifact of truncating the 5D Yang–Mills parent to 4D $\mathcal{L}_4$; in the UV-complete 5D parent YM+CS (`collab/openwave-m13-4-1-p282`, strictly quadratic in time derivatives), $\eta$ does not exist and annihilation yields the identical physical outcome (`97.7%` outgoing radiation, `1.15%` residual core energy).

---

## 2. Pillar 2 — Warped-Dirac Electron–Positron Sector (`P290`) & $e^+e^- \to 2\gamma / 3\gamma$

### 2.1 Exact 5D Warped Charge-Conjugation Operator $\mathcal{C}_5$

On `P282`'s induced 5D metric $ds_5^2 = a(s)^2\eta_{\mu\nu}dx^\mu dx^\nu + ds^2$ ($a(s) = \cosh^{2/5}(5s/2)$, $s \in [-S, S]$, $S = 2.579843$, $U = 413.2469\ \mathrm{MeV}$), the rescaled 5D Dirac spinor $\psi = a^2\Psi$ in conformal coordinate $dz = ds/a(s)$ satisfies:
$$\bigl[i\gamma^\mu(\partial_\mu - i q A_\mu) - \gamma^5(\partial_z - i q A_z) - M a(s)\bigr]\psi = 0, \qquad P_R \psi(x, -S) = 0, \quad P_L \psi(x, +S) = 0.$$
In the Weyl representation, $C_4 = i\gamma^2\gamma^0$ satisfies $C_4(\gamma^\mu)^T C_4^{-1} = -\gamma^\mu$, $C_4(\gamma^5)^T C_4^{-1} = +\gamma^5$, $C_4^T = -C_4$, $C_4^\dagger C_4 = \mathbb{I}$, and $\gamma^0 C_4 (\gamma^0)^T = -C_4$ (verified explicitly via $4\times 4$ SymPy matrices in `verify_p296.py`). Taking the Hermitian conjugate, right-multiplying by $\gamma^0$ (which anticommutes with $\gamma^5$!), transposing, and left-multiplying by $C_4$ flips the sign of $\gamma^5 \partial_z$ relative to $M a(s)$. Combining $C_4$ with the exact **antipodal cigar $\mathbb{Z}_2$ reflection $s \mapsto -s$** (under which $a(-s) = a(s)$ and $\partial_z \mapsto -\partial_z$) defines the exact 5D warped charge-conjugation operator:
$$(\mathcal{C}_5 \psi)(x, s) \equiv C_4 \bar{\psi}^T(x, -s) = i\gamma^2 \psi^*(x, -s).$$
This single operator simultaneously:
1. Preserves the bulk 5D Dirac equation with **exact opposite electric charge $q_{e^+} = -q_{e^-} = +e$** (coupling identically to the $s$-independent Neumann 4D photon $A_\mu^{(0)}(x)$),
2. Swaps chirality AND faces ($(\psi^c)_R(x,-S) = -i\sigma^2\psi_L^*(x,+S) = 0$, $(\psi^c)_L(x,+S) = i\sigma^2\psi_R^*(x,-S) = 0$), preserving the exact chiral BCs and Prüfer ODE $\theta_s = m/a(s) + M\sin(2\theta)$,
3. Enforces **exact mass degeneracy** ($m_{e^+} = m_{e^-} = \mathbf{0.7118044046\ \mathrm{MeV}}$, numerical relative difference **`0.00e+00 < 10^{-14}`**), **exact opposite Dirac magnetic moment** ($\mu_{e^+} = -\mu_{e^-}$ at tree-level $g = 2$, relative sum `< 1e-15`), and **exact opposite intrinsic parity** ($P(e^- e^+) = -1$ from $\gamma^0 C_4 (\gamma^0)^T = -C_4$).

**Exposing Mutation Controls (Pillar 2):**
- **Control 2a (Naive 4D $C$ omitting antipodal reflection $s \mapsto -s$):** Leaves the wrong $\gamma^5 \partial_z$ sign, mapping $M \to -M$ at fixed BCs and destroying the light positron (`1073.73 MeV` vs `0.711804 MeV`, ratio **`1508.5×`**).
- **Control 2b (Asymmetric bulk mass $M_+ = 1.01 M_-$):** A mere `+1%` bulk-mass asymmetry between sectors breaks mass degeneracy by **`7.994%`** (`0.654902 MeV` vs `0.711804 MeV`) due to exponential sensitivity $m_0 \propto e^{-2 M S}$.
- **Control 2c (Flipped photon $C$-sign $C_\gamma = +1$):** Makes $C(n\gamma) = (+1)^n = +1$ for all $n$, forbidding ortho-positronium ($C = -1$) from decaying to ANY number of photons.

### 2.2 Positronium $C$-Parity, Exact Dirac $e^+e^- \to 2\gamma$ Cross-Section & UV-Finite `P282` KK Bound

- **Selection rules:** With $P(e^- e^+) = (-1)^{L+1}$, $C(e^- e^+) = (-1)^{L+S}$, and $C(n\gamma) = (-1)^n$:
  - **Para-positronium ($^1S_0$: $L=0, S=0, C=+1$):** $e^+e^- \to 2\gamma$ allowed; $3\gamma$ (and all odd $n$) strictly forbidden.
  - **Ortho-positronium ($^3S_1$: $L=0, S=1, C=-1$):** $e^+e^- \to 3\gamma$ allowed; $2\gamma$ (and all even $n$) strictly forbidden (reinforced by Landau–Yang).
  - **Exact decay-rate ratio** (independent of $m_e$): $\Gamma({}^1S_0 \to 2\gamma)/\Gamma({}^3S_1 \to 3\gamma) = \frac{9\pi}{4(\pi^2 - 9)\alpha} = \mathbf{1113.90}$ (at CODATA $\alpha^{-1} = 137.035999$).
- **Exact tree-level Dirac $e^+e^- \to 2\gamma$ cross-section:** Direct SymPy $4\times 4$ Dirac trace gives:
  $$\frac{\overline{|\mathcal{M}|^2}}{e^4} = 4\,\frac{(1 - \beta^4\cos^4\theta) + 2(1-\beta^2)(\beta^2 - \beta^2\cos^2\theta)}{(1 - \beta^2\cos^2\theta)^2}, \qquad \frac{d\sigma}{d\Omega} = \frac{r_e^2}{16\gamma^2\beta}\,\frac{\overline{|\mathcal{M}|^2}}{e^4},$$
  integrating over identical photons ($\frac{1}{2}\cdot 2\pi\int_{-1}^1 d\cos\theta$) to the exact Dirac (1930) total cross-section:
  $$\sigma_{e^+e^- \to 2\gamma}(\beta) = \frac{\pi r_e^2}{2\gamma^2\beta}\left[\frac{3 - \beta^4}{\beta}\operatorname{arctanh}(\beta) - (2 - \beta^2)\right],$$
  verified by direct adaptive quadrature across $\beta \in [0.05, 0.99]$ to **`3.52 × 10⁻¹⁶`** (machine epsilon!).
- **Exact UV-finite `P282` KK-mode correction:** Because the massless 4D Neumann photon mode $A_\mu^{(0)}(s) = \mathrm{const}$ is flat across $s \in [-S, S]$, $L^2(dz)$-orthogonality of the warped Dirac eigenstates $\langle \psi_n | \psi_0 \rangle_z = \delta_{n0}$ **protects tree-level $e^+e^- \to 2\gamma$ from direct off-diagonal KK fermion exchange**. Subleading corrections from mixed-BC / massive vector-KK exchange scale as $(m_e / m_\rho)^2 = \mathbf{8.430 \times 10^{-7}}$, while the full infinite 1D warped Dirac KK-tower spectral sum converges UV-finitely:
  $$\sum_{n=1}^{\infty}\left(\frac{m_e}{m_n}\right)^2 = \mathbf{1.0916 \times 10^{-6}} \quad \Bigl(m_1 = 1077.66\ \mathrm{MeV},\ (m_e/m_1)^2 = 4.363\times 10^{-7},\ \text{tail}_{n\ge 100} = 1.609\times 10^{-8}\Bigr).$$

---

## 3. Blind Post-Numeric Symbolic Law Discovery (`PySR 2.7.3` on `conner`)

Executed completely blind (zero functional priors, deterministic `random_state=42`, interleaved train/holdout split) in `discover_p296_pysr.py` (`p296_pysr_results.json`, runtime `45.0s`):

| Experiment | Dataset | Pareto Cliff / Discovered Law | Holdout $R^2$ | Exact Physics Identification |
| :--- | :--- | :--- | :---: | :--- |
| **A1** | Dirac $\sigma(\beta)/(\pi r_e^2)$, $\beta \in [0.02, 0.30]$ | C3: `0.50217 / b`; C7: `0.50015 / b + b / 2.327`; Best (C11): `b - ((b - 0.8103/b - 0.0198)*0.6168)` | **`0.99999962`** (C3: `0.999747`) | Recovers exact $1/(2\beta)$ threshold pole (`0.03%` err at C7) + $\mathcal{O}(\beta)$ correction |
| **A2** | Dirac $\gamma^2\sigma(\gamma)/(\pi r_e^2)$, $\gamma \in [10, 500]$ | C2: `log(g)`; C4: `log(g) + 0.2013`; Best (C10): `log(g + 8.471/(g + 6.548)) + 0.193296` | **`0.99999999`** (`max rel 5.6e-5`) | Recovers exact $\ln(2\gamma) - \frac{1}{2} = \ln\gamma + 0.193147$ (`0.077%` const error!) |
| **B1** | RTX 3070 $80^3$ core energy $H_{\mathrm{core}}(t)/H_0$ | C5: `tanh(exp(2.856 - t))`; C7: `tanh(exp(-(t - 3.157)/0.423))`; Best (C10) | **`0.999788`** (`RMSE 0.00642`) | Core radiative exit time $t_{\mathrm{core}} = 3.157\,f_\pi^{-1}$ |
| **B2** | RTX 3070 $80^3$ half-space charge $B_L(t)$ | C6: `tanh(exp(6.671 - exp(t)))`; Best (C9): `exp(-0.00458 - exp(8.865*(t - 2.0418)))` | **`0.998839`** (`RMSE 0.0133`) | Gompertz collapse at $t_{\mathrm{ann}} = 2.042\,f_\pi^{-1}$; note $t_{\mathrm{core}} - t_{\mathrm{ann}} = 1.115 \approx R_1/c$! |

---

## 4. Machine-Checked Lean 4.37.1 Formalization (`formal/Emergence/AntimatterAnnihilation.lean`)

`Emergence.AntimatterAnnihilation` (imported and axiom-audited in `formal/Emergence.lean`) proves **20 named theorems** (`33` compiled theorem declarations, **zero `sorry`**, **zero warnings**, standard axioms `[propext, Classical.choice, Quot.sound]` only):
- **Warped 5D Charge Conjugation & Controls:** `warped_antipodal_even`, `warped_antipodal_pos`, `warped_mass_degeneracy`, `charge_neutrality_pair`, `dirac_magnetic_moment_opposite`, `asymmetric_bulk_mass_breaks_degeneracy`, `naive_4d_C_flips_mass_sign`.
- **Topological Baryon Algebra:** `baryon_antisoliton_annihilation_charge`, `baryon_same_sign_rebound_obstruction`, `baryon_pair_charge_dichotomy`, `omega_baryon_coupling_C_invariant`.
- **Positronium $C$-Parity & Selection Rules:** `fermion_antifermion_s_wave_intrinsic_parity`, `positronium_ground_C_parities`, `para_positronium_allows_two_gamma_forbids_odd`, `ortho_positronium_allows_three_gamma_forbids_even`, `flipped_photon_C_violates_ortho_selection`.
- **Kinematics, Cross-Section & KK Bounds:** `two_gamma_rest_kinematics`, `dirac_threshold_cross_section_pos_and_mono`, `positronium_rate_ratio_exceeds_thousand`, `p282_kk_correction_uv_finite_bound`.
