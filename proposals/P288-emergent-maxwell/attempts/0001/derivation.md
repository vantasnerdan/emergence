# P288 Derivation: Genuinely Emergent Maxwell & Two Transverse $c$-Waves from a Pure Scalar-Only Measure

- **Node:** `row-29-em-waves-maxwell` (incorporating Marvin's `entry_1548` & `entry_1549` analytic handoff)
- **Formalization:** `formal/Emergence/EmergentMaxwell.lean` (25 explicit Lean 4.37.1 theorems, 49 audited theorem declarations, zero `sorry`, standard axioms only)
- **High-Res Numerics & PySR:** `run_p288_hessian.py`, `discover_p288_pysr.py`, `verify_p288.py`

---

## 1. Microscopic Pure Scalar-Only Wall Measure (Zero Bare Gauge Field or $F_{\mu\nu}^2$)

Consider a 4D Euclidean periodic hypercubic lattice $\Lambda = (\mathbb{Z}/L\mathbb{Z})^4$ with $V = L^4$ sites, unit spacing $a = 1$, and an $N$-component complex scalar field $z_x \in \mathbb{C}^N$ at each site $x \in \Lambda$. Define the **pure matter-only** probability measure with **zero bare gauge field and zero bare Maxwell $F_{\mu\nu}^2$**:

$$d\mu(z) = \frac{1}{Z} \prod_{x \in \Lambda} \left( \frac{d^{2N} z_x}{\pi^N} e^{-z_x^\dagger z_x} \right) \prod_{e = (x, x+\hat\mu)} I_0\!\left(2 \kappa_\mu |z_x^\dagger z_{x+\hat\mu}|\right), \qquad \kappa_\mu > 0, \quad \sum_{\mu=0}^3 2\kappa_\mu < 1.$$

In the isotropic case ($\kappa_\mu = \kappa$), the convergence window is $0 < \kappa < \tfrac{1}{8}$. Every local phase rotation $z_x \mapsto e^{i\alpha_x} z_x$ leaves $|z_x^\dagger z_y|$ and $z_x^\dagger z_x$ strictly invariant: the microscopic measure is **strictly $U(1)$ locally gauge invariant without introducing any gauge boson in the bare action**.

### Exact Hubbard–Stratonovich Bessel Resolution

Using the exact integral representation of the modified Bessel function $I_0$,

$$I_0(2\kappa_\mu |s|) = \int_{-\pi}^{\pi} \frac{d\theta}{2\pi} \exp\!\bigl(2\kappa_\mu \operatorname{Re}(e^{i\theta} s)\bigr) = \int_{U(1)} dU \, \exp\!\bigl(\kappa_\mu (U s + U^* s^*)\bigr),$$

introduce an auxiliary phase $U_{x,\mu} = e^{i\theta_{x,\mu}} \in U(1)$ on each directed edge $e = (x, x+\hat\mu)$ with **flat Haar measure** (zero bare link action!). Setting $s_{x,\mu} = z_x^\dagger z_{x+\hat\mu}$, the exponent is quadratic in $z$:

$$\sum_x z_x^\dagger z_x - \sum_{x,\mu} \kappa_\mu \bigl(z_x^\dagger U_{x,\mu} z_{x+\hat\mu} + z_{x+\hat\mu}^\dagger U_{x,\mu}^\dagger z_x\bigr) = z^\dagger (I - H_U) z,$$

where the Hermitian hopping operator $H_U$ has operator norm $\|H_U\| \le \sum_\mu 2\kappa_\mu < 1$ (so $I - H_U$ is strictly positive definite for every link configuration $U$). Performing the exact complex Gaussian integral over $z \in \mathbb{C}^{NV}$ yields:

$$Z = \int \prod_{x,\mu} \frac{d\theta_{x,\mu}}{2\pi} \det(I - H_U)^{-N} = \int \prod_{x,\mu} \frac{d\theta_{x,\mu}}{2\pi} e^{-S_{\text{eff}}(U)}, \qquad S_{\text{eff}}(U) = N \operatorname{Tr}\ln(I - H_U).$$

---

## 2. Convergent Loop Expansion, $2N\kappa^4$ Plaquette Action, & Uniform Remainder Bound

Expanding $\ln(I - \kappa \tilde H_U) = -\sum_{n=1}^{\infty} \frac{\kappa^n}{n} \tilde H_U^n$ (isotropic case $H_U = \kappa \tilde H_U$, $\|\tilde H_U\| \le 8$):

1. **Odd lengths $n = 2m + 1$:** vanish identically because $\mathbb{Z}^4$ is bipartite (every closed walk has even length).
2. **Length $n = 2$:** immediate backtracks $x \to x \pm \hat\mu \to x$ have link product $U_{x,\mu} U_{x,\mu}^\dagger = 1$, cancelling identically in $S_{\text{eff}}(U) - S_{\text{eff}}(1)$.
3. **Length $n = 4$:** backtracking/tree walks cancel identically; each unoriented elementary plaquette $\square$ in the $(\mu, \nu)$ plane ($\mu < \nu$) is traversed by **$4$ starting corners $\times 2$ orientations $= 8$** closed walks (4 with $e^{+iF_\square}$ and 4 with $e^{-iF_\square}$), contributing:
   $$-N \frac{\kappa^4}{4} \Bigl[ 4(e^{iF_\square} - 1) + 4(e^{-iF_\square} - 1) \Bigr] = 2 N \kappa^4 (1 - \cos F_\square).$$
   In the anisotropic case, each plaquette in the $(\mu, \nu)$ plane carries two $\mu$-hops and two $\nu$-hops, yielding:
   $$S_{\text{eff}}^{(4)}(U) - S_{\text{eff}}^{(4)}(1) = \sum_{\mu < \nu} 2 N \kappa_\mu^2 \kappa_\nu^2 \sum_{\square \in (\mu,\nu)} (1 - \cos F_\square).$$
4. **Tail remainder $n = 2m \ge 6$:** Since $|\operatorname{Tr}(\tilde H_U^{2m}) - \operatorname{Tr}(\tilde H_1^{2m})| \le 2 V \cdot 8^{2m}$ and $2m \ge 6$ for $m \ge 3$,
   $$\frac{|R|}{V} \le N \sum_{m=3}^{\infty} \frac{\kappa^{2m}}{2m} \cdot 2 \cdot 8^{2m} \le \frac{2N}{6} \sum_{m=3}^{\infty} (8\kappa)^{2m} = \frac{2 N (8\kappa)^6}{6\bigl(1 - (8\kappa)^2\bigr)}, \qquad 0 < \kappa < \tfrac{1}{8}.$$
   All of these identities and partial-sum bounds are formally proved in Lean 4.37.1 (`plaquette_walk_multiplicity`, `plaquette_leading_coeff`, `anisotropic_plaquette_coeff`, `hopping_convergence_window`, `remainder_partial_sum_bound`).

---

## 3. Exact 4D Brillouin-Torus Vacuum Polarization, Lattice Ward Identity, & 11-FFT Decomposition

Writing $U_{x,\mu} = e^{i A_{x,\mu}}$ with midpoint Fourier convention $A_{x,\mu} = \frac{1}{V} \sum_q e^{i q \cdot (x + \hat\mu/2)} \tilde A_\mu(q)$, the exact second variation of $S_{\text{eff}}(A)$ around $A = 0$ is $\delta^2 S_{\text{eff}} = \frac{1}{2V} \sum_q \tilde A_\mu(-q) \Pi_{\mu\nu}(q) \tilde A_\nu(q)$ with:

$$\frac{\Pi_{\mu\nu}(q)}{N} = 2\kappa_\mu \delta_{\mu\nu} \left\langle \frac{\cos p_\mu}{D(p)} \right\rangle - 4\kappa_\mu \kappa_\nu \left\langle \frac{s_\mu(p, q) s_\nu(p, q)}{D(p) D(p+q)} \right\rangle,$$

where $D(p) = 1 - \sum_{\alpha=0}^3 2\kappa_\alpha \cos p_\alpha$, $s_\mu(p, q) = \sin(p_\mu + q_\mu/2)$, and $\langle \cdot \rangle$ denotes the average over the discrete 4D Brillouin zone $(2\pi/L)\mathbb{Z}_L^4$.

### Exact Lattice Ward Identity (Zero Photon Mass Subtraction)

With lattice momentum $\hat q_\mu = 2\sin(q_\mu/2)$, the exact trigonometric identity $2\sin(q_\mu/2)\sin(p_\mu + q_\mu/2) = \cos p_\mu - \cos(p_\mu + q_\mu)$ (`lattice_ward_trig_identity`) yields for arbitrary anisotropic $\kappa_\mu$ (`lattice_ward_4d_symbol`):

$$\sum_{\mu=0}^3 2\kappa_\mu \hat q_\mu s_\mu(p, q) = D(p + q) - D(p).$$

Contracting $\hat q_\mu$ with $\Pi_{\mu\nu}(q)/N$, splitting $(D(p+q)-D(p))/[D(p)D(p+q)] = 1/D(p) - 1/D(p+q)$ (`lattice_ward_partial_fraction`), shifting $p \mapsto p - q$ on the second term (exact bijection of the finite periodic Brillouin zone!), and applying $\sin(p_\nu + q_\nu/2) - \sin(p_\nu - q_\nu/2) = 2\cos p_\nu \sin(q_\nu/2) = \hat q_\nu \cos p_\nu$ (`lattice_ward_contact_trig_identity`) yields:

$$\sum_{\mu=0}^3 \hat q_\mu \Pi_{\mu\nu}(q) \equiv 0 \qquad \forall q \in \text{BZ}, \; \forall L \ge 2, \; \forall \kappa_\mu.$$

There is **zero photon mass subtraction**: the diamagnetic contact term $2\kappa_\mu \delta_{\mu\nu}\langle \cos p_\mu / D(p) \rangle$ cancels the longitudinal bubble contraction identically. Deleting the contact term destroys gauge invariance at $O(1)$ (global relative Ward residual jumps from $2.60 \times 10^{-13}$ to $2.000$ on $L = 32^4$, while $\Pi_{11}(0)$ jumps from $-1.08 \times 10^{-18}$ to $-1.835 \times 10^{-3}$).

### Exact $q \to 0$ Stiffness Integral & Subleading $120 \kappa^6$ Coefficient

Integrating by parts in $p_\mu$ gives the exact $q \to 0$ stiffness for $\mu \ne \nu$:

$$\frac{\beta_{\mu\nu}}{N} := \lim_{q_\mu \to 0} \frac{\Pi_{\nu\nu}(q_\mu \hat e_\mu)}{N q_\mu^2} = 8 \kappa_\mu^2 \kappa_\nu^2 \left\langle \frac{\sin^2 p_\mu \sin^2 p_\nu}{D(p)^4} \right\rangle.$$

Expanding $D(p)^{-4} = 1 + 8\sum_\alpha \kappa_\alpha \cos p_\alpha + 40 \sum_\alpha \kappa_\alpha^2 \cos^2 p_\alpha + \dots$ on the 4D torus ($\langle \sin^2 p_\mu \cos^2 p_\mu \rangle = 1/8$, $\langle \sin^2 p_\mu \rangle = 1/2$, $\langle \cos^2 p_\alpha \rangle = 1/2$):

$$\frac{\beta_{\mu\nu}}{N} = 2\kappa_\mu^2 \kappa_\nu^2 \left[ 1 + 10(\kappa_\mu^2 + \kappa_\nu^2) + 20 \sum_{\alpha \notin \{\mu,\nu\}} \kappa_\alpha^2 + O(\kappa^4) \right].$$

- **Isotropic limit:** $\beta_{\text{eff}}(\kappa)/N = 2\kappa^4 + 120\kappa^6 + O(\kappa^8)$ (`effective_stiffness_expansion_2_and_120`).
- **Anisotropic wave speed:** With $\beta_{0i} = 2N\kappa_0^2\kappa_s^2 [1 + 10\kappa_0^2 + 50\kappa_s^2 + O(\kappa^4)]$ and $\beta_{ij} = 2N\kappa_s^4 [1 + 20\kappa_0^2 + 40\kappa_s^2 + O(\kappa^4)]$:
  $$c_\gamma^2 = \frac{\beta_{ij}}{\beta_{0i}} = \left(\frac{\kappa_s}{\kappa_0}\right)^2 \Bigl[ 1 + 10(\kappa_0^2 - \kappa_s^2) + O(\kappa^4) \Bigr] \xrightarrow{\kappa \to 0} \left(\frac{\kappa_s}{\kappa_0}\right)^2.$$

### Exact 11-FFT Real-Space Bubble Algorithm

Let $G(x) = \frac{1}{L^4}\sum_p e^{i p \cdot x} / D(p) = \operatorname{ifftn}(1/D)[x]$. By Parseval's theorem and evenness $G(-x) = G(x)$, the entire 4D tensor $\Pi_{\mu\nu}(q)/N$ for all $L^4$ momenta evaluates in exactly $1 + 10 = 11$ 4D FFTs:

$$\frac{\Pi_{\mu\nu}(q)}{N} = 2\kappa_\mu \delta_{\mu\nu} G(\hat\mu) + 2\kappa_\mu \kappa_\nu e^{i(q_\mu - q_\nu)/2} \sum_{y \in \Lambda} e^{-i q \cdot y} \Bigl[ G(y - \hat\mu) G(y + \hat\nu) - G(y - \hat\mu + \hat\nu) G(y) \Bigr].$$

Cross-checked against direct 4D Brillouin-zone summation on $L = 10^4$, the maximum absolute discrepancy is $6.07 \times 10^{-18}$ (isotropic) and $4.34 \times 10^{-18}$ (anisotropic). On $L = 32^4$ ($1{,}048{,}576$ 4D momentum sites), a full tensor evaluation takes $< 1\text{ s}$ on single-thread CPU.

---

## 4. Propagating Two-Polarization Curl-Curl Pole & Longitudinal Contact Null

On $\hat q_\perp$ (which has dimension $\operatorname{Tr}(P_{\text{4D}}) = 3$, proved in `transProj_trace_4d`), invert $\Pi(q)$ via Moore–Penrose pseudoinverse $\Pi^+(q)$ by dropping the single Ward null eigenvector along $\hat q$. For any nonzero spatial momentum $\vec{k}$ with orthonormal transverse basis $\{\hat e^{(1)}, \hat e^{(2)}\} \perp \hat{\vec{k}}$ ($\operatorname{Tr}(P_{\text{3D}}) = 2$, proved in `spatial_transProj_trace_3d`), define the two manifestly gauge-invariant spatial curl (magnetic) 4-vectors $v^{(a)} = (0, \hat e^{(a)} \times \hat{\vec{k}})$ ($\hat q \cdot v^{(a)} = 0$, `curl_vector_gauge_invariant`) and the complementary gauge-invariant longitudinal electric 4-vector $v^{(0)} = (-|\hat{\vec{k}}|^2, \hat q_0 \hat{\vec{k}})/|\hat{\vec{k}}|$ ($\hat q \cdot v^{(0)} = 0$, `longitudinal_electric_contact`):

1. **Two transverse magnetic polarizations ($a, b \in \{1, 2\}$):**
   $$G_{ab}(q_0, \vec{k}) = (v^{(a)})^T \Pi^+(q_0, \vec{k}) v^{(b)} \approx \frac{|\hat{\vec{k}}|^2}{\beta_{0i}\bigl(\hat q_0^2 + c_\gamma^2 |\hat{\vec{k}}|^2\bigr)} \delta_{ab}.$$
   Inverse-FFT $q_0 \to \tau$ yields $C_{ab}(\tau, \vec{k}) \propto \cosh\bigl(E(\vec{k})(\tau - L/2)\bigr) \delta_{ab}$, whose exact periodic effective mass $E(\vec{k}) = \operatorname{arccosh}\bigl([C(\tau+1) + C(\tau-1)]/[2C(\tau)]\bigr)$ satisfies the exact lattice relativistic dispersion:
   $$4\sinh^2\!\bigl(E(\vec{k})/2\bigr) = c_\gamma^2 \sum_{i=1}^3 4\sin^2(k_i/2) \xrightarrow{|\vec{k}| \ll 1} c_\gamma^2 |\vec{k}|^2.$$
2. **Longitudinal electric channel (zero third polarization):**
   $$G_L(q_0, \vec{k}) = (v^{(0)})^T \Pi^+(q_0, \vec{k}) v^{(0)} \approx \frac{1}{\beta_{0i}} \quad (\text{independent of } q_0!),$$
   whose inverse-FFT is purely instantaneous contact $C_L(\tau, \vec{k}) \propto \delta_{\tau, 0}$. On $L = 32^4$, $|C_L(\tau=6)/C_L(0)| \le 4.38 \times 10^{-11}$ across all 9 axial, oblique, and withheld $\vec{k}$ vectors, proving **exactly two propagating photon polarizations**.

### High-Resolution $L = 32^4$ Verification Summary

| Regime ($L = 32^4$) | Mode $\vec{k}$ | $E_{\text{lat}}$ | $E_{\text{pol1}}$ | $E_{\text{pol2}}$ | Rel. err | Pol. split | $|C_L(6)/C_L(0)|$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Iso $\kappa=0.03$ | `(1,0,0)` axial | `0.195722` | `0.195729` | `0.195729` | `+0.0035%` | `0.00e+00` | `6.84e-13` |
| Iso $\kappa=0.03$ | `(1,2,0)` oblique | `0.433261` | `0.433325` | `0.433325` | `+0.0146%` | `1.43e-08` | `2.82e-11` |
| Iso $\kappa=0.03$ | `(2,1,3)` withheld | `0.711357` | `0.711607` | `0.711607` | `+0.0351%` | `9.62e-08` | `4.38e-11` |
| Iso $\kappa=0.015$ | `(1,0,0)` axial | `0.195722` | `0.195723` | `0.195723` | `+0.0009%` | `6.85e-12` | `2.79e-12` |
| Iso $\kappa=0.015$ | `(2,1,3)` withheld | `0.711357` | `0.711418` | `0.711418` | `+0.0086%` | `5.91e-09` | `2.70e-12` |

### Anisotropic Hopping Speed Mutation ($\kappa_s = 0.015$, $L = 32^4$)

| $\kappa_0/\kappa_s$ | $c_{\text{lead}} = \kappa_s/\kappa_0$ | $c_{O(\kappa^2)}$ analytic | $c_{\text{exact stiff}}$ | $c_{\text{pole}}$ extracted | Global Ward |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.60` | `1.666667` | `1.665466` | `1.665459` | `1.665473` | `1.58e-12` |
| `0.75` | `1.333333` | `1.332677` | `1.332673` | `1.332684` | `1.22e-12` |
| `1.00` | `1.000000` | `1.000000` | `1.000000` | `1.000009` | `1.12e-12` |
| `1.50` | `0.666667` | `0.667604` | `0.667611` | `0.667617` | `1.37e-12` |
| `1.80` | `0.555556` | `0.556954` | `0.556966` | `0.556971` | `1.27e-12` |

---

## 5. Exact Finite-$N$ Scalar-Only Plaquette Observables & Scope Boundaries

Conditioned on the scalar field $z$, the auxiliary link variables $U_e$ on distinct edges are conditionally independent with exact conditional mean:

$$W_e(z) := \mathbb{E}[U_e \mid z] = \frac{s_e^*}{|s_e|} \frac{I_1(2\kappa |s_e|)}{I_0(2\kappa |s_e|)}, \qquad s_e = z_x^\dagger z_y.$$

For any elementary plaquette $\square = (e_1, e_2, e_3, e_4)$ and any pair of **link-disjoint** plaquettes $\square_1, \square_2$, conditional independence gives the exact finite-$N$ identities (Rao–Blackwell estimators with strictly reduced variance):

$$\mathbb{E}[U_\square \mid z] = W_\square(z) := \prod_{e \in \partial\square} W_e(z), \qquad \langle \operatorname{Im} U_{\square_1} \operatorname{Im} U_{\square_2} \rangle_{\text{eff gauge}} \equiv \langle \operatorname{Im} W_{\square_1}(z) \operatorname{Im} W_{\square_2}(z) \rangle_{\text{pure scalar } z}.$$

Numerical verification (`run_p288_hessian.py`):
- **Quadrature check of $\mathbb{E}[U \mid z]$:** max error $9.64 \times 10^{-17}$ across 12 random complex $s$.
- **Pure-scalar 4-cycle Monte Carlo (ZERO $U$ variables in sampler, $N = 4, \kappa = 0.12, 4 \times 10^5$ draws):** $\langle \operatorname{Re} W_\square(z) \rangle_{\text{scalar}} = (8.945 \pm 0.083) \times 10^{-4}$ vs exact HS flux integral $\langle \cos F \rangle_{\text{exact}} = 8.797 \times 10^{-4}$ ($z = +1.78$).
- **Finite-$N$ exact Gibbs on $2 \times 2 \times 2$ cube ($N = 64, \kappa = 0.28$, opposite link- & site-disjoint faces):** $\langle \operatorname{Re} W_0(z) \rangle = 0.8558 \pm 0.0013$ vs $\langle \operatorname{Re} U_0 \rangle = 0.8562 \pm 0.0021$ ($z_{\text{diff}} = +0.16$), and $\langle \operatorname{Im} W_0(z) \operatorname{Im} W_1(z) \rangle = 0.01296 \pm 0.00117$ (**$11.1\sigma$** positive Bianchi-coupled scalar plaquette correlation!) agreeing with $\langle \operatorname{Im} U_0 \operatorname{Im} U_1 \rangle = 0.01506 \pm 0.00223$ ($6.8\sigma$, $z_{\text{diff}} = +0.84$).

**Honest scope boundary:** This establishes an exact Gaussian large-$N$ proof of emergent Maxwell kinetics, exact lattice Ward invariance, and two transverse $c$-waves with zero bare $F_{\mu\nu}^2$, plus exact finite-$N$ scalar-only conditional-mean plaquette identities and small-box finite-$N$ Monte Carlo tests. It does **not** claim a full non-perturbative finite-$N$ 4D Coulomb-phase existence theorem (which in compact $U(1)$ lattice gauge theory requires $\beta_{\text{eff}} = 2N\kappa^4 > \beta_c \approx 1.01$ and control of monopole suppression beyond Gaussian order).

---

## 6. Post-Numeric Symbolic Discovery (`PySR 2.7.3`)

Running deterministic `PySR 2.7.3` (`discover_p288_pysr.py`, `random_state=288`, `parallelism="serial"`) blindly on the numerical tables from `p288_hessian_results.json`:

1. **Raw stiffness $\beta_{\text{eff}}(\kappa)/N$ vs $\kappa$** ($\kappa \in [0.002, 0.030]$, relative-$L^2$ loss across 4.5 decades):
   - Complexity 5 knee (`loss = 2.84e-4`, $906\times$ reduction over $\kappa^4$): **`2.0295 * kappa^4`** (blindly recovering $\beta_{\text{eff}}/N = 2\kappa^4$!).
2. **Reduced stiffness $(\beta_{\text{eff}}(\kappa)/N)/\kappa^4$ vs $\kappa$** ($\kappa \le 0.015$):
   - Best Pareto equation (complexity 6, `loss = 8.18e-10`, `max rel err = 2.55e-5`): **`121.429 * kappa^2 + 1.999964`** (blindly recovering both the exact leading constant **`2`** to 18 ppm and the exact subleading **`120 * kappa^2`** coefficient to 1.2%!).
3. **Long-wavelength Euclidean dispersion $E(|\vec{k}|, c_\gamma)$** ($|\vec{k}| \le 0.35$, 21 points across all 7 anisotropic speeds $\kappa_0/\kappa_s \in [0.60, 1.80]$):
   - Complexity 3 knee (`loss = 7.49e-6`, $1{,}298\times$ reduction over $k$): **`c_gamma * k`** (blindly discovering the exact emergent light-cone dispersion $E = c_\gamma |\vec{k}|$!).
