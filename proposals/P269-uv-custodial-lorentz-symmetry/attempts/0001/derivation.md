# P269 Attempt 0001: UV Custodial Lorentz Symmetry and Conformal RG Protection Against Collins Shifts

**Frontier Addressed:** Open Microscopic UV Frontier 2 (`P267`) in `emergence/README.md` (closed as a sharp conditional symmetry/RG theorem).
**Verification Oracle:** `proposals/P269-uv-custodial-lorentz-symmetry/attempts/0001/verify_p269.py` (exact results in `results.json`).

## 1. Multi-Regulator Collins Obstruction and Stalled Weak-Coupling RG

In `P267`, a Gaussian preferred-frame spatial regulator $f(x) = e^{-x^2}$ in a non-supersymmetric Yukawa theory produced a UV-cutoff-independent marginal speed shift $\Delta c = \frac{g_Y^2}{12\pi^2} = 8.44343 \times 10^{-7}$ at $g_Y = 0.01$, roughly $8.9$ orders of magnitude above $|\Delta c / c| \lesssim 10^{-15}$.

Evaluating $\xi = \frac{2 g_Y^2}{3\pi^2}\int_0^\infty x f'(x)^2 dx$ across three smooth preferred-frame cutoffs confirms the obstruction is regulator-generic:

| Preferred-Frame Cutoff $f(x)$ | $I_f = \int_0^\infty x f'(x)^2 dx$ | $\xi(g_Y = 0.01)$ | $\Delta c = \xi/4$ |
| --- | --- | --- | --- |
| Gaussian $e^{-x^2}$ (`P267` baseline) | `1/2` | `3.377e-6` | `8.443e-7` |
| Exponential $e^{-x}$ | `1/4` | `1.689e-6` | `4.222e-7` |
| Rational Pauli-Villars $(1+x^2)^{-1}$ | `1/3` | `2.252e-6` | `5.629e-7` |

Moreover, weak-coupling RG running in `P267`'s IR-free 5-Weyl $U(1)$ sector ($b_0 = \frac{440}{3}$, $e_0 = 0.1$, Chadha-Nielsen coefficient $A = 8/3$) stalls logarithmically: across 19 energy decades ($\Lambda_{\mathrm{UV}} / \mu = 10^{19}$), $\Delta c(\mathrm{IR}) / \Delta c(\mathrm{UV}) = 0.994607$, leaving $\Delta c(\mathrm{IR}) = 8.398 \times 10^{-7}$. Weak non-supersymmetric preferred-frame UV completions therefore fail $|\Delta c / c| \lesssim 10^{-15}$ generically.

## 2. Mechanism A: Custodial $\mathcal{N}=1$ Supersymmetry (Groot Nibbelink-Pospelov)

Consider a 4D $\mathcal{N}=1$ Wess-Zumino chiral multiplet with superpotential $W = y \Phi_1 \Phi_2 \Phi_3 + m \Phi_2 \Phi_3$ regulated by a superfield Kahler spatial cutoff $\int d^4\theta\, \bar{\Phi}_a K(-\nabla^2/\Lambda^2)\Phi_a$ with $K(|\mathbf{p}|/\Lambda) = 1/f(|\mathbf{p}|/\Lambda)$. Integrating out the auxiliary $F$-fields yields three 1-loop contributions to the $\phi_1$ self-energy: the Weyl fermion loop $K_F$, the momentum-dependent $F$-term quartic tadpole $K_Q$, and the scalar trilinear bubble $K_T$.

* **Exact Algebraic Cancellation ($m_s = m_f = m$):** Symbolic simplification proves
  $$K_F + K_Q + K_T \equiv \frac{q_0^2 + |\mathbf{q}|^2}{2\left[(p + q/2)^2 + m^2\right]\left[(p - q/2)^2 + m^2\right]}.$$
  Because this integrand vanishes quadratically as $q \to 0$, $(\partial_{q_0}^2 - \frac{1}{3}\nabla_{\mathbf{q}}^2)[F_{\mathrm{cut}}(q_{\mathrm{sp}}) K_{\mathrm{WZ}}(q)]\big|_{q=0} \equiv 0$ holds **pointwise** for every mass $m \ge 0$ and every arbitrary preferred-frame cutoff $f(|\mathbf{p}|/\Lambda)$.
* **Soft SUSY Breaking ($m_s^2 = m_f^2 + m_{\mathrm{soft}}^2$):** Exact 4D numerical quadrature (with $m_f/\Lambda = 10^{-4}$, Gaussian $f(x) = e^{-x^2}$) verifies quadratic power-law decoupling:

| $m_{\mathrm{soft}} / \Lambda$ | $\Delta c / \Delta c_{\mathrm{Collins}}$ | $\Delta c (g_Y = 0.01)$ | Status vs. $10^{-15}$ |
| --- | --- | --- | --- |
| `0.0` | `+1.23e-17` | `+1.04e-23` | Exact zero (SUSY) |
| `1.0e-6` | `+2.33e-11` | `+1.97e-17` | Pass (`< 1e-15`) |
| `1.0e-5` | `+2.33e-9` | `+1.97e-15` | Boundary |
| `1.0e-4` | `+2.30e-7` | `+1.94e-13` | Fail |
| `1.0e-2` | `+1.20e-3` | `+1.01e-9` | Fail |
| `1.0e-1` | `+5.21e-2` | `+4.40e-8` | Fail |

* **Exposing Mutation M1a (Decoupled Superpartner, $m_s = 100\Lambda$):** Restores `99.53%` of the Collins shift ($\Delta c = 8.404 \times 10^{-7}$).
* **Exposing Mutation M1b (Non-SUSY Component Cutoff):** Dropping the $F$-field cutoff momentum dependence in $K_Q$ breaks superfield covariance and restores `75.00%` of the Collins shift even at $m_s = m_f$.

## 3. Mechanism B: Interacting Conformal / Banks-Zaks IR Fixed Point

Without supersymmetry, a UV sector flowing into an interacting IR fixed point ($g(\mu) \to g_* > 0$) with strictly positive Lorentz-violating anomalous dimension $\gamma_{\mathrm{LV}} = \gamma_* > 0$ replaces stalled logarithmic running by power-law suppression $\Delta c(\mu) = \Delta c(\Lambda_{\mathrm{UV}})(\mu/\Lambda_{\mathrm{UV}})^{\gamma_*}$. Exact RK45 integration of an explicit Banks-Zaks trajectory over 19 decades gives:

| Fixed-Point $\gamma_*$ | $\Delta c(\mathrm{IR})$ from `0.1` | $\Delta c(\mathrm{IR})$ from Collins (`8.44e-7`) | Decades Needed (from Collins to $10^{-15}$) |
| --- | --- | --- | --- |
| `0.25` | `2.05e-6` | `1.73e-11` | `35.7` |
| `0.50` | `4.19e-11` | `3.54e-16` | `17.9` |
| `1.00` | `1.76e-20` | `1.48e-25` | `8.9` |
| `1.50` | `7.35e-30` | `6.21e-35` | `6.0` |

In addition, an interacting fixed point with photon anomalous dimension $\eta_A = 1.0$ drives `P267`'s bare-vs-induced photon mixing ratio $Z_A / (Z_A + Z_F) \to 1.0 \times 10^{-16} < 10^{-15}$ across 16 decades, erasing bare kinetic mismatch alongside Collins shifts.

## 4. Conditional Verdict and Remaining Microscopic Interface

Frontier 2 is closed at the level of an exact conditional UV protection theorem: `P267`'s bare non-supersymmetric weak-coupling 5-Weyl wall EFT does not protect $|\Delta c / c| \lesssim 10^{-15}$ on its own; any microscopic UV completion of the `emergence` substrate must incorporate either (A) custodial $\mathcal{N}=1$ supersymmetry preserved by the UV regulator with $m_{\mathrm{soft}}/\Lambda \lesssim 5 \times 10^{-6}$, or (B) a strongly coupled conformal window with $\gamma_* \gtrsim 0.5\text{--}1.0$ spanning $\sim 9\text{--}18$ decades above the wall IR scale. Embedding either UV structure into the `(4+1)`D band-inversion wall substrate remains an explicit microscopic model-building task.
