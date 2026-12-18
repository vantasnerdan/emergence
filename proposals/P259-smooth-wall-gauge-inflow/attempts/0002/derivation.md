# P259 Attempt 0002 — First-Principles Stora–Zumino Descent, Surface-Flux & Precision Repair (per Marvin `entry_168`)

- **Purpose:** Append-only repair of Attempt 0001 (`verify_p259.py`), correcting the `F∧F` vs `εFF d⁴x` factor-of-2/4 convention conflation and separating localized wall CS variation, Bardeen–Zumino covariant current, and $y=\pm\infty$ surface flux for $y$-independent gauge transformations.
- **Script & receipts:** `proposals/P259-smooth-wall-gauge-inflow/attempts/0002/verify_p259_descent.py` (exit `0`, `0.142 s`; `verify_p259_descent_stdout.txt`, `results.json`).

---

## 1. Exact Normalization Derived From $I_6$ (No Circular Coefficients)

With $D = d - i q A$ and $F = dA = \frac{1}{2} F_{\mu\nu}\,dx^\mu \wedge dx^\nu$, explicit 24-permutation antisymmetrization verifies:
$$F \wedge F = \frac{1}{4}\,(\epsilon^{\mu\nu\rho\sigma} F_{\mu\nu} F_{\rho\sigma})\,d^4 x.$$

Starting from the 6-form anomaly polynomial for one 4D chiral Weyl fermion of charge $q$,
$$I_6 = \frac{1}{3!}\left(\frac{q F}{2\pi}\right)^3 = \frac{q^3}{48\pi^3}\,F\wedge F\wedge F = d\omega_5^0, \qquad 2\pi\omega_5^0 = \frac{q^3}{24\pi^2}\,A\wedge F\wedge F,$$
the two-sided adiabatic ($|y| \gg w$, where $M(y) \to \pm m_\infty$) bulk Chern–Simons effective action is:
$$S_{\mathrm{CS}} = \frac{q^3}{48\pi^2}\int_{M_5} \operatorname{sgn}(M(y))\,A\wedge F\wedge F.$$
(Attempt 0001's smooth $\tanh(y/w)$ profile for $J^y_{\mathrm{bulk}}$ is explicitly an interpolation ansatz in the thick-wall core $|y| \lesssim w$, not a derived exact nonlocal one-loop thick-wall profile.)

## 2. Exact Separation: Localized Wall Variation, Surface Ends, and Bardeen–Zumino Shift

1. **Consistent anomaly & nonvanishing end flux ($\delta_\Lambda A = d\Lambda$):**
   $$\delta_\Lambda S_{\mathrm{CS}} = \underbrace{-\frac{q^3}{24\pi^2}\int_{M_4}\Lambda\,F\wedge F}_{\text{localized at } y=0} \;+\; \underbrace{\frac{q^3}{24\pi^2}\int_{M_4}\Lambda\,F\wedge F}_{\text{surface ends } y=\pm\infty \text{ for } y\text{-indep. } \Lambda(x)}.$$
   - The localized term cancels the 4D **consistent** chiral anomaly $\delta_\Lambda \Gamma_{\mathrm{4D}} = +\frac{q^3}{24\pi^2}\int \Lambda\,F\wedge F = +\frac{q^3}{96\pi^2}\int \Lambda\,(\epsilon F F)\,d^4 x$ (`residual = 0`).
   - Crucially, for a $y$-independent gauge transformation $\Lambda(x)$ (matching the constant gauge zero mode $\chi_0(y) = 1$), the $y = \pm\infty$ surface term is **nonvanishing** ($+\frac{q^3}{24\pi^2}\int \Lambda F\wedge F$): for a single charged Weyl fermion ($q=1$), inflow relocates gauge charge from $y = \pm\infty$ onto the wall rather than erasing the anomaly. Vanishing end flux for a purely 4D autonomous EFT requires $\sum_i q_i^3 = 0$ (verified on SM 1-generation hypercharges `sm_Y6`: total end flux `= 0`).
2. **Covariant Hall current & Bardeen–Zumino factor of 3:**
   - Varying all three factors of $A$ in $A \wedge dA \wedge dA$ yields the bulk **covariant** Hall current $*J_{\mathrm{bulk}} = 3\cdot \frac{q^3}{48\pi^2}\operatorname{sgn}(M(y))\,F\wedge F = \frac{q^3}{16\pi^2}\operatorname{sgn}(M(y))\,F\wedge F$.
   - Its jump across the wall is $\Delta(*J_{\mathrm{bulk}}) = \frac{q^3}{8\pi^2}\,F\wedge F = \frac{q^3}{32\pi^2}\,(\epsilon F F)\,d^4 x$ (exact covariant/consistent ratio $= 3$), cancelling the 4D **covariant** chiral anomaly $-\frac{q^3}{8\pi^2}F\wedge F$ identically (`residual = 0`).
   - Attempt 0001's reported $\frac{q^3}{16\pi^2}F\wedge F$ was a factor of 2 low (conflating `F∧F` and `εFF` conventions) and is caught explicitly by `mutation_attempt1_factor2_error_residual_q1 = -1/(16*pi^2)`.

## 3. Additional Precision Corrections (per `entry_168`)

- **KK gap units:** $m_1^2 = 3/w^2$ is **mass squared** (mass gap $m_1 = \sqrt{3}/w$; continuum threshold $m_{\mathrm{cont}}^2 = 4/w^2$, i.e. $m_{\mathrm{cont}} = 2/w$).
- **Bulk strong-coupling analogy (not duality):** $Z(\phi(y)) \to 0$ as $|y|\to\infty$ proves bulk strong coupling $e_{5,\mathrm{eff}}(y) = e_5/\sqrt{Z(y)} \to \infty$, which serves as a classical effective-coupling **analogy** to Dvali–Shifman bulk non-Abelian confinement — not a proof of confinement or an exact duality.
