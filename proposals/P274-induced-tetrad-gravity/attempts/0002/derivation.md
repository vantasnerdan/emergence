# P274 Attempt 0002 — Corrected Visible-Face Mixing ($\chi = b/a$), Full $(3+1)$D ADM Obstruction & Decoupled Counterterm Basis

*(Append-only repair of Attempt `0001`, preserving `attempts/0001/` intact; adopts Marvin's technical audit catches in Fleet entries `688`, `692`, and `693`.)*

## 1. Exact Visible-Face Bimetric Mixing ($\chi = b/a$)

In `P265` and `P266`, with $a \equiv M_g^2$ (visible face $+$, matter-coupled metric $g$) and $b \equiv c^2 M_f^2$ (shadow face $-$, auxiliary metric $f$), the linearized metric decomposes as $h_g = h_{\mathrm{common}} + \frac{b}{a+b} h_{\mathrm{rel}}$ with kinetic weights $a+b$ and $\frac{ab}{a+b}$. The massive spin-2 Newtonian exchange residue on visible matter is therefore $\frac{4 b}{3 a} = \frac{4}{3}\chi$, so:

$$\chi \equiv \frac{b}{a} = \frac{c^2 M_f^2}{M_g^2} = c^2 \frac{C_R^-}{C_R^+} \left(\frac{\Lambda_-}{\Lambda_+}\right)^2 .$$

*(Attempt `0001` inverted this ratio to $M_g^2 / M_f^2$; at $\Lambda_-/\Lambda_+ = 350$, the true $\chi = 147{,}000$ fails Cassini by ten orders of magnitude, logged as an exposing mutation in `verify_p274_v2.py`.)*

With visible face $C_R^+ = +10$ (conformal) / $+14$ (minimal), shadow face $C_R^- = +12$, $c = 1$, and a **lighter shadow stereoma cutoff** $\Lambda_- / \Lambda_+ = 1/420$:

$$\chi_{\mathrm{conf}} = \frac{12}{10}\cdot\frac{1}{420^2} = 6.8027\times 10^{-6}, \qquad \chi_{\mathrm{min}} = \frac{12}{14}\cdot\frac{1}{420^2} = 4.8591\times 10^{-6},$$

both strictly below the `P266` sufficient line-of-sight deflection proxy ($8.625\times 10^{-6}$) and the Cassini constraint ($2.946\times 10^{-5}$). Physically, this hierarchy ($\Lambda_- \ll \Lambda_+$) simultaneously keeps visible-face Planck mass dominant ($M_{\mathrm{Pl}}^2 = M_g^2(1+\chi)$) and places the shadow stereoma sector at a naturally lighter mass scale suitable for dark-sector solitons (explored in Pack 3 / `P275`).

## 2. Collective-Field Saddle Scope & Decoupled Counterterm Basis

- **Scope of the cofactor identity:** On a prescribed invertible background tetrad $E_\mu{}^a$ with compatible spin connection $\omega[E]$, the cofactor identity $\partial \det(E)/\partial E_\mu{}^a = \det(E)(E^{-1})_a{}^\mu$ identifies the Dirac kinetic density; in a collective-field insertion $U(E_+, E_-) + \sum_s T_s : (\hat E_s - E_s)$, $T_s = \mathrm{cof}(E_s)$ holds on the decoupled volume saddle ($W_0, W_4$), whereas mixed $\beta_{1,2,3}$ potential wedges shift $T_s = \partial_{E_s} U$ and $\omega[E]$ variation must be retained. One-loop $C_R^\pm$ weights are UV-cutoff Sakharov contributions on the prescribed backgrounds.
- **Derived non-renormalization of $\beta_{1,2,3}$:** Expanding the decoupled one-loop zero-derivative counterterm $c_+ \det(E_+) + c_- \det(E_-)$ in the Hassan–Rosen wedge basis $W_n(E_+, \lambda E_+) = \binom{4}{n}\lambda^n \det(E_+)$ via SymPy polynomial extraction proves $\delta\beta_0 = c_+$, $\delta\beta_4 = c_-$, and $\delta\beta_1 = \delta\beta_2 = \delta\beta_3 = 0$ identically (no hardcoded list).

## 3. Full $(3+1)$D ADM Obstruction for Double-Coupled Matter

On identity spatial 3-metrics ($\gamma_{ij} = \delta_{ij}$), vanishing $f$-shift, visible lapse $N$, $f$-lapse $M$, and visible 3-shift $\mathbf{n} = (n_1, n_2, n_3)$, the composite double-coupled metric $g_{\mathrm{eff}} = a^2 g + b^2 f$ has exact 4D determinant:

$$-\det(g_{\mathrm{eff}}) = s^2\left(A N^2 + B M^2 - C \lvert\mathbf{n}\rvert^2\right), \qquad s = a^2 + b^2,\; A = s a^2,\; B = s b^2,\; C = a^2 b^2.$$

Hence $V_{\mathrm{eff}} = s\sqrt{A N^2 + B M^2 - C \lvert\mathbf{n}\rvert^2}$ has exact $4\times 4$ Hessian in $(N, n_1, n_2, n_3)$ at $\mathbf{n} = 0$:

$$H_4 = s\,\mathrm{diag}\!\left(\frac{A B M^2}{F^3},\; -\frac{C}{F},\; -\frac{C}{F},\; -\frac{C}{F}\right), \qquad F = \sqrt{A N^2 + B M^2},$$

which has full rank $4$ ($\det H_4 = -s^4 A B C^3 M^2 / F^6 \ne 0$) for all $a, b, M \ne 0$, directly lifting the Hassan–Rosen lapse-constraint null direction and exposing the Boulware–Deser obstruction. Verified both symbolically in `verify_p274_v2.py` and in Lean 4 (`Emergence.InducedTetradGravity`).
