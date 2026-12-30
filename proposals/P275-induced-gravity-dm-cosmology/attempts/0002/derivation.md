# P275 Attempt 0002 — Shared $c_{\mathrm{dS}} = 1$ Zero-Bare-$\Lambda$ Hassan–Rosen Cosmology (Fixing $H_f = H/c$ $c^2$ Factor)

*(Append-only repair of Row 28 in Attempt `0001`, preserving `attempts/0001/` intact; adopts Marvin's exact catch and constructive shared-parameter solution in Fleet entries `716` and `719`.)*

## 1. Exact $H_f = H/c$ Friedmann Pair & Shared $c_{\mathrm{dS}} = 1$ Attractor

With zero bare cosmological constants ($\beta_0 = \beta_3 = \beta_4 = 0$), $B = m^2 \beta_1 > 0$, $r = \beta_2 / \beta_1$, and $\epsilon = \alpha^2 = M_f^2 / M_g^2 = 6.802721\times 10^{-6}$ (from `P274` Attempt `0002`):

$$3 H^2 = \rho_g + 3 B (c + r c^2), \qquad 3 H_f^2 = \frac{B}{\epsilon c^3}(1 + 3 r c).$$

Substituting the Bianchi constraint $H_f = H / c$ multiplies the $f$-Friedmann RHS by $c^2$ (fixing Attempt `0001`'s missing $c^2$ factor):

$$3 H^2 = \frac{B}{\epsilon}\left(\frac{1}{c} + 3 r\right).$$

Choosing $r = \frac{3\epsilon - 1}{3(1 - \epsilon)} \approx -0.333329$ places the exact de Sitter vacuum at **$c_{\mathrm{dS}} = 1$**, matching `P274` / Rows 26–27's local $c = 1$ linear optics ($\chi_{\mathrm{dS}} = \epsilon = 6.8027\times 10^{-6}$) on one shared background:
- **Exact positive de Sitter scale (zero bare $\Lambda$):** $H_{\mathrm{dS}}^2 = \frac{2 B}{3(1 - \epsilon)} > 0$.
- **Exact deep Higuchi stability:** $\frac{m_{\mathrm{FP}}^2}{2 H_{\mathrm{dS}}^2} = \frac{(1 + 1/\epsilon)(1 + 3\epsilon)}{4} = 36{,}750.8 \gg 1$.
- **Unique finite expansion branch:** On $0 < c \le 1$, $\rho_g(c)/B = (1/c + 3r)/\epsilon - 3(c + rc^2)$ decreases strictly from $+\infty$ to $0$, giving $c_0 \approx 1$, $\chi(z) = \epsilon c(z)^2 \le \epsilon$, and late-time cosmic acceleration ($q_0 < -0.5$).
- **Scope disclosures:** $r = (3\epsilon - 1)/(3(1-\epsilon))$ is a parameter tuning (not a naturalness derivation), dS Higuchi stability does not by itself prove full FLRW perturbation health, and placing Row 19's shadow dark matter on $f$ adds $+c^2 \rho_f / M_f^2$ to the $f$-Friedmann RHS (distinct from the visible-dust branch integrated here).
