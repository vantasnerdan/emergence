# P285 — Quartic sign and finite-grid boost residuals

[Verifier](verify_p285.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

For signature $(+---)$ set $G_{ij}=\partial_i\Phi\cdot\partial_j\Phi$,
$v=\dot\Phi$, $X_i=\partial_i\Phi$. Replace the sign in 0001 equation 1
by $-\kappa_4[(\partial_\mu\Phi\cdot\partial^\mu\Phi)^2-
(\partial_\mu\Phi\cdot\partial_\nu\Phi)(\partial^\mu\Phi\cdot\partial^\nu\Phi)]/4$.
The quartic term expands to
$\kappa_4[v^2\operatorname{tr}G-\sum(v\cdot X_i)^2]/2-
\kappa_4[(\operatorname{tr}G)^2-\operatorname{tr}(G^2)]/4$.
Its momentum contribution is $\kappa_4[(\operatorname{tr}G)I-XX^T]v$.
The positive static energy agrees with the GPU kernel and P302.
The symbolic Legendre check also rejects the old sign.

The archived run used the rounded P282 pair $(0.018927,8.68840)$.
The original sub-percent comparison and regression use the **launch**
speed of already boosted seeds. Regressing the unwrapped centroid versus
time instead gives a roughly 1.22% aspect discrepancy at launch speed 0.75.
This fails a sub-percent measured-speed criterion. Grid convergence remains
open. The archived Gauss residual peaks near 0.95%. The magnetic force
ordering is algebraic, while the broadening ordering was seen at two speeds.
The new verifier reduces saved snapshots and checks step maxima from the
archive. It does not regenerate the GPU trajectory. The calibrated power-law
fit in the historical verifier starts from the relativistic exponents.
The UV calculation assumes messenger mass times width 2.8 and truncates
to four bound levels. The P272 result exceeds the old $10^{-17}$ goal.
The continuum contribution remains open.
