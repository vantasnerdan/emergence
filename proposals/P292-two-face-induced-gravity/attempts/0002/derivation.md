# What the two-face ceiling proves

[Verifier](verify_p292_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

For real integrable W on a finite interval the ordered odd-flip expansion
has finite positive measure μ of mass sinh(pL). Each reciprocal weight
is bounded by exp(∫|W|). The series converges absolutely by the exponential
majorant. Applying Cauchy–Schwarz to exp(±Φ/2) gives BC ≥ sinh²(pL).
The positive logarithm is therefore bounded by log coth²(pL).
Expanding the latter as 4 Σ_{odd k} exp(−2kpL)/k permits termwise
integration by positivity. With measure 2p dp this gives
2 Σ_{odd k} k⁻³/L² = 7ζ(3)/(4L²). Equality at W=0 is explicit.
This compares each profile to zero. It does not order arbitrary pairs
of profiles by a localization measure.

Lean proves the finite weighted inequality, its limit given convergent quadratures, integrand comparison given
the product inequality, and conditional propagation of the ceiling.
The ordered-simplex and integration steps above are analytic. The
verifier also tests a non-even signed W against the flat saturating
case and a one-sided weight mutation.

The Einstein response and γ=1 hold for a fixed radion and the postulated
equal-spectrum packages at leading matter order. P293 promotes S to a
field. P294 gives the additional scalar force in that regime. The
one-package value 11.934 MeV is an upper limit. The 0.120 MeV
ρ-matched example is not a lower limit.
