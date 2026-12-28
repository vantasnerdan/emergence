# P286 · Row 22 · Wilson force and matched heavy-quark benchmarks

[Verifier](verify_p286_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

This attempt supersedes the inference and small-box comparison in 0001. It
uses the same geometry, Wilson quadrature, and separate ANO normalization.
The historical blind recovery and bulk glueball identification are withdrawn.

## Force asymptote

Use dimensionless \(L\) and \(r_*=1+\epsilon\). In the separation integral of
0001 §1.2 the singular part near \(u=r-1=0\) is
\[
  \frac{1}{\sqrt5}\int_\epsilon^b \frac{du}{\sqrt{u(u-\epsilon)}}
  =\frac{2}{\sqrt5}\operatorname{arcosh}\sqrt{b/\epsilon}
  =-\frac{\log\epsilon}{\sqrt5}+O(1)
\]
for fixed small \(b>0\). The smooth prefactor differs from its tip value by
\(O(u+\epsilon)\), which contributes a bounded remainder. The Beltrami force
\(F/T_s=r_*^2\) then gives
\[
 \lim_{L\to\infty} F/T_s=1,\qquad
 \lim_{L\to\infty} -\log(F/T_s-1)/L=\sqrt5 .
\]
The subtracted constant leaves the same limiting slope for \(V/L\).
The finite UV cap bounds \(F/T_s\) by \(r_{\rm UV}^2\). The conformal
Coulomb limit of 0001 requires a separate large-cap limit. A bulk glueball
mass would require a fluctuation eigenproblem with stated boundary conditions.

## Sensitivity of the potential fit

Attempt 0001 used
\(V=-\alpha e^{-\mu L}/L+\sigma L+C+\beta e^{-k L}\) with \(k=\sqrt5\).
At \(\mu=k\), \(\partial_\mu V=\alpha e^{-k L}=\alpha\partial_\beta V\).
The corresponding Jacobian loses rank. Lean's
`coincident_rate_minor` checks the vanishing two-row minor. Changing the
imposed rate to 1.9 or 2.1 brings the fitted rate to that respective value
within \(10^{-4}\). This invalidates the 5.2 ppm independent recovery claim.

The new fit sets \(k=\mu\) and solves linearly for all four amplitudes for
each trial rate in [1,4]. All 30 potentials give 2.29955. Withholding indices
\(1\bmod 3\) gives 2.31400 and a relative test residual of 0.000474 in the
Euclidean norm. This checks interpolation on an existing sweep. A separate
log-slope regression of \(F/T_s-1\) at \(L>4\) gives 2.23655.

## Zero-tension control

The ANO choice \(g_m=\sqrt2(2.25)\) and matching
\(T_s=\sigma=\pi(m_\rho/g_m)^2\) give \(0.186487\ {\rm GeV}^2\).
The warp geometry leaves the dimensional string tension free. The
phenomenological Cornell comparison takes \(m_c=1.32\) GeV and a separate
\(\alpha_s=0.36\). At zero tension \(a=4\alpha_s/3=0.48\) and
\(m=m_c/2\), so \(E_n-2m_c=-ma^2/(2n^2)\) and the exact gap is
\(3ma^2/8=57.024\) MeV. Lean's `coulomb_control_levels` checks the level
ordering and difference given this spectrum.

At \(R=18\ {\rm GeV}^{-1}\), the second level was **6.36 MeV above threshold**.
The old 82.2 MeV difference thus involves a box state. Holding the mesh fixed
and enlarging the box to 72 and 144 puts both levels within 0.001 MeV of
the exact levels. Halving the mesh at 144 gives 57.02390 MeV. The matched
Cornell gap is 619.45 MeV under box and mesh variation. The confining
potential grows without bound, so the zero-tension continuum test applies
only to the Coulomb control.

Run `verify_p286_v2.py` in the repository environment. The adjacent
`results.json` contains the full fit and level controls.
