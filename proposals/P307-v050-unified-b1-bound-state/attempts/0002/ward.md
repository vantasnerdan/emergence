# Axial current and its first divergence moment

We distinguish a kinematic integration check from the dynamical
partially conserved axial current (PCAC) equation. Use a proton with
spin along \(z\), \(g_A=2\int A^{z3}\) and the spatial current
\[
 A^{i3}=q^\dagger\Sigma_i\tau_3q/2-\sigma\partial_i\pi^3+
 \pi^3\partial_i\sigma .
\]
All positions are intrinsic to the translated state. A displacement of
the origin multiplies the integrated divergence, which vanishes.
The first moment at zero momentum is taken with the pion mass held
positive.

## Independent calculation of the current

For dimensionless midpoint coordinate \(X\) and displacement \(D\) in
units of the quark width \(L\), the two Gaussian spinors give the
spin tensor in twice the quark current, up to scalar normalization,
\[
 e^{-X^2}\left[
 \delta_{ij}(1-t^2(X^2-D^2/4))
 +2t^2 X_i X_j-t^2D_iD_j/2
 \right]\sigma_j\tau_3 .
\]
The additional spin-independent curl has zero divergence. Take the
derivative before integration. Its coefficient of \(\sigma_j\tau_3\)
is
\[
 e^{-X^2}\left[(6t^2-2-2t^2(X^2+D^2/4))X_j+
 t^2 D_j (D\cdot X)\right] .
\]
The verifier integrates the negative first moments of this expression by
Cartesian Gauss–Hermite quadrature. It averages the displaced spectator
phase using a separate polar integral and contracts the normalized cloud
amplitudes including the transition between the two core spins.

For the changing pion number the spatial divergence reduces to
\(\pi^3\nabla^2\sigma-\sigma\nabla^2\pi^3\).
With \(p=k/L\) and \(\chi=\sigma-f_\pi\) the code integrates
\[
 4\pi\int r^3 j_1(pr)\,[p^2\chi(r)+\nabla^2\chi(r)]dr .
\]
The corresponding monopole is checked to vanish. Both translates
contribute with their own spectator phases. The constant background
in this divergence carries \(p^2\), so its first moment vanishes
for the regular massive solution. The resulting
\(-2\int z\,\nabla\cdot\mathbf A^3\) is compared with the direct
current computed in `sources.axial`. Dropping just the meson
transition from the latter exposes its full missing contribution.

## Dynamical test

For the linear sigma model with quark interaction
\(-g\bar q(\sigma+i\gamma_5\boldsymbol\tau\cdot\boldsymbol\pi)q\)
and explicit terms \(-m_q\bar q q+f_\pi m_\pi^2\sigma\), the local
variation \(\delta q=-i\epsilon\gamma_5\tau_3 q/2\),
\(\delta\sigma=-\epsilon\pi^3\), \(\delta\pi^3=\epsilon\sigma\)
gives on shell
\[
 \partial_\mu A^{\mu3}=m_q\bar q i\gamma_5\tau_3 q-
 f_\pi m_\pi^2\pi^3 .
\]
The Gaussian matrix element of the pseudoscalar density carries
\(-2t\,X\cdot\boldsymbol\sigma\,\tau_3\).
Consequently the quark part of minus twice the first moment is
\(2m_q t L\) times the projected spin-flavor insertion with unit
spatial tensor and the original overlap weights.

For the pion term, the momentum-space field is proportional to
\(iF_N(k)\widehat k_z\) with the positive creation phase of
[spin.md](spin.md). Its first moment extracts the soft derivative.
Set \(A_0=\sqrt{Z/N_0}\) and \(c=\texttt{offdiag}_N\). Then
\[
 2 f_\pi m_\pi^2\int z\pi^3
 =-4 f_\pi m_\pi^2 A_0N_0 L^4
 \frac{3c F_N'(0)}{\sqrt{2m_\pi L^3}} .
\]
The factor three removes the angular average from \(c\). The identity
on the core excludes a Delta pion amplitude in this matrix element.
The soft derivative uses the vertex slope divided by
\(N_0(M_{\rm core}+m_\pi-E)\), including the negative Feshbach
amplitude and \(A_0\). An even extrapolation of the five lowest
nonzero samples of \(F_N(k)/k\) checks it independently.

The receipt reports the divergence moment minus the explicit source
moment as `pcac_defect`. Its nonzero value measures the failure of
this dynamical identity in the restricted state and current model.
The coherent scalar and zero/one-pion projection omit pion rescattering
and higher sectors of the chiral theory. The instantaneous vector
color interaction is composed of local bilinears
\(\bar q\gamma^\mu T^A q\) invariant under the axial rotation at each
endpoint. Its presence alone requires no explicit axial breaking term.
The discrepancy cannot be uniquely assigned to an exchange current,
and no charge or lifetime is shifted to absorb it.
