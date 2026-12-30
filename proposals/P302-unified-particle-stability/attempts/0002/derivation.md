# P302 — Constrained stability and conditional decay exclusions

[Verifier](verify_p302.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

The static radial Hessian in 0001 has asymptotic equation
$-(r^2 u')'+2u=(\omega^2-m_\pi^2)r^2u$. Grand spin $K=0$
therefore has orbital $\ell=1$. Its free Dirichlet reference uses the
first positive zero of $j_1$, approximately 4.493409. In the translation
block ($K=1$) the far-field angular and radial weights are
$\left(\begin{smallmatrix}4&4\\4&4\end{smallmatrix}\right)$ and
$\operatorname{diag}(1,2)$, giving angular eigenvalues 0 and 6.
The lowest free channel uses $\ell=0$ and $\pi$. These are comparison
floors for interacting finite boxes. The corrected check solves a background
out to each box radius, avoiding extrapolation of the $R=9$ BVP.
At $R=10$ the free $K=0$ floor is 145.615 MeV and the measured values
are 145.610 and 145.609 MeV. The translation block at $R=9$ has free
floor 143.248 MeV and first positive continuum candidates at 143.245
and 143.237 MeV. The near-zero translation mode has a finite-grid residual.

The Derrick calculation tests one scaling direction. For $x=k^2,y=m_V^2$
the numerator of the second derivative at unit scale is
$2x^2+6xy+12y^2$. Subtracting $(2x+4y)(x+y)$ leaves $8y^2$,
and $(2x+12y)(x+y)$ bounds it above. Use $2K_\omega+4M_\omega$
as the unconditional lower contribution. The stronger coefficient 6 in
0001 does not follow mode by mode. The tabulated curvature is a finite
difference. The four-term Lean energy uses the local sextic limit.

The archived Verlet experiment uses an instantaneous Yukawa potential,
radial dilation data, and numerical quadrature for the canonical coordinate.
The exact discretized winding telescopes by fixed endpoints. The independent
diagnostics are radius, quadrature winding and sampled energy drift.
A moving hedgehog has $B^r=\dot F\sin^2F/(2\pi^2r^2)$, which sources the
spatial Proca field absent here. Other parity and higher grand-spin blocks
and unrestricted coupled evolution remain open.

Opposite chiral boundary conditions force both zero-energy solutions to
vanish. The measured KK separation is a tower gap. Lean now quantifies
over actual states in a supplied spectrum and checks witnesses for both
signs. A lighter same-charge P291 reference violates the lightest-state
premise. Isolated particle stability remains conditional on a complete
spectrum excluding such channels. P299 capture estimates in 0001 use a
massless neutrino and the bare P289 splitting. With a lightest accessible
neutrino of mass $m_\nu$, positive release requires
$m_e-B_H-\Delta_{np}-m_\nu>0$. Equality gives zero phase space.
The PySR regressions are finite-range approximations.
