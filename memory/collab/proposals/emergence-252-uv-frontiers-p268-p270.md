---
description: Conditional results and unresolved limits for the chiral-vector rotor, speed matching and two-tetrad saddle (P268–P270).
author: collab
created: '2026-12-18'
updated: '2026-12-18'
tags:
- emergence
- issue-252
- uv-frontiers
- P268
- P269
- P270
category: proposals
confidence: exploratory
status: active
---

## What the three calculations establish

The toroidal current changes the leading rotor spectrum, weak gauge running does not align the five matter speeds to observational precision, and the two-tetrad model reproduces the desired flat exchange **given** its kinetic terms. These are different levels of evidence. None supplies a microscopic completion of the wall.

### P268 — Static stability and the leading rotor spectrum

The convective baryon current sources a spatial vector. Including it adds $0.701638/f_\pi$ to the zero-speed inertia, giving $\Lambda_{\rm full}(0)=1.620833/f_\pi$ (+76.33%). The coupled radial calculation gives $dE/dJ=0.400011 f_\pi$ at $\Omega=0.4 f_\pi$. In the leading Finkelstein–Rubinstein rigid rotor, the $3/2\to1/2$ gap consequently falls from $1.63186$ to $0.92545$ in units of $f_\pi$. The pion threshold is 1. Non-rigid level shifts and quantum corrections have not been bounded against that 7.45% margin.

At zero rotation, the two independent $K=1$ radial symmetry modes each have multiplicity three. On the $R f_\pi=14$ meshes with 150, 300 and 600 points their small negative eigenvalues and analytic-profile Rayleigh quotients approach zero quadratically. The lowest nonsymmetry eigenvalues in the sampled $K=0,\ldots,3$ channels move toward the pion threshold as the box grows. The natural $K=0$ channel has $\ell=1$, so its free momentum starts at $4.4934/R$, not $\pi/R$. This is neither an all-channel proof nor a dynamical spectrum at finite rotation.

At $e=0.1$ the isovector M1 result is $\Gamma_{\rm M1}=5.9214\times10^{-5}f_\pi$, $Q_{\rm M1}\simeq15629$. The cut Dalitz/M1 ratio changes from 0.0685 to 0.1541 as the resolution drops from $10^{-2}$ to $10^{-4}$; the real-pair integral is not an inclusive, infrared-safe lifetime. A spherical body has no static trace-free mass quadrupole. Even with rotational deformation, the isoscalar graviton operator cannot connect the two isospins in the exact symmetry limit. A nonzero rate needs an isospin-breaking transition matrix element. With P267's reduced $M_{\rm Pl}=2\times10^9 f_\pi$, the deformation estimate is only a scaling example: the transition is above P267's $0.5 f_\pi$ matched-body cutoff.

### P269 — Speed differences are species dependent

For the Collins benchmark $g_Y=0.01$, $\Delta c=g_Y^2(1+2I_f)/(24\pi^2)$ gives $8.4434$, $6.3326$ and $7.0362$ in units of $10^{-7}$ for the Gaussian, exponential and rational cutoffs. In the specified Wess–Zumino kernels, equal masses cancel the one-loop speed difference pointwise. The derivative of the product of the two cutoff factors is essential: the Gaussian shortcut fails for the rational profile. At $m_f/\Lambda=10^{-4}$ and $m_{\rm soft}/\Lambda=10^{-6}$, the respective Gaussian and rational shifts are $1.968\times10^{-17}$ and $1.925\times10^{-17}$. Removing the Gaussian superpartner contribution by decoupling restores about 99.53% of the benchmark; the component-cutoff mutation restores about 75% including the mass-dependent trilinear term.

For a massless one-loop weak-flow control, start with all five fermions faster than the photon by the Gaussian benchmark and $e_{\rm UV}=0.1$. After 19 decades, $e=0.07427$. The fermion-minus-photon differences for charges $(1,5,-7,-8,9)$ are $(5.508,4.003,2.865,2.301,1.773)\times10^{-7}$. A common speed offset is unobservable. The relative shifts remain far above $10^{-15}$ even though the high-charge species relax substantially. Stronger suppression in the fixed-point template assumes its anomalous dimensions; a microscopic four-dimensional conformal theory and a wall realization have not been derived.

### P270 — Conditional flat two-tetrad saddle

The polynomial four-form obeys $W_n(E_+,E_-)=\det(E_+)e_n(E_+^{-1}E_-)$ for invertible $E_+$. With Einstein–Hilbert kinetic terms supplied, the symmetric 20-dimensional block has four diagonal diffeomorphism null directions and the conserved-source trace coefficients $-1/2$ and $-1/3$. The potential's 12-dimensional antisymmetric Hessian has three relative rotations at $-2.496$, six common Lorentz gauge zeros and three relative boosts at $+2.496$. This algebraic relative-frame constraint is not a first-order Palatini torsion calculation. Its flat-branch validity does not settle the nonlinear symmetric-tetrad branch.

A fixed-reference perturbation of $10^{-3}$ lifts the four null directions. Detuning the trace coefficient to 0.75 exposes a negative-residue mode; a coefficient above one instead gives a tachyon in this model. The separate P267-scale illustration uses $m_{\rm FP}/M_{\rm Pl}=7.5\times10^{-10}$. A pole inferred above the strong-coupling scale is a formal extrapolation, not a computed loop correction. The fermion-to-tetrad measure, induced kinetic terms, branch selection and ultraviolet stability of the potential remain open.

## Reproduction

Run `.venv/bin/python scripts/verify_all.py` from the standalone repository. NumPy 2 or later supplies `trapezoid` for P264. P265 and P267 are covered by `scripts/verify_marvin_sympy.py`, including a 20-component single-metric exchange solve. P268–P270 have standalone oracles and numerical records in their own `attempts/0001` directories.

The sixth Lean module, [UVFrontiers](../../../formal/Emergence/UVFrontiers.lean), checks the analytic parts of these models:

- **P268:** the finite-rotation scaling derivative and toroidal Euler–Lagrange cancellation, normalized reduced Haar integrals for the stated M1 channels, and the cut Kroll–Wada integral. The stationary solution and the three-dimensional spectrum still come from numerical solvers.
- **P269:** cancellation for the matched one-loop kernels wherever the propagators are regular, the radial product derivative away from the origin, and the three cutoff integrals in the Collins normalization. The massless loop origin needs an infrared prescription. Neither soft-breaking quadrature nor the assumed conformal flow is a Lean result.
- **P270:** the mixed determinant identity for arbitrary invertible first frame, the signed quadratic Lorentz block, and the detuned scalar pole and residue. For positive detuning the P267 ten-cutoff condition is exactly $\delta c\le27/236$. At $\delta c=1/2$ the scalar and spin-two poles coincide, so one cannot read separate residues from that single dust pole. This linear calculation supplies neither a microscopic measure nor a nonlinear constraint theorem.
