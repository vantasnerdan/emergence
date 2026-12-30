# P288 — Infrared pole approximation

[Verifier](verify_p288.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

The finite-volume Ward contraction in 0001 holds for discrete momenta
and positive scalar kernel. At zero momentum it is vacuous. Constant
holonomies can contribute at finite volume. Use the stiffness integral
after the infinite-volume limit. The even-walk plaquette expansion through
order four assumes an infinite lattice or an even torus of side greater
than four, excluding short winding loops.

For the leading Maxwell kernel the transverse pole has
$E=2\operatorname{asinh}(|\hat k|/2)$ in the isotropic case. Higher
derivatives in the scalar determinant change finite-momentum energies
and allow non-contact longitudinal correlations. The Lean contact identity
uses the leading kernel. The archive tests two low-energy transverse channels
and longitudinal suppression at one time separation. At hopping 0.03 the
withheld momentum has approximately 0.035% energy discrepancy. The small
axial discrepancy at 0.015 is not a uniform accuracy bound.
Finite-N Coulomb-phase existence and an exact full-spectrum mode count
remain open. The deleted-contact comparison tests the discrete Ward identity.
