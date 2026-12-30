# P295 — Matched profiles for the hydrogen baseline

[Verifier](verify_p295.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

Use $R_{\rm code}=-R$ relative to the $QL=mR$ convention of 0001
section 1.1. The probabilities are invariant. With a minimal Dirac
coupling the rest value $g=2$ is a tree-level statement. The precession
Hamiltonian already contains that coefficient. Lean checks its algebra
and the Belinfante decomposition after reduction. The independent spinor
and packet tests are in 0001.

For even profiles the linear term in $\eta$ integrates to zero.
The quadratic coefficient $K$ depends only on the photon measure, while
$C_{ep}(0)$ depends on both source profiles. Therefore matching the electron
requires recomputing $L,R$ and the cumulative vector profile. The historical
$-0.733$ MHz baseline holds the first profile fixed when changing the
reduced mass. The matched profile gives $C_{ep}(0)=1.29906\times10^{-6}$ MeV$^{-2}$
and a baseline of $-0.64698$ MHz.
The turn remains $-154.85\,\eta^2$ MHz at the hadronic benchmark and
$-57.33\,\eta^2$ MHz at the electron calibration. Both use the physical
proton mass, fixed fine structure constant and the P282 photon sector.
A tolerance applies only after separately matching the symmetric baseline
and other terms. The archived spectrum uses S states through $n=6$,
P and D states through $n=4$.
