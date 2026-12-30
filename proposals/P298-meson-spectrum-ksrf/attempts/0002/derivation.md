# Matched meson profiles and baryon inputs

[Verifier](verify_p298_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

F_A fixes the integrated shift of L₉ for a specified profile. Two
profiles with this same input give different ρ widths. Retain 149.17
MeV for the transgression profile and 140.02 MeV for the constant
control. The pole lower bound excludes the old κ₄ for the shifted
vertex. The P298 grid gives a slightly different U from the P290
anchor, so retain the input labels rather than silently rounding them.

The selected source also changes the pion radius by 12 ΔL₉ (ℏc/fπ)².
Passing only κ₄ and gω to the original P289 currents tests sensitivity.
It cannot establish a fully gauged P298 neutron splitting. P289 and
P299 report that branch separately.
