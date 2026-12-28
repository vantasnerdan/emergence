# P307 · Momentum-projected single baryon

**The projected impulse increases substantially. None of the five stationary
calculations meets all four targets.** The closest mass occurs with the
P286 tension scale and P298 vector exchange under a nonnegative scalar
constraint. Its very long lifetime and large dynamical axial discrepancy
preclude identifying it as a quantitative neutron model.

[Receipt](results.json) · [Verifier](verify_p307_v2.py) ·
[Previous attempt](../0001/derivation.md)

| Gap prescription | Vector | Mass MeV | Δ−N MeV | gA | gS | n−p MeV | W3 seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| Meson centroid | off | 790.958 | 95.78 | 1.5197 | .55501 | .78046 | 38,017 |
| Tension | off | 687.605 | 377.18 | 1.2865 | .30604 | −.57404 | closed |
| Meson centroid | on | 845.023 | 43.81 | 1.6441 | .71290 | 1.34196 | 457.31 |
| Tension | on | 941.997 | 132.22 | 1.5866 | .61214 | .65784 | 317,684 |
| Tension, unrestricted depth | on | 641.253 | 167.65 | 1.4755 | .31193 | .03986 | closed |

The four nonnegative walls form a two-by-two comparison. The last row
allows the scalar to reverse sign. Parameters and currents stay together
within each row. All quoted lifetimes are static diagnostics.

## Sharp control

The [MIT current calculation](mit.md) distinguishes the unprojected
mass derivative from a projected impulse insertion. At 0.9 fm the bare
scalar increases from 0.48192021 to 0.68522167 and the axial charge
from 1.091022 to 1.316913. The independent no-wall normalization
is 0.03964147272322564. The linear exterior flux test adds 0.481714
to the *unprojected* charge. It is excluded from all projected rows.

The [GPU pair calculation](mit_pair.md) gives C₀ = 1.7434221 and
Cσ = −0.1626047. The pair correction is −0.843082 MeV, color energy
−259.333 MeV and color gap 44.248 MeV. The unrelated equal-spectator
hyperon comparison gives 307.662 MeV. The impulse splitting is
0.919308 MeV. Including the color derivative lowers it to 0.868997 MeV.
A sharp orbital does not define the translated wall Hamiltonian.

## Common state

The Stage 2 interface is the translating scalar condensate. Three Stage 3
quarks carry exactly one baryon. The pion states carry no winding. The
Stage 4 clock is the normalized pole of the coupled projected Hamiltonian.
Stage 5 transfers its current and splitting to the original unit-vector
W3 consumer. The separate physical inputs reproduce 899.662 s at tree
level and 878.809 s in the on-shell comparison.

* [Translating field and quotient](wall.md) derives the variational equations.
* [Spin and isospin](spin.md) gives the orbital and transition factors.
* [Sources](sources.md) gives the independent mixed-mass solve.
* [Quark–pion electromagnetism](crossed.md) includes the singular cell.
* [Axial moment](ward.md) distinguishes the divergence integral from
  agreement with the explicit chiral breaking terms.

The new Lean results prove charge normalization, the impulse correlation,
the differentiable quotient and stationary condition, and the algebra of
a simple pole. Numerical stationarity and the interacting axial identity
are separate physical tests. No mass, splitting, lifetime or axial datum
of the nucleon sets a parameter. The proposals retain the failed
historical calculations and the unprojected control.
