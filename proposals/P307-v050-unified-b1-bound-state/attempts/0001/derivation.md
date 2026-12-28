# P307 · Two single-baryon mechanisms

**Result.** Neither branch reaches the mass, axial and decay targets
simultaneously. The finite wall transfers baryon number continuously.
The bulk calculation resolves both spatial coordinates. Both give
$\Delta_{np}<0$ at the selected points. Free neutron decay is closed
in these calculations. Neither is a universal exclusion of a baryon
on the dividing interface.

| State | $M_N$ MeV | $g_A$ | $g_S$ | $\Delta_{\rm EM}$ MeV | $\Delta_{np}$ MeV |
|---|---:|---:|---:|---:|---:|
| Wall, connected line | 1395.02 | .6962 | −.02362 | −1.0246 | −1.0853 |
| Wall, sea cranking | 1389.01 | .6889 | −.01602 | −1.0675 | −1.1087 |
| Wall, alternate subtraction and sea cranking | 1332.77 | .6792 | −.01561 | −1.0758 | −1.1160 |
| Bulk, shifted curvature | 1461.91 | .7220 | −.44996 | −.7588 | −1.9161 |

The wall entries sit on the 0.3 fm lower radius constraint. The full
sea update reoptimizes the angle there. The radius derivative remains
positive. The exterior uses reflecting vector data. Color exchange,
the axial wall current and dipole response require matching choices.
The bulk splitting uses elastic electromagnetic currents and a
dynamical singlet. No lifetime at a measured endpoint is assigned to
either of these states.

## Derivation map

* [Finite dividing surface](bag.md) gives the common energy, local
  Dirac and exterior boundary problems, pressure convention, cranking,
  axial torque, scalar response, electromagnetic kernels and translation.
* [Spectral flow](sea.md) specifies the signed two-parity interior
  spectrum, finite cutoff and continuation. [Sea response](full_crank.md)
  replaces the connected-line susceptibility with a regulated
  two-source variation and restores angular stationarity.
* [Bulk solution](bulk.md) constructs the two-coordinate connection,
  winding, energy, CS cranking and surface currents. The BPST benchmark
  uses the unshifted action. A symmetric classical ordering gives no
  linear axial lift. Quantum operator ordering remains an assumption.
* [Numerical receipt](results.json) includes failure controls and
  both independently normalized weak comparisons. Reproduce with the
  adjacent verifier using the project environment and CuPy on a CUDA host.

## Matched-body weak consumer

Use P306 W3, the selected P305 charged and neutral spectra and
$V_{ud}$ without modifying the v0.4 attempts. For positive
$\lambda=g_A/g_V$, the static inverse lifetime is

$$
\Gamma=\frac{G_{\max}^2|V_{ud}|^2g_V^2(1+3\lambda^2)}{2\pi^3\hbar}
\sum_i w_i\int_{m_e}^{\Delta-m_i}
 E\frac{2\pi\alpha E}{1-e^{-2\pi\alpha E/p}}
 (\Delta-E)\sqrt{(\Delta-E)^2-m_i^2}\,dE .
$$

Use MeV throughout and set closed integrals to zero. The $w_i$ are
probabilities already. Their sum is 0.999964244. Adaptive electron energy
quadrature agrees with Gaussian quadrature in a sine-squared neutrino
kinetic energy coordinate. At unit vector charge the open rate **equals**
its unit-vector reference. At $g_V=.9$ it falls by 19%. The P306 strict
inequality would reject equality. With $\lambda=1.275$ the endpoints
1.29333236 and 1.293 MeV give 899.6624 and 901.1710 s. The independent
on-shell control $4903.1(1.1)/[|V_{ud}|^2(1+3\lambda^2)]$ gives
878.8092 s using the effective ratio at the physical endpoint.
[The cited paper](https://arxiv.org/pdf/2106.09185#page=1) labels this
relation Eq. (2). It already incorporates normalization and physical
phase space. Never stack it on W3.

## External shell test

Fleet 1873, 1875 and 1877 supply a separate SU(6) comparator using
[meson](https://pdg.lbl.gov/2026/tables/rpp2026-sum-mesons.pdf) and
[hyperon](https://pdg.lbl.gov/2026/tables/rpp2026-sum-baryons.pdf)
table inputs. A normalized color-antisymmetric ground state gives
the same light hyperfine term $-3a_{ll}$ for the nucleon and $\Lambda$.
Transfer the strange replacement from spin-averaged meson masses.
Then $M_N=M_\Lambda-[3(K^*-\rho)+K-\pi]/4=937.3618$ MeV. The
one- and two-body axial sources obey $\alpha+\gamma=.718$ and
$-\alpha/3+\gamma=-.340$. Thus $5\alpha/3+\gamma=1.247\pm.024$
with the supplied input uncertainty. The asymmetry
$2\lambda(1-\lambda)/(1+3\lambda^2)$ is −.10874. Spectator-independent
shifts give $C_8=\Sigma^--\Sigma^+-(\Xi^--\Xi^0)=1.229\pm.223$ MeV.
This central value permits decay but gives **1307.52 s**.

If light-strange pair response depends on a light or strange spectator,
write the differences as $\delta v+\delta h\,\sigma_l\cdot\sigma_s$.
The octet and decuplet imply $\delta h=(C_{10}-C_8)/6$ and
$\Delta=(C_8+2C_{10})/3-2\delta v$. The external $C_{10}=1.17\pm.91$
does not determine $\delta v$. In the harmonic test diagonalize the
mass-weighted Jacobi spring matrix, discard the translation null, and
evaluate all three pair widths in its Gaussian ground state.
Fix the width on the $\Sigma$ isotensor and estimate one constituent
spurion from $\Sigma,\Xi$ with their quoted errors. Both contact choices
miss the $\Xi$ splitting by over .9 MeV. Their correlated corrections
to $C_8$ are only .00488–.00506 MeV. These comparators supply no input
to either variational problem. No nucleon datum fixes the subtraction,
pressure, bulk shift or wall radius.
