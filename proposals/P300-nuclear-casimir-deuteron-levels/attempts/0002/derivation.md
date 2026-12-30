# P300 · Rows 15–17 · Pion instability, deuteron inputs and the A=5 gap

[Verifier](verify_p300_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

This attempt supersedes 0001. It reuses the background and radial solvers
without changing historical evidence. The [quantum A=5 test](alpha_n.md)
uses the deuteron-calibrated force and the [angularly corrected core](omega.md).

## Row 15 · Negative eigenvalue in the truncated operator

The phase count constrains the number of discrete modes. For stable modes
the discrete term after the threshold subtraction is
\(\frac12\sum_b(\omega_b-m_\pi)\), including multiplicities. Replacing it
with \(-n_bm_\pi/2\) requires every counted frequency to vanish.

Using 0001 §1.3 with \(K=1\), \(s=\sin^2 F/r^2\), \(c=\cos F\), the reduced
electric radial pair has operator in units of \(f_\pi^2\)
\[
 -I\partial_r^2 + I m_\pi^2 c+
 \begin{pmatrix}
 4/r^2-4s & -2\sqrt2\,c/r^2\\
 -2\sqrt2\,c/r^2 & 2/r^2-F'^2-2s
 \end{pmatrix}.
\]
Use regular reduced waves at zero and a Dirichlet wall at \(R\). At vacuum
the centrifugal matrix has eigenvalues 0 and \(6/r^2\). The discrete
free floor is \(m_\pi^2+4\sin^2(\pi h/(2R))/h^2\). The banded matrix solver
recovers it within \(10^{-7}\) on every mesh.

| Background | \(h=0.01\) | \(h=0.005\) | \(h=0.0025\) |
| --- | ---: | ---: | ---: |
| P282 lowest \(\omega^2\), \(R=7\) | −7.95543 | −7.93898 | −7.93487 |
| P298 lowest \(\omega^2\), \(R=7\) | −6.43861 | −6.42556 | −6.42230 |

At \(h=0.005\), varying \(R=5,7,8\) leaves the lowest mode unchanged
within \(10^{-5}\). The second level moves down toward the free threshold
\(m_\pi^2=2.28160\). The first mode precludes a real fluctuation frequency.
Lean's `negative_eigenvalue_excludes_real_frequency` formalizes this implication.
The prior real one-loop masses and fitted matching scales are withdrawn.
The Gaussian bubble comparison only tests the perturbative subtraction.
The negative mode belongs to the truncated pion operator. Computing the full
coupled determinant requires the stabilizing interactions, kinetic metric,
collective zero-mode projection, and matched counterterms.

## Row 16 · Calibrated two-nucleon problem

The kinetic coefficient uses the empirical \(M_N=938.918754\) MeV.
The scalar mass and pion and core cutoffs are fixed to 550, 1150 and 1800 MeV.
Each line fits \(g_\sigma^2/(4\pi)\) separately to \(B_d=2.224575\) MeV.

| Axial input | Fitted strength | \(Q_d\) (fm²) | \(\eta_d\) | \(E_0\) at 90% strength (MeV) |
| --- | ---: | ---: | ---: | ---: |
| P282 0.82092 | 3.97005 | 0.13010 | 0.01305 | −0.032 |
| P298 0.95233 | 3.37918 | 0.16631 | 0.01663 | −0.350 |
| Empirical 1.2754 | 0.70133 | 0.26088 | 0.02557 | −1.916 |

The last column holds all other inputs fixed in the 35 fm box. The singlet
and zero-tensor controls have positive box energies. Infinite-volume
exclusion of arbitrarily shallow states would require further scattering or
box analysis. The historical magnetic moment also uses measured proton and
neutron moments. Binding is an input and the empirical line is a comparator.

## Row 17 · Total energy threshold

For \(S_5=E_4+E_1-E_5\), breakup into 4+1 is energetically open if
\(S_5<0\), equivalently
\[
 E_5/5-E_4/4 > (E_1-E_4/4)/5 .
\]
Lean's `breakup_4_plus_1_iff` proves the criterion. For P298, the
recomputed classical energies give
\(5407.281861+1497.288022-6762.514648=+142.055235\) MeV.
Lean's `p298_separation_counterexample` proves the sign using intervals
enclosing these inputs. P282 gives +145.61433 MeV. Both are below the
4+1 threshold in this ansatz. This rules out the original classical explanation.

The sign test includes above, below and exact threshold examples with the
same ordering of energy per particle.

The 0001 sample covers \(B=1,\ldots,8,12,16\). The new replay solves
\(B=1,2,3,4,5\) including the axial \(B=4\) control. The cubic trial map beats
that competitor on each background. All six proper integer partitions of five
have positive separation energies within this ansatz. The 4+1 threshold
is lowest, followed by 3+2 at +250.134 MeV for P282 and +281.606 MeV
for P298. This restricted comparison cannot
select a global minimum or establish alpha clustering.

### Does a fifth nucleon bind?

[Restoring the angular omega field](omega.md) and relaxing the radial profiles
leaves separation energies of +55.90 and +60.24 MeV for P282 and P298.
The classical shells still bind. In the [quantum alpha plus nucleon calculation](alpha_n.md)
the fifth nucleon must be orthogonal to the occupied spin-isospin saturated
core orbital. The half-line energy bound excludes a bound state in every
partial wave on both backgrounds, without fitting A=5. The worst fine-grid
bound on attraction relative to kinetic energy is 0.849. Removing the
projection binds an s wave. Strengthening scalar attraction by 50% binds a
p wave. This accounts for the gap within the inert-core approximation.
It does not predict the resonance parameters or derive the reduction
from a microscopic five-body quantization.

### Cluster geometry

For an equilateral triangle with side \(a\), use the same \(d=a/\sqrt3\)
in \(R^2=r_\alpha^2+d^2\) and
\(I_1/I_3=(d^2/2+2r_\alpha^2/3)/(d^2+2r_\alpha^2/3)\).
The historical radius assumed \(a=2.4r_\alpha\), whereas the rotor assumed
\(d=1.65r_\alpha\). Applying each choice consistently gives P298 pairs
(1.6114 fm, 0.62887) and (1.8194 fm, 0.59835). Neither spacing has been
obtained by minimizing a cluster energy. Character projections are
conditional on the chosen symmetries. The historical scaling fits confer
no additional evidence for saturation.

Run `verify_p300_v2.py` in the repository environment to regenerate the
adjacent `results.json`.
