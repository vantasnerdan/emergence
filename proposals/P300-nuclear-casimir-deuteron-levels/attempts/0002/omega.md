# Does angular omega exchange open the 4+1 channel?

**The classical shell remains below threshold on both backgrounds.**
Restoring the angular field removes more than half of the apparent
binding. The sign survives radial relaxation, angular cutoff changes,
and separate changes to box size and mesh spacing.

## Eliminating the angular field

Use the fixed degree-1, cubic degree-4 and degree-5 maps in attempt 0001.
Let \(J(\hat x)\) be the pullback area density. With
\(\int |Y_{\ell m}|^2d\Omega=1\), define
\[
 A_\ell=\frac{1}{4\pi}\sum_m
     \left|\int J Y_{\ell m}^*\,d\Omega\right|^2,\quad
 A_0=B^2,\quad \sum_\ell A_\ell=\mathcal I_B .
\]
In the original units \(f_\pi=1\), write the baryon density as
\(-J\sin^2 F\,F'/(2\pi^2r^2)\). Multiplying the static screened field
equation by \(r\) yields one radial problem per angular degree after
factoring out each coefficient of \(J\). For reduced amplitudes
\(u=r\omega\), define
\[
 H_\ell=-\partial_r^2 +m_V^2+\ell(\ell+1)/r^2,\quad
 j=-\frac{g_\omega}{2\pi^2r}\sin^2 F\,F',\quad
 u_\ell=H_\ell^{-1}j .
\]
The reduced modes vanish at the origin and outer wall. Angular orthogonality
and the field equation give the positive on-shell contribution
\[
 \frac{E_\omega}{4\pi f_\pi}
   =\frac12\sum_\ell A_\ell\langle j,H_\ell^{-1}j\rangle_{dr}.
\]
Keeping only \(A_0\) recovers the angularly averaged source of 0001.
At fixed \(F\), positivity and \(H_\ell\ge H_0\) imply
\[
 0\le E_{\rm omitted}\le
 E_{\omega,0}\frac{\mathcal I_B-\sum_{\ell\ \rm kept} A_\ell}{B^2} .
\]
The same ordering holds for the discrete matrices. This controls angular
truncation for a supplied profile. It does not bound other changes to the
trial space. In the numerical estimate the angular moments use quadrature
with a \(10^{-10}\) roundoff allowance. Comparing 96 by 192 with 128 by
256 angular nodes tests this choice. The resulting tail estimate for each
relaxed profile is below \(2\times10^{-6}\) MeV at \(\ell_{\max}=24\).

## Radial relaxation and controls

On each radial cell let \(a\) be midpoint field, \(b\) its slope and
\(s=\sin^2 a\). The pion energy density in the same normalization is
\[
 \tfrac12(r^2+2\kappa_4 B s)b^2+B s+
 \tfrac{\kappa_4\mathcal I_B s^2}{2r^2}
 +m_\pi^2r^2(1-\cos a).
\]
The cell source contributes half its integrated value to each adjacent
node. The field matrix has off-diagonals \(-1/h\) and diagonal
\(2/h+h(m_V^2+\ell(\ell+1)/r^2)\). Symmetry gives the exact discrete
first variation of exchange as \(\sum A_\ell\langle\delta j,u_\ell\rangle\)
using this same interpolation. A directional finite difference tests the
combined gradient. We solve from the monopole seed using an invertible
Cholesky change of coordinates and minimize over interior values of \(F\)
at fixed \(F(0)=\pi\), \(F(R)=0\). This is a numerical stationary branch
within the rational-map family. Global minimization over all 3D fields,
spin, statistics and scattering boundary conditions are separate questions.

## Evidence

Run `omega.check()` from this directory. The primary comparison changes
only \(\kappa_4\) between the two P300 branches (0.0189271502881 and
0.0289952565479). Both use the original P300 \(g_\omega=8.68833483220\).
Every separation uses the same discretization for all three totals.

| \(S_5=E_4+E_1-E_5\) in MeV | P282 | P298 |
| --- | ---: | ---: |
| Monopole, 6000 cells | 145.606 | 142.047 |
| Multipoles through 24, frozen seed, 6000 cells | 52.822 | 57.738 |
| Relaxed through 16, 3000 cells | 55.882 | 60.224 |
| Relaxed through 24, 3000 cells | 55.882 | 60.223 |
| Relaxed through 24, 6000 cells | 55.903 | 60.243 |
| Relaxed through 28, 6000 cells | 55.903 | 60.243 |

At fixed profile the extra exchange costs 91.75 and 184.54 MeV for
P282 degrees 4 and 5, or 84.05 and 168.36 MeV on P298. Degree 1 has
no angular correction. The table uses \(R=10\). Enlarging to 12 with
3600 cells at fixed coarse spacing changes each separation by less than
0.001 MeV. At 6000 cells replacing the P300 baseline by the archived
P282 pair \((0.018927108855,8.68835379953)\) or the rounded P289 pair
\((0.0189270,8.68840)\) gives 55.90280 and 55.90292 MeV respectively.
These results leave the physical A=5 gap unresolved by classical angular
exchange alone.
