# Translated one-pion scattering and the axial moment

## Fixed-profile test

Keep the quark orbitals, coherent scalar profiles, moving core Hamiltonian
and zero-to-one-pion vertex of the [previous calculation](../0002/wall.md).
Read $L,t,R,a$ from the committed tension-plus-vector row. Recompute
the pion sector and its mixing with the quark core at that fixed shape.
The reference 941.9968 MeV is the pole **before** this change. All
energies below are in MeV. In formulas $L,R$ carry inverse MeV, and
$D=d/L$ and the pion momenta $k,k'$ are dimensionless.

With $\sigma=f+\chi$, $\lambda=2G^2/f^2$ and $h=f m_\pi^2$, the
chiral potential contributes
$\lambda(f\chi+\chi^2/2)\pi^2+\lambda(\pi^2)^2/4$ in addition to
the previous terms. Between one-pion states the normal-ordered quartic
pion operator vanishes. The quadratic pion term leaves a scattering
kernel with curvature $\lambda(2f\bar\chi+\bar\chi^2)$, where
$\bar\chi$ is the **average of the two translates** in the coherent
matrix element. The two contractions of $\pi^2$ cancel the half
in the quadratic Hamiltonian. The remaining oscillator factor is
$1/(2\sqrt{\omega_k\omega_{k'}})$.

Define $s=R/L$, $p=|\mathbf k+\mathbf k'|/2$,
$q=|\mathbf k-\mathbf k'|$ and
\[
 d\nu=D^2\,dD\,W(D)O(D)^3,\qquad
 N_k=\int d\nu\,j_0(kD),\qquad
 C(p)=\int d\nu\,e^{-D^2/(4s^2)}j_0(pD).
\]
The pion phases referred to the two centers leave a midpoint phase
$\exp[-i(\mathbf k+\mathbf k')\cdot\mathbf D/2]$. A displaced
Gaussian Fourier transform contributes an additional
$\cos[(\mathbf k-\mathbf k')\cdot\mathbf D/2]$. Their angular average
with $d\nu$ gives $A=(N_k+N_{k'})/2$. The product of the two distinct
Gaussians in $\bar\chi^2$ is centered at the midpoint and yields $C(p)$.

The interaction is a spin and isospin scalar, diagonal in the two
core labels. Their normalized $l=1$ spin-angle functions supply the
same factor $x=\hat k\cdot\hat k'$ after averaging the total orientation.
Writing $T=\exp(-s^2 q^2/4)$, $c_1=-2a(2\pi)^{3/2}$ and
$c_2=a^2\pi^{3/2}/2$, the radial kernel is
\[
 U(k,k')=\frac{G^2s^3}{\sqrt{\omega_k\omega_{k'}}}
 \int_{-1}^1\frac{dx}{2}\,xT\,[c_1TA+c_2(A+C(p))].
\]
The physical momentum measure supplies the inverse $L^3$ in $s^3$.
The code first integrates the angle directly. A separate evaluator
expands $j_0(pD)$ in
$(2l+1)(-1)^l j_l(kD/2)j_l(k'D/2)P_l(x)$, then integrates
$xP_l(x)e^{bx}$ with the modified spherical Bessel derivative
$i'_l(b)$. The two normalized matrices agree to $6.3\times10^{-10}$
MeV using 32 multipoles and 56 polar nodes.

## Pole and soft derivative

Let $\mu_i$ be the radial quadrature weights including $k_i^2/(2\pi^2)$.
With $B=N,\Delta$ replace the diagonal energies of the previous calculation by
\[
 Q_{B,ij}=\delta_{ij}E_B(k_i)+V_{ij},\qquad
 V_{ij}=\sqrt{\mu_i/N_i}\,U(k_i,k_j)\sqrt{\mu_j/N_j}.
\]
For the normalized vertex $v_B$ the pole, residue and amplitudes follow from
\[
 E=E_0+\sum_B v_B^T(E-Q_B)^{-1}v_B,\quad
 Z^{-1}=1+\sum_B\|(E-Q_B)^{-1}v_B\|^2,\quad
 F_{B,i}=\frac{\sqrt Z[(E-Q_B)^{-1}v_B]_i}{\sqrt{N_i\mu_i}} .
\]
The resolvent calculation agrees with independent diagonalization of
the entire core-plus-pion matrix. The interaction expectation
$-50.4909$ MeV is already in the pole. Replacing the matrix by its
diagonal yields 938.7135 MeV. Using the momentum difference in the
cross Gaussian phase yields 914.4487 MeV on this grid. These last two
values diagnose missing couplings and a wrong phase, respectively.

For $A_0=\sqrt{Z/N_0}$ and the original **unnormalized** vertex $V_N$,
differentiating the radial equation gives
\[
 F'_N(0)=-
 \frac{A_0 V'_N(0)+\sum_j\mu_j U'_1(0,k_j)F_{N,j}}
 {N_0(E_0+m_\pi-E)} .
\]
At $k=0$ the derivative of $p$ is $x/2$. Take
$T=e^{-s^2k'^2/4}$, $A=(N_0+N_{k'})/2$, $C=C(k'/2)$ here. Then
\[
 U'_1(0,k')=\frac{G^2s^3 T}{3\sqrt{m_\pi\omega_{k'}}}
 \left[c_1TA\,s^2 k'+c_2
 \left(\frac{s^2 k'}2(A+C)+\frac{C'(k'/2)}2\right)\right].
\]
The two numerator contributions are 1373.3210 and 365.3114 in the
dimensionless-momentum convention. The slope $-5.44229531$ agrees
with an independent even extrapolation of $F_N(k)/k$. The
[earlier current and moment operators](../0002/ward.md) act on the
new amplitudes including the changed residue and both intermediate
core spins. The divergence integral agrees with the direct spatial
current. The dynamical PCAC defect remains large.

| Quantity | Prior fixed state | Scattering included |
|---|---:|---:|
| Pole | 941.99681 | 895.82122 |
| Residue | 0.777145 | 0.732520 |
| Quark axial current | 1.430561 | 1.420009 |
| Scalar-pion transition current | 0.156062 | 0.168399 |
| Total axial current | 1.586623 | 1.588408 |
| Explicit quark moment | 0.006312 | 0.006268 |
| Explicit pion moment | 0.166116 | 0.182458 |
| Current minus explicit moments | 1.414195 | 1.399682 |

Replacing only the old soft denominator $534.2580$ by $138$ raises
the explicit moment to 0.649420, leaving a deficit of 0.937204. The
analogous centroid-plus-vector control gives 0.931437 versus 1.644120.
A continuum threshold does not fix the pion source derivative or
the residue. Neither substitution is used in the pole.

The principal grid uses 72 pion momenta through $8/L$, 96 separations
and 112 scalar oscillator momenta. Repeating with 48 through $6.5/L$
and 72/80, then 88 through $9/L$ and 112/128 changes the mass by
less than 0.0003 MeV and the defect by less than $2\times10^{-8}$.
The derivative of the new pole with respect to depth is
$-328.93$ MeV at $a=1$, using displacements on **both** sides.
The fixed profiles remain nonstationary.

## Threshold checks and scope

For the **single diagonal** wall at $a=1$ the attractive curvature
shift is $V=2G^2(2e^{-u}-e^{-2u})$ with $u=r^2/(2R^2)$.
At $r=0$ the local curvature $m_\pi^2-V$ is $-353931$ MeV².
The gradient term matters. The reduced radial operator at the free
threshold is $-\partial_r^2+2/r^2$, whose Green function is
$r_<^2/(3r_>)$ by matching its regular and decaying powers.
With $y=\ln(r/R)$ and $z=r^2 V$, the squared Hilbert–Schmidt norm
of the threshold Birman–Schwinger operator obeys
\[
 \|K\|_{\rm HS}^2
 =\frac19\iint dy\,dy'\, z(y)z(y')e^{-3|y-y'|}
 \le \frac{2}{27}\int z^2dy
 =\frac{16}{27}(1-4/9+1/16)(GR)^4 .
\]
The convolution kernel has integral $2/3$. The last equality follows
by integrating $u(2e^{-u}-e^{-2u})^2$. For $GR=1.0870802$ the norm
bound is 0.7151795. Direct integration of the double integral on
$u'=ux^2$, $0<x<1$, doubling the lower triangle, gives 0.6562745.
Both are below one, excluding a subthreshold $l=1$ pion on this
fixed diagonal Gaussian alone.

For each **translated** radial matrix use its own bare threshold
$b_B=E_B(0)$ and $D_B=\operatorname{diag}(E_B(k_i)-b_B)>0$.
The largest eigenvalues of $-D_B^{-1/2} V D_B^{-1/2}$ are
0.359579 and 0.359414. Thus the finite blocks have no eigenvalue
below their respective bare thresholds 1476.255 and 1466.625 MeV.
The lowest discretized levels approach those edges from above.
This test distinguishes a continuum floor from the isolated pole
generated by mixing with the zero-pion sector. Neither bound includes
general orbital variations, further pion sectors or the gauged
quark response. The fixed-shape result does not establish a
stationary interacting baryon or a Ward identity in the enlarged theory.
