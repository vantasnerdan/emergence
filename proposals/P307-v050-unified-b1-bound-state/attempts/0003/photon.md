# Instantaneous electromagnetic splitting of the projected hedgehog

Use the same generator coordinates, generalized eigenvector and coherent
overlap as the energy calculation. Coordinates here are dimensionless
in the common quark width \(L\). The matrix element is first order in
\(\alpha\) with distinct quark pairs and normal-ordered coherent fields.
The Coulomb kernel is \(1/r\) and the static transverse kernel is
\((\delta_{ij}+\hat r_i\hat r_j)/(2r)\), with a minus sign on the
current-current contraction. There is no new short-distance
electromagnetic quark mass or radiative self-energy fit.

Write \(d=D\hat z\), \(U=w+i\boldsymbol\tau\cdot u\) with
\(u^2=1-w^2\). The relative rotation acts on the pion vector by
\(R x=(2w^2-1)x+2u(u\cdot x)-2w u\times x\). The bra is centered at
\(-d/2\), the ket at \(+d/2\). The supplied weight includes the projection
quadrature, both mixing coefficients and the meson overlap. With
\[
 f=e^{-D^2/4}/(1+3t^2/2),\qquad
 O=f[1+t^2(3/2-D^2/4)]
\]
its contraction with \(w(wO)^3\) must be unity. A vector in isospace
instead contracts with \(2iu_a/3\) for neutron minus proton. Every quark
spectator contributes \(wO\).

## Distinct quarks

The spin-isospin singlet gives
\(\langle(1,\boldsymbol\sigma)U\rangle=(w,-iu)\) and
\(i u_a\langle(1,\boldsymbol\sigma)\tau_a U\rangle=(-u^2,-iwu)\).
Only the product of one isoscalar \(1/6\) and one isovector
\(\tau_3/2\) charge survives the mirror difference. The three unordered
pairs and both orderings give the weighted kernel
\[
 -\frac{\alpha}{3L}w^2 O
 \left[u^2(C_0+C_s)+u_z^2 C_d\right].
\]
For \(A=\sqrt{2/\pi}\,f^2\) the Gaussian pair integrals are
\[
 C_0=A\left[(1+t^2(5-D^2)/4)^2+t^4/8+2t^2D^2/3\right],
 \quad C_s=-A(2t^2/3+t^4 D^2/12),\qquad C_d=A t^4D^2/12.
\]
These are the massless transverse pair kernels of attempt 0002.
At zero displacement with no pion, Haar integration gives
\(-\alpha(C_0+C_s)/(3L)\). An independent one-current convolution
checks the coefficients away from that limit.

## Quark-pion interference

Define \(r_\pm=x\pm d/2\). For widths \(a=P_i/L, b=P_j/L\) and
dimensionless amplitudes \(b_i,b_j\) use
\[
 A(x)=r_+\frac{b_i f_\pi L}{a}e^{-r_+^2/(2a^2)},\qquad
 B(x)=Rr_-\frac{b_j f_\pi L}{b}e^{-r_-^2/(2b^2)} .
\]
In these units \(P=(A+B)/2\) represents \(L\pi\) and
\(iK=i\omega(A-B)/2\) represents \(L^2\Pi\), where
\(\omega=\sqrt{-\nabla_x^2+(m_\pi L)^2}\).
In particular a static real coherent displacement has zero *diagonal*
momentum and generally nonzero transition momentum.
The heat representation used for each component is
\[
 \omega F=m F+\frac1{2\sqrt\pi}\int_0^\infty
 \frac{e^{-m^2 s}}{s^{3/2}}(F-e^{s\nabla^2}F)ds,\qquad m=m_\pi L.
\]
For a dipole Gaussian of width \(a\) the heat kernel replaces
\(a^2\) by \(a^2+2s\) in the exponential and multiplies its radial
coefficient by \((1+2s/a^2)^{-5/2}\). A separate spherical Bessel
transform tests this nonlocal multiplier.

Only the quark isoscalar current survives in the interference term.
After removing the factor \(f\), define
\[
 U_c=\operatorname{erf}(r)/r,\quad
 B_c=-U_c'/(2r),\quad
 G=r^{-3}\int_0^r y^2 U_c(y)dy,\qquad r=|x|.
\]
The Coulomb potential and the transverse vector potential divided by
\(-i\) are respectively
\[
 \Phi=w\left[(1+t^2(3/2-D^2/4))U_c-
             t^2 e^{-r^2}/\sqrt\pi\right]
       +t^2 B_c\,u\cdot(d\times x),
\]
\[
 \mathcal A=t\left[w\left((U_c-G)d+
       (3G-U_c)(x\cdot d)x/r^2\right)+2B_c(u\times x)\right].
\]
The rank-two longitudinal subtraction in the transverse projector is
essential for the translated convection current. Define
\(\rho=-u\cdot(P\times K)\) and
\(j_i=-u\cdot(P\times\partial_i P)\). The corresponding kernel is
\[
 \frac{\alpha}{3L} f(wO)^2\int d^3x\,(\Phi\rho-\mathcal A\cdot j).
\]
There is one crossed term after the half in the total quadratic energy
cancels the two orderings. In particular its electric term disappears
if the off-diagonal pion momentum is discarded.

For each displacement, azimuthal integration reduces the remaining
orientation tensors to \(u^2,u_z^2,w^2u^2,w^2u_z^2\). One useful
contraction is \(T(x,y)=(u\times x)\cdot(u\times y)\), giving
\[
 u\cdot(r_+\times Rr_-)
 =(2w^2-1)u\cdot(d\times x)-2w[T(x,x)-T(d,d)/4].
\]
The code integrates the resulting two-dimensional radial and polar
expressions at two resolutions. It separately evaluates the three-vector
form in the preceding equations with explicit rotated fields, gradients
and azimuthal nodes at generic and limiting orientations.

## Mirror and charge checks

A rotation by \(\pi\) about isospin axis 1 changes the sign of the
third pion current, both its density and its spatial part. Pure pion
current products are invariant. The minimal-coupling two-photon term
is proportional to \(\pi_1^2+\pi_2^2\), also invariant. The scalar
is neutral. These operators give zero mirror difference with a common
regulator. This argument addresses the specified tree-level and
normal-ordered kernels, without assigning finite values to separate
radiative mass corrections.

A normalization test independent of the photon propagator pairs the
quark charge difference \(-w^2u^2 O^3\) with the pion contribution
\((2/3)(wO)^3\int\rho\). Their projected sum must be \(-1\).
Indeed the latter measures the derivative of the coherent overlap
under isorotation. Haar integration by parts transfers this derivative
to the quark factor. Checking this sum probes both the phase of the
relative rotation and the sign and normalization of the canonical
pion momentum.

An independent nonzero-cloud control sets \(D=0, P_i=L, b_i=0.7\).
For this case the overlap is \(\exp[-\lambda(1-w^2)]\) with
\[
 \lambda=\tfrac{8\pi}3(b_i f_\pi L)^2
 \int_0^\infty y^4 e^{-y^2}\sqrt{y^2+(m_\pi L)^2}\,dy .
\]
Its Fourier-space overlap and position-space charge reproduce the
unit mirror difference. Omitting the pion charge spoils this result.
