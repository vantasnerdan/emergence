# P307 B · single winding on the antipodal strip

## Choice of state

The two Stage 2 faces carry the chiral sources. The Stage 3 object is one
bulk connection with a Wilson line between them. Its instanton charge
and the winding of that line count the **same baryon**. The light Stage 4
clock here is the collective orientation of that connection. The Stage 5
matching below uses its spin and flavor matrix elements. No separate
pion rotor or three-arm energy is added.

Use $U$ from the shared matter anchor, $g_5,V,f_\pi$ and the PIBETA
$\bar c$ from P298, the meson spurion from P289 and $N_c=3$. All coordinates,
energies and frequencies below are in $U$ units. With
$u=\int_0^s a^{-2}ds/V$, $a=\cosh^{2/5}(5s/2)$,
$P=du/ds=1/(Va^2)$ and $l=3\bar c(1-u^2)P/(2V)$, the two faces are
$u=\pm1$. The tangential curvature in the YM square is
$\mathcal F_{\mu\nu}=F_{\mu\nu}-l F_{\mu u}\times F_{\nu u}$
in Hermitian $\tau^a/2$ components. This reproduces the P298 replacement
$1-u^2\mapsto 1-u^2+l$ in the pion reduction. The **unshifted**
curvature enters the CS charge. Write $W$ for the abelian coefficient of
$\mathbf1_2/2$. The CS terms in orientation $dt\,d^3x\,du$ are

\[
 \frac{N_c}{16\pi^2}\int W\wedge{\rm tr}(F\wedge F)
 +\frac{N_c}{96\pi^2}\int W\wedge dW\wedge dW .
\]

This gives $-N_c W_0 q/2$ for the static source, the P289 sign. We
extend the light chiral source to the $U(2)$ Wilson line with its
singlet dynamical. This is a model choice. A positive singlet mass is
tested separately. No strange rotor, independent constituent source,
quantum determinant or recoil counterterm is fitted.

## Static equations before discretization

In axial gauge $A_u=0$, write the spherical connection at
$n=\hat r=\hat z$ as
$A_x=(i,j-1,0)/r,\ A_y=(1-j,i,0)/r,\ A_z=(0,0,b)$.
At the faces $(i,j,b)=(u\sin F,\cos F,u F')$. The holonomy is
$\exp(iF n\cdot\tau)$ with $F(0)=\pi$, $F(R)=0$.
The fluctuations about this interpolation are independent functions
of $(r,u)$ with parities odd, even, odd. In this centered gauge regularity
allows $j(0)=-1$, $i(0)=j_r(0)=0$, $b(0)=-i_r(0)$.
Define

\[
 a_0=i_r-bj,\qquad c_0=j_r+bi,\qquad t_0=i^2+j^2-1,\qquad
 (a_1,c_1,t_1)=(a_0+l b_u j_u,c_0-l b_u i_u,t_0-l(i_u^2+j_u^2)).
\]

Integrals use the positive half $0<u<1$ with the reflection factor
already included. The density
$q=[t_0 b_u-2(a_0j_u-c_0 i_u)]/\pi$ is a divergence, from
$d(b t_0\,dr)$ and $di\wedge dj$ with the corresponding orientation.
Indeed $\pi q=\partial_u(b t_0+2i j_r)-\partial_r(2i j_u)$.
The face gives $-2 F'\sin^2 F$ after integrating over $u$ and
discarding the radial boundary term. Thus $\int q=1$ for every regular
configuration. The code integrates the volume density without normalization.

With $A=a_{\rm mes}/U^2$, $\beta_*=\beta a_{\rm mes}$,
$e_5=\ell a_{\rm mes}$, $C=4\pi(f_\pi/U)^2$,
$c=\cos F,\ s_F=\sin F,\ G=F'^2+2s_F^2/r^2$, the energy is

\[
\begin{aligned}
 E_{\rm YM}&=\frac{4\pi}{g_5^2}\int dr\,du
 \left[\frac{t_1^2/r^2+2(a_1^2+c_1^2)}{P}
 +\frac{2(i_u^2+j_u^2)+r^2 b_u^2}{V}\right],\\
 E_{\rm CS}&=\tfrac12(N_c/2)^2(q,K^{-1}q),\\
 (w,K w)&=\frac{8\pi}{g_5^2}\int dr\,du\,r^2(w_r^2/P+w_u^2/V),\\
 E_{\rm src}&=C\int dr\,r^2[A(1-c+\beta_*s_F^2/2)+e_5(c-1)G/2].
\end{aligned}
\]

The Dirichlet inverse for $W_0=(N_c/2)K^{-1}q$ is recomputed at
every field update. The gradient contains both appearances of $q$.
Cubic radial B splines on a logarithmic mesh multiply Legendre
polynomials times $1-u^2$ for normalizable fluctuations. The static
functional, its analytic derivatives and the Poisson application run
in double precision on CuPy. A centered directional derivative checks
all blocks before L-BFGS. This is a stationary branch in the indicated
symmetry class. There is no assertion of global minimality.

An independent **unshifted** BPST test uses
$z=L\tan(\pi s/(2S))$, curvature amplitude
$4\rho^2/(r^2+z^2+\rho^2)^2$ and
$F=\pi(1-r/\sqrt{r^2+\rho^2})$ on a compactified infinite radial
domain. Extremizing both $\rho$ and $L$ gives 1460.415 MeV, 0.085 MeV
below entry 1879. Letting all modes relax without the shift gives
1198.28 MeV. With the matched P298 shift, the four terms in MeV are
1138.014, 199.129, 31.684 and −14.152. The last two are the potential
and derivative pieces of the source.

## Collective solve and currents

Use body angular velocity defined by $A^\dagger\dot A=-i\Omega\cdot\tau/2$.
Set $Q=n\cdot\Omega,\ T=\Omega-nQ,\ K_\Omega=n\times\Omega$.
At first order allow
\[
 \xi=A_0=f nQ+gT+hK_\Omega,\qquad W_i=v n_i Q+t(K_\Omega)_i,
 \qquad W_u=wQ .
\]
The angular gradient of $Q$ in $W_i$ is gauged away.
At the faces $(f,g,h)=(1,c,-u s_F)$, $v=t=0$, while $w$ varies
freely. The singlet angle of the Wilson line is
$\psi Q=-Q\int_0^1w\,du$. At the center $f+g=h=0$.
Use the YM quadratic forms from
$\mathcal F_{0i}=-D_i\xi-l\,\xi_u\times\partial_u A_i$,
$F_{0u}=-\xi_u$ and $dW$, plus the second variation of the chiral
source. In particular, the additional singlet form with measure
$C r^2dr/3$ is

\[
 (A(c+\beta_*\cos 2F)+m_0^2/U^2-e_5cG/2)\psi^2
 +e_5[(c-1)(\psi'^2+2\psi^2/r^2)-2s_F F'\psi\psi'] .
\]

The static mixed CS term reduces by parts to
$N_c\int dW\wedge\xi^a F^a/(16\pi^2)$ on the spatial strip.
The abelian quadratic term is $N_c\int W_0\,dW\wedge dW/(32\pi^2)$.
The resulting Lagrangian per $\Omega^2$ is
$\tfrac12 x^T S x+x^T C_{\rm mix}y-\tfrac12 y^T W_{\rm form} y$,
where $x_0=1$ fixes the face data. Eliminate $y$ by solving
$W_{\rm form} y=C_{\rm mix}^T x$, then minimize the resulting positive
quadratic form in free $x$. The code checks both Cholesky factors and
the coupled residual. The dimensionless inertia $I$ is twice this
stationary value. Removing the mixed source reduces it from 1.44513 to
1.19044 and suppresses the entire singlet response. Hence
$M_N=U(E+3/(8I))=1461.91$ MeV and $M_\Delta-M_N=3U/(2I)=428.94$ MeV.

**Axial response.** Reversing $\Omega$ reverses $\xi$ and the spatial
abelian one-form including $W_u$. The SU(2) spatial connection and
$W_0$ are even. In the CS five-form the terms with a temporal SU(2)
curvature also contain a spatial $W$. A spatial isovector axial
source preserves this parity. Thus the classical current has no
linear-in-$\Omega$ term, including at order $N_c^0$ from CS cranking.
This argument uses commuting collective coordinates with symmetric
ordering. It does not exclude a quantum correction from noncommuting
operators or loops. The leading PCAC moment is

\[
 g_A=\frac{2C}{9}\int dr\,r^3s_F[A(1+\beta_*c)-e_5G/2].
\]

The separate UV current uses $-2C/9$ times the integral of
$r^2 b_u+2r(c i_u-s_F j_u)+e_5(c-1)(r^2 F'+2r s_F c)$ at $u=1$.
The two evaluations give 0.72201 and 0.72171. Enlarging the box
from 32 to 46 and increasing both polynomial and radial resolution
changes the PCAC moment by 0.0013.

**Scalar response.** For P289's spurion $(a_{\rm mes}-\delta,
a_{\rm mes}+\delta)$ the energy variation proportional to
$\Omega\cdot D_3$ is

\[
 J=\frac{C\delta}{3U^2}\int dr\,r^2
 \left[-(s_F+\beta_*\sin2F)\psi+
 \tfrac12 e_5(s_F\psi G-2c F'\psi'-4s_F\psi/r^2)\right].
\]

The rotor Legendre transform gives $\Delta_{np}^{\rm str}=-UJ/I$,
with $D_3\cdot I_{\rm body}=+1/2$ for the proton.
Dividing by the P299 external light mass difference gives
$g_S=-0.44996$. The singlet susceptibility is a real model dependence.
Taking $m_0=900$ MeV instead of zero gives $-0.12480$.

**Electromagnetic estimate.** These are elastic spin-up matrix
elements. Extrapolate polynomial normal fluxes to $u=1$ and take
$4\pi$ times each radial density. Baryon and unit isovector charges
are $-C W_{0,u}/(N_c/2)$ and
$C[f_u+2(c g_u-s_F h_u)+2e_5(c-1)s_F^2]/(3I)$.
Their integrated values 0.999993 and 0.998229 are checked before
normalizing the electric shells $Q_B,Q_V$ with $r^2dr$.
The two magnetic shells $M_B,M_V$ include $r^2dr$ multiplying
$C t_u/[4(N_c/2)I]$ and
$C[s_F i_u+c j_u+e_5(c-1)s_F^2]/(3r)$, respectively.
These already include the half-baryon electric coefficient in $M_B$
and the spin projection in both. For $\alpha^{-1}=137.035999084$,
the neutron minus proton elastic energy in MeV is

\[
 \alpha U\int\!\int\left[-\frac{Q_B Q_V}{2r_>}
 +\frac{4 M_B M_V}{9}\frac{r_<}{r_>^2}\right]
 =-0.77855+0.01974 .
\]

The estimates omit inelastic intermediate states, radiative
counterterms and changes to the profile from electromagnetism.
The signed combined splitting is −1.916 MeV. It closes free neutron
decay in this approximation. The mass and axial misses already stand
independently of this electromagnetic estimate.
