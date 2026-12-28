# MIT controls and projection of one-body currents

Use P305's two light masses at 2 GeV and P286's matched color coupling
without adjusting them to a nucleon observable. Write $r$ in units of the
test radius $R$, $\mu=mR$, $\omega^2=k^2+\mu^2$ and use the first positive
root of $g(1)=f(1)$ with $g=j_0(kr)$ and $f=k j_1(kr)/(\omega+\mu)$.
Set $N=\int r^2(g^2+f^2)dr$. Implicit differentiation and the two radial
current integrals give

$$
\omega'=\frac{\omega/2+\mu(\omega-1)}{\omega(\omega-1)+\mu/2}
=\frac{\int r^2(g^2-f^2)dr}{N},\qquad
g_A=\frac{5\int r^2(g^2-f^2/3)dr}{3N}.
$$

In the P304 distinct-pair convention let $u=r^2(g^2+f^2)/N$ and
$j=2r^2 gf/N$. Then $J=2\int dr\,u(r)\int_0^r u(s)ds/r$ and
$K=(4/9)\int dr\,j(r)\int_0^r s j(s)ds/r^2$.
The electromagnetic splitting is $-\alpha(J-K)/(3R)$. For the
strong splitting the unlike pairs cancel at fixed average mass and
the like pair has spin product $+1$. The scalar contribution from
one-gluon exchange is therefore $-2\alpha_s(J'-K')/3$. Differentiating
the common nucleon kernel $J+K$ instead gives the wrong spin response.
We also take the finite $dd-uu$ difference. The non-nucleon gap
comparison uses equal spectators and the same hyperon inputs as
0001, $a_{ll}=(\Sigma-\Lambda)/4+(\Sigma^*-\Sigma)/6$.

The independent unprojected cloud test enforces the normal axial flux
with no wall divergence. For $u_\pi\propto e^{-x}(1+x)/x^2$ and $x=m_\pi R$
the logarithmic slope is $-L=-2-x^2/(1+x)$. Matching
$f_\pi u'_\pi(R)=B/(4\pi R^3)$ to $B=(g(1)^2+f(1)^2)/N$ gives the
exterior axial matrix element $-5(4\pi f_\pi R^2)u_\pi(R)/9=5B/(9L)$.
Here zero transfer precedes the chiral limit. This linear diagnostic
contributes no energy or current to the separate projected calculation.

For displacement $d$ between centers the normalized overlaps are
$A=\int g_-g_+\,d^3x/(4\pi N)$ and
$B_d=\int f_- f_+ \hat r_-\cdot\hat r_+\,d^3x/(4\pi N)$ on the lens.
The cylindrical midpoint quadrature integrates the squared transverse
radius. An independent two-center rule uses $r s\,dr\,ds/(2dN)$ with
$|r-d|\le s\le\min(1,r+d)$, splitting at all switches. For $O=A+B_d$
and $D=\int d^2\,dd\,O^3$ the projected impulse currents are
$\int d^2\,dd\,O^2 (A-B_d,5(A-B_d/3)/3,O)/D$. The third component is
exactly unity. The two spectator overlaps multiply every current.
Both massless and finite-mass tests compare 20 and 36 point quadrature
and differentiate the overlap including $N$ via
$k'=(\omega\omega'-\mu)/k$. The trial Hamiltonian $H=\omega O^3$ per
quark exposes why projecting just the currents is insufficient. Its
quotient derivative remains $\omega'$ whereas dropping the denominator
derivative adds $\omega D'/D$. Neither equals the projected impulse
scalar. A translated wall and a consistent off-diagonal Hamiltonian
are needed for a stationary mass derivative.
