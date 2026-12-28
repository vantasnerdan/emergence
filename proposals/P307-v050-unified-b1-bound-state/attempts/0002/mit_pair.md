# Bare projected pair response

This calculation keeps the P305 quark masses and P286 matched
$\alpha_s$ fixed as inputs. At $R=0.9$ fm it tests the translated
MIT product, $W_{\rm wall}=W_\pi=1$, in entries 1919 and 1922.
Only distinct pairs enter. A scalar or pionic wall with its own
overlap would change these kernels and their derivatives.

## Transition and transverse projection

Set $R=1$ inside the integrals. Use
$x_\mp=x\pm d\,\hat z/2$, $n_\mp=x_\mp/|x_\mp|$, with the same bra
and ket ordering for **both** quarks. Write
$u_\mp=f(|x_\mp|)n_\mp$, $g_\mp=g(|x_\mp|)$ for the lower and upper
radial functions of each flavor. Suppress the common lens indicator
and $1/(4\pi N)$ in each bilinear. Pauli multiplication gives

\[
\begin{aligned}
 \rho &= a+i b\cdot\sigma,&
 a &= g_- g_+ + u_-\cdot u_+,& b&=u_-\times u_+,\\
 j &= i h-v\times\sigma,&
 h &= g_-u_+-g_+u_-,& v&=g_-u_++g_+u_- .
\end{aligned}
\]

The Coulomb-gauge kernel for $z=x-y$ is
$D_{ij}=\delta_{ij}/|z|-\partial_i\partial_j |z|/2$.
Thus the integrated current contraction equals a Coulomb product plus
half the product of the divergences against $|z|$, by two integrations
by parts. The free, equal-energy Dirac equations make the interior
divergences zero. Differentiation of the lens indicator leaves surface
distributions. Let $h_n=n\cdot h$ and $v_n=n\times v$ on either
bounding cap, with its outward normal and surface delta included.
After averaging over the direction of the translation, define
$[p,q]_\nu=\int d^3x\,d^3y\,p(x)\cdot q(y)|x-y|^\nu$.
The coefficients of $1$ and $\sigma_1\cdot\sigma_2$ are

\[
\begin{aligned}
 T_0 &= [a_1,a_2]_{-1}+[h_1,h_2]_{-1}+\tfrac12[h_{n1},h_{n2}]_1,\\
 T_\sigma &=-\tfrac13\left([b_1,b_2]_{-1}
       +2[v_1,v_2]_{-1}+\tfrac12[v_{n1},v_{n2}]_1\right).
\end{aligned}
\]

The two factors of $i$ produce the positive $h$ and negative $b$
contributions. Conjugating the second transition changes the projected
pair $(C_0,C_\sigma)$ to $(1.27665,-0.15365)$. Dropping the cap
distributions gives $(1.87158,-0.16435)$.

## Independent GPU quadrature

The six-dimensional integral uses the addition theorem around the
lens midpoint. For $t=r_</r_>$ the Legendre coefficients of
$|x-y|^{-1}$ and $|x-y|$ are respectively

\[
 \frac{t^l}{r_>},\qquad
 r_>t^l\left(\frac{t^2}{2l+3}-\frac1{2l-1}\right).
\]

For scalar and axial components the angular factor for each leg is
$P_l(\mu)$, $\mu=\cos\theta$. For cylindrical transverse or azimuthal
components it is $\sqrt{1-\mu^2}P_l'(\mu)/\sqrt{l(l+1)}$ for $l>0$.
All other azimuthal modes vanish. The CUDA kernel computes these
moments including parity on
$|\mu|\le\min(1,(1-d^2/4-r^2)/(rd))$. On a cap the surface delta
contributes $2/(rd)$ evaluated at the angular edge. Split the radial
domain at $1-d/2$ and integrate both triangles separated by $r'=r$.
This avoids sampling the original diagonal singularity. The outer
measure $d^2\,dd$ is split at $d=1$.

At $d=0$ the independently integrated radial controls, using
$A=(g^2+f^2)/N,\ V=2gf/N$, are
\[
 J=2\int_0^1 r A(r)\int_0^r s^2 A(s)\,ds\,dr,\qquad
 K=\frac49\int_0^1 V(r)\int_0^r s^3 V(s)\,ds\,dr.
\]
The GPU returns $(J,-K)=(1.2798059753,-0.1355810496)$ within
$8\times10^{-15}$ of the radial values at the mean mass. The
$10^{-8}$ test runs for all five sampled masses. The projected
denominator is $0.03964147272323$ and the monopole overlap is checked
against the separate cylindrical lens rule at every separation.

| Radial order | Separation order per half | Multipoles | $C_0$ | $C_\sigma$ |
|---:|---:|---:|---:|---:|
| 28 | 14 | 40 | 1.743421710 | −0.162604481 |
| 36 | 18 | 40 | 1.743421714 | −0.162604481 |
| 36 | 18 | 64 | 1.743422100 | −0.162604709 |

The polar order is half the multipole count plus ten. The final
angular refinement moves the OGE energy by 0.000084 MeV and its
isovector scalar response by $2.7\times10^{-8}$. These changes estimate
resolution sensitivity. They do not bound model error.

## Common quotient and mass derivatives

For active flavors $i,j$ and spectator $k$ use
\[
 C_{ij;k}=\frac{\int d^2\,dd\,O_k T_{ij}}
                 {\int d^2\,dd\,O_i O_j O_k}
\]
for each of the two spin structures. At equal masses the nucleon spin
sum is $-3$, the delta sum $+3$. Restoring units with $u=\hbar c/R$ gives

\[
 E_N=-2\alpha_s u(C_0-C_\sigma),\quad
 E_\Delta-E_N=-4\alpha_s u C_\sigma,\quad
 \Delta_{\rm EM}=-\alpha u(C_0+C_\sigma)/3 .
\]

The resulting values are −259.3330, +44.2478 and −0.84308 MeV. The
nucleon magnetic term is exactly **minus half** the hyperfine gap.
For the mixed $aab$ state use $C_{aa;b}^0+C_{aa;b}^\sigma$ and twice
$C_{ab;a}^0-2C_{ab;a}^\sigma$ with the corresponding charge products.
A separate finite $udd-uud$ evaluation gives −0.84260 MeV for EM and
−0.05031 MeV for the strong pair difference.

For $\mu=m/u$ let $A$ now denote the derivative of $C$ with respect
to **one** active mass parameter and $S$ the spectator derivative.
Each includes the quotient term $-C\int d^2\,dd\,O^2 O'/\int d^2\,dd\,O^3$.
The active numerator derivative is half the equal-pair derivative,
including the mass dependence of all transition currents. The spectator
numerator derivative uses $O'T$. The common derivative is $2A+S$.
At fixed mean mass the like pair contributes $2A-S$ and each unlike
pair contributes $S$ to the neutron minus proton derivative. Thus
\[
 g_S^{\rm OGE}=-\frac{2\alpha_s}{3}
 \left[2(A_0+A_\sigma)+S_0-5S_\sigma\right].
\]
Centered differences at the physical half-splitting and half that
step, followed by Richardson cancellation, give −0.0195612, compared
with −0.0254789 before projection. Freezing overlap derivatives gives
−0.0588922 and dropping only the denominator derivative gives
−0.0909005. At fixed $\alpha_s$ and mean mass the radius derivative
of the OGE contribution is +288.14 MeV/fm. This bare response excludes
wall, cloud, self-energy and contact contributions.
