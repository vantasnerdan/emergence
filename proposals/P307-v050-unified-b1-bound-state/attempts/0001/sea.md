# Interior determinant and sea subtraction

Take the spatial gamma convention in [the wall calculation](bag.md).
Define $x=ER/(\hbar c)$, $M=mR/(\hbar c)$, $d=x+M$, $p^2=x^2-M^2$,
$c=\cos\theta$, $s=\sin\theta$. The positive MIT branch must move
downward. This condition fixes the relative sign of the normal and the
pion angle. Reversing just the angle changes the spectral flow.
For $K=0$ the boundary determinant reduces to
$(x-M)j_1(p)/(p j_0(p))=\tan(\pi/4-\theta/2)$. The code evaluates the
cross-multiplied entire functions through imaginary momentum.
The massless root starts at 2.04278694 and crosses with slope −3/2.
With positive mass the root at $\pi/2$ is $x=M$. The zero moves to

$$
\theta_c=\pi/2+2\arctan(\coth M-1/M).
$$

For grand spin $K\ge1$ take the two channels of upper orbital $l=K$
and $j=K\pm1/2$. Set $u=j_K(p)$, $\nu=K+1/2$, $v=p j_K'(p)+u/2$.
The two lower amplitudes with $i\sigma\cdot n$ factored out are
$(\pm\nu u-v)/d$. The involution
$T=\sigma\cdot n\,\tau\cdot n$ has diagonal $(-1,1)/(2K+1)$.
The condition $cf=(1+sT)g$ gives the regular secular expression

$$
c[v^2+(d^2-\nu^2)u^2]+d(2uv-su^2)=0.
$$

Use the continuous determinant at $c=0$ and remove kinematic zero
factors at threshold. The opposite parity follows by reflecting $x$
and $\theta$ together. Define
$b=d+\operatorname{sgn}(d)\sqrt{(sd+c/2)^2+c^2 K(K+1)}$.
The two factors $cv+bu$ and $bv+[c(d^2-\nu^2)-sd]u$ multiply to $b$
times the determinant. Bracket them separately to resolve near-doublets.
Count both energy signs with degeneracy $2K+1$ once per color.
See also the [grand-spin treatment](https://arxiv.org/abs/hep-ph/0606001).

## High modes and errors

For $|x|\le K/2$ the continued fraction
$w_K=pj_{K+1}/j_K=p^2/(2K+3-w_{K+1})$ gives
$|w_K|\le |p^2|/(K+1)$ by backward induction. Dividing the determinant
by $u^2 d$ gives
$c[d-(2\nu-w_K)w_K/d]+2\nu-2w_K-s$.
For real $p$ the ratio $(2\nu-w_K)/(2K+3-w_{K+1})$ lies between 0
and 2. The bracket then has magnitude at most $|x|+M$. For imaginary
$p$ it is at most $3M$ by the same ratio. The remaining term is at
least $3K/2$ for the masses here ($M<.018$). Thus the finite
$|x|<X$ search need only include $K<2X$.

A loose per-color count bound is $N(t)\le32(1+t)(2t+3)^2$.
In each parity compare the regular radial extension with vanishing
upper components. Each free orbital has Bessel zeros spaced by at
least $\pi$, two energy signs and at most one threshold state.
Changing the regular endpoint data changes the resolvent by rank at
most two per parity, hence the count in a gap-bounded interval by at
most four. Summing the two channels and parities and the magnetic
multiplicities gives the stated overestimate. Integrating the
count bound against the Gaussian derivative gives a tail below
$64(1+X)(2X+3)^2 e^{-(X/L)^2}$ for $X/L\ge6$.
This estimate applies to the uncontinued heat traces. Root isolation,
extrapolation and the mixed two-insertion response have separate errors.

## Charge and energy

Remove the single flowing level from the signed Gaussian sum.
Fit the constant term against inverse dimensionless cutoff for
$L=8,\ldots,23$ with orders 4, 5 and 6. Reinsert the signed level
in $\eta$ and add one occupied valence unit before the crossing.
Exactly at zero omit it from $\eta$ and add half a unit. This gives
$B_{\rm in}=n_{\rm val}-\eta/2$ with color canceled by quark charge.
Independently integrate the exterior winding
$(\theta-\sin(2\theta)/2)/\pi$. The continuation is numerical.
With $X=164$ the largest heat tail bound is $9.61\,10^{-14}$.
The net-charge tests require errors below $10^{-4}$ across the
crossing and at the selected walls. Keeping the valence occupied
after the crossing gives nearly two baryons.

Integrating the proper-time trace from $1/\Lambda^2$ to infinity gives
per signed root the energy
$3[\Lambda e^{-E^2/\Lambda^2}/\sqrt\pi-|E|\operatorname{erfc}(|E|/\Lambda)]/2$.
Subtract the MIT trace at the same radius. Keep $\Lambda=775$ MeV
finite. Adding $3\max(E,0)$ cancels the crossing cusp. Interpolate the
smooth remainder on an 11 × 29 quintic grid and restore the exact cusp.
Independent sample errors are below .008 MeV. The energy search uses
$X=32$ with a finer $X=40$ check.

MIT subtraction still allows finite wall terms
([example](https://arxiv.org/abs/hep-ph/9507347)). The alternate prescription
subtracts the value at $\pi$ and the quadratic Taylor coefficient there
times $\sin^2\theta$ at each radius. At 0.6 fm and $\pi/2$ the two
energies are 557.986 and 343.986 MeV. Neither prescription removes
all cutoff dependence. The first-order isovector response uses the
isospin-symmetric mass point with the transferred splitting as source.
