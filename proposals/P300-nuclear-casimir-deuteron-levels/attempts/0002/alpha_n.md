# Why the fifth nucleon does not bind in the occupied-core model

[Hamiltonian and bounds](alpha_n.py) · [Core calculation](omega.md) · [Replay](verify_p300_v2.py) · [Numerical evidence](results.json)

**Result.** The lowest accessible energy is the alpha plus nucleon continuum threshold. There is no bound fifth nucleon on either P300 branch in the inert-core model below. The mechanism is testable. Removing the orthogonality constraint produces an s-wave bound state on both branches. A 50% increase in scalar attraction binds even a Pauli-allowed p wave.

The classical shell calculation has a different verdict. Even after [angular exchange and radial relaxation](omega.md), its degree-five trial field lies below the classical 4+1 energy. Comparing energy per baryon cannot establish a gap. We use the row 16 quantum nuclear Hamiltonian for the relative motion and the row 17 degree-four field for the core density. The threshold is defined within this Hamiltonian. Adding a kinetic correction to the classical separation energy would double-count interactions and mix energy scales.

## Assumptions and inputs

Use the spin and isospin saturated alpha core and a single relative coordinate. Assign its four spin-isospin species the same occupied spatial orbital. For normalized radial probability $p(s)ds$, the reduced orbital is $u_c=\sqrt p$. The external nucleon must be orthogonal to this orbital in the s wave. Higher partial waves are automatically orthogonal. This is the inert-core orthogonality condition, a model of Pauli exclusion. It omits core excitations, nonlocal exchange beyond the projection, and coupling to other compact quantum configurations. It gives no resonance energy or width. The classical shell and this quantum Hamiltonian do not provide a common variational spectrum.

Use the relaxed cubic profile $F$ from the angular calculation. The probability of a cell is the change across it of

$$
P(s)=1-[F(s)-\sin(2F(s))/2]/\pi .
$$

Use uniform probability **per unit radius** inside each cell. We truncate the core at 8 fm, require discarded normalization below $10^{-7}$, remove roundoff-sized negative weights and renormalize. The two grids give rms radii of about 0.908 and 0.954 fm for P282 and P298. No core radius or coupling was chosen to fit A=5.

The direct pion spin-isospin and tensor terms trace to zero against the saturated core. Fold the row 16 scalar and vector interactions with the four occupants. Use the row 16 deuteron-calibrated $g_s=g_\sigma^2/(4\pi)$ for each branch, $g_v=g_\omega^2/(4\pi)$ and the same 550, 775.26 and 1800 MeV masses and cutoff. In inverse fm, let $m$ denote the exchanged mass and $L$ the cutoff, with $D=(L^2-m^2)/(2L)$. Then

$$
Y_m(d)=\frac{e^{-md}-e^{-Ld}}{d}-D e^{-Ld},\qquad
V(r)=4\hbar c\int p(s)\,\overline{g_v Y_v-g_sY_s}\,ds .
$$

The bar denotes a normalized spherical average over the displacement $d=|\mathbf r-\mathbf s|$. With $H_m(d)=\int_d^\infty tY_m(t)dt$, the angular integral gives $r\overline Y_m=[H_m(|r-s|)-H_m(r+s)]/(2s)$. The code evaluates this primitive in closed form.

## Half-line test

With $C=(\hbar c)^2/(2\mu)$ and $\mu=4M_N/5$ at leading nonrelativistic order, the threshold-subtracted form for reduced waves on $0<r<\infty$ is

$$
E_\ell[u]=C\,T_\ell[u]+\int V |u|^2dr,\quad
T_\ell[u]=\int(|u'|^2+\ell(\ell+1)|u|^2/r^2)dr,\quad u(0)=0.
$$

Write $W=(-V)_+/C$. The kinetic energy inner product has evaluation kernel
$G_\ell(r,s)=r_<^{\ell+1}/[(2\ell+1)r_>^\ell]$. The regular and outer solutions of the zero-energy radial equation join continuously with derivative jump $-1$. Integration by parts thus gives the evaluation identity against any smooth compactly supported wave. The inequality extends by closure.

For $\ell=0$ put $a=G_0 u_c$ and $D_c=\langle u_c,a\rangle$. In the kinetic inner product, $a$ represents the linear functional $u\mapsto\int u_c u$. Subtract its rank-one projection to obtain

$$
G_Q(r,s)=\min(r,s)-a(r)a(s)/D_c .
$$

For $\ell\ge1$, $0\le G_\ell\le G_1$ pointwise. Thus only two kernels need testing. On the interior $[0,R]$ the map $A:u\mapsto\sqrt W u$ from the kinetic space to ordinary square-integrable functions has $AA^*$ kernel $\sqrt W G\sqrt W$. Its Hilbert–Schmidt norm bounds $\|A\|^2$. For the exterior use $|u(r)|^2\le r T_\ell[u]$. Adding the two estimates **on the energy form** gives

$$
\int W|u|^2\le q T_\ell[u],\qquad
q=\left[\int_0^R\!\int_0^R W(r)|G(r,s)|^2 W(s)\,dr ds\right]^{1/2}
+\int_R^\infty rW(r)dr .
$$

If $q<1$, all nonzero allowed waves have strictly positive form. Arbitrarily broad normalized waves supported ever farther from the core approach zero energy. This gives continuum onset at zero without identifying any finite-box eigenvalue as a particle. A nonnegative proton Coulomb interaction preserves exclusion and decays at infinity. This is the A=5 gap in the sense of **absence of a bound isotope**, with no positive gap to scattering states.

## Envelopes and controls

The bounds below are evaluated in floating point for the specified cell densities. They incorporate radial mesh and tail estimates. They are not interval enclosures of the underlying nonlinear field solver.

1. Set $f(t)=tY_m(|t|)$ on the real line. For $t\ge0$, $f''=m^2(e^{-mt}-e^{-Lt})-DL^2t e^{-Lt}$. Its absolute value is below 16 fm$^{-2}$ for both masses. Since $r\overline Y=\frac12\int_{-1}^1 f(r+sx)dx$, the second derivative bounds in $r,s$ are respectively 16 and $16/3$. For cell size $h$, linear interpolation in $r$ and four midpoint panels per core cell in $s$ thus cost at most $4\hbar c(g_s+g_v)[16h^2/8+(16/3)(h/4)^2/24]$ in $rV$. Divide the resulting upper envelope of $(-rV)_+$ by the lower radius of each cell. At the origin use $Y_m\le Y_m(0)=(L-m)^2/(2L)$. Positivity and monotonicity follow by integrating $e^{-td}-(t/L)e^{-Ld}$ over $m\le t\le L$.
2. Evaluate $a$ at each endpoint and use monotonicity to bound its entire cell. The mean of $\min(r,s)$ on a diagonal square is the midpoint minus $h/6$. This gives $D_c$ directly. Bound both signs of $G_Q$ and use the lesser radius upper endpoint and greater radius lower endpoint for $G_1$, with the ratio capped at one.
3. Beyond $R>8$ fm discard vector repulsion and use $Y_s(d)\le e^{-m_s d}/d$, $d\ge r-s$. The trace tail is at most $4\hbar c g_s R/[C m_s(R-8)]$ times the mass-weighted sum of $e^{-m_s(R-s_{\rm hi})}$. It is below $3\times10^{-9}$ in all runs.
4. For the binding controls take $u=r^{\ell+1}e^{-br}$ with $b=0.95$ and $1.6$ inverse fm for s and p. The kinetic expectation is $Cb^2$. Integrate $r^{2\ell+1}e^{-2br}$ exactly per cell by incomplete gamma functions against an upper bound for $rV$. In the exterior retain only an upper bound for vector repulsion. Negative variational energy suffices to establish binding.

| Core | Cells in core solve | h, R (fm) | Projected s, q upper | All higher, q upper | Unprojected s, MeV upper | 1.5× scalar p, MeV upper |
|---|---:|---|---:|---:|---:|---:|
| P282 | 3000 | 0.010, 10 | 0.769 | 0.867 | −26.61 | −50.48 |
| P282 | 6000 | 0.008, 12 | 0.716 | 0.849 | −28.13 | −52.22 |
| P298 | 3000 | 0.010, 10 | 0.515 | 0.497 | −0.49 | −15.41 |
| P298 | 6000 | 0.008, 12 | 0.466 | 0.480 | −1.95 | −17.06 |

All entries are rounded toward larger values. The largest fine-grid bound leaves over 15% of the kinetic form. Lean proves the finite matrix contraction and the final energy implication in `cell_kernel_contracts` and `alpha_n_positive_energy`. The half-line reduction is analytic and [the numerical gates](alpha_n.py) enforce both control reversals on both meshes.
