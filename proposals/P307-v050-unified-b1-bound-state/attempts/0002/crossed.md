# Quark–pion electromagnetic exchange

Use the projected one-pion amplitudes $F_B(k)$ from the pole solve, with
$k$ in units of $1/L$ and $B=N,\Delta$. The common phase cancels.
The double integral has measure $k^2dk\,k'^2dk'\,dc/(8\pi^4)$ for
$c=\hat k'\cdot\hat k$ and prefactor $4\pi\alpha/L$. There is one
quark–pion cross term since the two orderings cancel the factor $1/2$
in the electromagnetic energy. Define $q=k'-k$, $p=k'+k$ as vectors,
$P=|p|$, $p_T=p-q(q\cdot p)/q^2$,
$w=\sqrt{k^2+(m_\pi L)^2}$ and likewise $w'$. The pion current is
$Q_\pi(w+w',p)/(2\sqrt{ww'})$. The Fourier convention for the struck
quark is $e^{-iq\cdot x}$ with bra centered at $-D/2$. For
$n=1+3t^2/2$ its charge and spatial kernels, after removing
$e^{-(q^2+D^2)/4}/n$ and the quark charge, are

$$
n-t^2(D^2+q^2)/4-t^2\sigma\cdot(q\times D)/2,
\qquad it(-D+q\times\sigma).
$$

The relative-center phase $e^{-ip\cdot D/2}$ averages to
$j_0(PD/2)$. The first moment is $-i D j_1(PD/2)p/P$.
Integrate the three functions $j_0$, $D^2 j_0$, $D j_1/P$ over
$D^2dD\ W O^2 e^{-D^2/4}/n$ to obtain $A,B,H$ respectively.
The two powers of $O$ are spectators. At fixed $k',k$ contract the
matrices `charge_cross` and `magnetic_cross` with $F(k')^T$ and $F(k)$
to obtain $C,S$. Their spin and angular definitions respectively remove
$c$ and $1-c^2$ from the matrix elements of $Q_B Q_\pi$ and
$i Q_\pi\sum_i Q_i\sigma_i\cdot(\hat k'\times\hat k)$.
The neutron minus proton integrand after removing the measure and
prefactor above is

$$
\frac{e^{-q^2/4}}{2q^2\sqrt{ww'}}\left\{
(w+w')\left[c C\{(n-t^2 q^2/4)A-t^2 B/4\}
+t^2 kk'(1-c^2) S H\right]
+t c C |p_T|^2 H+2t kk'(1-c^2) S A\right\}.
$$

This is the instantaneous Coulomb-gauge kernel. The scalar wall carries
no charge. One-body self energies are assigned to the matched masses.
Within this truncation a local two-photon charged-pion seagull is even
under charge reversal and cancels in the isospin difference. There is
no second classical pion source. The calculation omits retardation and
higher Fock sectors.

## Singular cell and convergence

By interchange symmetry integrate on $r=\max(k,k')$,
$z=1-\min(k,k')/r$, $y=\sqrt{(1-c)/2}$ and double the result.
The denominator $q^2=r^2[z^2+4(1-z)y^2]$ vanishes at the corner.
Split the unit square into $(z,y)=(u,uv)$ and $(uv,u)$. The Jacobian
$u$ and angular weight $2y$ cancel the singularity. All cells contribute.
For constant unit form factors the resulting integral of $1/q^2$ with
measure $k^2dk\,k'^2dk'\,dc/2$ on the unit ball equals
$\int_0^1 r^3dr\int_0^1 x\log[(1+x)/(1-x)]dx=1/4$.
Dropping a triangle fails this check.

Barycentric interpolation uses the same Legendre nodes as the pole
equation. The 32 and 52 node tensor rules test cross-term convergence at
fixed input. CUDA evaluates the center integrals, with independent CPU
Bessel checks and explicit complex angular quadrature at a noncollinear
transition. The input grid, ansatz and Fock truncation provide separate
sources of uncertainty.
