# Two-source cranking of the regulated determinant

This is a separate response test on both constrained bag branches. Keep
the angle-only finite subtraction in the static energy, hold it independent
of external sources and apply the **same sources to the MIT reference**.
This specifies a regulator prescription for response. A more general
boundary action could contain additional source-dependent counterterms.

## Second variation

Let \(u=\hbar c/R\), \(e_i=E_i/u\), \(L=775\,{\rm MeV}/u\).
Perturb the one-body Hamiltonian by
\(-\Omega\tau_3/2-d\beta\tau_3/2\). Differentiating the proper-time
energy per color gives
\[
 w_i=-\tfrac12\operatorname{sgn}(e_i)\operatorname{erfc}(|e_i|/L)
       +n_i ,
\]
where the occupation is one only for the added positive flowing level
and always zero in the MIT reference. The negative Hessian with respect
to the angular velocity and a second source is
\[
 \mathcal I_X=\frac{3}{4u}\sum_{ij}
 \frac{w_i-w_j}{e_j-e_i}
 (\tau_3)_{ij}(X\tau_3)_{ji}.
\]
Use \(X=1,\beta,\Phi\) for inertia, scalar mixing and the isovector
density integrated against the core Coulomb potential. All ordered
pairs occur. The equal-energy kernel is
\(-\exp[-(e_i/L)^2]/(L\sqrt\pi)\), including diagonal terms. At zero
angle \([H,\tau_3]=0\), so the complete MIT inertia equals
\(-3\operatorname{Tr}\exp[-(H/775)^2]/(4uL\sqrt\pi)\). The independent
root trace checks the degeneracy count and the contact term.
The unsubtracted result in `omit_MIT` exhibits a sign reversal in
the interior susceptibility.

## Angular reduction

Use \(((l,1/2)j,1/2)K M\) spin-isospin harmonics.
The two upper channels have \(j=K\pm1/2\) where allowed. The two
parity sectors have \(l=K\) and \(l=2j-K\). The lower harmonic is
\(i\sigma_r\) times the upper. The regular radial pair is
\(j_l(px),s p j_{l+s}(px)/(e+\mu)\) with \(s=2(j-l)\).
In this basis
\[
 \sigma_r\tau_r=\tfrac12[\sigma\cdot\tau+
  \sigma_r(\sigma\cdot\tau)\sigma_r]=1-2aa^T ,
\]
where \(a\) is the spin-isospin singlet overlap in the \(l=K\) sector.
The boundary singular vector of each independent spectral root fixes
the mixing. The calculation checks both its residual and the full
radial overlap matrix. For a fixed \(j\), the angular matrix element is
\[
 \sum_{s=\pm1} s\,
 \langle j,M-s/2;1/2,s/2|K M\rangle
 \langle j,M-s/2;1/2,s/2|K' M\rangle .
\]
Only equal parity and \(K'=K,K\pm1\) contribute. The Gram sum over
\(M\) retains interference between channels. Blocks in the receipt
are labeled by the larger grand spin. The flowing-line subset
independently reproduces the inhomogeneous resolvent calculation.

## Transfer back into the constrained state

The subtracted response replaces \(b I_q,b C_q\) and the corresponding
weighted Coulomb integral in the collective action of [bag.md](bag.md).
Use \(\Phi(x)=\int\rho(x')/\max(x,x')\,dx'\) from the same core profile
for the physical and reference traces. The core isoscalar distribution,
distinct-pair convention, spin dipole closure, static OGE model and
PCAC prescription are unchanged. The electric term now uses the sea
polarization density in the isovector channel. This study does not
vary the determinant with a transverse magnetic or axial background.

The reported triples are inertia, scalar mixing and Coulomb-weighted
response, all in inverse MeV. The two resolutions use
\((K_{\max},|e|_{\max},N_{\rm Gauss},\Delta e)=(7,64,96,0.19)\)
and \((9,144,192,0.11)\). Although the heat weights decay exponentially,
a pair with just one high-energy member can contribute an algebraic
tail. We test the change in the summed response under refinement,
without assigning an exponential truncation error to this mixed tail.

On the raw constrained profile the new interior inertia is
\(+5.44731\times10^{-5}\) and the mixed response
\(-5.45621\times10^{-5}\). At fixed radius the previous angular
extremum now has a residual torque of 17.15 MeV. The initial
\(g_A\) therefore still presumes torque balance. The unbalanced value
includes the defect. We re-minimize in the original basin, checking
the angular derivative at both points by symmetric differences with
step 0.0002. The search and torque checks use the first resolution.
The mass and transferred currents at the new angle use the second,
with an independent mass difference check below 0.001 MeV.

The resulting raw profile at \(R=0.3\) fm has
\(\theta=1.79182\), \(M_N=1389.006\) MeV,
\(g_A=0.68891\), \(g_S=-0.01602\), and
\(\Delta_{np}=-1.10872\) MeV. The angular residual drops below
0.001 MeV but the one-sided radial slope remains positive at about
1301 MeV/fm. Full sea cranking in this regulator changes the sign
of the interior inertia and leaves the simultaneous baryon and
weak target unresolved.
