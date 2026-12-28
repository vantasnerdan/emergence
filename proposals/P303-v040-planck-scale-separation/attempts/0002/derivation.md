# P303 · Which parts of the locked vacuum survive a portal?

[Oracle](verify_p303_v2.py) · [Results](results.json) · [Lean](../../../../formal/Emergence/PlanckScaleSeparation.lean) · [Free solution](../0001/derivation.md)

**Result.** A projected four-dimensional partner sector preserves the static Planck coefficient, swap energy, pressure and Hessian for every constant Higgs background with a positive mass matrix. A varying Higgs violates the cancellation. Closing just one physical Higgs propagator gives a positive term proportional to \(c^2\) in a finite Euclidean momentum band. It exceeds the matched swap energy there for \(|c|>3.09\times10^{-12}\) using a conservative bound. This tests the proposed symmetry. The renormalized cosmological constant also depends on independent local terms.

The oracle reruns all of [0001](../0001/verify_p303.py) and extends its receipt. The Stage 2 probes, Stage 3 masses and Stage 5 gravitational coupling are unchanged at static Gaussian order. It reads only the historical 0001 receipts of P305 and P306 for the reference Higgs projection, mediator parameters and unpaired control. No relic abundance or fitted portal coupling selects the vacuum. The `transfer` object passed to P306 is still
\[
 D_*=5.929225\times10^{36}\ {\rm GeV}^2,\quad L_\chi=2.0815803537956845,\quad
 V_{\rm swap}=2.52658981728\times10^{-47}\ {\rm GeV}^4 .
\]
These are calibrated parameters of the original branch. The new `partners` object specifies how many states to populate.

## A probe action for all four lengths

Take \(\xi=(S,Y,d,L_\chi)\), \(q=E\xi=(S,-S,Y,Y+d,L_\chi/2,-L_\chi/2)\). The first four positions are proper cigar coordinates. For the last two use the optical coordinate \(z(s)=\int_0^s ds'/a(s')\). Write \(G=1\) in the former chart, \(G=a^2\) in the latter. With mostly positive metric, a probe of induced metric \(a^2g_{\mu\nu}+G\partial_\mu q\partial_\nu q/U^2\) and an equal charge coupling to a prescribed four-form potential \(a^4\,{\rm vol}_g\) has Lagrangian per unit metric volume
\[
 -T_i a_i^4\left[\sqrt{1+\frac{G_i}{U^2a_i^2}(\partial q_i)^2}-1\right].
\]
This is a probe prescription with a fixed background potential. It includes neither a dynamical bulk flux sector nor its stress or junction conditions. The static energy and its first two derivatives vanish for every position. For timelike motion the factor \(1-\sqrt{1-t}=t/(1+\sqrt{1-t})\) retains a positive kinetic coefficient. Expanding gives
\[
 K=E^T{\rm diag}(T_i a_i^2 G_i/U^2)E,\qquad
 T_i=\frac{D_*U^2}{a_{i*}^2G_{i*}} .
\]
The six constant tensions are **matched** at the reference geometry. The resulting \(K/D_*=E^TE\) reproduces the four generalized eigenmasses of 0001 to relative \(4\times10^{-12}\), including the Einstein-frame rank-one update. Transport stiffness, interior dynamics and material slopes retain the assumptions of 0001. The probe action does not derive charge equality. Reducing only the outer charge by 1% gives a positive \(d\)-derivative \(0.04\,T a^4\tanh(5(Y+d)/2)\), \(3.50\times10^{54}\) times \(C_{dd}\) in dimensionless length coordinates. The local small-displacement estimate then fails.

## Preserve the swapped package before adding a portal

P293 moves one conformal scalar out of RR. Its ground state at \(m=bU=10.36274494\) GeV therefore has three real conformal scalars \(X\) and one neutral Dirac fermion. In P292 units the flat and curvature weights \((a_0,C_R)\) of a real scalar are \((1,1-6\xi_R)\), of a Majorana fermion \((-2,1)\). Thus the original ground weight is \((-1,2)\). **Erasing this weight would destroy the swap.**

Split the neutral Dirac into two Majoranas, assuming no conserved Dirac number. Add two more Majoranas, a triplet \(Y_s\) of real scalars and a real spectator. Organize the resulting ground fields as follows, all at mass \(m\) before coupling to the mediator.

| Sector | Fields | \((a_0,C_R)\) |
|---|---|---|
| Each of three active components | \(X\) with \(\xi_R=1/6\), \(Y_s\) with \(\xi_R=1/3\), one Majorana | \((0,0)\) |
| Spectators | One minimal real scalar and one Majorana | \((-1,2)\) |

This preserves both original heat coefficients at every proper time. Replacing \(Y_s\) by a conformal scalar instead gives \((0,1)\) per active component. All higher modes and the other boundary sectors are left alone. This construction uses the normalized constant profile \(L_\chi^{-1/2}\int dz\,\chi(z)\) and corresponding ground-state fermion fields. It is local in four spacetime dimensions, nonlocal along the interval. It assumes access to the four-dimensional neutral ground modes. A point interaction on a five-dimensional boundary would also populate other modes.

## Match the whole mass matrix

For each active component add one mediator copy of the same field content and curvature couplings. Use the [P306 potential](../../../P306-v040-weak-completion-dm-relic/attempts/0001/derivation.md) with \(M_s=20\) TeV, \(r=1,\ c_0=2c,\ u^2=2\sum_a H_a^\dagger H_a,\ h_b=e^{-bL_\chi/2}\). Both real scalar pairs have squared mass matrix
\[
 A=m^2 I+ M_s^2 \begin{pmatrix}1&-1\\-1&1\end{pmatrix}
       +c h_b u^2\begin{pmatrix}0&0\\0&1\end{pmatrix}.
\]
Use the real positive Majorana mass
\[
 W=\sqrt A=\frac{A+\sqrt{\det A}\,I}{\sqrt{{\rm tr}A+2\sqrt{\det A}}}.
\]
Cayley–Hamilton gives \(W^2=A\) throughout the positive domain. For frozen backgrounds these are free chiral multiplets with canonical kinetic terms, complex scalars \((X+iY_s,Z+iZ')/\sqrt2\) and quadratic superpotential \(\Phi^T W\Phi/2\). The equal masses follow from that flat-space symmetry. The curvature coefficients are separately chosen. The real, nonholomorphic \(H^\dagger H\) dependence is a background parameter in this argument. There is no dynamical supersymmetry of the Higgs bath.

Each eigenvalue has two real scalar and two fermion degrees of freedom with opposite determinant signs and zero combined curvature weight. This cancels the static determinant pointwise in Euclidean momentum, including the heavy eigenvalue. All constant-background derivatives cancel, including the off-diagonal Hessian elements. The verifier checks \(W^2\) and separately evaluates both spectra. It takes all derivatives through order two in \(L_\chi,u\) at four backgrounds and two scales at 110-digit working precision. Each absolute residual times \(v^{n_u}/V_{\rm swap}\) is below \(10^{-36}\). Higher curvature and field derivative terms are outside this identity.

For a single unpaired real triplet use the finite difference from \(c=0\) of \(3t^2[\ln(t/\mu^2)-3/2]/(64\pi^2)\) at squared mass \(t\). At \(c=1,\mu=m,u=v\) the light contribution is \(-1.42\times10^{-7}\) and the heavy contribution \(+15.686\) in GeV⁴. The log-scale derivative is \(-2.1163\) GeV⁴, checked against the trace of \(A^2-A_0^2\). These are scheme-specific threshold sensitivities. Freezing the fermion matrix at the matched point keeps the value there but leaves \(\partial_{L_\chi}V/V_{\rm swap}=-1.557\times10^{49}\). A relative detuning of the fermion portal of \(8.05\times10^{-49}\) at unity costs one swap energy to first order in this prescription.

## What P306 must populate

At zero portal the light mode is \((1,1)/\sqrt2\). Its squared mass becomes \(m^2+c h_b u^2/2+O((c h_b u^2)^2/M_s^2)\). At \(u=v\), the leading light Majorana mass shift is \(6.71870\times10^{-9} c\) GeV. For a radial mode with projection \(r_h\) on the VEV direction, the scalar vertex is \(g=c h_b v r_h\) and the Majorana vertex is \(g/(2m)\). The spin sum gives \(2(s-4m^2)\) times the squared Majorana vertex. The identical-particle factors are the same. At fixed invariant mass \(s>4m^2\) the ratio to production of one real triplet is therefore
\[
 2+\frac{2(s-4m^2)}{(2m)^2}=\frac{s}{2m^2}.
\]
The result applies to a single insertion of the same scalar source, including its contact channel. At 125.25 GeV the enhancement is 73.04254. For scattering it must remain inside the thermal integral. The receipt specifies **two real triplets and one Majorana triplet**, with a corresponding heavy sector. The common reflection forbids single-particle decay to the bath. The model gives spectators no portal. Initial spectator populations, gravitational production and heavy decays need their own abundance accounting if present. The old single-triplet normalization only enters a mutation test of its vacuum shift.

## Dynamical obstruction and a finite momentum test

Let \(A_0=-\partial^2+W(x)^2\) now denote the common differential operator. For one pair the real Euclidean effective action in flat space is
\[
 \Gamma={\rm Tr}\log A_0-\tfrac14 {\rm Tr}_{\rm spin}\log(A_0-\gamma_\mu\partial_\mu W)
        =-\tfrac14{\rm Tr}_{\rm spin}\log(1-K),\quad
 K=A_0^{-1/2}(\gamma_\mu\partial_\mu W)A_0^{-1/2}.
\]
The first trace counts both real bosons, and the second takes the modulus of the Majorana Pfaffian using \(D_F^\dagger D_F\), \(D_F=\gamma_\mu\partial_\mu+W\). Work in finite volume with smooth backgrounds and a symmetric finite-mode projection of the second-order operators. The real symmetric \(W\) has a strictly positive lower bound. Thus \(D_F,D_F^\dagger\) have no kernel by taking the real part of their quadratic forms. Both \(A_0\pm\gamma_\mu\partial_\mu W\) are strictly positive, also on compression. The Hermitian \(K\) anticommutes with \(\gamma_5\), so eigenvalues pair as \(\pm\kappa\) with \(|\kappa|<1\). Each nonzero pair gives \(-\log(1-\kappa^2)/4>0\). This is a statement about regulated determinants. Local counterterms can change the renormalized answer.

The single insertion vanishes. At quadratic order \({\rm Tr}_{\rm spin} K^2/8\) has a positive kernel, including the squares of off-diagonal mass derivatives. This already includes the cancellation of nonderivative seagulls. With the free propagators at \(c=0\), the light diagonal entry is \(\delta W=(g/2m)h\). Closing one radial Higgs line gives the **two-loop** term
\[
 \Delta V_B=\frac32\left(\frac{c h_b v r_h}{2m}\right)^2
 \int_{m\le |k|\le 2m}\frac{d^4 k}{(2\pi)^4}\frac{k^2}{k^2+m_h^2}
 \int_{|p|\le m}\frac{d^4 p}{(2\pi)^4}
 \frac{1}{(p^2+m^2)((p+k)^2+m^2)} .
\]
The triplet gives three copies, and the spin trace gives four. This term selects a domain with \(|p+k|\le3m\) inside the larger regulated diagram. Other entries at this order in a positive free Higgs covariance add nonnegative squares. The finite subtracted bubble supplies an independent test that the unintegrated response is momentum dependent,
\[
 B(0)-B(k)=\frac1{16\pi^2}\int_0^1
 \log[1+x(1-x)k^2/m^2]\,dx .
\]
At \(k^2=m^2\) this is \(0.00096283434\). A local kinetic subtraction cannot remove the entire logarithmic shape.

The angular mean of \(1/(a+d\cos\theta)\) on the unit three-sphere is \(2/(a+\sqrt{a^2-d^2})\) with \(a=p^2+k^2+m^2,\ d=2pk\). Direct angular quadrature agrees. For an analytic floor bound the two denominators above by \(2m^2,10m^2\) and the Higgs factor below by \(m^2/(m^2+m_h^2)\). The ball and shell measures are \(m^4/(32\pi^2)\) and 15 times that. With the **P305/0001 reference** \(v=245.354897\) GeV, \(r_h=0.999543446002,\ m_h=125.25\) GeV this gives
\[
 \frac{\Delta V_B}{c^2}=2.1976120\times10^{-23}\ {\rm GeV}^4
 \quad\ge\quad 2.6498894\times10^{-24}\ {\rm GeV}^4 .
\]
For another transfer use `dynamic_cost(report, p305_transfer)`. At fixed mass and total VEV both numbers scale as the squared radial projection. The floor alone requires \(|c|\le 3.08783\times10^{-12}\) if this band may cost at most the swap energy with no compensating terms. This is a conditional naturalness test, **not** an observational bound on \(c\).

At fixed Jordan masses and mixing the term varies as \(e^{-bL_\chi}\). Its derivative per \(c^2\) is \(-5.51082\times10^{-22}\) GeV⁴. Converting to the Einstein frame gives
\[
 \delta\xi_B=-C^{-1}\left(-b e_{L_\chi}-2\nabla\ln D\right)\Delta V_B .
\]
The largest absolute shift is \(9.64\times10^{-41}c^2\), even though the energy is \(8.70\times10^{23}c^2\) swap units. Stiff locks keep positions close while leaving a large vacuum threshold. This separates mechanical stability from radiative stability.

The [Lean module](../../../../formal/Emergence/PlanckScaleSeparation.lean) proves the curvature solution, inclusive rate identity given the spin sum, strict sign of each nonzero determinant pair and pointwise shell floor. The spectral representation, field content, numerical integrations and choice of matching prescription are independent inputs to those proofs. The static extension fails as a self-contained protection mechanism once the Higgs propagates. A theory specifying extra interactions or finite vacuum matching could change the total energy. No such compensating term has been fitted here.
