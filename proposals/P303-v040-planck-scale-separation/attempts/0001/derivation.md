# P303 · A short neutral strip and four movable lengths

[Proposal](../../proposal.yaml) · [Oracle](verify_p303.py) · [Data](results.json) · [Lean](../../../../formal/Emergence/PlanckScaleSeparation.lean)

**Finding.** At free-determinant order a common metric can acquire a large Einstein coefficient on a second probe while the matter scale stays fixed. The numerical example matches the strength of gravity, the dark energy density and an endpoint action separately. It predicts a change of the shadow excitation gap conditional on these choices. It does not solve the radiative cosmological constant problem.

This implements G1–G3 and the review in entry 1800 at a737c4e. The Stage 2 probes share the P282 vacuum background. Stage 3 matter and Stage 4 rest energies source the Stage 5 metric. The [shared inputs](../../../../scripts/frontier_inputs.py) use P290's committed \(U=0.4132469045523141\) GeV, \(M=1.8760213118592342\) and \(S_*=0.4\operatorname{asinh}\sqrt{99999}\). P293/0002 supplies \(b=25.07640064496197\) as a fixed input. Hence \(bU=10.3627449438442\) GeV. No new root for \(b\) is needed.

## G1 · What becomes large

Continue the smooth vacuum cigar past the passive flavor boundary \(a(S_*)=10\), with \(a(s)=\cosh^{2/5}(5s/2)\). Each probe has its own finite support. There is no gravitating cap or change in bulk Ricci curvature in the probe limit. Add one **neutral** high-radius P292 quartet on \([Y,Y+d]\) with \(W_G=0\) coupled to the **same** auxiliary metric. Its paired sectors cancel flat-space energy per eigenvalue and local curvature weights per endpoint. The mixed modes have minimum mass \(\pi U/(2\ell)>0\), where \(\ell=\int_Y^{Y+d}ds/a\). Its transfer product is \(BC=\sinh^2(p\ell)>0\) on positive Euclidean momentum. The neutral RR zero mode survives at the endpoint \(p=0\) and yields an integrable logarithm. If a strictly gapped strip is required, a common shift of the four squared spectra by \((MU)^2\) lifts even that mode. It lowers the saturated coefficient by a fraction \(1.96\times10^{-38}\) from the missing integral over \([0,M\ell]\). Only the ungapped quartet saturates the following flat coefficient.

With \(y=p\ell\) and \(g(y)=\log\coth^2 y=4\sum_{k\ \mathrm{odd}}e^{-2ky}/k\),
\[
 \int_0^\infty 2y g(y)dy=7\zeta(3)/4,
 \quad c^2=7\zeta(3)/(192\pi^2),\qquad
 D=\frac{U^2}{48\pi^2}\left[F_{\rm vis}(S,M)+F_b(L_\chi)\right]+\frac{U^2c^2}{\ell^2}.
\]
Use P293's integrated transfer and actual shadow spectrum. P292's ceiling applies per quartet. The oracle obtains 2.10359958052929 by rescaled quadrature and differentiates the UV term with \(\ell_Y=1/a(Y+d)-1/a(Y)\), \(\ell_d=1/a(Y+d)\). Finite differences check the separate IR and UV derivatives before mixing scales. A dimensionless rescaling of the quadrature does not guarantee a microscopic theory at momenta \(U/\ell\), which exceed the induced Planck mass.

Write \(A'=q\), \(A(0)=0\), \(h(0)=10\), \(h(X)=1\). For any \(w>0\) with finite compliance, minimizing
\[
 \frac{\Lambda^4}{2}\int_0^X w(h'+qh)^2ds
 =\frac{\Lambda^4}{2}\int_0^X w e^{-2A}[(e^A h)']^2ds
\]
makes \(we^{-2A}(e^Ah)'\) constant. Thus the on-shell energy is \(\Lambda^4 R_X^2/2\) with
\(R_X=(e^{A(X)}-10)/\sqrt{\int_0^X e^{2A}/w}\).
Use \(w=1\) and \(A=\log a,\epsilon s,s\) for lengths \(S,Y,d\) respectively. The zeroes give \(S_*\), \(Y=\ln(10)/\epsilon\), \(d=\ln 10\). In the last lock, \(s\) is distance from the strip's inner edge.

* The round choice \(\epsilon=1/20\) yields \(M_{\rm red}=2.31881525\times10^{18}\) GeV, −4.77145% relative to the match.
* Matching \(2.435\times10^{18}\) GeV gives \(\epsilon=0.049946974250011\), \(Y=46.10059222944\), \(\ell=1.13089345337\times10^{-20}\). The sensitivity \(d\ln M_{\rm red}/d\ln\epsilon=-Y\partial_Y\ln D/2=-46.10059\) agrees with direct detuning and \(\ell\simeq 2^{0.4}e^{-Y}(1-e^{-d})\).
* Removing the strip recovers \(0.1201361\) MeV at the original length with a single flat visible quartet ceiling of 11.9340 MeV. Rescaling both original sectors preserves their dimensionless \(Gm_\chi^2=2.96\times10^8\). Moving visible masses up by \(1/\ell\) against the new UV scale would give \(Gm_\chi^2\simeq5635\) for a similarly moved shadow mass.

## G3 · Independent shadow calibration

Move the **entire** gapped P293 quartet to the symmetric optical interval \([-L_\chi/2,L_\chi/2]\). Keep the discrete projector swap. For \(L=\int_{-S}^S ds/a\), lock the fraction with \(R_\chi=L_\chi-\rho L(S)\), also at stiffness \(\Lambda^4\). Both lengths move. In P293 conventions,
\[
 (F_b,J_b)=\int_0^\infty(1,u)g(L_\chi\sqrt{u+b^2})\,du,\quad
 V=U^4J_b/(32\pi^2),\quad J_b'=-(4J_b+2b^2 F_b)/L_\chi<0.
\]
The winding sum agrees with independent quadrature. At matched \(D\), \(Gm_\chi^2=7.20629153\times10^{-37}\), \(H_\Lambda^2=V/(3D)\). Use the P293 comparator \(H_0=1.44\times10^{-42}\) GeV. The KK difference is \(U[\sqrt{b^2+(\pi/2L_\chi)^2}-b]\).

| Fraction | \(V\) [GeV⁴] | \(H_\Lambda\) [GeV] | \(H_\Lambda^{-1}\) [Gpc] | \(\Omega_\Lambda\) | mixed − RR [MeV] |
|---|---|---|---|---|---|
| 1 | 2.46555e−52 | 3.72304e−45 | 1717.66 | 6.68452e−6 | 3.817732 |
| 0.9021085422 | 2.52659e−47 | 1.19181e−42 | 5.36572 | 0.685 input | 4.691044 |

The latter solves \(V=3DH_0^2\Omega_\Lambda\), giving \(L_\chi=2.0815803537956845\). Rounding \(b\) to 25.0764 moves this to 2.08158040532. Setting \(\rho=0.9\) gives 1.28243 times the target energy. The JSON transfer supplies \(D,L_\chi,V\) directly to P306. W3 can replace the charged interval while the P292 neutral package stays on the original slab. An extra uncancelled charged tower would change the action.

## G2 · Stabilization with the swap turned on

At the original length the P293 pressure \(\partial_S\ln(V/D^2)\) is zero to \(2\times10^{-13}\). Adding the UV strip changes it to −10.20614. Fixing \(L_\chi\) independently instead gives \(\partial_S\ln D=-1.24217\times10^{-44}\). These are distinct variations.

Use \(\xi=(S,Y,d,L_\chi)\), \(J_{ij}=\partial_j R_i\), \(C=\Lambda^4J^TJ\), \(g=\nabla\ln D\) and \(D_*=D(\xi_0)\). The four zero residuals give a positive lock Hessian since \(J\) has nonzero diagonal and only one off-diagonal entry, \(-\rho L'(S)\) in the last row. Expanding \(D_*^2(V+\Lambda^4 R^TR/2)/D^2\) gives
\[
 \delta\xi=C^{-1}V(2g-\nabla\ln V)+O((V/\lambda_{\min}(C))^2).
\]
The omitted term is at fixed smooth parameters. The implicit function theorem gives a local branch with positive Hessian for sufficiently weak swap pressure. Without the S lock the tangent \((1,0,0,\rho L')\) costs no quadratic lock energy and its log pressure is −9.22447, driving local expansion. This says nothing about remote vacua.

For a concrete **matched** example choose \(\Lambda=1000v_{\rm EW}=245354.9\) GeV and equal kinetic weights \(D_*\) per end in coordinates \((S,-S,Y,Y+d,L_\chi/2,-L_\chi/2)\). Writing this linear map as \(E\) gives \(K/D_*=E^TE\). Transport fluctuations relative to each instantaneous minimizing profile are taken to have diagonal positive 4D weight \(\Lambda^2\) in comoving coordinates with the proper interval measure. With Dirichlet fluctuations their radial operator is \(-\partial_s^2+q^2-q'\). For constant \(q\) the floor is \(\Lambda^2\pi^2/X^2\) or higher. For \(q=a'/a\), the Dirichlet expression includes a negative well. Here the factorization also supplies a bound: writing \(u=a\,\delta h\) gives \(\int a^{-2}|u'|^2/\int a^{-2}|u|^2\ge\pi^2/(100 S_*^2)>\pi^2/Y^2\). Thus the three interior spectra start at least at 16.72 TeV. The time kinetic prescription and fixed endpoint ratios are assumptions. Any independently movable extra boundary requires its own stabilization test.

The shifts are \((3.21\times10^{-68},1.11\times10^{-64},-1.53\times10^{-69},3.62\times10^{-67})\). The oracle checks the pressure on the shifted solution using 100 digits and nonlinear transport integrals. It retains the local IR gradient, drops relative \(D_{\rm IR}/D\) in the UV derivative and uses the leading winding (next term below \(10^{-90}\) relative). The maximum residual in units of \(V\) is below \(10^{-11}\). The shifts have no effect at reported precision on the transfer.

In Einstein units,
\[
 Z=K/D+3gg^T/2,\qquad Cv_j\simeq Dm_j^2Zv_j,\qquad v_i^TZv_j=\delta_{ij}.
\]
The four masses are 0.13868, 24.56, 34.13 and 35.24 eV. The longest range is 1.423 μm, growing to 1.423 m at \(\Lambda=v_{\rm EW}\). Subtracting \(gg^T\) from \(K/D\) makes its lowest eigenvalue −2.589 while the lowest Einstein eigenvalue is +0.5. Increasing the subtraction to 1.700495 times that rank-one matrix reaches a singular metric and crossing it creates a ghost. The oracle solves the pencil at 112-digit working precision to retain tiny mode components, then independently checks masses and orthogonality in double precision.

## Material charges and force tests

The isolated P294 baseline reproduces \(G_{\chi e}/G_{\rm tensor}=0.97353366\) at zero Jordan kinetic coefficient. For fixed \(U,M\) the normalized P290 Dirac solution obeys \(\partial_S\ln m_e=-2/[a(S)\int(L_e^2+R_e^2)ds/a]=-2.75412394\) with unit initial left amplitude. The verifier checks the stored P294 slope against both its normalization and a centered variation of the Prüfer root. The independent W3 strip instead has zero partial derivative with respect to S when its own parameters are held fixed. A second calculation sets just this slope to zero, keeping the P290 mass as a control.

For a neutral body use \(N=Zm_p+(A-Z)m_n\), \(E=Zm_e\), \(m_A^J=N+E-B\). Here \(Z\) in the mass formula is proton number. The benchmark takes approximate empirical nucleon masses and binding energies per nucleon 0, 8.79, 8.72 and 7.91 MeV for H, Fe-56, Ti-48 and Pt-195, plus the model electron mass. At fixed P282 bulk coupling and face term let
\[
 f=\sqrt{V_{\pi,*}/V_\pi(S)},\quad V_\pi(S)=\int_0^S a^{-2}ds,\qquad
 t=\alpha(S)/\alpha_*=[1+2e_*^2(S-S_*)/g_5^2]^{-1}.
\]
Model \(N(S)=N_*f\) and \(B(S)=f[B_*-0.71\,\mathrm{MeV}\, Z(Z-1)A^{-1/3}(t-1)]\). This fixes dimensionless strong coefficients and scales Coulomb energy with \(\alpha f\). These are conditional material responses. A nuclear calculation allowing dimensionless hadronic couplings to run could change them. Electronic binding, isotope mixtures and actual source profiles are omitted.

Compute \(s_A=(N'+E'-B')/m_A^J\), \(\beta_{Aj}=(s_A e_S-g/2)\cdot v_j\). The Ti and Pt slopes are −0.007812 and −0.007695. They become −0.006846 and −0.006853 with the independent strip. Even the constant-mass RR ground state has a nonzero UV charge. Relative to tensor exchange, the extra potential has ratio \(\eta_{AB}=2\sum_j\beta_{Aj}\beta_{Bj} e^{-x_j}\), \(x_j=m_j r/(\hbar c)\). The force has the extra factor \(1+x_j\) in each term.

* The Ti–Fe force ratio tends to 0.294093 at short distances and falls to \(5.36\times10^{-30}\) at 0.1 mm. Against an Fe source the short-range Ti–Pt differential acceleration divided by mean acceleration tends to \(7.05\times10^{-7}\), changing sign to \(-3.76\times10^{-8}\) with the fixed electron. These are point-source diagnostics.
* Using minimum source distances 600 km and \(10^{11}\) m, the absolute mode sums times the largest Yukawa factor give base-ten log force bounds below \(-10^{11}\) and \(-10^{16}\), respectively. This avoids reading floating point underflow as exact vanishing. For extended spherical sources one can additionally bound the ratio to the monopole by the squared ratio of center to minimum distance, negligible here. The H and Fe examples give ample suppression compared with the [MICROSCOPE Ti/Pt sensitivity](https://doi.org/10.1103/PhysRevLett.129.121102) and the [Cassini measurement](https://www.nature.com/articles/nature01997) \(\gamma-1=(2.1\pm2.3)10^{-5}\). These are range checks, not mission data fits.
* Releasing Y alone gives a long-range universal component \(2\beta_{AY}\beta_{BY}/Z_{YY}=0.25\) using coordinate charges. It would imply \(\gamma-1=-2\eta/(1+\eta)=-0.40\). The remaining vacuum pressure would also drive Y.

The Lean module proves transport identities, endpoint uniqueness, rescaling invariance, positivity of the four-coordinate lock form, the released direction, kinetic rescue, the positive pencil implication and charge subtraction. It does not certify quadrature, the assumed kinetic terms, or material matching. Exact cancellation of vacuum energy beyond the free packages, including lock, portal and electroweak loops, remains unestablished.
