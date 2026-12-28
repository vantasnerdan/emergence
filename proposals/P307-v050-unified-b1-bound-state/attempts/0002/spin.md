# Spin, isospin and phase conventions of the one-pion sectors

## Basis and normalization

Only the two-flavor subspace of the symmetric SU(6) three-quark
representation enters. Color antisymmetry is implicit. In the occupation
basis ordered \((u\uparrow,u\downarrow,d\uparrow,d\downarrow)\),
\[
 |p\uparrow\rangle=(\sqrt2|2001\rangle-|1110\rangle)/\sqrt3,
 \qquad |n\uparrow\rangle=\tfrac12(T_x-iT_y)|p\uparrow\rangle.
\]
Here \(S_i=\sum_r\sigma_{ri},\ T_a=\sum_r\tau_{ra},
G_{ia}=\sum_r\sigma_{ri}\tau_{ra}\) use Pauli normalization.
The exact projection \(P_\Delta=(S^2-3)/12=(T^2-3)/12\)
selects the decuplet sector and \(P_N=1-P_\Delta\).
For \(n=\widehat k\), strip the common pion creation phase \(+i\)
and define the real radial convention through
\[
 U^a_B(n)=\frac{P_B n_i G_{ia}|p\uparrow\rangle}{\sqrt{v_B}},
 \quad v_B=\tfrac13\sum_{ia}\|P_B G_{ia}|p\uparrow\rangle\|^2,
 \qquad (v_N,v_\Delta)=(25,32)/3 .
\]
The two reduced vertices have positive square roots. A common radial
factor, including coupling, form factor and the one-pion normalization,
multiplies these amplitudes. For canonical pion fields the angle-integrated
measure is \(k^2 dk/(2\pi^2\,2\omega)\). Neither \(1/(2f_\pi)\)
nor any angular or pion-energy measure is in `vertex2`. When the radial
vertex already contains \(1/\sqrt{2\omega}\), use the measure without
the second factor. All following matrices use the order \((N\pi,\Delta\pi)\)
and include \(\int d\Omega/(4\pi)\).

For an external Delta the four spin projections give equal angle-averaged
strengths \((8,25)/3\) for the two intermediate sectors. The off-diagonal
strengths satisfy \(16 v_{\Delta\to N}=4 v_{N\to\Delta}\).
The corresponding longitudinal spin pair averages are \((-1,13/5)\).
Within the Delta the longitudinal vertex weights each helicity \(m\)
by \(m^2\), so the second value follows from averaging
\((4m^2-3)/2\) with those weights.

## Scalar and vector sources

With Cartesian pion generators \((J_c)_{ab}=-i\epsilon_{cab}\), the
proton-sector core \(T_3\) and pion \(J_3\) averages are respectively
\((-1,5)/3\) and \((2,-1)/3\). The total electric charge
\((1+T_3)/2+J_3\) acts as one on the proton and zero on its neutron
partner, separately in every angular harmonic. The full raising
operator \((T_x+iT_y)/2+J_x+iJ_y\) maps each neutron coefficient to
the corresponding proton coefficient. Thus arbitrary normalized
real channel amplitudes give \(g_V=1\) at the isospin-symmetric point.
Omitting the pion term gives \((-1,5)/3\) in the cloud sectors.
Both mirrors have charged-pion probabilities \((2,2)/3\), so a common
charged-neutral mass shift gives zero mirror difference.

A bare strong source on the incoming or outgoing struck quark inserts
\(\tau^a\tau^3\) or \(\tau^3\tau^a\) in the pion vertex. Summation
over the two spectators inserts \(\tau_i^a\sum_{j\ne i}\tau_j^3\).
The normalized cloud bra and unit proton ket yield
\[
 V_{\rm in}=(13\sqrt3,-4\sqrt6)/9,\quad
 V_{\rm out}=(-7\sqrt3,4\sqrt6)/9,\quad
 V_{\rm spec}=(2\sqrt3,16\sqrt6)/9 .
\]
Adding the spectator to each gives \(\sqrt{v_B}\) and
\(\sqrt{v_B}\langle T_3\rangle_B\) respectively. The neutron
insertions reverse sign. These are matrix elements before applying
the mass derivative and its sign convention.

## Pair kernels

Let \(P=\sum_{r<s}\boldsymbol\sigma_r\cdot\boldsymbol\sigma_s\)
and let \(A\) weight each pair by \(\tau^3_r+\tau^3_s\).
The spectator weight gives \(T_3P-A\). In the bare proton and
\(\Delta^+\) states \(P=(-3,3)\) and \(A=(2,2)\).
For a fixed direction replace each spin by its projection on \(n\)
to obtain the longitudinal pair. The one-body term in
\(A=S_iG_{i3}-3T_3\) becomes just \(T_3\) in
\(A_\parallel=(n_i S_i)(n_j G_{j3})-T_3\).
The corresponding proton cloud matrices are
\[
 P=\operatorname{diag}(-3,3),\quad P_\parallel=-1_2,\quad
 A=\operatorname{diag}(-2,10)/3,\quad
 A_\parallel=\frac19
 \begin{pmatrix}-2&8\sqrt2\\8\sqrt2&-10\end{pmatrix}.
\]
The electromagnetic weights are neutron minus proton. For distinct
quarks \(q_r=1/6+\tau_r^3/2\), only the isovector part of
\(q_r q_s\) changes under mirror exchange. Hence the spin and
longitudinal charge pair differences equal \(-A/6\) and
\(-A_\parallel/6\). The spin-independent difference is
\(-\langle T_3\rangle/3\). These relations also hold for the
bare mirror pairs, with the corresponding bare matrix elements.

For a pion direction \(n'\) in the bra, write \(c=n'\cdot n\).
Averaging over common rotations and taking neutron minus proton gives
\[
 \langle Q_{\rm core} J_3\rangle_{n',n}
    =c\,\operatorname{diag}(-2,1)/3,\qquad
 \langle i\sum_r q_r\boldsymbol\sigma_r\cdot(n'\times n)J_3\rangle_{n',n}
    =(1-c^2)\operatorname{diag}(-4,5)/18 .
\]
The two coefficients are returned without the angular factors.
Exchanging bra and ket directions in the cross product alone changes
the magnetic sign.

## Axial matrix and independent checks

The quark axial matrices for \(G_{z3}\) and \(n_z n_i G_{i3}\) are
\[
 \frac1{27}\begin{pmatrix}5&16\sqrt2\\16\sqrt2&25\end{pmatrix},
 \qquad
 \frac1{27}\begin{pmatrix}-5&8\sqrt2\\8\sqrt2&5\end{pmatrix}.
\]
Both retain the transition between the two core spins. The pion creation
operator with flavor 3, angular factor \(n_z\) and identity on the core
gives \((\sqrt3/9,0)\) after removing the common phase. The bare
spin-isospin axial coefficient is \(5/3\) when the vertex is switched off.

The exact implementation uses SymPy on 20 occupation states and the
isotropic second and fourth angular moments. A separate 64-state ordered
product calculation constructs the proton explicitly, projects by
symmetrizing flavor labels, evaluates each distinct pair, and integrates
the moving-core currents on a polar and azimuthal grid. It also rotates
three distinct direction pairs through the 24 proper cube rotations
to test the charge and magnetic factors numerically. This tests the
recoupling coefficients independently of the radial model.

## Finite flavor source

The function `spin.flavor()` resolves the same normalized proton
amplitudes by the number \(r=0,1,2,3\) of up quarks in the intermediate
core. The projector \(P_r\) is diagonal in the occupation basis. Its
\((N\pi,\Delta\pi)\) diagonal weights are
\[
 (0,0),\quad (2/3,1/6),\quad (1/3,1/3),\quad (0,1/2)
\]
in order of increasing \(r\). The arrays contain the full weights,
without division by the probability of the charge sector.

For pair type \(t=0,1,2\) count up quarks in the unordered pair, so the
spectator has \(r-t\) up quarks. Define
\(S_{u,d}=(S\pm G_{\cdot 3})/2\) and
\(N_{u,d}=(3\pm T_3)/2\). For a like-flavor pair the tensor is
\((S_{fi}S_{fj}-\delta_{ij}N_f)/2\), and for unlike flavors it is
\(S_{ui}S_{dj}\). The two symmetric contractions are stored separately.
The trace produces `spin[r,t]` and the projection along the pion
direction produces `long[r,t]`. Weighting either by \(2t-2\) or
\(2(r-t)-1\) must recover the active-pair and spectator derivatives
respectively. In particular the longitudinal transition between the
core spins must be retained before summing.

The vertex array indices are core up count, outgoing struck flavor,
incoming struck flavor, and final baryon channel. Flavor bits 1 and 0
mean up and down. On the active quark the inserted matrix is
\(P_o\tau^a P_i\) with the corresponding flavor projectors. A nonzero
entry requires \(r=2+o-i\). The two spectators contain \(2-i\) up
quarks. The sum over both flavor bits equals \(\sqrt{v_B}\)
times the probability for that charge sector. The checks additionally
weight by \(2i-1\), \(2o-1\), and \(2-2i\) to reconstruct the three
independently reduced vertex slopes. The finite-source radial kernels
can therefore use the individual flavor assignments directly.
