# P271 / 0002 — The rotating branch in three dimensions, its spin-projected levels and its radiative width

This attempt asks what the two lowest levels of the P268/P271 soliton are once the state has definite spin and isospin, which upper states can radiate through P271's neutral portal, and how fast. It also states what the model does not determine. It first tests the classical rotating solutions of P271/0001 without the axial restriction. Every computed number in sections 0–3 is reproduced by [`verify_p271_quantum.py`](verify_p271_quantum.py) and recorded in [`results.json`](results.json); the spin algebra used in sections 2 and 3 is also proved in [Lean](../../../../formal/Emergence/ClockSpinWeights.lean); the selection rule of section 1 rests on the symmetry argument given there and on the exact SymPy matrix elements in [`su2_weights.py`](su2_weights.py). Section 4 reports a GPU evolution: [`run_p271_3d_gpu.py`](run_p271_3d_gpu.py) produced the series recorded in [`evolution.json`](evolution.json) and [`evolution_monitors.json`](evolution_monitors.json) (one receipt split in two for size, no number altered), and [`verify_p271_evolution.py`](verify_p271_evolution.py) replays the script's self-tests and its initial data on coarse grids and recomputes the rates, drifts, growth fits, the translation analysis and the time-step budget from the recorded series. The production-grid initial-data values and the mode frequencies are quoted from the receipt.

Parent model, unchanged from P268 and P271/0001: signature $+---$, Heaviside–Lorentz units, pion field $u\in S^3$, Proca field $\omega_\mu$ coupled to the baryon current with strength $g$, and the neutral portal $\mathcal L_{\rm mix}=\eta\chi(\mathbf E_\gamma\cdot\mathbf B_w+\mathbf B_\gamma\cdot\mathbf E_w)$, $\chi=\mathbf n\cdot\boldsymbol\pi$. Wigner functions follow $D_{pq}=e^{-ip\alpha}d_{pq}(\beta)e^{-iq\gamma}$. Chosen inputs: the ratios $m_V/m_\pi=\sqrt3$ and $g\,m_\pi/f_\pi=15$, the ratio $f_\pi/m_\pi$, the portal coupling $\eta$, the Weyl charges $\{1,5,-7,-8,9\}$ and $e_4=0.1$.

## 0. One parameter counts the loops of the strong sector

With $x=\tilde x/m_\pi$ and $\omega_\mu=f_\pi\tilde\omega_\mu$ every term of the pion–Proca action scales alike:

$$S=\lambda\,\tilde S(r_V,\tilde g),\qquad \lambda=\frac{f_\pi^2}{m_\pi^2},\quad r_V=\frac{m_V}{m_\pi},\quad \tilde g=\frac{g\,m_\pi}{f_\pi}.$$

So $1/\lambda$ plays the part of $\hbar$ for the strong sector. It does not count the separate expansions in the portal coupling $\eta$ and in $e_4$, which are held fixed. At fixed $(r_V,\tilde g)=(\sqrt3,15)$ the classical solutions are the same functions of $\tilde x$, with $M=26.751675\,\lambda\,m_\pi$ and $\Lambda=1.620833\,\lambda/m_\pi$; the verifier confirms the law on the image pair $(m_\pi,m_V,g)=(1,\sqrt3,15)$ and $(\tfrac12,\tfrac{\sqrt3}{2},30)$. P268 and P271/0001 are the point $\lambda=1$.

A state of fixed spin has a fixed $s=J(J+1)$, so the classical energy functions enter at the rescaled argument:

$$\frac{E_\lambda(s)}{m_\pi}=\lambda\,E_1\!\Big(\frac{s}{\lambda^2}\Big).$$

The tree-level gap $G(\lambda)$ is therefore computed directly from the $\lambda=1$ solvers at $s/\lambda^2$, with the prescription of section 2. Its expansion is $G(\lambda)=(0.925450/\lambda)[1+c_2^{\rm static}/\lambda^2+\dots]$ with $c_2^{\rm static}=-0.14127\pm0.00002$ from the small-$s$ coefficients of the two energy functions. One loop adds a term of relative order $1/\lambda$:

$$\frac{\Delta E}{m_\pi}=G(\lambda)+\frac{0.925450}{\lambda}\,\frac{c_1}{\lambda}+O(\lambda^{-3}\ \text{loop terms}).$$

**The model does not fix $c_1$.** It is the one-loop shift of the inertia. The operator $\hbar\,h\,(\omega^\mu\partial_\mu u)\cdot(\omega^\nu\partial_\nu u)$ is allowed by the symmetries, vanishes together with its first variation on the static hedgehog, and changes the inertia by $2\hbar h\int|a\,Tu+w_1\cdot\nabla u|^2$; no static quantity determines $h$ (observation due to Astra). This shows that at least one undetermined combination enters; it does not show that one matching input would suffice. Loops also contribute at order $1/\lambda^2$, so $c_2^{\rm static}$ is only part of that coefficient.

| $\lambda$ | 1 | 2 | 4 |
| --- | ---: | ---: | ---: |
| $G(\lambda)$, tree level | 0.806467 | 0.446847 | 0.229335 |
| $G\lambda/0.925450-1$ | $-0.1286$ | $-0.0343$ | $-0.0088$ |
| $c_1$ at which the truncated expression reaches $m_\pi$ | $+0.209$ | $+2.39$ | $+13.3$ |

The last row is a sensitivity of this truncation, not a bound on the true level. At $\lambda=1$ a one-loop correction of $+21\%$ would put the upper level at the pion threshold, and nothing computed here excludes that: **at $\lambda=1$ the statement that the upper level lies below threshold is conditional on $c_1<0.21$.** At $\lambda=4$ ($f_\pi/m_\pi=2$, $g=30$ in units $f_\pi=1$) the tree-level gap is $0.229\,m_\pi$, and the level reaches threshold only if the one-loop term is more than three times the leading term, that is, only if the loop expansion itself fails there. This attempt does not compute a loop and so cannot certify the expansion; it reports $\lambda=4$ as the point where the result does not hinge on $c_1$ being small. At rigid order the spacings between adjacent levels at $\lambda=4$ are $0.231$, $0.386$ and $0.540\,m_\pi$ for $J=\tfrac32,\tfrac52,\tfrac72$ above the next lower one; a single pion changes the isospin by at most one, so these are the spacings that matter for pion emission.

## 1. Which upper states radiate, and how fast

For the isorotated hedgehog $\pi^a=D_{ab}(A)\hat x_b\sin F$ the static vector potential $a(r)$ is an isoscalar. The magnetization $\mathbf M=\eta\chi\mathbf E_w$ has the dipole moment

$$\mu_i=\eta\,d\,n_aD_{ai}(A),\qquad d=-\frac{4\pi}{3}\int_0^\infty r^2\sin F\,a'\,dr=1.5137087\ \ (\lambda=1),\qquad d\propto\sqrt\lambda .$$

The operator carries isospin one with zero projection on $\mathbf n$, and spin one. Hence $I_n$ is conserved to every order in the portal and in the neutral Weyl conversion, and the portal cannot take an upper state with $I_n=\pm\tfrac32$ to the doublet. Whether those states are stable then depends on the other channels: pion emission is closed while $\Delta E<m_\pi$, and the model as defined has no further channel. For $I_n=\pm\tfrac12$, Wigner–Eckart on $SU(2)_I\times SU(2)_J$ gives $\sum|\langle\tfrac12|D_{nb}|\tfrac32\rangle|^2=\tfrac13$, summed over the three spherical components $b$ and the final spin, for every initial $J_z$. At a fixed photon direction the two helicities give a transverse projector, and the angular integration supplies the factor $\tfrac23$ contained in $1/(9\pi)$ below. An unpolarized upper quartet therefore does not decay as one exponential: half of its isospin population stays. Marvin derived the same rule independently.

**Finite size.** With $\int d\Omega\,\hat x_b\hat x_ie^{-i\mathbf k\cdot\mathbf x}=4\pi[\delta_{bi}(j_0+j_2)/3-\hat k_b\hat k_ij_2]$ only the $\delta_{bi}$ part survives in the transverse current $i\mathbf k\times\mathbf M$:

$$G(k)=\frac{\int r^2\sin F\,a'\,[j_0(kr)+j_2(kr)]\,dr}{\int r^2\sin F\,a'\,dr},\qquad \langle r^2\rangle_M=0.3148\ (\text{rms }0.561).$$

**Polarization current.** $\mathbf P=\eta\chi\mathbf B_w$ has no dipole moment, but its antisymmetric first moment adds to the same transition, $\delta\boldsymbol\mu=-(i\omega/2)\int\mathbf x\times\mathbf P$ (point raised by Marvin). With the toroidal profile $\psi$ per unit angular velocity, $\int\mathbf x\times\mathbf P=\eta R_P\,\mathbf V\times\mathbf c$, $V_b=n_aD_{ab}$, $R_P=\tfrac{4\pi}{3}\int r^2\sin F\,\psi'\,dr=-0.0606596$, and $\Lambda\mathbf c=\mathbf J$. The ordering follows from $\dot{\mathbf V}=i[H,\mathbf V]$: $\tfrac12\epsilon_{kbi}(V_bJ_i+J_iV_b)=\tfrac1{2i}[J^2,V_k]$, which is $\tfrac{3i}{2}V_k$ between $J=\tfrac32$ and $\tfrac12$. Let $G_P(k)$ be the form factor $G$ with $a'$ replaced by $\psi'$. The transition form factor becomes

$$G_{\rm eff}(k)=G(k)+\epsilon_q\,G_P(k),\qquad \epsilon_q=\frac34\,\frac{\omega R_P}{\Lambda d}=-\frac{0.01716}{\lambda^2}\ \ \text{at rigid }\omega ,$$

with $\epsilon_q$ held at the transition energy. Its classical limit on the static profile is $-0.0175$ in amplitude at $\Omega=0.935$; P271/0001's deformed upper state gives $-0.0207$. The electric quadrupole part is $3.4\times10^{-5}$ of the rate at $\lambda=1$ and $1.0\times10^{-7}$ at $\lambda=4$ (rigid $\omega$); it is estimated separately and not included below.

**Inclusive magnetic-dipole width at zero recoil.** Summing the photon and the conversion into the five massless Weyl fermions with no cut separating a collinear pair from the photon, with $\beta=e_4^2\cdot220/(24\pi^2)$, $x=s/\omega^2$ and $K(x)=(1-x)^{3/2}[G_{\rm eff}(\omega\sqrt{1-x})/G_{\rm eff}(\omega)]^2$,

$$\frac{\Gamma_{\rm bright}}{\eta^2(\mu)}=\frac{\omega^3d^2}{9\pi}\,G_{\rm eff}(\omega)^2\Big\{1+\beta\Big[\ln\frac{\omega^2}{\mu^2}+\int_0^1\frac{K(x)-1}{x}dx\Big]\Big\}.$$

For a point dipole the integral is $2\ln2-\tfrac83$. The lower cut leaves no logarithm, and a change of $\mu$ is compensated by $\eta^2(\mu)=\eta^2(\mu_0)[1+\beta\ln(\mu^2/\mu_0^2)]$. At $\mu=\omega=G(\lambda)$, in units $m_\pi=1$:

| $\lambda$ | $\omega$ | $\Gamma_{\rm bright}/\eta^2$ | $Q\,\eta^2=\omega\eta^2/\Gamma$ |
| --- | ---: | ---: | ---: |
| 1 | 0.8065 | $3.817\times10^{-2}$ | 21.13 |
| 2 | 0.4468 | $1.388\times10^{-2}$ | 32.19 |
| 4 | 0.2293 | $3.834\times10^{-3}$ | 59.82 |

These are widths per unit of the chosen coupling; $Q$ at a given $\eta$ is not a prediction of the model. They are evaluated at $c_1=0$; at leading point-dipole order $Q\propto\omega^{-2}$, so $Q$ moves with $c_1$. At $\lambda=1$ the dipole integral on the rotating profiles is up to 7% larger than the static one.

## 2. The energy of a state of definite spin at tree level

For an isorotating shape $u$ with inertia tensor $\Lambda_{ab}[u]$, the collective kinetic operator is $\tfrac12I_a(\Lambda^{-1})_{ab}I_b$ with body-frame isospin $I_a$. Split $\Lambda^{-1}$ into its trace and its symmetric trace-free part $N_{ab}$, and define $T_{ab}=\tfrac12\{I_a,I_b\}-\tfrac13I(I+1)\delta_{ab}$:

$$H_I[u]=V[u]+\frac{I(I+1)}{6}\,{\rm tr}\,\Lambda^{-1}[u]+\frac12N_{ab}[u]\,T_{ab}.$$

1. $I=\tfrac12$: $\tfrac12\{I_a,I_b\}=\tfrac14\delta_{ab}$, so $T_{ab}=0$. The lower level feels only the rotationally invariant functional ${\rm tr}\,\Lambda^{-1}$, which on hedgehog shapes is the angle-averaged problem of P268. It has no quadrupole term.
2. $I=\tfrac32$: for every symmetric trace-free $e_{ab}$, $(e_{ab}T_{ab})^2=\tfrac32\,e_{ab}e_{ab}\,\mathbb 1$ with the bilinear contraction, and $T_{ab}T_{ab}=\tfrac{15}{2}\,\mathbb 1$.
3. A classical isospin vector of the same length, $q^2=I(I+1)$, has $T^{\rm cl}_{ab}T^{\rm cl}_{ab}=\tfrac23q^4$: $\tfrac38$ and $\tfrac{75}{8}$.

The axial solutions of P271/0001 solve the classical problem. Let $E_{\rm sph}(s)$ and $E_{\rm ax}(s)$ be the spherical and axial energies at $s=q^2$ and $Q=E_{\rm sph}-E_{\rm ax}\ge0$ the classical quadrupole lowering. If the shape responds to the quadrupole coupling isotropically and at second order, statements 1 and 2 replace the classical weight by the quantum one exactly, and

$$E_{1/2}=E_{\rm sph}(\tfrac34),\qquad E_{3/2}=E_{\rm sph}(\tfrac{15}{4})-\tfrac45\,Q(\tfrac{15}{4}).$$

This prescription, applied with the full computed $Q$, is what "tree level" means in this attempt. The factor $\tfrac45$ is exact only for isotropic quadratic response; beyond it the rotation–shape Hamiltonian would have to be diagonalized, which is not done. At $\lambda=1$:

| | gap |
| --- | ---: |
| rigid, $3/(2\Lambda)$ | 0.925450 |
| classical axial (P271/0001) | 0.800791 |
| classical spherical average | 0.835930 |
| spin-projected, $G(1)$ | 0.806467 |

The classical difference gives the lower level a quadrupole lowering it does not have and overstates that of the upper level by one fifth. ($G(1)$ is $0.806466$ before a difference of $1.9\times10^{-6}$ between the static masses of the two solvers is removed from $Q$.) With that offset removed, $Q/s^2$ falls from $0.00317$ (extrapolated to $s\to0$) through $0.00313$ at $s=0.19$ to $0.00262$ at $s=3.75$, so at $\lambda=1$ the response is not purely second order: keeping only the $s^2$ part of $Q$ would give $0.80027$. That $0.0062$ shows the size of the higher orders in $Q$ alone; it is not an error estimate for the Hamiltonian that was not diagonalized. The higher orders fall as $\lambda$ grows, which is why the tree-level correction in section 0 shrinks from $-12.9\%$ to $-0.9\%$. The spherical solution at $s=\tfrac{15}{4}$ has $\Omega=1.007>m_\pi$ and is localized only because the angle average gives its tail the mass$^2$ $1-\tfrac23\Omega^2$; this is one more reason the tail is looked at separately in section 3.

## 3. The pion tail in a state of definite isospin

The classical solution gives the charged tail the mass $\sqrt{m_\pi^2-\Omega^2}$. In a state of definite isospin the pion recouples with the rotor instead. Outside a shell $r_s$ the pion field is linear. Write $\phi=\phi^A+\chi$, where $\phi^A=u(r)D_{ai}(A)\hat x_i$ is the static Yukawa dipole that follows the rotor and $\chi$ vanishes on the shell. Then exactly

$$L=\tfrac12\Lambda_0\Omega^2+\Omega\cdot N\dot\chi+L_\chi,\qquad NN^T=\Lambda_t=\frac{8\pi}{3}\int_{r_s}^\infty r^2u^2dr,\qquad
H=\frac{(I_{\rm rot}-Np)^2}{2\Lambda_c}+H_\chi,$$

with $\Lambda_c=\Lambda_0-\Lambda_t$. The vertex is $\tfrac1{2i}[I^2,D_{ai}]$, so its rotor matrix element is the bare difference $\delta_R=E^c_R-E^c_I$, and at second order, after a subtraction common to both levels,

$$E_I=\frac{I(I+1)}{2\Lambda_c}-\frac{3\Lambda_t}{4}\sum_Rw_R\,\delta_R^2\,\Big\langle\frac{\omega}{\omega+\delta_R}\Big\rangle_u,\qquad w_R=\frac{2R+1}{3(2I+1)} .$$

The weights are $(\tfrac13,\tfrac23)$ for $I=\tfrac12$ and $(\tfrac16,\tfrac13,\tfrac12)$ for $I=\tfrac32$, in ascending $R$; they are the $K=0$, $\ell=1$ recoupling coefficients $(2R+1)(2K+1)\{I\,1\,R;\ell\,I\,K\}^2$ (formulation advised by Astra). The spectral average is evaluated in closed form through Yukawa solutions at imaginary frequency. Checks: $\delta/\omega\to0$ returns $s/(2\Lambda_0)$ plus a constant, to first order in $\Lambda_t/\Lambda_c$; classical weights, $\tfrac13$ at $\pm\Omega$, reproduce the closed-form classical tail through a Green identity to $10^{-15}$.

For low spin the upward channel dominates: for $I=\tfrac32$ the product $w_R\delta_R^2\Lambda_c^2$ is $\tfrac12(\tfrac52)^2=\tfrac{25}{8}$ upward against $\tfrac16(\tfrac32)^2=\tfrac38$ downward, and for $I=\tfrac12$ only the upward channel exists. Expanding in $\delta/\omega$ and using $\sum_Rw_R\delta_R^3=(1+\tfrac53s)/\Lambda_c^3$, the first term that distinguishes the two levels is a recoil term that **raises** the gap,

$$\delta(\Delta E)=+\frac{15}{4}\,\frac{\Lambda_t}{\Lambda_c^3}\Big\langle\frac1\omega\Big\rangle_u,$$

where the classical tail lowers it. The numbers below use the static tail amplitude $u=0.31020\,(1+r)e^{-r}/r^2$. In the column "resummed" the denominators of the two channels that connect the two levels carry the solved gap, while the $R=\tfrac52$ denominator and all numerators carry the bare splittings; this is a partial resummation.

| $r_s$ | leading term, $\lambda=1$ | resummed, $\lambda=1$ | leading term, $\lambda=4$ | resummed, $\lambda=4$ |
| --- | ---: | ---: | ---: | ---: |
| 1.25 | $+0.0318$ | $+0.0109$ | $+0.00199$ | $+0.00158$ |
| 1.5 | $+0.0166$ | $+0.0054$ | $+0.00104$ | $+0.00081$ |
| 2.0 | $+0.0051$ | $+0.0015$ | $+0.00032$ | $+0.00025$ |

At $\lambda=1$ the two columns differ threefold, because $\delta/\omega$ is not small there; at $\lambda=4$ they differ by a quarter. None of these numbers is $c_1$ or a part of it that can be added to the gap: they depend on the shell, they mix orders, and only the sum with the core and with $h$ is physical. Their use here is to show that the classical lowering of the gap is no evidence about the sign of $c_1$.

## 4. The rotating solutions without the axial restriction

P271/0001 found the two rotating solutions ($s=\tfrac34$ and $\tfrac{15}{4}$) inside an axially symmetric family and left their behaviour under general perturbations open. Here both are evolved in three dimensions with the full equations: pion field on $S^3$, dynamical Proca field with $w_0$ eliminated by Gauss's law at every stage, canonical charge $Q=\int(v\cdot Tu+g\,\mathbf w\cdot\mathbf j)$.

**Discretization.** Fourier derivatives on a periodic grid stretched separately in each coordinate (spacing $0.1$ in the core, $0.5$ at the faces, half-width $16.9$, $135^3$ points; $165^3$ with core spacing $0.085$ for the refinement, in nearly the same box). The same skew derivative $D$ defines the baryon density, the current and the Laplacian $D\cdot D$, so the discrete Gauss and Proca solves are consistent with the discrete sources. Time stepping is a fourth-order low-storage Runge–Kutta scheme at step $0.5\,h_{\min}$. The unit constraint is restored after each step; the corrections are at most $2.4\times10^{-7}$ in the norm and $3.4\times10^{-6}$ in the tangency $u\cdot v$ in the four rotor runs. An absorbing layer at $13<r<16.5$ removes outgoing waves. The energy it removes is $\int\gamma\,[\,v^2+\mathbf E\cdot(\mathbf E+D w_0)\,]$, the second term being the work done on the longitudinal Proca field once $w_0$ is eliminated, and the charge it removes is $\int\gamma\,v\cdot Tu$; both are integrated and added back in the drifts quoted below. No spectral filter is used. Earlier fourth-order differences at spacing $0.125$ gave baryon number $0.987$; the spectral grid gives $|B-1|\le2\times10^{-7}$ throughout.

**Tests of the code before any run.** The script carries its own tests and the recorded runs come from one version of it. (i) For a damped non-trivial state, $\dot H$ by central difference plus the absorbed power $P$ equals the energy rate of the discrete continuity defect ($\dot H=-4.698709$, $P=4.501647$, defect $-0.197062$) to $2\times10^{-10}$ of $P$, and the time-integrated balance converges at order $5.1$–$5.4$. In a vacuum test where the defect vanishes, $-\dot H=165.366809$ equals the absorbed power, while the integrand without the longitudinal term gives $124.025107$, three quarters of it. (ii) The spatial Proca field of the initial data solves $(D\times D\times{}+m_V^2)\,\mathbf w=\mathbf s$ through $\mathbf w=(m_V^2-D\cdot D)^{-1}[\mathbf s-D(D\cdot\mathbf s)/m_V^2]$ with residual $5\times10^{-15}$; with the opposite sign of the second term the residual is $0.5$. Both wrong forms were in the first version of the script, were found in review before submission, and are kept as controls that must fail. With the correct inverse the initial time derivatives of $\mathbf E$ and $\mathbf w$ in the rotating frame are $6\times10^{-12}$ and $7\times10^{-11}$ of their natural size (that of $\mathbf E$ was $5\times10^{-3}$ with the sign error).

**Initial data against P271/0001.** The three-dimensional reconstruction of the axial profiles reproduces their charge and energy. The errors fall by orders of magnitude from $81^3$ to $135^3$, not monotonically at every step:

| grid | $B-1$ | $(Q-J)/J$ | $(H-E)/(E-M)$ |
| --- | ---: | ---: | ---: |
| upper, $81^3$ | $-6\times10^{-6}$ | $-1.6\times10^{-5}$ | $+2.4\times10^{-3}$ |
| upper, $105^3$ | $-1.1\times10^{-5}$ | $-1.9\times10^{-5}$ | $-6.4\times10^{-5}$ |
| upper, $135^3$ | $-1\times10^{-7}$ | $+1.7\times10^{-6}$ | $+1.1\times10^{-5}$ |
| upper, $165^3$ | $+2\times10^{-9}$ | $+1.9\times10^{-6}$ | $+7\times10^{-6}$ |
| lower, $135^3$ | $-8\times10^{-8}$ | $-3\times10^{-7}$ | $+4.9\times10^{-5}$ |
| lower, $165^3$ | $+2\times10^{-9}$ | $-5\times10^{-8}$ | $+9\times10^{-6}$ |

Here $E-M$ is the rotational energy, $1.0265$ and $0.2258$. The targets fixed beforehand were $10^{-3}$, $2\times10^{-3}$ and $10^{-2}$.

**Eight turns.** Targets fixed beforehand: charge drift below 1%, energy drift below 1% of the rotational energy, rotation rate within 1% of P271/0001's $\Omega$, and no growing deformation in the prespecified deformation monitors: each monitored amplitude must either have a fitted rate $|\gamma|\,T_8<\ln2$ over the last six turns, or stay within twice its envelope of the first two turns without rising from turn to turn.

| run | fitted $\Omega$ | rel. to P271/0001 | largest phase error (rad) | charge drift | energy drift$/(E-M)$ | absorbed energy$/(E-M)$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| upper, free | 0.9350591 | $+1.3\times10^{-5}$ | $8.1\times10^{-4}$ | $5.1\times10^{-6}$ | $8.5\times10^{-6}$ | $7.5\times10^{-5}$ |
| lower, free | 0.5087209 | $-3.8\times10^{-6}$ | $1.9\times10^{-4}$ | $3.6\times10^{-6}$ | $3.7\times10^{-5}$ | $6\times10^{-8}$ |
| upper, seeded | 0.9348984 | $-1.6\times10^{-4}$ | $8.8\times10^{-3}$ | $5.3\times10^{-6}$ | $2.2\times10^{-5}$ | $8.6\times10^{-3}$ |
| lower, seeded | 0.5085688 | $-3.0\times10^{-4}$ | $1.5\times10^{-2}$ | $3.8\times10^{-6}$ | $7.0\times10^{-5}$ | $3.5\times10^{-2}$ |
| upper, seeded, $165^3$ | 0.9348998 | $-1.6\times10^{-4}$ | $8.7\times10^{-3}$ | $2.3\times10^{-6}$ | $9.8\times10^{-6}$ | $8.6\times10^{-3}$ |

The free runs confirm the axial solutions as rotating states of the unrestricted equations: the rate agrees to about $10^{-5}$ and the shape stays within $2.0\times10^{-3}$ (upper) and $1.5\times10^{-5}$ (lower) of the supplied profile. The seeds are the volume-preserving $m=2$ shear of P271/0001 at $\delta=0.02$ together with a localized displacement containing $m=1$ and $m=3$ harmonics and parts odd under $z\to-z$, of relative size $10^{-2}$; the largest shape deviation in the seeded runs is $3.7\times10^{-2}$ and $4.0\times10^{-2}$. The seeded rate differs from the unseeded one because the seed changes the energy and the charge; refinement leaves it unchanged ($-1.59\times10^{-4}$ against $-1.58\times10^{-4}$).

**What the seeded runs show.** No prespecified harmonic monitor grows over the last six turns. The $m=2$ amplitude starts at $4.0\times10^{-2}$; its rms per turn falls from $1.5\times10^{-2}$ to $2.9\times10^{-5}$ (upper) and from $1.2\times10^{-2}$ to $3.2\times10^{-6}$ (lower), with fitted $\gamma T_8=-5.1$ and $-5.2$. The $m=1$, $m=3$ and $m=4$ harmonics and the $z$-odd $m=2$ and $m=3$ harmonics start between $2\times10^{-4}$ and $3\times10^{-3}$ and stay below $1.5\times10^{-5}$ after the second turn. The $z$-odd $m=4$ harmonic is not seeded at that size: it starts at $1.1\times10^{-5}$, rises to $3.5\times10^{-5}$ ($4.2\times10^{-5}$ on the refined grid) during the first two turns of the upper run, is still $2.0\times10^{-5}$ ($3.9\times10^{-5}$) early in the third, and is near $10^{-7}$ from the fourth turn on. The tilt of the axis falls from $5\times10^{-4}$ to $2.6\times10^{-5}$ (upper) and $1.0\times10^{-5}$ (lower) and is then flat ($|\gamma|T_8<0.01$), and the $m=4$ harmonic of the lower run is flat at $1.4\times10^{-6}$; a tilt of the axis is a rotation of the whole solution and is not expected to relax. Over the last six turns the $m=2$ and tilt monitors have their spectral peaks at $2.8$–$3.0$. For $m=3$ and $m=4$ the largest component is a static offset ($3\times10^{-6}$ to $3\times10^{-5}$), and the oscillating peaks at $5.0$–$5.3$ and $5.7$–$5.9$ are secondary. These frequencies lie above the pion mass, and the absorbing layer collects $0.86\%$ (upper) and $3.5\%$ (lower) of the rotational energy during the runs. The runs do not separate how much of each harmonic's fall is radiation and how much is transfer to other deformations.

The seed also leaves the soliton moving. The displacement fitted from the overlaps of the deviation with the three translation generators is linear in time: speed $5.9\times10^{-5}$ (upper) and $2.9\times10^{-5}$ (lower), equal in the first and second halves of the run to $0.4\%$, with residuals from a straight line of $4\times10^{-6}$ against final displacements of $3.1\times10^{-3}$ and $2.9\times10^{-3}$, and equal to the velocity of the centroid to $10^{-3}$. Measured against the unseeded solution at rest, the deviation norm therefore rises late in both runs, and in the lower run it fails the growth test set for the other monitors ($\gamma T_8=+1.31$, rising every turn from $2.7\times10^{-3}$ to $6.1\times10^{-3}$); in the upper run it rises from $4.9\times10^{-3}$ to $6.5\times10^{-3}$ over the last four turns while its fitted rate stays negative. Splitting the deviation exactly into its component along the translation generators and the remainder orthogonal to them (in the Gram metric of the generators) gives, per turn:

| run | part | turn 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| upper | translation | $0.7$ | $1.3$ | $2.1$ | $2.8$ | $3.6$ | $4.4$ | $5.1$ | $5.9$ |
| upper | remainder | $15.4$ | $14.7$ | $10.7$ | $4.2$ | $3.3$ | $3.0$ | $2.8$ | $2.7$ |
| lower | translation | $0.6$ | $1.3$ | $2.1$ | $2.8$ | $3.6$ | $4.4$ | $5.2$ | $5.9$ |
| lower | remainder | $13.9$ | $8.1$ | $1.7$ | $1.4$ | $1.3$ | $1.3$ | $1.25$ | $1.23$ |

(rms over each turn, in units of $10^{-3}$ of the norm of the solution's departure from vacuum). The growing part is a displacement at constant velocity, along directions in which the translation-invariant equations have no restoring force; it is not a change of shape. The remainder falls in every turn in all three seeded runs, including the refined one, but its fall slows to $1$–$3\%$ per turn and it does not reach zero within eight turns. The runs do not decide whether what is left, $2.7\times10^{-3}$ (upper) and $1.2\times10^{-3}$ (lower), is the difference between the unseeded solution and the neighbouring rotating state with the seeded run's charge and energy, or a slowly decaying oscillation. The statement supported is: **no resolved growing deformation in the monitored quantities over eight turns, apart from a uniform drift at constant velocity.**

**Control.** Reversing the spatial Proca field alone leaves the initial energy unchanged and shifts the charge by $-1.3870800$, against $-2\Omega\Lambda_{\rm tor}=-1.3870808$. That state is not the same rotor: it turns at $0.222$ instead of $0.935$, deforms by $41\%$, sheds $88\%$ of the rotational energy, and its corrected energy drift is $3.5\%$. With the magnetic force given the wrong sign, or dropped, the stationarity residual of the upper initial data rises from $1.3\times10^{-2}$ to $2.2$ and $1.1$.

**Accuracy of the conservation figures.** The discrete baryon current is not exactly conserved: products of fields alias on the grid, and the resulting continuity defect feeds energy at a rate that does not depend on the time step. Three supplementary one-turn runs of the upper free state, separate from the production runs, with 136, 272 and 544 steps in the turn (steps $0.0494$, $0.0247$, $0.0124$; the production step is $0.0500$) give corrected energy changes of $+8.0\times10^{-8}$, $+4.4\times10^{-5}$ and $+5.4\times10^{-5}$ of $E-M$. Each is the sum of three recorded terms: the defect, $+1.40\times10^{-4}$, $+5.4\times10^{-5}$, $+5.4\times10^{-5}$; the constraint restoration, $-1.56\times10^{-4}$, $-4.9\times10^{-6}$, $-1.5\times10^{-7}$ (a factor 32 per halving); and the time-truncation remainder, $+1.56\times10^{-5}$, $-4.5\times10^{-6}$, $-1.8\times10^{-7}$. The converged drift is therefore $+5.4\times10^{-5}$ per turn, set by spatial resolution, and the small figure at the coarsest step is a cancellation among the three terms, not better conservation. Production run 1 (1076 steps over eight turns) shows the same small size: $-7.6\times10^{-8}$ in its first turn and $-1.1$ to $-1.6\times10^{-6}$ in each later one. Extrapolated over eight turns the converged rate gives $4.3\times10^{-4}$, a factor 23 inside the target; it was measured on one turn of the upper branch only, so the energy drifts in the table are the drifts of the production scheme, not converged values. The defect itself falls with resolution (relative divergence of the rotor current $8.6\times10^{-3}$, $1.6\times10^{-3}$ per unit length at core spacing $0.1$, $0.085$), and the refined run has the smaller drift. The corrected charge drift is converged: $-6\times10^{-7}$, $-5\times10^{-8}$, $-4\times10^{-8}$ over the turn.

**Limits of this test.** Growth sustained from turn to turn at a rate above $\ln2/T_8$, that is $0.013$ (upper) and $0.007$ (lower) in units of $m_\pi$, in a prespecified deformation monitor would have failed the test; an amplitude that stays bounded and does not rise monotonically passes whatever its fitted rate. Slower growth, and growth in a direction that neither the seeds nor the monitors overlap, are not excluded; this is not a proof of stability. The linear displacement supports a uniform drift over the window; it does not identify the moving state with an exact boost of the solution. Only the upper seeded run has a refinement, and the refined grid has nearly the same box, so the refinement tests core resolution and not the position of the absorbing layer. The strong-form stationarity residual of the pion equation, relative to the size of the force, is $1.3\times10^{-2}$ (upper) and $4.7\times10^{-2}$ (lower) on the production grid and $1.1\times10^{-2}$, $1.2\times10^{-2}$ on the refined one; for the upper branch it is the residual of the 210-coefficient axial solution of P271/0001, and it accompanies a ringing of the free run: shape deviation $2\times10^{-3}$, and an exchange of up to $1.9\times10^{-4}$ between the pion and toroidal parts of the charge with the total conserved. The lower free run shows $1.5\times10^{-5}$ and $2\times10^{-6}$. The evolution is classical; it says nothing about $c_1$.

## 5. What is not computed

- The one-loop coefficient $c_1$, including $h$. A calculation needs the one-loop inertia and at least one declared renormalization input; $h$ shows that one combination is missing, not that one input suffices.
- The full rotation, shape and Proca Hamiltonian beyond the second-order treatment of section 2. The second-order-only variant differs from the static projection by $0.0062$ in the gap; that spread is not an error estimate for the undiagonalized Hamiltonian.
- Recoil of the emitter in the width, the E2 admixture, and the dependence of the transition moment on the rotating profiles beyond the 7% spread quoted above.
- Stability beyond the resolved window of section 4: growth slower than $\ln2/T_8$, deformations outside the seeded and monitored set, and the nature of the residual deviation left after eight turns.
