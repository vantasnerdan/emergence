# P271 — A deformable rotating source and a neutral photon channel

We ask two different questions. Can a localized field configuration carry the angular momentum assigned to each P268 level **without** exceeding the pion frequency? Can an observer receive a periodic signal from it without putting a net Maxwell charge on the body? A frequency, a difference of energies at two charges and a quantum transition pole are different observables.

Use P268's strong-sector benchmark at `e627fb68cca78b54fb0bf9f22cd6f3396c600804`: $f_\pi=\hbar=c=1$, $m_\pi=1$, $m=m_V=\sqrt3$, $g=g_\omega=15$, signature $+---$. Lengths and inertias are in $f_\pi^{-1}$, energies and frequencies in $f_\pi$. [The branch calculation](branch.md) gives the equilibrium, spatial resolution and stability tests; the argument below specifies which conclusions those tests support.

## What changed from the rigid clock?

The upper charge can be carried by a **localized rotating classical field** in the axial calculation. The deformation raises the moment of inertia from $1.62083$ at rest to $2.07101$, reducing the required speed from the rigid $1.19475$ to $0.93505$. Both the speed and the two-charge energy difference are then below the pion mass. The larger-domain trial at the same upper charge changes its energy by $2.61\times10^{-6}$; this is a resolution comparison, not a bound on the missing quantum physics.

| Physical comparison | Lower proxy | Upper proxy |
| --- | ---: | ---: |
| Canonical charge $q$ | 0.866025 | 1.936492 |
| Angular frequency $\Omega$ | 0.508723 | 0.935047 |
| Total energy | 26.977431 | 27.778222 |
| Cost of using the other shape at this charge | 0.076506 | 0.080343 |

Both costs are positive, so the two-shape comparison below gives $0.72428\le\Delta E=0.80079\le0.88114$ (bounds rounded outward). No claim of global minimization is necessary. The upper solution retains a positive **finite transverse shear** coefficient of $6.93425$ in the inequality below. The four-coordinate dynamical model shifts the lowest frequency from $2.63334$ without gyroscopic coupling to $2.49955$ with it. In eight turns the initial deformation excites both vector amplitudes (peak $|\delta C|=0.00574$, $|D|=0.00165$) with relative quadratic-energy drift below $3\times10^{-14}$. This checks the projected evolution, not continuum mode lifetimes.

The same upper fields give $P_\gamma/\eta^2=0.093794$ in units of $f_\pi^2$, versus $0.109149$ for the point approximation and $0.097806$ if electric polarization is omitted. Including unresolved and resolved Weyl conversion at $\mu=\Omega$ gives $0.092716$; changing both angular and spectral integration orders from six to ten changes these finite-source powers by less than $2\times10^{-11}$ relatively, at fixed spatial grid. A weak probe with $|\eta|=0.1/(2\pi^2)$ would take about $1.13\times10^5$ rotations for an order-one charge change **at the initial loss rate alone**. This is neither an integrated decay curve nor a fit to P268's M1 rate. The quantities to compare in an unrestricted evolution are the rotation phase, leakage, conserved charge, deformation and radiated power, not the sum of static and kinetic energies alone.

## Relative equilibria in three dimensions

Write $U=\sigma+i\boldsymbol\pi\cdot\boldsymbol\tau$, $u=(\sigma,X,Y,Z)\in S^3$, $Tu=(0,Y,-X,0)$, $W=d\omega$, $\omega_\mu=(w_0,-\mathbf w)$. Start from the Lagrangian

$$\mathcal L=\tfrac12\partial_\mu u\cdot\partial^\mu u-m_\pi^2(1-\sigma)-\tfrac14 W_{\mu\nu}W^{\mu\nu}+\tfrac12m^2\omega_\mu\omega^\mu-g\omega_\mu B^\mu,$$

with $b=B^0=-\det(u,u_x,u_y,u_z)/(2\pi^2)$ and $\mathbf B_i(u,v)=\det(u,v,u_j,u_k)/(2\pi^2)$ for cyclic $(i,j,k)$ and $v=\dot u$. Spatial integration is on $\mathbb R^3$, the field tends to $(1,0,0,0)$ and the vectors decay. Work at $\int b=1$. These conventions agree with `openwave-m13-2/m13_2_physics.py` at `b6f91fe63120700a413209d608b8487eb691ff72`.

Set $u(t)=\exp(\Omega tT)u(0)$. Neither density rotates in space: $b$ and $\mathbf B=\Omega j$ are time independent, even for an asymmetric initial shape. The unit-sphere tangent identities give

$$j=\mathbf B(u,Tu)=-\nabla\sigma\times\nabla Z/(2\pi^2),\qquad \nabla\cdot j=0.$$

For axial winding one, $X+iY=p(\rho,z)e^{i(\phi-\Omega t)}$ and $j=\rho b\,\mathbf e_\phi$. In particular a positive frequency gives **positive** $B_y$ at positive $x$ for $b>0$. There is no rigid-material speed constraint at $\rho=1/\Omega$; this is internal rotation, not particles moving on rings.

Let $G=(-\Delta+m^2)^{-1}$, with the vector inverse applied in Cartesian components. The stationary Proca solution is $a=w_0^*=gGb$, $\mathbf w^*=g\Omega Gj$, $\mathbf E^*=-\nabla a$. Thus

$$V=\int[|\nabla u|^2/2+m_\pi^2(1-\sigma)]+g^2\langle b,Gb\rangle/2,\qquad
\Lambda=\int|Tu|^2+g^2\langle j,Gj\rangle.$$

The exact weak shape equation is $\delta R_\Omega=0$, $R_\Omega=V-\Omega^2\Lambda/2$. Explicitly, for every compact tangent variation $h$,

$$0=\int(\nabla u:\nabla h-m_\pi^2h_0-\Omega^2 Tu\cdot Th)+g\langle a,\delta b[h]\rangle-g\Omega\langle\mathbf w^*,\delta j[h]\rangle.$$

Differentiate each determinant column once; $\delta j=-(\nabla h_0\times\nabla Z+\nabla\sigma\times\nabla h_3)/(2\pi^2)$. These equations do not freeze the pion profile, average the centrifugal source or drop the vector response. The vacuum transverse pion mass squared in this equation is $m_\pi^2-\Omega^2$; $Z$ retains $m_\pi^2$. An exponentially localized charged tail needs $|\Omega|<m_\pi$; equality needs a separate multipole analysis.

The toroidal term does not make the rotating functional run away at these speeds. Write $j=\nabla\times A$, $A=(Z\nabla\sigma-\sigma\nabla Z)/(4\pi^2)$. Fourier transformation gives $\langle j,Gj\rangle\le\|A\|_2^2\le\|\nabla u\|_2^2/(16\pi^4)$. Also $|Tu|^2\le2(1-\sigma)$. Hence

$$R_\Omega\ge\tfrac12(1-g^2\Omega^2/(16\pi^4))\|\nabla u\|_2^2+(m_\pi^2-\Omega^2)\int(1-\sigma)+\tfrac{g^2}2\langle b,Gb\rangle.$$

Both coefficients stay positive below threshold. This is a lower bound on the functional, **not** convexity, a degree-compactness theorem or a spectral gap.

## What controls finite-frequency perturbations?

The physical charge is $Q=\int(v\cdot Tu+g\mathbf w\cdot j)$, not just the pion term. Eliminate $w_0=(gb-\nabla\cdot\mathbf E)/m^2$ by Gauss, where $\mathbf E=-\dot{\mathbf w}-\nabla w_0$. The positive Hamiltonian contains the pion kinetic and static terms and half the integral of $|\mathbf E|^2+|\nabla\times\mathbf w|^2+m^2|\mathbf w|^2+(gb-\nabla\cdot\mathbf E)^2/m^2$. At **each instantaneous shape**, including a perturbed one, complete the squares. With $e=\mathbf E+\nabla a$, $d=\mathbf w-\mathbf w^*$,

$$2(H-\Omega Q-R_\Omega)=\|v-\Omega Tu\|^2+\|e\|^2+\|\nabla\cdot e\|^2/m^2+\|\nabla\times d\|^2+m^2\|d\|^2.$$

In the conservative problem the left-hand combination $H-\Omega Q$ is conserved. Its quadratic variation at a relative equilibrium is the shape Hessian plus the squares of the **linearized** residuals, including the variations of both Proca solutions. Thus positivity on the physical shape space modulo symmetries suffices to exclude exponentially growing modes there, even with gyroscopic mixing. It is not necessary, and a positive projected block cannot exclude an unstable omitted direction. For fixed $Q$ the shape Hessian gains $\Omega^2 D\Lambda\otimes D\Lambda/\Lambda$ at the matched solution. The squared residuals cannot be deleted from an off-equilibrium energy ledger.

A test of the branch on an unrestricted three-dimensional mesh should reconstruct $v=\Omega Tu$ and $\mathbf w=w_\phi\mathbf e_\phi$, $\mathbf E=-\nabla a$. On a periodic grid with skew first derivative $D$, solve $(m^2-D\cdot D)a=gb_D$ for the **discrete** determinant density, not the continuum density or a different second derivative. Evaluate $j_D$ with the same current routine at $v=Tu$; a finite difference lacks the continuum product rule. Compare $B,Q,H-\Omega Q$, core Gauss error, and the modulus and unwrapped phase of $\int (X_0-iY_0)(X_t+iY_t)$. Its phase is $-\Omega t$ in the exact solution. Separate phase drift from shape change. Compare a free run, a small nonaxisymmetric quadrupole perturbation and reversal of $\mathbf w$ alone. The last leaves initial $H$ unchanged but changes $Q$ by $-2\Omega\Lambda_{\rm tor}$; it must not pass as the same rotor. Account for boundary flux or sponge losses before inferring decay. These are predictions for M13.5, not a report of GPU evolution.

**Exterior for Cartesian boxes.** The upper profile's last quadrature node is at $r=13.923$, inside the corners of a side-20 cube. For $D_m(r)=(1+mr)e^{-mr}/r^2$, projection on the leading charged and neutral dipoles at $8.26\lesssim r\lesssim9.92$ gave amplitudes $0.30599$–$0.30613$ and $0.331999$–$0.332004$. An exterior continuation is
$$p\simeq0.30604\sin\theta\,D_{0.35452325},\qquad Z\simeq0.33200\cos\theta\,D_1,\qquad
w_\phi\simeq0.0745\sin\theta\,D_{\sqrt3}.$$
The vector amplitude is approximate (already of order $10^{-8}$ in field magnitude). Blend between the measured fields and this expansion over $8<r<10$; use the positive vacuum branch of $\sigma$. Interpolate $p/\rho$ and $w_\phi/\rho$ before multiplication by $(x,y)$ and $(-y,x)$. For a periodic grid account for nearest translated tails or use a smooth window: wrapping the odd pion components directly introduces face jumps. Reproject the unit constraint before constructing the velocity and discrete Gauss data. The continuation is for initialization only, not part of the stationary solve.

### A finite nonaxisymmetric deformation

There is one three-dimensional channel we can address without an angular truncation. For any axial background above, take $S=\mathrm{diag}(e^\delta,e^{-\delta},1)$, $u_\delta(x)=u(S^{-1}x)$ and define $C=\cosh(2\delta)$. This breaks axial symmetry; its infinitesimal harmonic is $m_{\rm az}=2$. Re-solve both vector fields. With $E_\perp=\int(|u_x|^2+|u_y|^2)/2$ and $V_e=g^2\langle b,Gb\rangle/2$,
$$R_\Omega[u_\delta]-R_\Omega[u]\ \ge\
(C-1)\left(E_\perp-\frac{V_e}{4}-\frac{\Omega^2\Lambda_{\rm tor}}{2}\right).$$

Indeed $b_\delta(Sx)=b(x)$ and $j_\delta(Sx)=S j(x)$ by the cofactor rule. The pion gradient change is exactly $(C-1)E_\perp$; the pion mass and inertia do not change. In material Fourier coordinates put $x=k_\perp^2/(k^2+m^2)$ and $t=C-\sinh(2\delta)\cos(2\phi_k)$. The Yukawa denominator ratio is $1+x(t-1)$. The scalar density is azimuth independent, so the average inverse ratio is
$$[1+2x(1-x)(C-1)]^{-1/2}\ge 1-(C-1)/4.$$
The unperturbed toroidal transform points along $\mathbf e_{\phi_k}$ by axial symmetry and transversality in the plane. Its squared numerator acquires **the same $t$**. The concave function $t/[1+x(t-1)]$ has mean at most $C/[1+x(C-1)]\le C$. Integration against both positive spectral weights proves the claim. At the original $q=\Omega\Lambda[u]$ the fixed-charge cost satisfies the same lower bound by Legendre completion. This tests finite shears of either sign, not arbitrary spatially varying quadrupoles or their coupling to every other perturbation.

### A dynamical test with independent vector velocities

To see actual mode mixing rather than relabel a static Hessian, restrict the **phase-space action** on each computed background. Use material coordinates $x=S X$, $S=\mathrm{diag}(e^\alpha,e^\alpha,e^\beta)$, $D_s=\det S$. Pull back the pion shape and rotate its phase by $-\theta(t)$. The material velocity has components $(\dot\alpha\rho,\dot\theta\rho,\dot\beta z)$ in physical cylindrical coordinates, so the current is that velocity times $b(X)/D_s$. Use the spatial one-form
$$\mathbf w=S^{-T}[Cw_\phi(X)\mathbf e_\phi+D\nabla_X a(X)],\qquad
\mathbf E_{\rm mer}=-(1+y)S\nabla_X a(X)/D_s.$$
Gauss fixes the scalar potential, not a new dynamical amplitude. The toroidal electric field is $-\partial_t\mathbf w_{\rm tor}$ at fixed physical position. Here $w_\phi$ already contains the equilibrium angular speed. $D$ is a physical longitudinal Proca coordinate, not a gauge mode.

Write $K_i=\int|\partial_i a|^2$ for $i=\rho,z$, $K=K_\rho+K_z$, $A=m^2\int a^2$, $L=\int(gb-m^2a)^2/m^2$, $I=\int p^2$, $\kappa=g\int\rho b w_\phi$. Eliminate the cyclic phase at fixed $q=D_s I\dot\theta+C\kappa$. The potential for $(\alpha,\beta,C,y)$ at $D=0$ is
$$
\begin{aligned}
U={}&V_\pi[u(S^{-1}x)]+\frac{(q-C\kappa)^2}{2D_s I}\\
 &+\frac{(1+y)^2(e^{2\alpha}K_\rho+e^{2\beta}K_z)+A-2yK+y^2 L}{2D_s}\\
 &+\frac{C^2}2\int[e^{\beta-2\alpha} B_{w,z}^2+e^{-\beta} B_{w,\rho}^2+e^\beta m^2 w_\phi^2].
\end{aligned}
$$
The last two lines are the electric/Gauss and spatial Proca energies. $V_\pi$ includes the mass term. Add $m^2D^2(e^\beta K_\rho+e^{2\alpha-\beta}K_z)/2$. For $s=(\alpha,\beta)$, $\mathcal D=(\rho\partial_\rho,z\partial_z)$ the pion shape kinetic term is $D_s\int|\dot s\cdot\mathcal D u|^2/2$; the toroidal one is $e^\beta\int[\dot C w_\phi-C(\dot\alpha+\dot s\cdot\mathcal D)w_\phi]^2/2$.

The velocity-linear terms are important. From $-\int\mathbf E_{\rm mer}\cdot\dot{\mathbf w}_{\rm mer}+g\int\mathbf w_{\rm mer}\cdot\mathbf B$ one gets
$$K(1+y)\dot D+D\sum_i\dot s_i[-n_iA/2-y(K_i-n_iK/2)],\qquad n=(2,1),$$
by integrating $\int\nabla a\cdot\nabla\mathcal D_i a=K_i-n_iK/2$ and using the background Gauss equation. At the nearby stationary point, let $h=U''$ and $r=(\alpha,\beta,C)$. Eliminating the electric momentum fluctuation adds $(K\dot D-h_{yr}\delta r)^2/(2h_{yy})$ to the quadratic Lagrangian. Thus the shape stiffness uses the Schur complement, the $D$ mass is $K^2/h_{yy}$, and the $D\dot s_i$ coefficient gains $K h_{yi}/h_{yy}$ up to a total derivative. This fixes the skew block of $M\ddot\xi+G\dot\xi+K_{\rm eff}\xi=0$ for $\xi=(\delta\alpha,\delta\beta,\delta C,D)$.

`verify_response.py` compares the dynamical frequencies with $G=0$ and propagates an initially stationary, volume-preserving displacement $(10^{-3},-2\cdot10^{-3},0,0)$ through eight rotations with the constant linear propagator. Positive mass and stiffness control this finite system for all time. The frequencies are **not** isolated continuum eigenvalues: a finite Galerkin space cannot radiate pions into the continuum or reproduce every nonaxisymmetric perturbation.

## Which gap is bounded?

Minimizing the squares at fixed $q=Q$ gives $F_s=V+s/(2\Lambda)$ with $s=q^2$, $\Omega=q/\Lambda$. Along a smooth stationary family $dH=\Omega\,dq$. The P268 comparison chooses $s_l=3/4$, $s_h=15/4$ from $J(J+1)$; it does **not** identify $J$ with the classical charge or $\Omega$ with the transition frequency. Deformed states need not even have a single isotropic inertia tensor.

For any two candidate shapes $l,h$ that each beat the other at their own charge, subtraction gives

$$\frac{3}{2\Lambda_h}\le F_{15/4}(h)-F_{3/4}(l)\le\frac{3}{2\Lambda_l}.$$

This is directly testable without global minimality. For the envelope on one common admissible set, let $m_0$ be **a lower bound** on all static energies, $t$ a trial, $L=\inf F_{3/4}$ and $H_h\le F_{15/4}(u)+\epsilon$ for every admitted $u$. Since $5F_{3/4}=4V+F_{15/4}$,

$$H_h-L\le\frac{3}{2\Lambda_t}+\frac45(V_t-m_0)+\epsilon.$$

[Lean](../../../../formal/Emergence/NonrigidClock.lean) proves the comparisons and the sufficient condition $\Lambda_t\ge81/50$, $4(V_t-m_0)/5+\epsilon<2/27$ for a gap below one. In particular, **if** P268's static profile minimizes $V$, the optimized gap is no larger than its rigid value ($0.925450$ numerically). Its numerical energy alone is an upper bound, not that lower bound. Nonattainment could describe angular momentum escaping into a tail rather than a localized clock.

The same envelope argument permits quantum shape mixing in the restricted case of a common form domain with $H_s=H_0+sA$, $A>0$: take $V=\langle H_0\rangle$ and $1/(2\Lambda)=\langle A\rangle$ on normalized states. The needed expectation is of **inverse** inertia. A classical inertia is not that expectation. Spin-dependent domains, additional collective axes, Coriolis terms and loop matching can invalidate this form. No spin-projected quantum pole or lifetime follows from a classical solution.

## Making the neutral rotor visible

P267's gauge-sector contract specifies a neutral Adkins–Nappi body. Neutrality permits a magnetic transition, but the five Weyl charges alone do not supply its coefficient. Here is a specific extension, not a reinterpretation of the minimal model. Couple the massless Maxwell field $F$ to the *existing* vector field by

$$\mathcal L_{\rm mix}=\eta\chi(\mathbf E_\gamma\cdot\mathbf B_w+\mathbf B_\gamma\cdot\mathbf E_w),\qquad \chi=\mathbf n\cdot\boldsymbol\pi,\quad \mathbf B_w=\nabla\times\mathbf w.$$

Equivalently this is $-\eta\chi F_{\mu\nu}\widetilde W^{\mu\nu}/2$ for $F\widetilde F=-4\mathbf E\cdot\mathbf B$. It is local, gauge invariant, parity even for pseudoscalar $\chi$, and linear in the electric fields. It shifts the canonical momenta without adding a negative electric kinetic term. In a wall EFT one way to generate it is a pair of heavy vectorlike Dirac species with equal electric charge $e_4$, opposite vector couplings $\pm h$, and opposite mass phases $\pm\lambda\chi$. In the axial Jacobian convention $\theta\mathcal F\widetilde{\mathcal F}/(16\pi^2)$ per Dirac mass phase, summing $\pm\lambda\chi(e_4F\pm hW)\widetilde{(e_4F\pm hW)}$ cancels both diagonal terms, leaving $|\eta|=|\lambda e_4h|/(2\pi^2)$ at low momentum. This is a possible heavy sector, not an identification with P267's massless Weyls. It requires matching the parity-even terms as well. We report power per $\eta^2$; setting $e_4=0.1,\lambda=h=1$ merely illustrates a weak probe.

To first order in $\eta$, the strong solution is unchanged. The induced polarization and magnetization are $\mathbf P=\eta\chi\mathbf B_w$, $\mathbf M=\eta\chi\mathbf E_w$. Then $\rho_\gamma=-\nabla\cdot\mathbf P$, $\mathbf J=\dot{\mathbf P}+\nabla\times\mathbf M$ are conserved identically and the total charge vanishes. For $\mathbf n$ parallel to the isorotation axis there is **no periodic source**. For $\mathbf n=\hat x$, $\chi=\Re[p\exp(i\phi-i\Omega t)]$. The radiating harmonic has azimuthal number one. At zero speed the hedgehog dipole per unit coupling is $-(4\pi/3)\int r^2\sin F\,a'\,dr$ along the selected axis. It is not necessary to assume a point dipole at finite speed.

Use spatial Fourier phase $e^{-i\mathbf k\cdot\mathbf x}$. For phasors, $J=i(\mathbf k\times M-\Omega P)$ and $\rho=-i\mathbf k\cdot P$. At $\mathbf k=k(\sqrt{1-v^2},0,v)$ the azimuthal integral of $e^{i\phi}(A_\rho\mathbf e_\rho+A_z\hat z)e^{-i\xi\cos\phi}$ is $\pi((J_0-J_2)A_\rho,i(J_0+J_2)A_\rho,-2iJ_1 A_z)$, with Bessel argument $\xi=k\rho\sqrt{1-v^2}$. Integrate **amplitudes** including $e^{-ikvz}$ before squaring. The time-averaged outgoing power in Heaviside–Lorentz units is

$$P_\gamma=\frac{\Omega^2}{32\pi^2}\int_{S^2}|J_T(\Omega\hat k)|^2\,d\hat k.$$

A circular point dipole of amplitude $d$ gives $\Omega^4d^2/(6\pi)$. In a slow drift along the conservative branch, energy balance gives $\dot q\simeq-P/\Omega$. The ratio $q\Omega^2/(2\pi P)$ measures the local number of rotations for an order-one fractional charge change, **not** an exponential lifetime. This assumes no significant other losses and adiabatic following; the transverse spurion breaks the pure internal symmetry. A classical signal at $\Omega$ is not a photon at the P268 level separation.

### Inclusive photon plus conversion power

Sum over all final states created by **one insertion of this prescribed conserved source**, with no cut distinguishing a collinear Weyl pair from the photon. Keep the leading massless vacuum-polarization correction, not all radiative corrections to the soliton. With $x=s/\Omega^2$, $k=\Omega\sqrt{1-x}$, current conservation gives $|\mathbf J|^2-|\rho|^2=|J_T|^2+x|J_L|^2$. Define

$$K(x)=\sqrt{1-x}\,\frac{\int(|J_T(k)|^2+x|J_L(k)|^2)\,d\hat k}{\int |J_T(\Omega)|^2\,d\hat k}.$$

For a nonzero source $K(0)=1$. At spacelike subtraction momentum $\mu$, the massless Weyl cut has weight $\beta\,ds/s$, $\beta=e_4^2\sum_i q_i^2/(24\pi^2)$, $\sum q_i^2=220$. The corresponding photon weight is fixed by $\mu^2D_E(\mu^2)=1$: subtract $\beta\int ds\,\mu^2/[s(s+\mu^2)]$ with the **same** lower regulator. The combined first-order correction is finite:

$$\frac{P_{\rm incl}}{P_\gamma}=1+\beta\left[\log\frac{\Omega^2}{\mu^2}+\int_0^1\frac{K(x)-1}{x}\,dx\right]+O(\beta^2).$$

Here $\eta$ is defined with the subtracted photon field. For a point magnetic dipole $K=(1-x)^{3/2}$, giving $2\log2-8/3$ for the integral, **not** $-11/6$. The source below is evaluated at finite wavelength, including polarization and longitudinal conversion. This cancellation is a restricted, collinear-safe power observable. A quantum lifetime additionally needs the spin-resolved transition current, recoil, virtual matching and all degenerate channels of the dynamical emitter; the source calculation does not supply them. Frequencies above P267's $0.5$ matched-body window are parent-model probes, not predictions of its slow-probe theory.

## Replay

From the repository root with the project Python environment activated, use the archived [upper profile](p271_upper.npz) to reproduce the coupled evolution and signal directly. To solve the equilibrium again without overwriting the archive, use the subsequent commands:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
attempt=proposals/P271-nonrigid-rotating-clock/attempts/0001
python "$attempt/verify_response.py" --profile "$attempt/p271_upper.npz"

# Independent regeneration of the fields:
out=$(mktemp -d)
cp "$attempt"/verify_*.py "$out/"
python "$out/verify_p271.py" --export-profile "$out/upper.npz"
python "$out/verify_response.py" --profile "$out/upper.npz"
```

Compare `$out/results.json` with [results.json](results.json), and the response commands' standard output with [response.json](response.json). Use the actual profile, not the rounded numbers in the text. Without `--profile` the response script checks only symbolic identities, cancellation of the resolution logarithm and the analytic Gaussian source with interfering electric and magnetic amplitudes. It does not evolve a soliton. The archived `seconds` field measures run time, not physical time.
