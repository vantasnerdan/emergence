# P271: independent charged/longitudinal axial rotating branch

This calculation uses the P268 parameters `f_pi=m_pi=1`, `m_V=sqrt(3)`, `g=15`, the same pion normalization, and nonzero degree-one vacuum boundary conditions. Its outputs are classical relative equilibria and fixed-Casimir **energy proxies**, not quantized poles or a clock lifetime. `verify_p271.py` is standalone: the repository runner may copy that one file to an empty directory. An ordinary run writes only its adjacent `results.json`; `--export-profile path.npz` additionally exports the primary `R=14` upper-proxy physical fields. The unchanged consumed NPZ is 510,296 bytes, SHA-256 `837c66aba378543bd2b375daabf7f1d2f30d61909b70034c8114304fc7b146a6`; the final copied-file replay reproduced these exact bytes.

## Actual two-dimensional variational problem

In spherical coordinates, write

\[
 U=\sigma+i\tau\cdot(P\cos(\phi-\Omega t),P\sin(\phi-\Omega t),Z),\qquad
 q=(\sigma,P,Z),\quad q^2=1.
\]

Every field below depends independently on `(r,theta)`, with reflection symmetry `sigma,P` even and `Z` odd under `z -> -z`. This is an equivariant axial field problem, not the spherical six-ODE branch. In particular, both the pion angle and its internal meridional orientation may deform. Set `rho=r sin(theta)`. The baryon density and current in the sign convention shared with P268/M13.2 are

\[
 b=\frac{P\det(q,q_r,q_\theta)}{2\pi^2r^2\sin\theta},\qquad
 B_\phi=\Omega\rho b.
\]

Thus a hedgehog gives `b=-F' sin(F)^2/(2 pi^2 r^2)>0`. The electrostatic potential `w` and the toroidal vector per unit angular velocity `a=omega_phi/Omega` obey **different** elliptic problems:

\[
 K_0w=gb,\quad K_0=-\Delta+m_V^2;
 \qquad K_1a=g\rho b,\quad K_1=-\Delta+\rho^{-2}+m_V^2.
\]

Here the scalar Laplacian acts on axisymmetric scalar components; the extra `rho^-2` is the toroidal vector connection. Regularity requires `a=O(rho)` on the axis. Eliminating both fields gives

\[
 V=\int\!d^3x\left[\frac12\left(|q_r|^2+\frac{|q_\theta|^2}{r^2}
           +\frac{P^2}{\rho^2}\right)+1-\sigma\right]
       +\frac12\langle gb,K_0^{-1}gb\rangle,
\]
\[
 \Lambda=\int\!d^3x P^2+\langle g\rho b,K_1^{-1}g\rho b\rangle>0,
 \quad R_\Omega=V-\frac{\Omega^2}2\Lambda,
 \quad J=\Omega\Lambda,\quad E=V+\frac{\Omega^2}2\Lambda.
\]

The independently varied source in the shape equation is `g(w-Omega^2 rho a) delta b`; freezing the vector sources or their deformation is not the solved equation. At fixed proxy spin norm `j=sqrt(s)`, the functional is `V+s/(2 Lambda)`. The labels `s=3/4,15/4` only select two classical momenta. The calculation makes no quantum-spectrum identification.

## Discretization and regular chart

Cubic B-splines on `r=0.4 sinh(xi)` and even Legendre functions in `mu=cos(theta)` represent two independent log-shape fields `A,C`. Their degree-`l` radial factors vanish as `r^l` at the origin. The common radial coefficient has zero first derivative there. Let `t(r)=tan(F_static(r)/2)`, `h(r)=exp(-(r/0.7)^4)`, and

\[
 u=(e^A\sin\theta,e^C\cos\theta),\quad d=u\cdot u,\quad S=(2A+C)/3,
 \quad v=t\exp[-h(\log d-2S)]u,\quad
 q=\frac{(1-v^2,2v_1,2v_2)}{1+v^2}.
\]

Near the origin `h=1+O(r^4)`, so the pion field is a smooth anisotropic Cartesian linear map rather than a singular log-coordinate deformation. At infinity `h -> 0`, so the two independent pion tails are represented directly. Subtracting the common mean log-scale `2S` is essential: under a common shift `A,C -> A+epsilon,C+epsilon`, `v -> exp(epsilon) v` at **every** radius. The two local logarithmic-coordinate Jacobian has determinant exactly one, since `(partial_A+partial_C)(log d-2S)=0`. Omitting `2S` incorrectly pins the pion amplitude on the shell `h=1/2`; that exploratory chart and its numerical values were rejected. The executable checks the actual common-amplitude response to prevent this wrong variant from returning. The static spherical BVP supplies the reference chart only: all retained charged and longitudinal shape coefficients vary at finite Omega. The charged reference correction

\[
 A_{tail}=(1-\kappa)r+\log(1+\kappa r)-\log(1+r),\qquad
 \kappa=\sqrt{1-\Omega^2}
\]

is the origin-normalized ratio of massive `l=1` Yukawa tails. Neutral tails have mass `1`. There is no artificial finite-Omega use of P268's angularly averaged pion mass. Corrections vanish at the outer boundary; massive vector fields use homogeneous outer Dirichlet data. Scalar even harmonics and independent odd-`l` associated-Legendre toroidal harmonics solve both vector problems. Radial/angular quadrature is applied to the nonlinear density before harmonic projection, not after averaging it.

The first variation is assembled from the exact local variation of `q,q_r,q_theta,b` and both eliminated vector terms. Local complex-step differentiation evaluates only the analytic six-variable chart, not the nonlinear PDE solve or a total-energy subtraction. L-BFGS finds the stationary branch; directional scalar finite differences discriminate errors in that first variation. The two-dimensional regulator and larger-domain comparison are recorded in `results.json`.

## Finite-Omega stability meaning

The full retained charged/longitudinal **shape** Hessian differentiates the same reduced `R_Omega`, including the electric positive Schur complement, toroidal negative Schur complement, their source derivatives, and finite-Omega coupling. Its generalized eigenvalues use the pion kinetic metric `M_ij=integral (partial_i q) dot (partial_j q) d^3x`, not the Euclidean coefficient norm. At fixed `J`, the exact correction is

\[
 H_J=H_{R_\Omega}+\frac{\Omega^2}{\Lambda}(\nabla\Lambda)(\nabla\Lambda)^T.
\]

The finite-dimensional `H_R>0` criterion controls the augmented energy in this tested shape sector; completing the canonical momentum/Proca squares includes their finite-Omega mixing (the independent full-Hamiltonian derivation is in the companion response calculation). It does **not** give actual normal-mode frequencies. A position-dependent axial phase twist contributes `integral P^2 |grad chi|^2/2 >=0`, with the constant phase an exact symmetry. Nonaxisymmetric/odd-reflection modes, arbitrary radiation, the continuum limit, and quantum stability are not inferred from this test. The mass metric is not truncated by deleting small physical directions.

A deliberately wrong electric Schur sign is tested on the very same rotating background and retained space; its negative mode is an exposing control, not a second physical branch.

## Export interface

`p271-axial-profile-v1` is compressed NPZ. The ascending axes are `r` and `mu=cos(theta)`, covering the full `-1<mu<1` domain. Physical arrays have shape `(len(r),len(mu))`. Keys are:

- `sigma`, `pi_rho`, `pi_z`, each also with `_r` and `_theta` derivatives;
- `omega0`, `omega0_r`, `omega0_theta`;
- `omega_phi`, `omega_phi_r`, `omega_phi_theta` (already multiplied by Omega);
- `B0`, scalar `Omega`, `J`, `E`, and `conventions_json`;
- `radial_weights` integrates `dr`, **without** `r^2`; `mu_weights` integrates `dmu`. Thus `d^3x=2 pi r^2 radial_weights[:,None] mu_weights[None,:]` after azimuthal integration.

Three-dimensional reconstruction is exactly the ansatz above; the spatial vector is `omega_phi*(-sin(phi),cos(phi),0)`. Derivatives are at fixed `theta` or `r`, and `partial_mu=-partial_theta/sqrt(1-mu^2)`. The quadrature grid avoids coordinate singularities. Exact axis samples are additionally supplied as `axis_mu=[-1,+1]`, `axis_q`, `axis_q_r`, `axis_q_theta`, `axis_omega0`, `axis_omega0_r`, and `axis_omega_phi_theta`; `q` has component order `(sigma,pi_rho,pi_z)`. At the origin `origin_q=(-1,0,0)`; `origin_pion_cartesian_slopes` gives the charged and longitudinal linear slopes, and `origin_omega0` gives the scalar potential. On either axis `pi_rho=omega_phi=0`, while scalar fields are even. `spline_knots`, `shape_coefficients`, the reference PPoly `reference_spline_x,c`, and full cubic radial `electric_radial_coefficients,toroidal_radial_coefficients` additionally permit exact evaluation without interpolating quadrature nodes. Far fields tend to vacuum with the stated charged, neutral, and Proca masses. These conventions, rather than an arbitrary Cartesian interpolation of component axes, define the GPU consumer.

## Numerical outcome

The final copied-file standalone run completed in **40.29 s**, with all numerical libraries pinned to one thread and a 4 GiB process address-space cap. Static recovery is `M=26.7516732645`, `Lambda=1.6208323668`, compared with P268's `26.751675286` and `1.62083304`. Degree-one baryon number differs from one by at most `2.3e-12` on the recorded branch.

| Classical spin norm | s | Omega | E | Lambda_pi | Lambda_toroidal |
|---|---:|---:|---:|---:|---:|
| sqrt(3/4) | 0.75 | 0.5087228111 | 26.9774307655 | 0.9882812525 | 0.7140709548 |
| sqrt(15/4) | 3.75 | 0.9350471988 | 27.7782216636 | 1.3292925937 | 0.7417169804 |

Thus the upper proxy is realized with `Omega<1`; no near-threshold extrapolation or claimed endpoint is needed. The **classical proxy energy difference is 0.8007908981**, leaving `0.1992091019` below the pion mass. This differs from the static leading rigid value `0.9254504233`. The finite-Omega states are stationary in 210 independent shape coefficients (34 radial elements, angular degrees 0,2,4); their preconditioned first-variation norms are at most `5.7e-7`.

At `Omega=0.7`, the actual axial values are `J=1.25724041`, `E=27.21497510`, hence `R=26.3349068`, **below** P268's spherical trial `R=26.3415672`. This comparison exposes the rejected pinned-shell chart, not just its solver residual.

Nonradial deformation is resolved in **both** pion variables. At the upper proxy, the angular RMS variation of `F=arccos(sigma)` is `6.1394%` of its full spatial RMS; the weighted meridional orientation displacement is `0.1023993 rad`. The baryon STF axial quadrupole divided by the baryon mean-square radius is `-0.0161597`, and the baryon RMS radius is `0.42209134`. At the lower proxy these values are `1.2470%`, `0.0180625 rad`, `-0.00602288`, and `0.40985140`. These are baryon-density/shape diagnostics, not electromagnetic or gravitational transition moments.

The independent larger regulator uses 46 radial elements, angular degrees through 6, scalar harmonics through 10, toroidal harmonics through 11, 28 polar quadrature nodes, and `R=24` rather than `14`. At the **same upper Omega**, `delta J=8.71345e-6`, `delta E=1.07857e-5`. Evaluating `V+j^2/(2 Lambda)` removes the first-order Legendre mismatch: its upper fixed-spin trial energy changes by only `2.61223e-6`, much smaller than the `0.1992` threshold margin. This is a combined mesh/angular/domain comparison of the upper state, not a rigorous error enclosure for a gap or a proof of a global minimum. The lower state's charged mass is `0.86093`; its outer-quarter pion inertia fraction is `6.5e-9`.

The upper charged tail mass is `kappa=0.35452325`, distinctly nonzero, while the neutral mass is one. The outer-quarter pion inertia fraction drops from `9.10e-5` at `R=14` to `4.53e-7` at `R=24`; the corresponding sigma-model gradient-energy fractions are `8.97e-7` and `3.51e-9`. These fractions, the matched asymptotic chart, and the actual domain comparison support localization on the sampled branch. They are not analytic exterior upper bounds and say nothing about an uncomputed `Omega -> 1` endpoint.

The upper-point retained fixed-Omega Hessian has lowest pion-metric eigenvalue `0.22861693`; at fixed spin it is `0.24625357`. The next fixed-Omega values are `0.37482718`, `0.42941416`, and `0.57228058`. Reversing the electric Schur sign instead gives `-90.82016`, an unambiguous wrong-variant rejection. Eigenpair residuals are below `2.7e-12` in the finite kinetic metric. These values are curvature diagnostics, not frequencies. Actual kinetic-metric whitening gives an antisymmetry norm `0.0182128` at derivative step `1e-4`; increasing that step to `1e-3` reduces the antisymmetry to `0.00288771` and moves the lowest curvature by only `6.36e-7`. The **entire** whitened operator changes by `0.0171345`. Subtracting this observed operator change and half the antisymmetry norm from the smallest curvature leaves `0.202376>0`. This is empirical finite-difference/symmetry sensitivity, not a proved derivative-error bound; it makes clear why the tiny eigensolver residual alone is not the stability evidence.

Directional total-Routhian finite differences agree with the assembled first variation to `4.9e-9` absolute on the compared states. Pointwise unit-norm defects are below `7e-16`; the actual common-amplitude chart response is correct to `1.4e-15`. A separate exported-file read reconstructs the stored-density integral `B=1.000000000001856` and canonical collective spin `J=1.936491700917758` from the physical arrays and quadrature weights, with finite axis/origin values; this is a consumer-format consistency check, not independent verification of the PDE.

These are finite numerical evidence, not interval bounds. No global minimizing theorem, exact branch endpoint, all-sector stability theorem, quantum pole, inclusive width, or substrate closure is asserted here. The companion calculation owns the independent canonical coupled-mode and radiation consumers.
