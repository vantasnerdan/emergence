# P269 Attempt 0001: Conditional Custodial Symmetry and Charge-Weighted RG

**Scope:** one-loop regulated Wess–Zumino kernels, the linearized massless five-Weyl-plus-photon weak-coupling RG control, and a separately **assumed** conformal-RG template. This does not construct a microscopic custodial wall theory, prove all-orders protection, or derive a four-dimensional CFT. No registry claim is proposed. The microscopic Frontier 2 interface remains open.

**Producer:** `verify_p269.py`; numerical output: `results.json`. The comparison target is the illustrative speed-mismatch benchmark `1e-15`, not a universal observational bound on every possible species. All Part 2 masses and momenta below are dimensionless in units of the positive cutoff scale `Lambda`.

## 1. Collins normalization, including the universal term

[Collins et al., gr-qc/0403053v4, Eq. (A.2)](https://arxiv.org/pdf/gr-qc/0403053) give

$$I_f=\int_0^\infty x[f'(x)]^2\,dx,\qquad
\xi_f=\frac{g_Y^2}{6\pi^2}(1+2I_f),\qquad
\Delta c_f=\frac{\xi_f}{4}+O(g_Y^4).$$

The `1` cannot be omitted. The former `2 g_Y^2 I_f/(3 pi^2)` expression agrees only at `I_f=1/2`. This correction agrees with the merged P267 oracle `scripts/verify_marvin_sympy.py` without modifying frozen P267 files.

| Preferred-frame propagator cutoff | `I_f` | `xi`, `g_Y=0.01` | `Delta c=xi/4` |
| --- | --- | --- | --- |
| `exp(-x^2)` | `1/2` | `3.377372788e-6` | `8.443431970e-7` |
| `exp(-x)` | `1/4` | `2.533029591e-6` | `6.332573978e-7` |
| `1/(1+x^2)` | `1/3` | `2.814477323e-6` | `7.036193308e-7` |

These are the leading `m/Lambda -> 0` Yukawa control, independent of the cutoff scale but dependent on its shape. The rational cutoff is a smooth multiplicative cutoff, not a claim of Lorentz-covariant Pauli–Villars subtraction. The radial exponential is adequate for this integral but is not used for the smooth two-leg derivative at the origin in Part 2.

The algebraic dual-kinetic identity

$$c_\gamma^2-v_F^2=\frac{Z_A}{Z_A+Z_F}(c_A^2-v_F^2)$$

is also replayed. It assumes a common matter cone **at that matching step**. It does not justify imposing a common fermion speed during the unequal-charge RG flow below.

## 2. Conditional custodial supersymmetric kernel

### 2.1 Regulated model and exact cancellation

Use three chiral multiplets, a local cubic superpotential `y Phi1 Phi2 Phi3`, and a common spatial superfield kernel `K=1/f`. To obtain the equal-denominator massive kernels actually tested here, regulate the **quadratic mass term as well as the Kahler term**:

$$S_K=\int d^4x\,d^4\theta\sum_a\bar\Phi_a K\Phi_a,
\qquad W=m\Phi_2K\Phi_3+y\Phi_1\Phi_2\Phi_3.$$

`K` is a positive, even spatial operator commuting with the supercharges; its insertion in the holomorphic quadratic term preserves supersymmetry. Eliminating the auxiliary fields gives propagators `f/(p^2+m^2)`, local mass-cubic cross terms, and the auxiliary-field cutoff in the quartic vertex. The soft scalar quadratic term is likewise multiplied by `K`, giving `m_s^2=m^2+m_soft^2` in the scalar denominators. A **Kahler-only** regulator with an unmodified local mass instead has momentum-dependent effective masses; that different massive model is not calculated here.

Let `p_±=p±q/2`, `D_f±=p_±^2+m^2`, `D_s±=p_±^2+m_s^2`, and

$$F(q)=f(|\mathbf p+\mathbf q/2|)f(|\mathbf p-\mathbf q/2|),\qquad
\mathcal D=\partial_{q_0}^2-\tfrac13\nabla_{\mathbf q}^2.$$

The normalized one-loop kernels are

$$K_F=-\frac{p^2-q^2/4}{D_{f+}D_{f-}},\quad
K_Q=\frac12\left(D_{s+}^{-1}+D_{s-}^{-1}\right),\quad
K_T=-\frac{m^2}{D_{s+}D_{s-}}.$$

At `m_s=m`, the exact identity

$$K_F+K_Q+K_T=\frac{q^2}{2D_{f+}D_{f-}}$$

makes `D[F(K_F+K_Q+K_T)]|_0=0` pointwise wherever the kernels are defined, for every admissible smooth cutoff. The massless statement is understood with an IR regulator/limit at the singular loop origin. This is an exact identity of the specified **one-loop** kernels, not an all-orders theorem for the substrate.

### 2.2 Explicit two-leg Leibniz derivative

Write `r=|p_vec|`, temporarily with `Lambda=1`. The two legs give

$$\partial_{q_i}F|_0=0,\qquad
\partial_{q_i}\partial_{q_j}F|_0
=\tfrac12\left(f\,\partial_i\partial_j f-\partial_i f\,\partial_j f\right).$$

Consequently

$$H_f(r):=-\tfrac13\nabla_q^2F|_0
=-\tfrac16\left(ff''+\frac{2ff'}r-f'^2\right),\qquad
\mathcal D(FK)|_0=f^2\mathcal D K|_0+H_f K|_0.$$

For `x=r/Lambda`, restore `1/Lambda^2` in `H_f` and take derivatives with respect to `x`. In the numerical units:

$$H_{\rm Gaussian}=e^{-2r^2}=f^2,\qquad
H_{\rm rational}=\frac{3+r^2}{3(1+r^2)^4}\ne f^2.$$

Both are checked symbolically against direct differentiation of the two legs. Inserting `H=f^2` for the rational cutoff changes its soft integral by **2.40514%** at `m_f=1e-4`, `m_soft=1e-4`; this is an exposing control, not a permissible alternative prescription.

### 2.3 Soft integral and stable reduction

After the exact `p0` integral, put `E_f=sqrt(r^2+m^2)`, `E_s=sqrt(r^2+m_s^2)`. Then

$$I_0=\int dp_0 K|_0=\pi\left[\frac1{E_s}-\frac1{E_f}-\frac{m^2}{2}\left(\frac1{E_s^3}-\frac1{E_f^3}\right)\right],$$

$$I_d=\int dp_0\mathcal D K|_0=\pi\left[\frac{m_s^2}{4E_s^5}
+\frac{m^2(2r^2-3m_s^2)}{24E_s^7}
-\frac{m^2(8r^2+3m^2)}{24E_f^7}\right].$$

The raw dimensionless loop and physical leading speed shift in the P267 normalization are

$$I_{\rm soft}=\int_0^\infty dr\,r^2(H_f I_0+f^2I_d),\qquad
\Delta c_{\rm soft}=-\frac{g_Y^2}{4\pi^3}I_{\rm soft}.$$

There is **no regulator-dependent fit** of this prefactor. For the pure fermion kernel,

$$\lim_{m\to0}I_F=-\pi\left(\frac16+\frac{I_f}{3}\right)
=-\frac\pi6(1+2I_f),$$

which recovers exactly the full Collins expression in Part 1. The finite `m_f=1e-4` raw fermion references are `-1.04719710954244` (Gaussian) and `-0.872664193845548` (rational); ratios in the output use the exact leading Collins limits `-pi/3` and `-5pi/18`, respectively, not an approximate heavy-scalar reference.

To avoid cancellation of much larger IR terms, use the exact total derivative

$$r^2 I_d=P'(r),\quad
P=\frac{\pi r^3}{24}\left[2(E_s^{-3}-E_f^{-3})-m^2(E_s^{-5}-E_f^{-5})\right],$$

$$I_{\rm soft}=\int_0^\infty\left[r^2H_f I_0-(f^2)'P\right]dr.$$

The boundary term vanishes for the stated positive masses and cutoffs. Differences of inverse powers are evaluated with `log1p(m_soft^2/(r^2+m^2))` and `expm1`, so exact SUSY gives numerical zero without subtracting independent loops. The explicit Leibniz integral and the integrated-by-parts integral agree within `4.6e-18` in raw units at `m_soft=1e-4` for both cutoffs. Integration extends to infinity, with splits at the physical mass scales. QUADPACK errors in JSON are numerical estimates, not rigorous enclosures or uncertainties on omitted loops/model assumptions.

For `m_f/Lambda=1e-4`, `g_Y=0.01`:

| `m_soft/Lambda` | Gaussian `Delta c` | Rational `Delta c` |
| --- | --- | --- |
| `0` | exactly `0` | exactly `0` |
| `1e-6` | `1.9677330e-17` | `1.9245768e-17` |
| `5e-6` | `4.9192056e-16` | `4.8113152e-16` |
| `1e-5` | `1.9675233e-15` | `1.9243671e-15` |
| `1e-4` | `1.9447193e-13` | `1.9015631e-13` |
| `1e-3` | `1.5845706e-11` | `1.5414162e-11` |
| `1e-2` | `1.0123362e-9` | `9.6929551e-10` |
| `1e-1` | `4.4009341e-8` | `4.0142978e-8` |

At `1e-6`, the quadrature error estimates on `Delta c` are `4.82e-24` and `3.81e-24`. The small-soft-mass behavior is quadratic with the logarithmic scale dependence expected from `O((m_soft/Lambda)^2 log(Lambda/m_f))`; it is not a cutoff-independent universal soft-mass bound. The `5e-6` samples clear the target, whereas `1e-5` does not.

### 2.4 Preserved exposing mutations, including the mass term

**M1a:** `m_soft/Lambda=100` decouples the scalar partners, leaving `0.99529971` (Gaussian) and `0.99528690` (rational) of the corresponding leading Collins shifts.

**M1b:** replace **only the quartic/auxiliary** cutoff `F(q)` by `f(r)^2`, retaining `F(q)` in both `K_F` and `K_T`. At equal masses, the unweighted derivative of the total kernel still vanishes, but the cutoff derivative leaves

$$I_{\rm M1b}=\int dr\,r^2H_f\int dp_0(K_{F0}+K_{T0})
=-\pi\int_0^\infty dr\,\frac{r^2H_f}{\sqrt{r^2+m^2}}.$$

The previously omitted trilinear term is explicitly calculated:

$$I_{{\rm M1b},T}=-\frac{\pi m^2}{2}\int_0^\infty\frac{r^2H_f}{(r^2+m^2)^{3/2}}dr.$$

| Cutoff | Raw `K_T` contribution | `K_T` contribution / Collins | Full M1b / Collins |
| --- | --- | --- | --- |
| Gaussian | `-1.298782532e-7` | `1.240245960e-7` | `0.7499998685` |
| Rational | `-1.263293611e-7` | `1.447627844e-7` | `0.6999998462` |

The separate `F` and `T` integrals agree with the combined `-pi/E` integral within `1e-13`. Thus both controls restore unsuppressed Lorentz violation; cancellation is not being hidden by neglecting `O(m^2)`.

## 3. Actual charge-weighted weak RG: five Weyl speeds and one photon

### 3.1 Coefficients, domain, and sign

Use the canonical interaction `e q_i psi_i^dagger sigma^mu A_mu psi_i` with `q={1,5,-7,-8,9}`. The set has `sum q=0`, `sum q^3=0`, and `sum q^2=220`. Assume all five Weyl fermions remain massless throughout the window, only this Abelian gauge interaction contributes to their running, speeds are close to one, and no thresholds intervene. This is a conditional weak-EFT control, not a derived wall-to-UV spectrum.

For `beta=d/d ln mu`, [Anber–Donoghue, arXiv:1110.0132, Eq. (1)](https://arxiv.org/html/1110.0132v1#S2.E1) give the Dirac-QED speed beta functions. Expanding their photon factor `(c_gamma^2-c_f^2)/(c_f c_gamma)` gives `2(delta_gamma-delta_f)`. Expanding their fermion rational factor gives `8/4=2`. Hence the coefficients in units `e^2/(16 pi^2)` are `8/3` for a **Dirac photon loop** and `16/3` for an external fermion. One Weyl loop halves the photon polarization; it does not halve the external-chirality self-energy. Charge weighting therefore gives

$$\frac{d\delta_i}{dt}=\frac{e^2}{16\pi^2}\frac{16}{3}q_i^2(\delta_i-\delta_\gamma),\qquad
\frac{d\delta_\gamma}{dt}=\frac{e^2}{16\pi^2}\frac43\sum_i q_i^2(\delta_\gamma-\delta_i),$$

$$\frac{de}{dt}=\frac{b_0 e^3}{16\pi^2},\quad b_0=\frac23\sum_iq_i^2=\frac{440}{3},\quad t=\ln(\mu/\Lambda_{\rm UV}).$$

For IR time `s=-t>=0`, **all right-hand sides change sign**. Thus the charge and all relative speeds decrease toward the IR; the old single coefficient `A=8/3` combined with `b0=440/3` was not this theory.

The exact invariant is `sum delta_i+4 delta_gamma`. The positive quadratic form `V=sum delta_i^2+4 delta_gamma^2` obeys

$$\frac{dV}{ds}=-\frac{2e^2}{16\pi^2}\frac{16}{3}\sum_iq_i^2(\delta_i-\delta_\gamma)^2\le0.$$

This establishes the IR-attractive common-speed line, but not rapid convergence over a finite scale window.

### 3.2 Initial data, analytic matrix solution, and numbers

Take `e(UV)=0.1`, `delta_gamma(UV)=0`, and each `delta_i(UV)=Delta_0=8.443431970e-7`. These are explicitly chosen UV data: neither the UV charge nor this Yukawa-inspired mismatch pattern is inferred from an IR value or derived from the wall. The largest individual and aggregate UV loop factors are `0.00512938` and `0.01393166`; they decrease in the IR. Corrections beyond linear speed mismatch and one-loop running are not included.

For `x_i=delta_i-delta_gamma`, `L=19 ln 10`,

$$\frac{dx}{ds}=-\frac{e^2}{16\pi^2}Mx,\quad
M=\frac{16}{3}\operatorname{diag}(q_i^2)+\frac43\mathbf1(q_j^2)^T,$$

$$e^2(s)=\frac{e_0^2}{1+b_0e_0^2s/(8\pi^2)},\quad
x(s)=e^{-\tau(s)M}x(0),\quad
\tau(s)=\frac{\ln[1+b_0e_0^2s/(8\pi^2)]}{2b_0}.$$

The similarity transform `D M D^-1`, `D=diag(|q_i|)`, is symmetric positive definite, permitting an unambiguous matrix exponential. A separate integration of **all six speed offsets plus the charge** agrees with the analytic mismatches to `3.31e-13` in units of `Delta_0`; the weighted invariant error is `8.88e-16` in those units.

At 19 decades, `e(IR)=0.07427477668` and `delta_gamma(IR)=2.863024287e-7`:

| `q_i` | Retained initial photon mismatch | `delta_i(IR)-delta_gamma(IR)` |
| --- | --- | --- |
| `1` | `0.6523564067` | `5.508126940e-7` |
| `5` | `0.4740578269` | `4.002675011e-7` |
| `-7` | `0.3393266375` | `2.865081379e-7` |
| `-8` | `0.2725468437` | `2.301230734e-7` |
| `9` | `0.2099652379` | `1.772827202e-7` |

There is **no single retained percentage** and no common running fermion speed. Every mismatch in this control remains more than eight orders above `1e-15`. The flow is asymptotically logarithmic (a matrix of powers of `log`), not incapable of eventual convergence; the result is failure over the stated 19-decade window and initial data, not a claim that every possible tuned UV datum fails.

## 4. Separate assumed conformal-RG template

The following equations are a phenomenological template with a Banks–Zaks-shaped beta function, **not** a calculated Banks–Zaks gauge theory, not a microscopic four-dimensional CFT, and not a fixed point derived from the preceding IR-free five-Weyl sector:

$$\frac{dg}{ds}=\tfrac12g^3(1-g^2),\quad g(0)=0.8,\quad
\gamma_{\rm LV}(g)=\gamma_*g^2,\quad
\frac{d\Delta c}{ds}=-\gamma_*g^2\Delta c.$$

The values `gamma_*={0.25,0.5,1,1.5}` are **assumed**. With `v0=1/0.8^2-1=0.5625`, the analytic integrated exposure is

$$v(s)=W(v_0e^{v_0-s}),\quad J(s)=\int_0^s g^2ds=s+v(s)-v_0,\quad
\Delta c(s)=\Delta c(0)e^{-\gamma_*J(s)}.$$

The producer integrates `(g,J)` independently rather than small amplitudes below an absolute ODE tolerance. At an exact fixed point `g=1`, suppression is `exp(-gamma_* s)`; the actual trajectory has a transient delay. For a required exposure `R=log(Delta c_UV/target)/gamma_*`, the exact trajectory crossing is `s=R+v0(1-exp(-R))`.

| Assumed `gamma_*` | From `0.1`, 19 decades | From Collins, 19 decades | Exact-FP decades, Collins to `1e-15` | Actual template trajectory decades |
| --- | --- | --- | --- | --- |
| `0.25` | `2.0467871e-6` | `1.7281907e-11` | `35.70608` | `35.95037` |
| `0.50` | `4.1893372e-11` | `3.5372384e-16` | `17.85304` | `18.09733` |
| `1.00` | `1.7550547e-20` | `1.4818685e-25` | `8.92652` | `9.17081` |
| `1.50` | `7.3525158e-30` | `6.2080467e-35` | `5.95101` | `6.19530` |

The first column starts at the illustrative `0.1`, not at unity. The earlier `17.9`-decade statement described the **exact-fixed-point** limit, not this `g0=0.8` trajectory.

A further **independent assumption**, `Z_A=Z_F(UV)=1` and `Z_F(mu)=(Lambda_UV/mu)^eta_A`, gives `Z_A/(Z_A+Z_F)=1/(1+10^16)≈1e-16` over 16 decades for `eta_A=1`. Neither this photon scaling nor any relation between `eta_A` and `gamma_*` is derived. Whether a unitary microscopic gauge theory supplies the required operator dimensions, couplings and window remains unresolved.

## 5. Conditional conclusion and reproduction

The specified one-loop superfield kernel cancels exactly at equal masses and is softly suppressed in the two tested regulators. The consistently normalized five-Weyl weak control does not erase the stated initial mismatches in 19 decades. Positive anomalous dimensions **if supplied by a suitable microscopic theory** can instead give power-law suppression; this template establishes the conditional arithmetic, not existence or uniqueness of such a completion. These are examples of sufficient conditions, not an exhaustive proof that a UV theory must choose one of two mechanisms.

From the repository root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python proposals/P269-uv-custodial-lorentz-symmetry/attempts/0001/verify_p269.py
```

The script unconditionally pins those same variables before NumPy imports, writes deterministic `results.json`, and prints elapsed time only to the console. No frozen P254–P267 attempt or shared documentation is modified by this producer.
