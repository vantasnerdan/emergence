# P272 Attempt 0002: Repaired Dual-Stereoma Normalization, Periodic $T^3$ Gap, Nonlinear CS Overlap, Induced YM Quartic Soliton BVP & Finite-Interval Kaplan BCs

Attempt `0002` preserves `attempts/0001/` intact (append-only provenance) and lands five exact analytic and numerical repairs identified during peer audit (`entry_627`, `entry_628`, `entry_635`):

1. **Exact $f_\pi^2$ normalization matching `P268`:** With $\mathcal{L}_\pi = \frac{f_\pi^2}{4}\mathrm{Tr}(\partial_\mu U^\dagger \partial^\mu U) = \frac{f_\pi^2}{8}(\partial_\mu \theta)^2$ for $U = \exp(i\theta \tau^3/2)$, matching the 5D Yang–Mills Wilson-line kinetic term $\frac{1}{2 g_5^2 I_0(b)}(\partial_\mu \theta)^2$ gives
   $$f_\pi^2 = \frac{4}{g_5^2\, I_0(b)}$$
   (fixing the factor-of-4 discrepancy in Attempt `0001`; proved in Lean 4 `Emergence.StereomaUnification.fpi_sq_normalization`).
2. **Periodic common-endpoint $T^3$ boundary conditions eliminating the light odd tunneling mode:** Imposing $A_\mu^3(-d/2) = A_\mu^3(+d/2)$ and $Z A_\mu^{3\prime}(-d/2) = Z A_\mu^{3\prime}(+d/2)$ (identifying the two reservoir faces on the $U(1)_{\mathrm{EM}}$ gauge fiber while keeping $A_5^a$ unconstrained so the Wilson line $U(x) = \mathcal{P}\exp(i\int_{-d/2}^{d/2} A_5\,dy)$ remains gauge-invariant) retains the exact massless photon zero mode ($m_0^{\mathrm{per}} = 0$) and removes the Attempt `0001` light odd Neumann tunneling mode, leaving an immediate KK mass gap $m_1^{\mathrm{per}} > \sqrt{3}/w$ ($1.7814/w$ at $b_{\mathrm{phys}} = 2.5105$).
3. **Exact nonlinear 5D Chern–Simons baryon overlap vs. linear WZW transition overlap:** With $A_i = h(y) L_i$ ($L_i = U^\dagger \partial_i U$, $h(-d/2)=0$, $h(+d/2)=1$, $h'(y) = (I_0 Z(y))^{-1}$) and $F_{ij} = -h(1-h)[L_i, L_j]$, the 5D Chern–Simons term yields the nonlinear baryon density weight $6 h(y)(1 - h(y)) h'(y)$ rather than the linear weight $h'(y)$ (which governs the linearized neutral $\pi^3 F \tilde W$ WZW vertex). In the asymptotic slab limit ($b \to \infty$, $\psi_1 \propto \mathrm{sech}^3(y/w)$):
   $$I_{\mathrm{lin}}(\infty) = \frac{5\pi}{16}, \qquad I_{\mathrm{nonlin}}(\infty) = \frac{2961\pi}{8192}, \qquad \frac{I_{\mathrm{nonlin}}(\infty)}{I_{\mathrm{lin}}(\infty)} = \frac{2961}{2560} = 1.156640625 \neq 1.$$
   Consequently the portal ratio is **profile-conditional** rather than universal (proved in Lean 4 `cs_nonlinear_to_linear_ratio` and `conditional_wzw_portal_ratio`):
   $$\eta_{\mathrm{dimless}} = \frac{I_{\mathrm{lin}}}{I_{\mathrm{nonlin}}}\,\frac{e_4\, g_\omega}{4\pi^2} \approx 0.8625\,\frac{e_4\, g_\omega}{4\pi^2} \quad (\text{at } b_{\mathrm{phys}} = 2.5105).$$
4. **Actual $B=1$ soliton BVP at the wall-derived physical point including induced 5D YM quartic Skyrme energy $E_4$:**
   With the corrected $f_\pi^2 = 4/(g_5^2 I_0)$ and nonlinear $g_\omega$, matching $m_V / f_\pi = 8.41$ and $\alpha_{\mathrm{EM}}^{-1} = 137.035$ fixes $b_{\mathrm{phys}} = 2.5105$ ($d/w = 5.0209$), $g_5/\sqrt{w} = 8.3348$, $g_\omega(N_c=3) = 7.8451$, and simultaneously induces a 5D YM quartic Skyrme term from $F_{ij} = -h(1-h)[L_i, L_j]$:
   $$E_4 = -\frac{I_{\mathrm{Skyrme}}}{2 g_5^2}\int d^3x\,\mathrm{Tr}([L_i, L_j]^2) = \frac{\kappa_4}{2}\cdot 4\pi \int_0^\infty \!\left(2 F'^2\sin^2 F + \frac{\sin^4 F}{r^2}\right) dr, \qquad \kappa_4 \equiv \frac{16\, I_{\mathrm{Skyrme}}}{g_5^2} = \frac{1}{e_S^2}.$$
   At $b_{\mathrm{phys}} = 2.5105$, $I_{\mathrm{Skyrme}} = 0.07525\,w \implies \kappa_4 = 0.017332$ ($e_S = 7.596$). Supplying the explicit chiral-symmetry-breaking pion mass input $m_\pi / f_\pi = 139.57 / 92.4 = 1.5105$, we solve BOTH the pure Adkins–Nappi BVP ($\kappa_4 = 0$) and the **full self-consistent variational Adkins–Nappi + induced YM Skyrme BVP** ($\kappa_4 = 0.017332$), verifying the exact Derrick virial identity $E_2 + 3 E_0 - E_4 - |E_{\omega,\mathrm{kin}}| - 3|E_{\omega,\mathrm{mass}}| = 0$ to $< 10^{-6}$:

   | Wall-point $B=1$ BVP ($m_V=8.41$, $g_\omega=7.845$, supplied $m_\pi=1.5105$) | Pure AN ($\kappa_4 = 0$) | Full AN + induced YM $E_4$ ($\kappa_4 = 0.01733$) |
   |---|---:|---:|
   | Baryon number $B$ | $1.000001$ | $1.000000$ |
   | Derrick virial residual | $2.93\times 10^{-7}$ | $7.70\times 10^{-7}$ |
   | Classical mass $M_{\mathrm{cl}} / f_\pi$ | $10.3509$ ($956.4\ \mathrm{MeV}$ at $f_\pi=92.4$) | $13.7176$ ($1267.5\ \mathrm{MeV}$ at $f_\pi=92.4$) |
   | Induced quartic $E_4 / f_\pi$ | $3.7193$ (perturbative, $35.9\%$ of $M_{\mathrm{cl}}$) | $3.0978$ (variational, $22.6\%$ of $M_{\mathrm{cl}}$) |
   | Baryon radius $r_{\mathrm{rms}}$ (at $f_\pi=92.4$) | $0.393\ \mathrm{fm}$ | $0.459\ \mathrm{fm}$ |
   | Total inertia $\Lambda_{\mathrm{tot}} = \Lambda_\pi + \Lambda_4 + \Lambda_{\mathrm{tor}}$ | $0.15359$ | $0.29965$ |
   | Rigid rotor $\Delta E_{3/2-1/2} = \frac{3}{2\Lambda_{\mathrm{tot}}}$ | $9.767\,f_\pi$ ($6.47\,m_\pi$) | $5.006\,f_\pi$ ($3.31\,m_\pi$) |

   **Key physics conclusion (`entry_635`):** The induced 5D YM quartic term $E_4$ is **not negligible** — evaluated perturbatively on the pure-AN profile it is $35.9\%$ of $M_{\mathrm{cl}}$, and solved self-consistently it carries $22.6\%$ of $M_{\mathrm{cl}}$, raises the classical mass from $956.4\ \mathrm{MeV}$ to $1267.5\ \mathrm{MeV}$ (distinct from the quantized $J=1/2$ level and prior to 1-loop Casimir subtraction), expands $r_{\mathrm{rms}}$ by $+17\%$ to $0.459\ \mathrm{fm}$, and **nearly doubles** the moment of inertia $\Lambda_{\mathrm{tot}}$ ($0.1536 \to 0.2996$), halving the rigid rotational splitting (which still sits above $m_\pi$ rigidly, reinforcing `P271`'s non-rigid deformation mechanism).
5. **Exact finite-interval Kaplan boundary conditions, corrected conformal Sakharov formula, and explicit matched-benchmark scope:**
   - The eigenvalue equation $\tanh(\kappa d) = \kappa / M$ is the **exact** quantization condition of a single constant-mass 5D Dirac fermion on the finite interval $y \in [0, d]$ with opposite chiral boundary conditions $R(0) = 0$, $L(d) = 0$ (proved in Lean 4 `kaplan_finite_interval_bc` and SymPy), avoiding any two-step infinite-line matching ambiguity.
   - The Sakharov induced-gravity coefficient for $N_0$ real scalars, $N_D$ Dirac fermions ($N_W = 2 N_D$), and $N_1 = 2$ gauge vectors is $C_R = N_0(1 - 6\xi) + 2 N_D - 8$, giving $C_R = 2 N_D - 8 = +10$ at $\xi = 1/6$ and $C_R = 4 + 2 N_D - 8 = +14$ at $\xi = 0$ (where $N_0 = 4$ explicitly counts the 3 $SU(2)$ pions plus 1 radial $\sigma$ chiral-condensate scalar).
   - All benchmark numbers ($d/w = 5.0209$ for $\alpha_{\mathrm{EM}}^{-1} = 137.036$, $M_\tau d = 3.00$, $M_\mu d = 6.60$, $M_e d = 12.57$, and supplied $m_\pi / f_\pi = 1.5105$) are explicitly labeled as **matched-input benchmarks**, not zero-parameter predictions.

## Verification

- **Python/SymPy/SciPy oracle:** `proposals/P272-wall-soliton-unification/attempts/0002/verify_p272_v2.py` $\to$ `attempts/0002/results.json` (single-thread BLAS, exact SymPy identities, periodic common-endpoint $T^3$ SL spectrum, pure-AN and full AN+$E_4$ BVPs with $<10^{-6}$ Derrick checks, compensated finite-interval Kaplan solver).
- **Lean 4.37.1 formalization:** `formal/Emergence/StereomaUnification.lean` (**25 checked theorem declarations**, adding `fpi_sq_normalization`, `cs_nonlinear_to_linear_ratio`, `conditional_wzw_portal_ratio`, and `kaplan_finite_interval_bc`, zero warnings, strictly standard axioms).
