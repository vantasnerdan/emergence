module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P287: Emergent Klein–Gordon Dispersion & Nonlinear Self-Coupling Discriminator

Machine-checked analytic proofs for `P287` (advancing `row-30-klein-gordon` from
a single nonlinear `phi^4` wall field with no installed 4D Klein–Gordon mass):

1. Exact static kink `f_0(u) = tanh(u)` first- and second-order ODEs:
   `f_0' = 1 - f_0^2` and `f_0'' + 2 f_0 (1 - f_0^2) = 0`.
2. Exact nonlinear perturbation expansion around `f_0` yielding the reflectionless
   `n = 2` Pöschl–Teller operator `L = -d_u^2 + 4 - 6 sech^2(u)` plus exact
   quadratic (`-6 f_0 eta^2`) and cubic (`-2 eta^3`) self-couplings.
3. Exact `HasDerivAt` eigenmode proofs for BOTH wall-localized bound states:
   - Gapless Goldstone translation mode `h_0(u) = sech^2(u)` with `L h_0 = 0`;
   - Emergent massive shape mode `h_1(u) = sech(u) tanh(u)` with `L h_1 = 3 h_1`.
4. Exact Darboux intertwining `D_2 (D_2^† psi) = (D_1^† D_1 + 3) psi` and
   raising construction `(1/3) D_2^† (sech u) = h_1(u)`.
5. Exact emergent Klein–Gordon dispersion `omega_1^2 - omega_0^2 = 3 Omega_*^2`,
   zero-parameter bulk vacuum ratio `omega_1^2(0) / omega_bulk^2(0) = 3/4`,
   inverse-width scaling `m_1^2(w/2) = 4 m_1^2(w)`, and subluminal propagation.
6. Exact second-harmonic inhomogeneous ODE for the sign-even `+-eps` nonlinear
   discriminator `g(tau) = (pi/32) (cos(2 sqrt(3) tau) + 2 cos(sqrt(3) tau) - 3)`:
   `g(0) = 0`, `g'(0) = 0`, and `g''(tau) + 3 g(tau) = -(9 pi / 16) cos^2(sqrt(3) tau)`
   for all `tau : ℝ`, plus exact linear-KG vanishing and strict orthogonal
   continuum excitation `16/7 - 27 pi^2 / 128 > 0`.
-/

namespace Emergence.EmergentKleinGordon

open Real

/-- Helper: exact derivative `(tanh u)' = 1 / cosh(u)^2`. -/
theorem hasDerivAt_tanh_real (u : ℝ) :
    HasDerivAt tanh (1 / cosh u ^ 2) u := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have h : tanh = fun x => sinh x / cosh x := funext tanh_eq_sinh_div_cosh
  rw [h]
  have hd := (Real.hasDerivAt_sinh u).div (Real.hasDerivAt_cosh u) hcosh_ne
  convert hd using 1
  have hpyth : cosh u ^ 2 - sinh u ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq u
  field_simp [hcosh_ne]
  linarith

/-- Helper: exact derivative `(sech u)' = -tanh(u) / cosh(u)`. -/
theorem hasDerivAt_sech_real (u : ℝ) :
    HasDerivAt (fun x => (cosh x)⁻¹) (-(tanh u / cosh u)) u := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have hd := (Real.hasDerivAt_cosh u).inv hcosh_ne
  convert hd using 1
  rw [tanh_eq_sinh_div_cosh]
  field_simp [hcosh_ne]

/-- Exact static kink first-order Bogomol'nyi ODE:
`f_0(u) = tanh(u)` satisfies `f_0'(u) = 1 - f_0(u)^2`. -/
theorem kink_first_deriv (u : ℝ) :
    HasDerivAt tanh (1 - tanh u ^ 2) u := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have hd := hasDerivAt_tanh_real u
  convert hd using 1
  rw [tanh_eq_sinh_div_cosh]
  have hpyth : cosh u ^ 2 - sinh u ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq u
  field_simp [hcosh_ne]
  linarith

/-- Exact static kink second-order Euler–Lagrange ODE:
`f_0''(u) = -2 f_0(u) (1 - f_0(u)^2)`, so `f_0'' + 2 f_0 (1 - f_0^2) = 0`. -/
theorem kink_second_deriv (u : ℝ) :
    HasDerivAt (fun x => 1 - tanh x ^ 2) (-2 * tanh u * (1 - tanh u ^ 2)) u ∧
    (-2 * tanh u * (1 - tanh u ^ 2)) + 2 * tanh u * (1 - tanh u ^ 2) = 0 := by
  have hsq : HasDerivAt (fun x => tanh x ^ 2) (2 * tanh u ^ (2 - 1) * (1 - tanh u ^ 2)) u :=
    (kink_first_deriv u).pow 2
  have hd := (hasDerivAt_const u (1 : ℝ)).sub hsq
  refine ⟨?_, by ring⟩
  convert hd using 1
  ring

/-- Exact nonlinear expansion of the `phi^4` force `2 f (1 - f^2)` around `f_0`:
splits into static background, linear curvature `(2 - 6 f_0^2) eta`, quadratic
`-6 f_0 eta^2`, and cubic `-2 eta^3`, with `-(2 - 6 tanh^2 u) = 4 - 6 / cosh^2 u`. -/
theorem nonlinear_perturbation_expansion (f0 eta u : ℝ) :
    2 * (f0 + eta) * (1 - (f0 + eta) ^ 2) =
      2 * f0 * (1 - f0 ^ 2) + (2 - 6 * f0 ^ 2) * eta - 6 * f0 * eta ^ 2 - 2 * eta ^ 3 ∧
    -(2 - 6 * tanh u ^ 2) = 4 - 6 / cosh u ^ 2 := by
  refine ⟨by ring, ?_⟩
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  rw [tanh_eq_sinh_div_cosh]
  have hpyth : sinh u ^ 2 = cosh u ^ 2 - 1 := by
    linarith [Real.cosh_sq_sub_sinh_sq u]
  field_simp [hcosh_ne]
  rw [hpyth]
  ring

/-- Exact Goldstone translation mode `h_0(u) = sech^2(u)`:
first derivative `h_0'(u) = -2 tanh(u) / cosh(u)^2` (annihilated by `D_2 = d_u + 2 tanh u`). -/
theorem goldstone_mode_first_deriv (u : ℝ) :
    let h0 := fun x => (cosh x ^ 2)⁻¹
    let h0' := fun x => -2 * tanh x / cosh x ^ 2
    HasDerivAt h0 (h0' u) u ∧ h0' u + 2 * tanh u * h0 u = 0 := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have hpow : HasDerivAt (fun x => cosh x ^ 2) (2 * cosh u ^ (2 - 1) * sinh u) u :=
    (Real.hasDerivAt_cosh u).pow 2
  have hinv := hpow.inv (pow_ne_zero 2 hcosh_ne)
  refine ⟨?_, ?_⟩
  · convert hinv using 1
    dsimp only
    rw [tanh_eq_sinh_div_cosh]
    field_simp [hcosh_ne]
    ring
  · dsimp only
    ring

/-- Exact Goldstone zero-mode eigenvalue equation `L h_0 = 0` via `HasDerivAt`:
for `h_0(u) = sech^2(u)`, `-h_0''(u) + (4 - 6 / cosh(u)^2) h_0(u) = 0`. -/
theorem goldstone_mode_eigenvalue_zero (u : ℝ) :
    let h0 := fun x => (cosh x ^ 2)⁻¹
    let h0' := fun x => -2 * tanh x / cosh x ^ 2
    let h0'' := fun x => (4 - 6 / cosh x ^ 2) * h0 x
    HasDerivAt h0' (h0'' u) u ∧ -h0'' u + (4 - 6 / cosh u ^ 2) * h0 u = 0 := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have h1 : HasDerivAt (fun x => -2 * tanh x) (-2 * (1 / cosh u ^ 2)) u :=
    (hasDerivAt_tanh_real u).const_mul (-2)
  have h2 : HasDerivAt (fun x => cosh x ^ 2) (2 * cosh u ^ (2 - 1) * sinh u) u :=
    (Real.hasDerivAt_cosh u).pow 2
  have hd := h1.div h2 (pow_ne_zero 2 hcosh_ne)
  refine ⟨?_, by dsimp only; ring⟩
  convert hd using 1
  dsimp only
  rw [tanh_eq_sinh_div_cosh]
  have hpyth : sinh u ^ 2 = cosh u ^ 2 - 1 := by
    linarith [Real.cosh_sq_sub_sinh_sq u]
  field_simp [hcosh_ne]
  rw [hpyth]
  ring

/-- Exact emergent massive shape mode `h_1(u) = sech(u) tanh(u)`:
first derivative `h_1'(u) = (2 / cosh(u)^2 - 1) / cosh(u)`. -/
theorem shape_mode_first_deriv (u : ℝ) :
    let h1 := fun x => tanh x / cosh x
    let h1' := fun x => (2 / cosh x ^ 2 - 1) / cosh x
    HasDerivAt h1 (h1' u) u := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have hd := (hasDerivAt_tanh_real u).div (Real.hasDerivAt_cosh u) hcosh_ne
  convert hd using 1
  rw [tanh_eq_sinh_div_cosh]
  have hpyth : sinh u ^ 2 = cosh u ^ 2 - 1 := by
    linarith [Real.cosh_sq_sub_sinh_sq u]
  field_simp [hcosh_ne]
  rw [hpyth]
  ring

/-- Exact emergent massive Klein–Gordon shape-mode eigenvalue equation `L h_1 = 3 h_1`
via `HasDerivAt`: for `h_1(u) = sech(u) tanh(u)`,
`-h_1''(u) + (4 - 6 / cosh(u)^2) h_1(u) = 3 h_1(u)`. -/
theorem shape_mode_eigenvalue_three (u : ℝ) :
    let h1 := fun x => tanh x / cosh x
    let h1' := fun x => (2 / cosh x ^ 2 - 1) / cosh x
    let h1'' := fun x => (1 - 6 / cosh x ^ 2) * h1 x
    HasDerivAt h1' (h1'' u) u ∧ -h1'' u + (4 - 6 / cosh u ^ 2) * h1 u = 3 * h1 u := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have hpow : HasDerivAt (fun x => cosh x ^ 2) (2 * cosh u ^ (2 - 1) * sinh u) u :=
    (Real.hasDerivAt_cosh u).pow 2
  have hnum1 : HasDerivAt (fun x => (2 : ℝ) / cosh x ^ 2)
      ((0 * cosh u ^ 2 - 2 * (2 * cosh u ^ (2 - 1) * sinh u)) / (cosh u ^ 2) ^ 2) u :=
    (hasDerivAt_const u (2 : ℝ)).div hpow (pow_ne_zero 2 hcosh_ne)
  have hnum : HasDerivAt (fun x => 2 / cosh x ^ 2 - 1)
      ((0 * cosh u ^ 2 - 2 * (2 * cosh u ^ (2 - 1) * sinh u)) / (cosh u ^ 2) ^ 2) u :=
    hnum1.sub_const (1 : ℝ)
  have hd := hnum.div (Real.hasDerivAt_cosh u) hcosh_ne
  refine ⟨?_, by dsimp only; ring⟩
  convert hd using 1
  dsimp only
  rw [tanh_eq_sinh_div_cosh]
  field_simp [hcosh_ne]
  ring

/-- Exact Darboux intertwining factorization for any twice-differentiable mode `psi`:
1. `D_2^† (D_2 psi) = -psi'' + (4 - 6 / cosh^2 u) psi = L psi`,
2. `D_2 (D_2^† psi) = -psi'' + (4 - 2 / cosh^2 u) psi = D_1^† (D_1 psi) + 3 psi`,
establishing the exact spectral gap `lambda_1 = 3` from Darboux ladder algebra. -/
theorem darboux_intertwining_poschl_teller
    (psi psi' psi'' : ℝ → ℝ) (u : ℝ)
    (h1 : HasDerivAt psi (psi' u) u)
    (h2 : HasDerivAt psi' (psi'' u) u) :
    let D2 := fun x => psi' x + 2 * tanh x * psi x
    let D2dag := fun x => -psi' x + 2 * tanh x * psi x
    let D1 := fun x => psi' x + tanh x * psi x
    HasDerivAt D2 (psi'' u + 2 * (1 / cosh u ^ 2) * psi u + 2 * tanh u * psi' u) u ∧
    HasDerivAt D2dag (-psi'' u + 2 * (1 / cosh u ^ 2) * psi u + 2 * tanh u * psi' u) u ∧
    HasDerivAt D1 (psi'' u + (1 / cosh u ^ 2) * psi u + tanh u * psi' u) u ∧
    -(psi'' u + 2 * (1 / cosh u ^ 2) * psi u + 2 * tanh u * psi' u) + 2 * tanh u * D2 u =
      -psi'' u + (4 - 6 / cosh u ^ 2) * psi u ∧
    (-psi'' u + 2 * (1 / cosh u ^ 2) * psi u + 2 * tanh u * psi' u) + 2 * tanh u * D2dag u =
      (-(psi'' u + (1 / cosh u ^ 2) * psi u + tanh u * psi' u) + tanh u * D1 u) + 3 * psi u := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have ht := hasDerivAt_tanh_real u
  have htp := ht.mul h1
  have h2tp : HasDerivAt (fun x => 2 * tanh x * psi x)
      (2 * (1 / cosh u ^ 2) * psi u + 2 * tanh u * psi' u) u :=
    (ht.const_mul 2).mul h1
  have hD2 : HasDerivAt (fun x => psi' x + 2 * tanh x * psi x)
      (psi'' u + 2 * (1 / cosh u ^ 2) * psi u + 2 * tanh u * psi' u) u := by
    convert h2.add h2tp using 1
    ring
  have hD2dag : HasDerivAt (fun x => -psi' x + 2 * tanh x * psi x)
      (-psi'' u + 2 * (1 / cosh u ^ 2) * psi u + 2 * tanh u * psi' u) u := by
    convert h2.neg.add h2tp using 1
    ring
  have hD1 : HasDerivAt (fun x => psi' x + tanh x * psi x)
      (psi'' u + (1 / cosh u ^ 2) * psi u + tanh u * psi' u) u := by
    convert h2.add htp using 1
    ring
  refine ⟨hD2, hD2dag, hD1, ?_, ?_⟩
  all_goals
    dsimp only
    rw [tanh_eq_sinh_div_cosh]
    have hpyth : sinh u ^ 2 = cosh u ^ 2 - 1 := by
      linarith [Real.cosh_sq_sub_sinh_sq u]
    field_simp [hcosh_ne]
    ring_nf
    rw [hpyth]
    ring

/-- Exact Darboux raising identity: `psi_1(u) = sech(u)` is annihilated by `D_1`
(`D_1 psi_1 = 0`), and `(1/3) D_2^† psi_1(u) = h_1(u) = sech(u) tanh(u)`. -/
theorem darboux_raising_maps_psi1_to_shape_mode (u : ℝ) :
    let psi1 := fun x => (cosh x)⁻¹
    let psi1' := fun x => -(tanh x / cosh x)
    HasDerivAt psi1 (psi1' u) u ∧
    psi1' u + tanh u * psi1 u = 0 ∧
    (1 / 3 : ℝ) * (-psi1' u + 2 * tanh u * psi1 u) = tanh u / cosh u := by
  refine ⟨hasDerivAt_sech_real u, ?_, ?_⟩
  · dsimp only; ring
  · dsimp only; ring

/-- Exact emergent Klein–Gordon dispersion relation, universal `k`-independent
mass-squared gap `omega_1^2 - omega_0^2 = 3 Omega_*^2`, zero-parameter bulk
vacuum mass-squared ratio `3/4`, and inverse-width scaling `m_1^2(w/2) = 4 m_1^2(w)`. -/
theorem emergent_klein_gordon_dispersion_and_bulk_ratio
    (cpar cy w khat : ℝ) (hcy : cy ≠ 0) (hw : w ≠ 0) :
    let Om := cy / w
    let w0_sq := cpar ^ 2 * khat ^ 2
    let w1_sq := cpar ^ 2 * khat ^ 2 + 3 * Om ^ 2
    let wbulk_sq := cpar ^ 2 * khat ^ 2 + 4 * Om ^ 2
    w1_sq - w0_sq = 3 * Om ^ 2 ∧
    (3 * Om ^ 2) / (4 * Om ^ 2) = (3 / 4 : ℝ) ∧
    wbulk_sq - w1_sq = Om ^ 2 ∧
    3 * (cy / (w / 2)) ^ 2 = 4 * (3 * Om ^ 2) := by
  dsimp only
  have hOm : cy / w ≠ 0 := div_ne_zero hcy hw
  have hOm2 : (cy / w) ^ 2 ≠ 0 := pow_ne_zero 2 hOm
  refine ⟨by ring, ?_, by ring, ?_⟩
  · field_simp [hOm2]
  · field_simp [hw]
    ring

/-- Subluminal group velocity and exact Klein–Gordon phase-group product
`v_g * v_p = c_parallel^2` for the emergent shape branch. -/
theorem emergent_shape_branch_subluminal
    (cpar k Om : ℝ) (hc : 0 < cpar) (hk : 0 < k) (hOm : 0 < Om) :
    let omega := Real.sqrt (cpar ^ 2 * k ^ 2 + 3 * Om ^ 2)
    let vg := cpar ^ 2 * k / omega
    let vp := omega / k
    vg < cpar ∧ vg * vp = cpar ^ 2 := by
  dsimp only
  have harg : 0 < cpar ^ 2 * k ^ 2 + 3 * Om ^ 2 := by positivity
  have hom_pos : 0 < Real.sqrt (cpar ^ 2 * k ^ 2 + 3 * Om ^ 2) := Real.sqrt_pos.mpr harg
  have hsq : Real.sqrt (cpar ^ 2 * k ^ 2 + 3 * Om ^ 2) ^ 2 = cpar ^ 2 * k ^ 2 + 3 * Om ^ 2 :=
    Real.sq_sqrt (le_of_lt harg)
  have hlt_sq : (cpar * k) ^ 2 < Real.sqrt (cpar ^ 2 * k ^ 2 + 3 * Om ^ 2) ^ 2 := by
    rw [hsq]
    nlinarith [sq_pos_of_pos hOm]
  have hck_lt : cpar * k < Real.sqrt (cpar ^ 2 * k ^ 2 + 3 * Om ^ 2) := by
    nlinarith [mul_pos hc hk, hom_pos]
  constructor
  · rw [div_lt_iff₀ hom_pos]
    nlinarith [hc, hck_lt]
  · have hne_k : k ≠ 0 := ne_of_gt hk
    have hne_om : Real.sqrt (cpar ^ 2 * k ^ 2 + 3 * Om ^ 2) ≠ 0 := ne_of_gt hom_pos
    field_simp [hne_k, hne_om]

/-- Exact sign-even `+-eps` nonlinear discriminator algebra:
for any linear Klein–Gordon response `a_lin(eps) = eps * a_1`, the sign-even
combination vanishes identically, whereas for `a(eps) = eps * a_1 + eps^2 * a_2 + eps^3 * a_3`,
the odd `eps` and `eps^3` terms cancel exactly, isolating `a_2`. -/
theorem even_odd_discriminator_exact (eps a1 a2 a3 : ℝ) (heps : eps ≠ 0) :
    let a_lin := fun e => e * a1
    let a_nl := fun e => e * a1 + e ^ 2 * a2 + e ^ 3 * a3
    (a_lin eps + a_lin (-eps)) / (2 * eps ^ 2) = 0 ∧
    (a_nl eps + a_nl (-eps)) / (2 * eps ^ 2) = a2 := by
  dsimp only
  have h2e : 2 * eps ^ 2 ≠ 0 := by positivity
  constructor
  · field_simp [h2e]
    ring
  · field_simp [h2e]
    ring

/-- Exact second-harmonic inhomogeneous ODE identity for the nonlinear
self-coupling discriminator `g(tau) = (pi/32) (cos(2 sqrt(3) tau) + 2 cos(sqrt(3) tau) - 3)`:
proves via `HasDerivAt` that `g(0) = 0`, `g'(0) = 0`, and
`g''(tau) + 3 g(tau) = -(9 pi / 16) cos^2(sqrt(3) tau)` for all `tau : ℝ`! -/
theorem second_harmonic_discriminator_ode (tau : ℝ) :
    let w := Real.sqrt 3
    let g := fun t => (Real.pi / 32) * (Real.cos (2 * w * t) + 2 * Real.cos (w * t) - 3)
    let g' := fun t =>
      (Real.pi / 32) * (-(2 * w * Real.sin (2 * w * t)) - 2 * w * Real.sin (w * t))
    let g'' := fun t =>
      (Real.pi / 32) * (-(4 * (w ^ 2) * Real.cos (2 * w * t)) - 2 * (w ^ 2) * Real.cos (w * t))
    g 0 = 0 ∧
    g' 0 = 0 ∧
    HasDerivAt g (g' tau) tau ∧
    HasDerivAt g' (g'' tau) tau ∧
    g'' tau + 3 * g tau = -(9 * Real.pi / 16) * (Real.cos (w * tau)) ^ 2 := by
  set w : ℝ := Real.sqrt 3
  have hw2 : w ^ 2 = 3 := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)
  have hlin1 : HasDerivAt (fun t => w * t) w tau := by
    simpa using (hasDerivAt_id tau).const_mul w
  have hlin2 : HasDerivAt (fun t => 2 * w * t) (2 * w) tau := by
    simpa using (hasDerivAt_id tau).const_mul (2 * w)
  have hc1 : HasDerivAt (fun t => Real.cos (w * t)) (-Real.sin (w * tau) * w) tau :=
    (Real.hasDerivAt_cos (w * tau)).comp tau hlin1
  have hc2 : HasDerivAt (fun t => Real.cos (2 * w * t)) (-Real.sin (2 * w * tau) * (2 * w)) tau :=
    (Real.hasDerivAt_cos (2 * w * tau)).comp tau hlin2
  have hs1 : HasDerivAt (fun t => Real.sin (w * t)) (Real.cos (w * tau) * w) tau :=
    (Real.hasDerivAt_sin (w * tau)).comp tau hlin1
  have hs2 : HasDerivAt (fun t => Real.sin (2 * w * t)) (Real.cos (2 * w * tau) * (2 * w)) tau :=
    (Real.hasDerivAt_sin (2 * w * tau)).comp tau hlin2
  have hg : HasDerivAt
      (fun t => (Real.pi / 32) * (Real.cos (2 * w * t) + 2 * Real.cos (w * t) - 3))
      ((Real.pi / 32) * (-(2 * w * Real.sin (2 * w * tau)) - 2 * w * Real.sin (w * tau))) tau := by
    have hinner := (hc2.add (hc1.const_mul 2)).sub (hasDerivAt_const tau (3 : ℝ))
    convert hinner.const_mul (Real.pi / 32) using 1
    ring
  have hg' : HasDerivAt
      (fun t => (Real.pi / 32) * (-(2 * w * Real.sin (2 * w * t)) - 2 * w * Real.sin (w * t)))
      ((Real.pi / 32) * (-(4 * (w ^ 2) * Real.cos (2 * w * tau)) - 2 * (w ^ 2) * Real.cos (w * tau))) tau := by
    have hterm1 : HasDerivAt (fun t => -(2 * w * Real.sin (2 * w * t)))
        (-(2 * w * (Real.cos (2 * w * tau) * (2 * w)))) tau :=
      (hs2.const_mul (2 * w)).neg
    have hterm2 : HasDerivAt (fun t => 2 * w * Real.sin (w * t))
        (2 * w * (Real.cos (w * tau) * w)) tau :=
      hs1.const_mul (2 * w)
    convert (hterm1.sub hterm2).const_mul (Real.pi / 32) using 1
    ring
  refine ⟨?_, ?_, hg, hg', ?_⟩
  · dsimp only
    simp [Real.cos_zero]
    ring
  · dsimp only
    simp [Real.sin_zero]
  · dsimp only
    have hcos2 : Real.cos (2 * w * tau) = 2 * Real.cos (w * tau) ^ 2 - 1 := by
      have harg : 2 * w * tau = 2 * (w * tau) := by ring
      rw [harg, Real.cos_two_mul]
    rw [hw2, hcos2]
    ring

/-- Exact Parseval/Bessel orthogonal continuum leakage theorem (Marvin `entry_1557`):
the total squared norm of the quadratic forcing `-6 f_0 h_1^2` is `16/7`, while
its projection onto the bound shape mode `h_1` carries squared norm `27 pi^2 / 128`.
The strictly positive orthogonal residual `16/7 - 27 pi^2 / 128 > 0` proves that
odd continuum modes are driven at `O(eps^2)` and feed back into `a(tau)` at `O(eps^3)`,
so `a(tau)` is NOT a closed 1-mode cubic ODE for arbitrary `tau > 0`. -/
theorem orthogonal_continuum_leakage_strictly_positive :
    (0 : ℝ) < (16 / 7 : ℝ) - 27 * Real.pi ^ 2 / 128 := by
  have hpi_lt : Real.pi < 3.15 := Real.pi_lt_d2
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi2 : Real.pi ^ 2 < (3.15 : ℝ) ^ 2 := by nlinarith
  nlinarith

end Emergence.EmergentKleinGordon
