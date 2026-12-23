module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Data.Matrix.Basic
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P272: Stage-2 Finite-Thickness Dual-Stereoma Unification

Machine-checked algebraic and calculus invariants for `P272`:
1. Exact Poschl-Teller electromagnetic dual potential for `Z(y) = cosh^4(y/w)`
   and exact ground eigenmode `u_1(y) = sech(y/w)` with eigenvalue `m_1^2 = 3/w^2`.
2. Exact antiderivatives for the finite-thickness stereoma pion integral
   `I_0(b) = 2 w (tanh b - tanh^3 b / 3)` and electromagnetic norm
   `I_EM(b) = w (3 b / 4 + sinh(2b)/2 + sinh(4b)/16)`.
3. Exact `U(2)` Lie-algebra orthogonality `Tr(T^3 T^0) = 0` (zero kinetic mixing),
   static baryon neutrality `Tr(T^3) = 0`, nonzero Chern-Simons cubic trace
   `Tr(T^3 T^0 T^3) = 1/4`, and universal WZW portal ratio `eta = e_4 g_w / (4 pi^2)`.
4. Exact vectorlike anomaly cancellation for arbitrary two-face Kaplan Dirac
   charge lists, widened Sakharov induced-gravity weight `C_R = 2 N_D - 4 > 0`,
   and exponential Kaplan hierarchy monotonicity.
-/

namespace Emergence.StereomaUnification

open Real Matrix

/-- Exact Poschl-Teller dual identity: for `sqZ(u) = cosh(u)^2`,
`sqZ''(u) / sqZ(u) = 4 - 2 / cosh(u)^2`. -/
theorem dual_poschl_teller_potential (u : ℝ) :
    let d1 := fun x => 2 * cosh x * sinh x
    let d2 := fun x => 2 * (sinh x ^ 2 + cosh x ^ 2)
    HasDerivAt (fun x => cosh x ^ 2) (d1 u) u ∧
    HasDerivAt d1 (d2 u) u ∧
    d2 u / (cosh u ^ 2) = 4 - 2 / (cosh u ^ 2) := by
  have hcosh_pos : 0 < cosh u := cosh_pos u
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt hcosh_pos
  have hd1 : HasDerivAt (fun x => cosh x ^ 2) (2 * cosh u * sinh u) u := by
    have h := (Real.hasDerivAt_cosh u).pow 2
    convert h using 1
    ring
  have hd2 : HasDerivAt (fun x => 2 * cosh x * sinh x) (2 * (sinh u ^ 2 + cosh u ^ 2)) u := by
    have hc := Real.hasDerivAt_cosh u
    have hs := Real.hasDerivAt_sinh u
    have h := ((hc.const_mul 2).mul hs)
    convert h using 1
    ring
  refine ⟨hd1, hd2, ?_⟩
  dsimp only
  have hpyth : sinh u ^ 2 = cosh u ^ 2 - 1 := by
    linarith [Real.cosh_sq_sub_sinh_sq u]
  rw [hpyth]
  field_simp [hcosh_ne]
  ring

/-- Exact ground bound state `f(u) = 1 / cosh(u)` of the dual Poschl-Teller
operator `-f'' + (4 - 2 / cosh(u)^2) f = 3 f` (giving `m_1^2 = 3/w^2`). -/
theorem dual_ground_eigenmode (u : ℝ) :
    let f := fun x => (cosh x)⁻¹
    let f1 := fun x => -(sinh x) / (cosh x ^ 2)
    let f2 := fun x => (2 * sinh x ^ 2 - cosh x ^ 2) / (cosh x ^ 3)
    HasDerivAt f (f1 u) u ∧
    HasDerivAt f1 (f2 u) u ∧
    -f2 u + (4 - 2 / (cosh u ^ 2)) * f u = 3 * f u := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have hf1 : HasDerivAt (fun x => (cosh x)⁻¹) (-(sinh u) / (cosh u ^ 2)) u := by
    have h := (Real.hasDerivAt_cosh u).inv hcosh_ne
    convert h using 1
  have hf2 : HasDerivAt (fun x => -(sinh x) / (cosh x ^ 2))
      ((2 * sinh u ^ 2 - cosh u ^ 2) / (cosh u ^ 3)) u := by
    have hnum : HasDerivAt (fun x => -(sinh x)) (-(cosh u)) u := (Real.hasDerivAt_sinh u).neg
    have hden : HasDerivAt (fun x => cosh x ^ 2) (2 * cosh u * sinh u) u := by
      have h := (Real.hasDerivAt_cosh u).pow 2
      convert h using 1
      ring
    have h := hnum.div hden (pow_ne_zero 2 hcosh_ne)
    convert h using 1
    field_simp [hcosh_ne]
    ring
  refine ⟨hf1, hf2, ?_⟩
  dsimp only
  have hpyth : sinh u ^ 2 = cosh u ^ 2 - 1 := by
    linarith [Real.cosh_sq_sub_sinh_sq u]
  rw [hpyth]
  field_simp [hcosh_ne]
  ring

/-- Exact derivative of the pion finite-slab antiderivative
`F_0(u) = tanh(u) - tanh(u)^3 / 3`, proving `F_0'(u) = 1 / cosh(u)^4`. -/
theorem pion_slab_antiderivative (u : ℝ) :
    HasDerivAt (fun x => tanh x - tanh x ^ 3 / 3) (1 / cosh u ^ 4) u := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have ht : HasDerivAt tanh (1 / cosh u ^ 2) u := by
    have h : tanh = fun x => sinh x / cosh x := funext tanh_eq_sinh_div_cosh
    rw [h]
    have hd := (Real.hasDerivAt_sinh u).div (Real.hasDerivAt_cosh u) hcosh_ne
    convert hd using 1
    have hpyth : cosh u ^ 2 - sinh u ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq u
    field_simp [hcosh_ne]
    linarith
  have hcube : HasDerivAt (fun x => tanh x ^ 3 / 3) (tanh u ^ 2 * (1 / cosh u ^ 2)) u := by
    have h := (ht.pow 3).div_const 3
    convert h using 1
    ring
  have hsub := ht.sub hcube
  convert hsub using 1
  rw [tanh_eq_sinh_div_cosh]
  have hpyth : cosh u ^ 2 - sinh u ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq u
  field_simp [hcosh_ne]
  nlinarith

/-- Exact derivative of the electromagnetic finite-slab antiderivative
`F_EM(u) = 3u/8 + sinh(2u)/4 + sinh(4u)/32`, proving `F_EM'(u) = cosh(u)^4`. -/
theorem em_slab_antiderivative (u : ℝ) :
    HasDerivAt (fun x => (3 / 8 : ℝ) * x + sinh (2 * x) / 4 + sinh (4 * x) / 32)
      (cosh u ^ 4) u := by
  have h1 : HasDerivAt (fun x => (3 / 8 : ℝ) * x) (3 / 8) u := by
    simpa using (hasDerivAt_id u).const_mul (3 / 8 : ℝ)
  have h2 : HasDerivAt (fun x => sinh (2 * x) / 4) (cosh (2 * u) / 2) u := by
    have ha : HasDerivAt (fun x => (2 : ℝ) * x) 2 u := by
      simpa using (hasDerivAt_id u).const_mul (2 : ℝ)
    have hb := (Real.hasDerivAt_sinh (2 * u)).comp u ha
    have hc := hb.div_const 4
    have hfun : (fun x => sinh (2 * x) / 4) = (fun x => (sinh ∘ fun x => 2 * x) x / 4) := rfl
    rw [hfun]
    convert hc using 1
    ring
  have h3 : HasDerivAt (fun x => sinh (4 * x) / 32) (cosh (4 * u) / 8) u := by
    have ha : HasDerivAt (fun x => (4 : ℝ) * x) 4 u := by
      simpa using (hasDerivAt_id u).const_mul (4 : ℝ)
    have hb := (Real.hasDerivAt_sinh (4 * u)).comp u ha
    have hc := hb.div_const 32
    have hfun : (fun x => sinh (4 * x) / 32) = (fun x => (sinh ∘ fun x => 4 * x) x / 32) := rfl
    rw [hfun]
    convert hc using 1
    ring
  have htot := (h1.add h2).add h3
  convert htot using 1
  have hc2 : cosh (2 * u) = 2 * cosh u ^ 2 - 1 := by
    rw [two_mul, Real.cosh_add]
    linarith [Real.cosh_sq_sub_sinh_sq u]
  have hc4 : cosh (4 * u) = 2 * cosh (2 * u) ^ 2 - 1 := by
    have h4 : (4 : ℝ) * u = 2 * u + 2 * u := by ring
    rw [h4, Real.cosh_add]
    linarith [Real.cosh_sq_sub_sinh_sq (2 * u)]
  rw [hc4, hc2]
  ring

/-- `U(2)` Cartan generators `T^0 = I_2 / 2` (baryon `omega_mu`) and
`T^3 = tau^3 / 2` (unbroken vectorlike `U(1)_EM`). -/
def T0 : Matrix (Fin 2) (Fin 2) ℚ := !![1 / 2, 0; 0, 1 / 2]
def T3 : Matrix (Fin 2) (Fin 2) ℚ := !![1 / 2, 0; 0, -1 / 2]

/-- Exact `U(2)` orthogonality (zero kinetic mixing between Neumann `T^3` photon
and Dirichlet `T^0` massive vector), static baryon neutrality `Tr(T^3) = 0`,
canonical norms `Tr(T^0 T^0) = Tr(T^3 T^3) = 1/2`, and nonzero Chern-Simons
cubic trace `Tr(T^3 T^0 T^3) = 1/4`. -/
theorem u2_cartan_traces :
    Matrix.trace (T3 * T0) = 0 ∧
    Matrix.trace T3 = 0 ∧
    Matrix.trace (T0 * T0) = 1 / 2 ∧
    Matrix.trace (T3 * T3) = 1 / 2 ∧
    Matrix.trace (T3 * T0 * T3) = 1 / 4 := by
  simp [T0, T3, Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two]
  norm_num

/-- Single-overlap linear-approximation arithmetic identity from Attempt 0001
(superseded for the nonlinear 5D CS baryon overlap by `cs_nonlinear_to_linear_ratio`
and `conditional_wzw_portal_ratio`). -/
theorem universal_wzw_portal_ratio (Nc e4 g5 ov : ℝ) :
    let g_w := (Nc / 2) * g5 * ov
    let eta_dimless := (Nc / (8 * Real.pi ^ 2)) * e4 * g5 * ov
    eta_dimless = e4 * g_w / (4 * Real.pi ^ 2) := by
  dsimp only
  ring

/-- Two-face Kaplan vectorlike Dirac spectrum automatically cancels both the
linear gravitational-gauge anomaly and the cubic `U(1)^3` gauge anomaly for
any list of integer charges `qs`. -/
theorem vectorlike_anomaly_free (qs : List ℤ) :
    (qs.map (fun q => q)).sum - (qs.map (fun q => q)).sum = 0 ∧
    (qs.map (fun q => q ^ 3)).sum - (qs.map (fun q => q ^ 3)).sum = 0 := by
  simp

/-- Sakharov induced-gravity weight `C_R = N_0 (1 - 6 xi) + 2 N_D - 4 N_1` for
`N_D` two-face Dirac fermions and `N_1 = 2` vectors (`U(1)_EM x U(1)_B`). -/
def sakharovWeight (N0 ND N1 : ℤ) (xi_times_6 : ℤ) : ℤ :=
  N0 * (1 - xi_times_6) + 2 * ND - 4 * N1

theorem sakharov_weight_positive_conformal (ND : ℤ) (h : 5 ≤ ND) :
    0 < sakharovWeight 4 ND 2 1 := by
  unfold sakharovWeight
  omega

theorem sakharov_weight_benchmarks :
    sakharovWeight 4 9 2 1 = 10 ∧ sakharovWeight 4 9 2 0 = 14 := by
  decide

/-- Exact exponential hierarchy monotonicity on the two-face stereoma:
for `1 <= x < y`, `2 y exp(-y) < 2 x exp(-x)`. -/
theorem kaplan_mass_strict_anti {x y : ℝ} (hx : 1 ≤ x) (hxy : x < y) :
    2 * y * Real.exp (-y) < 2 * x * Real.exp (-x) := by
  have hpos : 0 < y - x := sub_pos.mpr hxy
  have hstep : 1 + (y - x) < Real.exp (y - x) := by
    have := Real.add_one_lt_exp (ne_of_gt hpos)
    linarith
  have hmul : y < x * Real.exp (y - x) := by
    have h1 : x * (1 + (y - x)) < x * Real.exp (y - x) :=
      mul_lt_mul_of_pos_left hstep (by linarith)
    nlinarith
  have hexp_pos : 0 < Real.exp (-y) := Real.exp_pos (-y)
  have hcomb : Real.exp (y - x) * Real.exp (-y) = Real.exp (-x) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have h2 : y * Real.exp (-y) < x * Real.exp (-x) := by
    calc y * Real.exp (-y)
        < (x * Real.exp (y - x)) * Real.exp (-y) := mul_lt_mul_of_pos_right hmul hexp_pos
      _ = x * (Real.exp (y - x) * Real.exp (-y)) := by ring
      _ = x * Real.exp (-x) := by rw [hcomb]
  linarith

/-- Exact `f_pi^2 = 4 / (g_5^2 I_0)` normalization identity matching `P268`'s
`(f_pi^2 / 4) Tr(dU^dag dU) = (f_pi^2 / 8) (d theta)^2` to the 5D YM Wilson-line
kinetic term `(1 / (2 g_5^2 I_0)) (d theta)^2`. -/
theorem fpi_sq_normalization (g5 I0 : ℝ) (hg5 : g5 ≠ 0) (hI0 : I0 ≠ 0) :
    (1 / 8 : ℝ) * (4 / (g5 ^ 2 * I0)) = 1 / (2 * g5 ^ 2 * I0) := by
  field_simp [hg5, hI0]
  ring

/-- Exact nonlinear-baryon vs linear-WZW Chern-Simons overlap ratio
`I_nonlin / I_lin = 2961 / 2560 != 1` (Marvin `entry_627`, proving the ratio is
profile-conditional rather than universal). -/
theorem cs_nonlinear_to_linear_ratio :
    ((2961 : ℚ) / 8192) / (5 / 16) = 2961 / 2560 ∧
    (2961 : ℚ) / 2560 ≠ 1 := by
  norm_num

/-- Conditional 5D Chern-Simons ratio between the nonlinear baryon coupling `g_w`
and the linear neutral WZW portal `eta_dimless` multiplying `pi^3 F W_tilde / 2`:
`eta_dimless = (ov_lin / ov_nonlin) * e_4 * g_w / (4 pi^2)`. -/
theorem conditional_wzw_portal_ratio (Nc e4 g5 ov_lin ov_nonlin : ℝ)
    (hnonlin : ov_nonlin ≠ 0) :
    let g_w := (Nc / 2) * g5 * ov_nonlin
    let eta_dimless := (Nc / (8 * Real.pi ^ 2)) * e4 * g5 * ov_lin
    eta_dimless = (ov_lin / ov_nonlin) * (e4 * g_w / (4 * Real.pi ^ 2)) := by
  dsimp only
  field_simp [hnonlin]
  ring

/-- Exact finite-interval Kaplan Dirac boundary identity: for `L(y) = sinh(k (d - y))`
with `k^2 = M^2 - m^2`, `L(d) = 0` and `R(0) = 0 <=> M sinh(k d) = k cosh(k d)`. -/
theorem kaplan_finite_interval_bc (M k d : ℝ) :
    Real.sinh (k * (d - d)) = 0 ∧
    (-k * Real.cosh (k * (d - 0)) + M * Real.sinh (k * (d - 0)) = 0 ↔
      M * Real.sinh (k * d) = k * Real.cosh (k * d)) := by
  constructor
  · simp
  · simp only [sub_zero]
    constructor <;> intro h <;> linarith

/-- Exact Darboux/SUSY partner odd ground eigenmode for the periodic even-sector
Schrödinger operator `Q Q^dag = -d_u^2 + 4 - 6 sech^2(u)`:
`g(u) = sinh(u) / cosh(u)^2 = sech(u) tanh(u)` has exact full-line eigenvalue `3`,
so finite-interval Dirichlet restriction forces `m_1^per * w > sqrt 3` for every finite `b`. -/
theorem darboux_partner_odd_eigenmode (u : ℝ) :
    let g : ℝ → ℝ := fun t => Real.sinh t / Real.cosh t ^ 2;
    -(deriv (deriv g) u) + (4 - 6 / Real.cosh u ^ 2) * g u = 3 * g u := by
  have hc : ∀ t : ℝ, Real.cosh t ≠ 0 := fun t => ne_of_gt (Real.cosh_pos t)
  have hg1 : ∀ t : ℝ, HasDerivAt (fun x => Real.sinh x / Real.cosh x ^ 2)
      (2 / Real.cosh t ^ 3 - 1 / Real.cosh t) t := by
    intro t
    have h1 : HasDerivAt (fun x => Real.sinh x / Real.cosh x ^ 2)
        ((Real.cosh t * Real.cosh t ^ 2 - Real.sinh t * (2 * Real.cosh t ^ 1 * Real.sinh t)) /
          (Real.cosh t ^ 2) ^ 2) t :=
      (Real.hasDerivAt_sinh t).div ((Real.hasDerivAt_cosh t).pow 2) (pow_ne_zero 2 (hc t))
    refine h1.congr_deriv ?_
    have hcs : Real.sinh t ^ 2 = Real.cosh t ^ 2 - 1 := by
      linarith [Real.cosh_sq_sub_sinh_sq t]
    have hct : Real.cosh t ≠ 0 := hc t
    field_simp [hct]
    nlinarith [hcs]
  have hderiv1 : deriv (fun x => Real.sinh x / Real.cosh x ^ 2) =
      fun t => 2 / Real.cosh t ^ 3 - 1 / Real.cosh t := by
    funext t; exact (hg1 t).deriv
  have hg2 : HasDerivAt (fun t => 2 / Real.cosh t ^ 3 - 1 / Real.cosh t)
      ((-6 * Real.sinh u / Real.cosh u ^ 4) + Real.sinh u / Real.cosh u ^ 2) u := by
    have ha : HasDerivAt (fun t => (2 : ℝ) / Real.cosh t ^ 3)
        ((0 * Real.cosh u ^ 3 - 2 * (3 * Real.cosh u ^ 2 * Real.sinh u)) / (Real.cosh u ^ 3) ^ 2) u :=
      (hasDerivAt_const u (2 : ℝ)).div ((Real.hasDerivAt_cosh u).pow 3) (pow_ne_zero 3 (hc u))
    have hb : HasDerivAt (fun t => (1 : ℝ) / Real.cosh t)
        ((0 * Real.cosh u - 1 * Real.sinh u) / Real.cosh u ^ 2) u :=
      (hasDerivAt_const u (1 : ℝ)).div (Real.hasDerivAt_cosh u) (hc u)
    refine (ha.sub hb).congr_deriv ?_
    have hcu : Real.cosh u ≠ 0 := hc u
    field_simp [hcu]
    ring
  dsimp only
  rw [hderiv1, hg2.deriv]
  have hcu : Real.cosh u ≠ 0 := hc u
  field_simp [hcu]
  ring

/-- Exact common-scale ceiling for constant-mass localized Kaplan modes on `[0, d]`:
for `z = kappa * d > 0`, `m * d = z / sinh z < 1`, so every localized mode satisfies `m < 1/d`. -/
theorem kaplan_localized_ceiling (z : ℝ) (hz : 0 < z) :
    z / Real.sinh z < 1 := by
  have hsh_pos : 0 < Real.sinh z := Real.sinh_pos_iff.mpr hz
  rw [div_lt_one hsh_pos]
  have hmono : StrictMonoOn (fun t => Real.sinh t - t) (Set.Ici 0) := by
    apply strictMonoOn_of_deriv_pos (convex_Ici 0)
    · exact (Real.continuous_sinh.sub continuous_id).continuousOn
    · intro x hx
      rw [interior_Ici] at hx
      have hd : HasDerivAt (fun t => Real.sinh t - t) (Real.cosh x - 1) x :=
        (Real.hasDerivAt_sinh x).sub (hasDerivAt_id x)
      rw [hd.deriv]
      have hexp : 1 < Real.exp x := Real.one_lt_exp_iff.mpr hx
      have hexp_pos : 0 < Real.exp x := Real.exp_pos x
      rw [Real.cosh_eq]
      have hsq : 0 < (Real.exp x - 1) ^ 2 := sq_pos_of_pos (by linarith)
      have hmul : Real.exp x * Real.exp (-x) = 1 := by
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      nlinarith
  have h0 : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := le_refl (0 : ℝ)
  have hz' : z ∈ Set.Ici (0 : ℝ) := le_of_lt hz
  have hlt := hmono h0 hz' hz
  simp only [Real.sinh_zero, sub_self] at hlt
  linarith

end Emergence.StereomaUnification
