module

public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.Polynomial.Coeff
public import Mathlib.Analysis.Calculus.ContDiff.Deriv
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
public import Mathlib.Analysis.SpecialFunctions.Complex.Circle
public import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Basic.Real.Basic
public import Mathlib.GroupTheory.Perm.Fin
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.Notation
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.MeasureTheory.Integral.IntegralEqImproper
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.IntegrationByParts
import Mathlib.Tactic.Convert
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P268–P270: analytic results in the specified reduced models

The inputs are the radial action and rotor states, the matched one-loop kernels,
and the two-frame potential and kinetic terms. No numerical profile, quadrature
output, microscopic measure or ultraviolet completion is assumed to be proved.
-/

noncomputable section

namespace Emergence.UVFrontiers.Rotor

open MeasureTheory Set
open scoped Interval

/-- P268's radial action evaluated on the dilation of all three profiles.
The coefficients are the unscaled radial energy/inertia integrals, not fields
that are varied independently. The source integrals are scale invariant. -/
def scaledAction (E2 Empi Egw Emw Eint Lpi Ltk Ltm Lti Ω ℓ : ℝ) : ℝ :=
  -E2 / ℓ - Empi / ℓ ^ 3 + Egw / ℓ + Emw / ℓ ^ 3 - Eint +
    (Ω ^ 2 / 2) * (Lpi / ℓ ^ 3 - Ltk * ℓ - Ltm / ℓ + 2 * Lti)

def virial (E2 Empi Egw Emw Lpi Ltk Ltm Ω : ℝ) : ℝ :=
  E2 + 3 * Empi - Egw - 3 * Emw - (3 / 2 : ℝ) * Ω ^ 2 * Lpi -
    (Ω ^ 2 / 2) * (Ltk - Ltm)

theorem scaledAction_hasDerivAt (E2 Empi Egw Emw Eint Lpi Ltk Ltm Lti Ω : ℝ) :
    HasDerivAt (scaledAction E2 Empi Egw Emw Eint Lpi Ltk Ltm Lti Ω)
      (virial E2 Empi Egw Emw Lpi Ltk Ltm Ω) 1 := by
  have h := hasDerivAt_id (1 : ℝ)
  have hi := h.inv (by norm_num : (1 : ℝ) ≠ 0)
  have hi3 := (h.pow 3).inv (by norm_num : (1 : ℝ) ^ 3 ≠ 0)
  have hd := (((((hi.const_mul (-E2)).add (hi3.const_mul (-Empi))).add
    (hi.const_mul Egw)).add (hi3.const_mul Emw)).sub_const Eint).add
    (((((hi3.const_mul Lpi).sub (h.const_mul Ltk)).sub
      (hi.const_mul Ltm)).add_const (2 * Lti)).const_mul (Ω ^ 2 / 2))
  convert hd using 1
  · funext z
    simp only [scaledAction, Pi.add_apply, Pi.sub_apply, Pi.inv_apply, Pi.pow_apply, id_eq, div_eq_mul_inv]
    ring
  · norm_num [virial]
    ring

/-- Stationarity is the variational hypothesis; the virial is derived, not assumed. -/
theorem toroidal_scaling_virial (E2 Empi Egw Emw Eint Lpi Ltk Ltm Lti Ω : ℝ)
    (hstationary : HasDerivAt
      (scaledAction E2 Empi Egw Emw Eint Lpi Ltk Ltm Lti Ω) 0 1) :
    virial E2 Empi Egw Emw Lpi Ltk Ltm Ω = 0 :=
  (scaledAction_hasDerivAt E2 Empi Egw Emw Eint Lpi Ltk Ltm Lti Ω).unique hstationary

def torPrefactor (Ω : ℝ) : ℝ := (4 / 3 : ℝ) * Real.pi * Ω ^ 2
def torCoupling (g : ℝ) : ℝ := g / Real.pi ^ 2
def torPotential (m r : ℝ) : ℝ := 2 / r ^ 2 + m ^ 2

/-- Actual radial toroidal Lagrangian density per dr; u=F', v=ψ'. -/
def torDensity (g m Ω r F u ψ v : ℝ) : ℝ :=
  torPrefactor Ω * (-v ^ 2 - torPotential m r * ψ ^ 2 -
    torCoupling g * ψ * u * Real.sin F ^ 2)

def momentumF (g Ω F ψ : ℝ) : ℝ :=
  -torPrefactor Ω * torCoupling g * ψ * Real.sin F ^ 2

def momentumPsi (Ω v : ℝ) : ℝ := -2 * torPrefactor Ω * v

def forceF (g Ω F u ψ : ℝ) : ℝ :=
  -torPrefactor Ω * torCoupling g * ψ * u * (2 * Real.sin F * Real.cos F)

def forcePsi (g m Ω r F u ψ : ℝ) : ℝ :=
  torPrefactor Ω * (-2 * torPotential m r * ψ - torCoupling g * u * Real.sin F ^ 2)

theorem density_partial_F (g m Ω r F u ψ v : ℝ) :
    HasDerivAt (fun z => torDensity g m Ω r z u ψ v) (forceF g Ω F u ψ) F := by
  have h := (((hasDerivAt_id F).sin.pow 2).const_mul
    (torCoupling g * ψ * u)).const_sub (-v ^ 2 - torPotential m r * ψ ^ 2)
  convert h.const_mul (torPrefactor Ω) using 1
  · funext z
    dsimp [torDensity]
  · simp only [forceF, id_eq, Nat.cast_ofNat, mul_one]
    ring

theorem density_partial_Fprime (g m Ω r F u ψ v : ℝ) :
    HasDerivAt (fun z => torDensity g m Ω r F z ψ v) (momentumF g Ω F ψ) u := by
  have h := ((hasDerivAt_id u).const_mul
    (torCoupling g * ψ * Real.sin F ^ 2)).const_sub
      (-v ^ 2 - torPotential m r * ψ ^ 2)
  convert h.const_mul (torPrefactor Ω) using 1
  · funext z
    dsimp [torDensity]
    ring
  · dsimp [momentumF]
    ring

theorem density_partial_psi (g m Ω r F u ψ v : ℝ) :
    HasDerivAt (fun z => torDensity g m Ω r F u z v) (forcePsi g m Ω r F u ψ) ψ := by
  have h := (((hasDerivAt_id ψ).pow 2).const_mul (torPotential m r)).const_sub (-v ^ 2)
  have h' := (hasDerivAt_id ψ).const_mul (torCoupling g * u * Real.sin F ^ 2)
  convert (h.sub h').const_mul (torPrefactor Ω) using 1
  · funext z
    dsimp [torDensity]
    ring
  · dsimp [forcePsi]
    ring

theorem density_partial_psiprime (g m Ω r F u ψ v : ℝ) :
    HasDerivAt (fun z => torDensity g m Ω r F u ψ z) (momentumPsi Ω v) v := by
  have h := ((hasDerivAt_id v).pow 2).neg.sub_const
    (torPotential m r * ψ ^ 2 + torCoupling g * ψ * u * Real.sin F ^ 2)
  convert h.const_mul (torPrefactor Ω) using 1
  · funext z
    dsimp [torDensity]
    ring
  · norm_num [momentumPsi]
    ring

/-- The radial derivative of ∂L/∂F' includes the differentiated sin²F.
Subtracting ∂L/∂F cancels precisely those terms. -/
theorem toroidal_backreaction (g Ω r Fp ψp : ℝ) (F ψ : ℝ → ℝ)
    (hF : HasDerivAt F Fp r) (hψ : HasDerivAt ψ ψp r) :
    deriv (fun s => momentumF g Ω (F s) (ψ s)) r - forceF g Ω (F r) Fp (ψ r) =
      -torPrefactor Ω * torCoupling g * ψp * Real.sin (F r) ^ 2 := by
  have hd := ((hψ.mul (hF.sin.pow 2)).const_mul (-torPrefactor Ω * torCoupling g))
  have he : deriv (fun s => momentumF g Ω (F s) (ψ s)) r =
      (-torPrefactor Ω * torCoupling g) *
        (ψp * Real.sin (F r) ^ 2 + ψ r * (2 * Real.sin (F r) * (Real.cos (F r) * Fp))) := by
    convert hd.deriv using 1
    · congr 1
      funext s
      dsimp [momentumF]
      ring
    · norm_num
  rw [he]
  unfold forceF
  ring

/-- Dividing the derived E–L term by the pion radial kinetic coefficient
gives precisely P268's correction to the F'' equation. -/
theorem toroidal_backreaction_F_equation (g Ω r Fp ψp : ℝ) (F ψ : ℝ → ℝ)
    (hr : r ≠ 0) (hF : HasDerivAt F Fp r) (hψ : HasDerivAt ψ ψp r) :
    (deriv (fun s => momentumF g Ω (F s) (ψ s)) r - forceF g Ω (F r) Fp (ψ r)) /
      (4 * Real.pi * r ^ 2) =
      -(2 / 3 : ℝ) * (g / (2 * Real.pi ^ 2)) * Ω ^ 2 * ψp * Real.sin (F r) ^ 2 / r ^ 2 := by
  rw [toroidal_backreaction g Ω r Fp ψp F ψ hF hψ]
  unfold torPrefactor torCoupling
  field_simp [Real.pi_ne_zero, hr]

/-- Actual ψ Euler–Lagrange differential expression, with no Ω division. -/
theorem toroidal_psi_EL (g m Ω r F Fp ψpp : ℝ) (ψ : ℝ → ℝ)
    (hψ' : HasDerivAt (deriv ψ) ψpp r) :
    deriv (fun s => momentumPsi Ω (deriv ψ s)) r - forcePsi g m Ω r F Fp (ψ r) =
      2 * torPrefactor Ω *
        (-ψpp + torPotential m r * ψ r + torCoupling g / 2 * Fp * Real.sin F ^ 2) := by
  have hd := hψ'.const_mul (-2 * torPrefactor Ω)
  have he : deriv (fun s => momentumPsi Ω (deriv ψ s)) r = -2 * torPrefactor Ω * ψpp := by
    simpa [momentumPsi] using hd.deriv
  rw [he]
  unfold forcePsi
  ring

/-- At nonzero rotation the density's ψ E–L equation is the sourced ODE.
The separate Ω=0 density is identically zero and cannot imply this ODE. -/
theorem toroidal_psi_equation (g m Ω r F Fp ψpp : ℝ) (ψ : ℝ → ℝ)
    (hΩ : Ω ≠ 0) (hψ' : HasDerivAt (deriv ψ) ψpp r) :
    (deriv (fun s => momentumPsi Ω (deriv ψ s)) r - forcePsi g m Ω r F Fp (ψ r) = 0) ↔
      -ψpp + (2 / r ^ 2 + m ^ 2) * ψ r = -(g / (2 * Real.pi ^ 2)) * Fp * Real.sin F ^ 2 := by
  rw [toroidal_psi_EL g m Ω r F Fp ψpp ψ hψ']
  have hc : 2 * torPrefactor Ω ≠ 0 := by
    unfold torPrefactor
    exact mul_ne_zero (by norm_num) (mul_ne_zero (mul_ne_zero (by norm_num) Real.pi_ne_zero) (pow_ne_zero _ hΩ))
  rw [mul_eq_zero, or_iff_right hc]
  unfold torPotential torCoupling
  have hg : g / Real.pi ^ 2 / 2 = g / (2 * Real.pi ^ 2) := by ring
  rw [hg]
  constructor <;> intro h <;> linarith

/-- The source and the second derivative in the toroidal equation are those
of the actual profiles, not independent jet variables. -/
theorem toroidal_psi_ode (g m Ω r : ℝ) (F ψ : ℝ → ℝ)
    (hΩ : Ω ≠ 0) (hψ' : HasDerivAt (deriv ψ) (deriv (deriv ψ) r) r) :
    (deriv (fun s => momentumPsi Ω (deriv ψ s)) r -
      forcePsi g m Ω r (F r) (deriv F r) (ψ r) = 0) ↔
      -deriv (deriv ψ) r + (2 / r ^ 2 + m ^ 2) * ψ r =
        -(g / (2 * Real.pi ^ 2)) * deriv F r * Real.sin (F r) ^ 2 :=
  toroidal_psi_equation g m Ω r (F r) (deriv F r) (deriv (deriv ψ) r) ψ hΩ hψ'

/-- Kroll–Wada primitive, including its logarithmic infrared term. -/
def dalitzPrimitive (x : ℝ) : ℝ := Real.log x - 3 * x + (3 / 2 : ℝ) * x ^ 2 - x ^ 3 / 3

theorem dalitzPrimitive_hasDerivAt (x : ℝ) (hx : 0 < x) :
    HasDerivAt dalitzPrimitive ((1 - x) ^ 3 / x) x := by
  have h := (((Real.hasDerivAt_log hx.ne').sub ((hasDerivAt_id x).const_mul 3)).add
    (((hasDerivAt_id x).pow 2).const_mul (3 / 2 : ℝ))).sub
    (((hasDerivAt_id x).pow 3).div_const 3)
  convert h using 1
  · funext z
    dsimp [dalitzPrimitive]
  · dsimp
    field_simp
    ring

/-- Closed interval 0<a≤1: the endpoint a=1 is included, not a limiting claim. -/
theorem kroll_wada_interval (a : ℝ) (ha : 0 < a) (ha1 : a ≤ 1) :
    (∫ x in a..1, (1 - x) ^ 3 / x) =
      -Real.log a - (11 / 6 : ℝ) + 3 * a - (3 / 2 : ℝ) * a ^ 2 + a ^ 3 / 3 := by
  have hpos : ∀ x ∈ uIcc a 1, 0 < x := by
    intro x hx
    rw [uIcc_of_le ha1] at hx
    exact lt_of_lt_of_le ha hx.1
  have hc : ContinuousOn (fun x : ℝ => (1 - x) ^ 3 / x) (uIcc a 1) := by
    exact (continuous_const.sub continuous_id).pow 3 |>.continuousOn.div continuous_id.continuousOn
      (fun x hx => (hpos x hx).ne')
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun x hx => dalitzPrimitive_hasDerivAt x (hpos x hx)) hc.intervalIntegrable]
  simp [dalitzPrimitive]
  ring

theorem kroll_wada_endpoint : (∫ x : ℝ in 1..1, (1 - x) ^ 3 / x) = 0 := by simp

/-! In the SU(2) Euler chart α∈[0,2π], β∈[0,π], γ∈[0,4π],
normalized Haar is dα/(2π)·sinβ dβ/2·dγ/(4π).
Set t=cos²(β/2)=(1+cosβ)/2; the reversed β interval is t∈[0,1]
with uniform measure. These are the actual small-d entries in that variable.
The convention is D^j_ab=e^{-iaα}d^j_ab e^{-ibγ}.
For the q=-1 final state we choose minus the standard d^(1/2)_{+,-}
state, making the amplitude +1/3 (without that state rephasing it is -1/3).
-/
def haarT (β : ℝ) : ℝ := (1 + Real.cos β) / 2

theorem haarT_hasDerivAt (β : ℝ) : HasDerivAt haarT (-Real.sin β / 2) β := by
  convert ((hasDerivAt_id β).cos.const_add 1).div_const 2 using 1
  · rfl
  · simp

theorem haarT_endpoints : haarT 0 = 1 ∧ haarT Real.pi = 0 := by simp [haarT]

/-- Exact pushforward of the normalized polar Haar factor; no quadrature hypothesis. -/
theorem haar_change_variable (f : ℝ → ℝ) (hf : Continuous f) :
    (∫ β in (0 : ℝ)..Real.pi, Real.sin β / 2 * f (haarT β)) =
      ∫ t in (0 : ℝ)..1, f t := by
  have h := intervalIntegral.integral_comp_mul_deriv
    (a := (0 : ℝ)) (b := Real.pi) (f := haarT) (f' := fun β => -Real.sin β / 2)
    (g := f) (fun β _ => haarT_hasDerivAt β)
    ((Real.continuous_sin.neg.div_const 2).continuousOn) hf
  rw [haarT_endpoints.1, haarT_endpoints.2] at h
  calc
    _ = -(∫ β in (0 : ℝ)..Real.pi, (f ∘ haarT) β * (-Real.sin β / 2)) := by
      rw [← intervalIntegral.integral_neg]
      apply intervalIntegral.integral_congr
      intro β _
      dsimp
      ring
    _ = -(∫ t in (1 : ℝ)..0, f t) := by rw [h]
    _ = _ := by rw [intervalIntegral.integral_symm]; simp

private theorem half_angle_squares (β : ℝ) :
    Real.cos (β / 2) ^ 2 = haarT β ∧ Real.sin (β / 2) ^ 2 = 1 - haarT β := by
  have h := Real.cos_two_mul (β / 2)
  have hs := Real.sin_sq_add_cos_sq (β / 2)
  have hb : 2 * (β / 2) = β := by ring
  rw [hb] at h
  unfold haarT
  constructor <;> nlinarith

private theorem half_angle_sqrts (β : ℝ) (hβ : β ∈ Icc (0 : ℝ) Real.pi) :
    Real.sqrt (haarT β) = Real.cos (β / 2) ∧
      Real.sqrt (1 - haarT β) = Real.sin (β / 2) := by
  have hc : 0 ≤ Real.cos (β / 2) :=
    Real.cos_nonneg_of_mem_Icc ⟨by linarith [hβ.1, Real.pi_pos], by linarith [hβ.2]⟩
  have hs : 0 ≤ Real.sin (β / 2) :=
    Real.sin_nonneg_of_mem_Icc ⟨by linarith [hβ.1], by linarith [hβ.2, Real.pi_pos]⟩
  constructor
  · rw [← (half_angle_squares β).1, Real.sqrt_sq hc]
  · rw [← (half_angle_squares β).2, Real.sqrt_sq hs]

def dHalf (t : ℝ) : ℝ := Real.sqrt t
def dThreeHalf (t : ℝ) : ℝ := (3 * t - 2) * Real.sqrt t
def dHalfMinus (t : ℝ) : ℝ := -Real.sqrt (1 - t)
def dOneZero (t : ℝ) : ℝ := 2 * t - 1
def dOneMinus (t : ℝ) : ℝ := -Real.sqrt 2 * Real.sqrt t * Real.sqrt (1 - t)
def stateHalf (t : ℝ) : ℝ := Real.sqrt 2 * dHalf t
def stateThreeHalf (t : ℝ) : ℝ := 2 * dThreeHalf t
def stateHalfMinus (t : ℝ) : ℝ := -Real.sqrt 2 * dHalfMinus t

/-- The displayed transformed functions are the standard small-d entries,
not polynomials substituted for the entries. -/
theorem wigner_d_beta_entries (β : ℝ) (hβ : β ∈ Icc (0 : ℝ) Real.pi) :
    dHalf (haarT β) = Real.cos (β / 2) ∧
    dThreeHalf (haarT β) = (3 * Real.cos β - 1) / 2 * Real.cos (β / 2) ∧
    dHalfMinus (haarT β) = -Real.sin (β / 2) ∧
    dOneZero (haarT β) = Real.cos β ∧
    dOneMinus (haarT β) = -(Real.sqrt 2 / 2) * Real.sin β := by
  rcases half_angle_sqrts β hβ with ⟨hc, hs⟩
  have hd : Real.sin β = 2 * Real.sin (β / 2) * Real.cos (β / 2) := by
    convert Real.sin_two_mul (β / 2) using 1
    congr 1
    ring
  simp only [dHalf, dThreeHalf, dHalfMinus, dOneZero, dOneMinus, hc, hs]
  refine ⟨trivial, ?_, trivial, ?_, ?_⟩
  · unfold haarT
    ring
  · unfold haarT
    ring
  · rw [hd]
    ring

/-- Full phase factor for a conjugate final state, rank-one insertion, and initial state.
Weights are doubled; physical half-integer weights therefore have integer values. -/
def eulerPhase (a b α γ : ℝ) : ℂ :=
  Complex.exp (Complex.I * (((a * α + b * γ) / 2 : ℝ) : ℂ))

theorem phase_selection (af bf ai bi qa qb α γ : ℝ)
    (ha : af - ai - qa = 0) (hb : bf - bi - qb = 0) :
    eulerPhase af bf α γ * eulerPhase (-qa) (-qb) α γ *
      eulerPhase (-ai) (-bi) α γ = 1 := by
  have ha' : af = ai + qa := by linarith
  have hb' : bf = bi + qb := by linarith
  unfold eulerPhase
  rw [← Complex.exp_add, ← Complex.exp_add]
  rw [ha', hb']
  have hz : Complex.I * ((((ai + qa) * α + (bi + qb) * γ) / 2 : ℝ) : ℂ) +
      Complex.I * (((-qa * α + -qb * γ) / 2 : ℝ) : ℂ) +
      Complex.I * (((-ai * α + -bi * γ) / 2 : ℝ) : ℂ) = 0 := by
    push_cast
    ring
  rw [hz, Complex.exp_zero]

/-- Both retained M1 channels satisfy the phase rule, not a radial-only average. -/
theorem m1_phase_channels (α γ : ℝ) :
    eulerPhase 1 1 α γ * eulerPhase 0 0 α γ * eulerPhase (-1) (-1) α γ = 1 ∧
    eulerPhase 1 (-1) α γ * eulerPhase 0 2 α γ * eulerPhase (-1) (-1) α γ = 1 := by
  constructor
  · simpa only [neg_zero] using phase_selection 1 1 1 1 0 0 α γ (by norm_num) (by norm_num)
  · simpa only [neg_zero, neg_neg] using
      phase_selection 1 (-1) 1 1 0 (-2) α γ (by norm_num) (by norm_num)

/-- Normalized Euler Haar in the transformed variable, after justified phase selection. -/
def haarReduced (f : ℝ → ℝ) : ℝ :=
  (2 * Real.pi)⁻¹ * (4 * Real.pi)⁻¹ *
    (∫ _α in (0 : ℝ)..2 * Real.pi, ∫ _γ in (0 : ℝ)..4 * Real.pi, ∫ t in (0 : ℝ)..1, f t)

theorem haarReduced_eq (f : ℝ → ℝ) : haarReduced f = ∫ t in (0 : ℝ)..1, f t := by
  simp [haarReduced, intervalIntegral.integral_const]
  field_simp

/-- Actual Euler-angle matrix entry; a,b are twice the magnetic weights. -/
def wignerD (a b α γ d : ℝ) : ℂ := eulerPhase (-a) (-b) α γ * (d : ℂ)

private theorem eulerPhase_conj (a b α γ : ℝ) :
    starRingEnd ℂ (eulerPhase a b α γ) = eulerPhase (-a) (-b) α γ := by
  unfold eulerPhase
  rw [← Complex.exp_conj]
  congr 1
  simp only [map_mul, Complex.conj_I, Complex.conj_ofReal]
  push_cast
  ring

/-- Pointwise cancellation of the actual conjugated Wigner-D product's phases. -/
theorem wigner_product_selection (af bf ai bi qa qb α γ f o i : ℝ)
    (ha : af - ai - qa = 0) (hb : bf - bi - qb = 0) :
    starRingEnd ℂ (wignerD af bf α γ f) *
      wignerD qa qb α γ o * wignerD ai bi α γ i = ((f * o * i : ℝ) : ℂ) := by
  calc
    _ = (eulerPhase af bf α γ * eulerPhase (-qa) (-qb) α γ *
        eulerPhase (-ai) (-bi) α γ) * ((f * o * i : ℝ) : ℂ) := by
      simp only [wignerD, map_mul, eulerPhase_conj, neg_neg, Complex.conj_ofReal,
        Complex.ofReal_mul]
      ring
    _ = _ := by rw [phase_selection af bf ai bi qa qb α γ ha hb]; simp

/-- Full normalized SU(2) matrix element in the uniform polar Haar coordinate.
The real part is redundant on phase-selected products, as the preceding theorem proves. -/
def matrixHaar (af bf ai bi qa qb : ℝ) (f o i : ℝ → ℝ) : ℝ :=
  (2 * Real.pi)⁻¹ * (4 * Real.pi)⁻¹ *
    (∫ α in (0 : ℝ)..2 * Real.pi, ∫ γ in (0 : ℝ)..4 * Real.pi, ∫ t in (0 : ℝ)..1,
      (starRingEnd ℂ (wignerD af bf α γ (f t)) *
        wignerD qa qb α γ (o t) * wignerD ai bi α γ (i t)).re)

theorem matrixHaar_selection (af bf ai bi qa qb : ℝ) (f o i : ℝ → ℝ)
    (ha : af - ai - qa = 0) (hb : bf - bi - qb = 0) :
    matrixHaar af bf ai bi qa qb f o i = haarReduced (fun t => f t * o t * i t) := by
  unfold matrixHaar haarReduced
  congr 1
  apply intervalIntegral.integral_congr
  intro α _
  apply intervalIntegral.integral_congr
  intro γ _
  apply intervalIntegral.integral_congr
  intro t _
  dsimp only
  rw [wigner_product_selection af bf ai bi qa qb α γ (f t) (o t) (i t) ha hb]
  rfl

private theorem cubic_integral (a b c d : ℝ) :
    (∫ t : ℝ in 0..1, a * t ^ 3 + b * t ^ 2 + c * t + d) = a / 4 + b / 3 + c / 2 + d := by
  have h3 : IntervalIntegrable (fun t : ℝ => a * t ^ 3) volume 0 1 :=
    (continuous_const.mul (continuous_id.pow 3)).intervalIntegrable _ _
  have h2 : IntervalIntegrable (fun t : ℝ => b * t ^ 2) volume 0 1 :=
    (continuous_const.mul (continuous_id.pow 2)).intervalIntegrable _ _
  have h1 : IntervalIntegrable (fun t : ℝ => c * t) volume 0 1 :=
    (continuous_const.mul continuous_id).intervalIntegrable _ _
  rw [intervalIntegral.integral_add ((h3.add h2).add h1) intervalIntegrable_const,
    intervalIntegral.integral_add (h3.add h2) h1,
    intervalIntegral.integral_add h3 h2]
  rw [intervalIntegral.integral_const_mul a (fun t : ℝ => t ^ 3),
    intervalIntegral.integral_const_mul b (fun t : ℝ => t ^ 2),
    intervalIntegral.integral_const_mul c (fun t : ℝ => t)]
  norm_num [integral_pow, integral_id, intervalIntegral.integral_const]
  ring

private theorem sqrt_products (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) :
    Real.sqrt t ^ 2 = t ∧ Real.sqrt (1 - t) ^ 2 = 1 - t :=
  ⟨Real.sq_sqrt ht.1, Real.sq_sqrt (sub_nonneg.mpr ht.2)⟩

theorem wigner_d_norm_half : haarReduced (fun t => dHalf t ^ 2) = 1 / 2 := by
  rw [haarReduced_eq]
  calc
    _ = ∫ t : ℝ in 0..1, 0 * t ^ 3 + 0 * t ^ 2 + 1 * t + 0 := by
      apply intervalIntegral.integral_congr
      intro t ht
      rw [uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
      simp [dHalf, (sqrt_products t ht).1]
    _ = _ := by rw [cubic_integral]; norm_num

theorem wigner_d_norm_threeHalf : haarReduced (fun t => dThreeHalf t ^ 2) = 1 / 4 := by
  rw [haarReduced_eq]
  calc
    _ = ∫ t : ℝ in 0..1, 9 * t ^ 3 + (-12) * t ^ 2 + 4 * t + 0 := by
      apply intervalIntegral.integral_congr
      intro t ht
      rw [uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
      simp only [dThreeHalf, mul_pow, (sqrt_products t ht).1]
      ring
    _ = _ := by rw [cubic_integral]; norm_num

theorem wigner_d_orthogonality : haarReduced (fun t => dHalf t * dThreeHalf t) = 0 := by
  rw [haarReduced_eq]
  calc
    _ = ∫ t : ℝ in 0..1, 0 * t ^ 3 + 3 * t ^ 2 + (-2) * t + 0 := by
      apply intervalIntegral.integral_congr
      intro t ht
      rw [uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
      dsimp [dHalf, dThreeHalf]
      nlinarith [(sqrt_products t ht).1]
    _ = _ := by rw [cubic_integral]; norm_num

theorem m1_diagonal : haarReduced (fun t => stateHalf t * dOneZero t * stateHalf t) = 1 / 3 := by
  rw [haarReduced_eq]
  calc
    _ = ∫ t : ℝ in 0..1, 0 * t ^ 3 + 4 * t ^ 2 + (-2) * t + 0 := by
      apply intervalIntegral.integral_congr
      intro t ht
      rw [uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
      dsimp [stateHalf, dHalf, dOneZero]
      have h2 : Real.sqrt 2 ^ 2 = (2 : ℝ) := Real.sq_sqrt (by norm_num)
      calc
        _ = Real.sqrt 2 ^ 2 * Real.sqrt t ^ 2 * (2 * t - 1) := by ring
        _ = _ := by rw [h2, (sqrt_products t ht).1]; ring
    _ = _ := by rw [cubic_integral]; norm_num

theorem m1_transition_zero :
    haarReduced (fun t => stateHalf t * dOneZero t * stateThreeHalf t) = Real.sqrt 2 / 3 := by
  rw [haarReduced_eq]
  calc
    _ = ∫ t : ℝ in 0..1,
        (12 * Real.sqrt 2) * t ^ 3 + (-14 * Real.sqrt 2) * t ^ 2 + (4 * Real.sqrt 2) * t + 0 := by
      apply intervalIntegral.integral_congr
      intro t ht
      rw [uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
      dsimp [stateHalf, stateThreeHalf, dHalf, dThreeHalf, dOneZero]
      calc
        _ = 2 * Real.sqrt 2 * Real.sqrt t ^ 2 * (2 * t - 1) * (3 * t - 2) := by ring
        _ = _ := by rw [(sqrt_products t ht).1]; ring
    _ = _ := by rw [cubic_integral]; ring

theorem m1_transition_minus :
    haarReduced (fun t => stateHalfMinus t * dOneMinus t * stateThreeHalf t) = 1 / 3 := by
  rw [haarReduced_eq]
  calc
    _ = ∫ t : ℝ in 0..1, 12 * t ^ 3 + (-20) * t ^ 2 + 8 * t + 0 := by
      apply intervalIntegral.integral_congr
      intro t ht
      rw [uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
      dsimp [stateHalfMinus, stateThreeHalf, dHalfMinus, dThreeHalf, dOneMinus]
      have h2 : Real.sqrt 2 ^ 2 = (2 : ℝ) := Real.sq_sqrt (by norm_num)
      calc
        _ = -2 * Real.sqrt 2 ^ 2 * Real.sqrt t ^ 2 * Real.sqrt (1 - t) ^ 2 * (3 * t - 2) := by ring
        _ = _ := by rw [h2, (sqrt_products t ht).1, (sqrt_products t ht).2]; ring
    _ = _ := by rw [cubic_integral]; norm_num

/-- Undoing the stated final-state rephasing reverses the q=-1 amplitude,
while leaving all norms and the transition sum unchanged. -/
theorem m1_transition_minus_standard_phase :
    haarReduced (fun t => (Real.sqrt 2 * dHalfMinus t) * dOneMinus t * stateThreeHalf t) =
      -(1 / 3 : ℝ) := by
  rw [haarReduced_eq]
  calc
    _ = -(∫ t : ℝ in 0..1, stateHalfMinus t * dOneMinus t * stateThreeHalf t) := by
      rw [← intervalIntegral.integral_neg]
      apply intervalIntegral.integral_congr
      intro t _
      dsimp [stateHalfMinus]
      ring
    _ = _ := by rw [← haarReduced_eq, m1_transition_minus]

theorem normalized_rotor_norms :
    haarReduced (fun t => stateHalf t ^ 2) = 1 ∧
    haarReduced (fun t => stateThreeHalf t ^ 2) = 1 := by
  have h2 : Real.sqrt 2 ^ 2 = (2 : ℝ) := Real.sq_sqrt (by norm_num)
  constructor
  · simp only [stateHalf, mul_pow, h2]
    rw [haarReduced_eq, intervalIntegral.integral_const_mul,
      ← haarReduced_eq, wigner_d_norm_half]
    norm_num
  · simp only [stateThreeHalf, mul_pow]
    rw [haarReduced_eq, intervalIntegral.integral_const_mul,
      ← haarReduced_eq, wigner_d_norm_threeHalf]
    norm_num

theorem normalized_rotor_minus_norm :
    haarReduced (fun t => stateHalfMinus t ^ 2) = 1 := by
  rw [haarReduced_eq]
  calc
    _ = ∫ t : ℝ in 0..1, 0 * t ^ 3 + 0 * t ^ 2 + (-2) * t + 2 := by
      apply intervalIntegral.integral_congr
      intro t ht
      rw [uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
      dsimp [stateHalfMinus, dHalfMinus]
      rw [mul_pow, neg_pow_two, neg_pow_two, Real.sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num),
        (sqrt_products t ht).2]
      ring
    _ = _ := by rw [cubic_integral]; norm_num

theorem normalized_rotor_orthogonality :
    haarReduced (fun t => stateHalf t * stateThreeHalf t) = 0 := by
  rw [haarReduced_eq]
  calc
    _ = (Real.sqrt 2 * 2) * (∫ t : ℝ in 0..1, dHalf t * dThreeHalf t) := by
      rw [← intervalIntegral.integral_const_mul]
      apply intervalIntegral.integral_congr
      intro t _
      dsimp [stateHalf, stateThreeHalf]
      ring
    _ = 0 := by rw [← haarReduced_eq, wigner_d_orthogonality]; ring

theorem m1_transition_sum :
    haarReduced (fun t => stateHalf t * dOneZero t * stateThreeHalf t) ^ 2 +
      haarReduced (fun t => stateHalfMinus t * dOneMinus t * stateThreeHalf t) ^ 2 = 1 / 3 := by
  rw [m1_transition_zero, m1_transition_minus]
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num)]

/-- The full Euler-Haar amplitudes, with q=-1 in the stated final-state phase convention. -/
theorem m1_full_haar_elements :
    matrixHaar 1 1 1 1 0 0 stateHalf dOneZero stateHalf = 1 / 3 ∧
    matrixHaar 1 1 1 1 0 0 stateHalf dOneZero stateThreeHalf = Real.sqrt 2 / 3 ∧
    matrixHaar 1 (-1) 1 1 0 (-2) stateHalfMinus dOneMinus stateThreeHalf = 1 / 3 := by
  rw [matrixHaar_selection 1 1 1 1 0 0 stateHalf dOneZero stateHalf (by norm_num) (by norm_num),
    matrixHaar_selection 1 1 1 1 0 0 stateHalf dOneZero stateThreeHalf (by norm_num) (by norm_num),
    matrixHaar_selection 1 (-1) 1 1 0 (-2) stateHalfMinus dOneMinus stateThreeHalf
      (by norm_num) (by norm_num)]
  exact ⟨m1_diagonal, m1_transition_zero, m1_transition_minus⟩

theorem m1_full_haar_transition_sum :
    matrixHaar 1 1 1 1 0 0 stateHalf dOneZero stateThreeHalf ^ 2 +
      matrixHaar 1 (-1) 1 1 0 (-2) stateHalfMinus dOneMinus stateThreeHalf ^ 2 = 1 / 3 := by
  rw [m1_full_haar_elements.2.1, m1_full_haar_elements.2.2]
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num)]

end Emergence.UVFrontiers.Rotor

namespace Emergence.UVFrontiers.Wess

open scoped Topology ContDiff
open Filter

abbrev Momentum := Fin 4 → ℝ
abbrev SpatialMomentum := Fin 3 → ℝ

/-- Euclidean four-momentum square; the zeroth coordinate is the time axis. -/
def square (p : Momentum) : ℝ := ∑ i, (p i) ^ 2

def shifted (p q : Momentum) (s : ℝ) : Momentum := fun i => p i + s * q i / 2

def denominator (p q : Momentum) (m s : ℝ) : ℝ := square (shifted p q s) + m ^ 2

/-- Equal-mass fermion, auxiliary/quartic, and mass-trilinear kernels.
The quadratic mass and Kähler terms use the same superfield regulator. -/
def fermionKernel (p q : Momentum) (m : ℝ) : ℝ :=
  -(square p - square q / 4) / (denominator p q m 1 * denominator p q m (-1))

def quarticKernel (p q : Momentum) (m : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (1 / denominator p q m 1 + 1 / denominator p q m (-1))

def trilinearKernel (p q : Momentum) (m : ℝ) : ℝ :=
  -(m ^ 2) / (denominator p q m 1 * denominator p q m (-1))

def totalKernel (p q : Momentum) (m : ℝ) : ℝ :=
  fermionKernel p q m + quarticKernel p q m + trilinearKernel p q m

theorem denominator_sum (p q : Momentum) (m : ℝ) :
    denominator p q m 1 + denominator p q m (-1) =
      2 * (square p + m ^ 2) + square q / 2 := by
  simp [denominator, square, shifted, Fin.sum_univ_succ]
  ring

/-- The cancellation is an identity of the three actual kernels, at every
external momentum where both propagator denominators are nonzero. -/
theorem three_kernel_identity (p q : Momentum) (m : ℝ)
    (hp : denominator p q m 1 ≠ 0) (hm : denominator p q m (-1) ≠ 0) :
    totalKernel p q m =
      (square q / 2) / (denominator p q m 1 * denominator p q m (-1)) := by
  have h := denominator_sum p q m
  unfold totalKernel fermionKernel quarticKernel trilinearKernel
  field_simp
  nlinarith

def axis (i : Fin 4) (t : ℝ) : Momentum := fun j => if j = i then t else 0

def spatial (p : Momentum) : SpatialMomentum := fun j => p j.succ

/-- The two regulator legs depend only on spatial momentum. No radiality,
positivity, or normalization of the regulator is needed for cancellation. -/
def spatialCut (f : SpatialMomentum → ℝ) (p q : Momentum) : ℝ :=
  f (spatial (shifted p q 1)) * f (spatial (shifted p q (-1)))

def regulatedSum (f : SpatialMomentum → ℝ) (p q : Momentum) (m : ℝ) : ℝ :=
  spatialCut f p q * totalKernel p q m

/-- Actual second real derivative along one of the four coordinate axes. -/
def axisSecond (G : Momentum → ℝ) (i : Fin 4) : ℝ :=
  deriv (deriv (fun t => G (axis i t))) 0

/-- The preferred-frame operator at zero external momentum. -/
def anisotropy (G : Momentum → ℝ) : ℝ :=
  axisSecond G 0 - (axisSecond G 1 + axisSecond G 2 + axisSecond G 3) / 3

lemma axis_zero (i : Fin 4) : axis i 0 = 0 := by
  ext j
  simp [axis]

lemma square_axis (i : Fin 4) (t : ℝ) : square (axis i t) = t ^ 2 := by
  simp [square, axis]

lemma shifted_zero (p : Momentum) (s : ℝ) : shifted p 0 s = p := by
  ext j
  simp [shifted]

lemma denominator_zero (p : Momentum) (m s : ℝ) :
    denominator p 0 m s = square p + m ^ 2 := by
  rw [denominator, shifted_zero]

lemma smooth_axis (i : Fin 4) : ContDiff ℝ 2 (axis i) := by
  apply contDiff_pi.mpr
  intro j
  dsimp [axis]
  split_ifs <;> fun_prop

lemma smooth_denominator_axis (p : Momentum) (m s : ℝ) (i : Fin 4) :
    ContDiff ℝ 2 (fun t => denominator p (axis i t) m s) := by
  unfold denominator square shifted
  apply ContDiff.add
  · apply ContDiff.sum
    intro j hj
    exact (contDiff_const.add
      ((contDiff_const.mul ((contDiff_pi.mp (smooth_axis i)) j)).div_const 2)).pow 2
  · exact contDiff_const

lemma smooth_cut_axis (f : SpatialMomentum → ℝ) (p : Momentum) (i : Fin 4)
    (hf : ContDiffAt ℝ 2 f (spatial p)) :
    ContDiffAt ℝ 2 (fun t => spatialCut f p (axis i t)) 0 := by
  have hleg (s : ℝ) :
      ContDiff ℝ 2 (fun t => spatial (shifted p (axis i t) s)) := by
    apply contDiff_pi.mpr
    intro j
    simp only [spatial, shifted]
    exact contDiff_const.add
      ((contDiff_const.mul ((contDiff_pi.mp (smooth_axis i)) j.succ)).div_const 2)
  have hzero (s : ℝ) : spatial (shifted p (axis i 0) s) = spatial p := by
    rw [axis_zero, shifted_zero]
  have hfleg (s : ℝ) : ContDiffAt ℝ 2 f (spatial (shifted p (axis i 0) s)) := by
    rw [hzero]
    exact hf
  exact ((hfleg 1).comp 0 (hleg 1).contDiffAt).mul
    ((hfleg (-1)).comp 0 (hleg (-1)).contDiffAt)

/-- Real second-derivative Leibniz rule, with local C² hypotheses. -/
lemma second_mul {u v : ℝ → ℝ} {x : ℝ}
    (hu : ContDiffAt ℝ 2 u x) (hv : ContDiffAt ℝ 2 v x) :
    deriv (deriv (fun t => u t * v t)) x =
      deriv (deriv u) x * v x + 2 * deriv u x * deriv v x +
        u x * deriv (deriv v) x := by
  have h := iteratedDeriv_fun_mul hu hv
  simp only [Finset.sum_range_succ, Finset.sum_range_zero,
    iteratedDeriv_succ, iteratedDeriv_zero] at h
  norm_num at h
  convert h using 1
  ring

lemma second_square_mul {a : ℝ → ℝ} (ha : ContDiffAt ℝ 2 a 0) :
    deriv (deriv (fun t => t ^ 2 * a t)) 0 = 2 * a 0 := by
  have hpow : deriv (deriv (fun t : ℝ => t ^ 2)) 0 = 2 := by
    have h : iteratedDeriv 2 (fun t : ℝ => t ^ 2) 0 = 2 := by norm_num
    simpa only [iteratedDeriv_succ, iteratedDeriv_zero] using h
  rw [second_mul (by fun_prop) ha]
  simp [hpow]

/-- Each of the four real second derivatives of the regulated *three-kernel
sum* is the same. The only excluded internal point is the zero denominator. -/
theorem regulated_axis_second (f : SpatialMomentum → ℝ) (p : Momentum) (m : ℝ)
    (hf : ContDiffAt ℝ 2 f (spatial p)) (h0 : square p + m ^ 2 ≠ 0)
    (i : Fin 4) :
    axisSecond (fun q => regulatedSum f p q m) i =
      (f (spatial p)) ^ 2 / (square p + m ^ 2) ^ 2 := by
  have hd (s : ℝ) : ContDiffAt ℝ 2 (fun t => denominator p (axis i t) m s) 0 :=
    (smooth_denominator_axis p m s i).contDiffAt
  have hn (s : ℝ) : denominator p (axis i 0) m s ≠ 0 := by
    simpa [axis_zero, denominator_zero] using h0
  have he (s : ℝ) : ∀ᶠ t in 𝓝 (0 : ℝ), denominator p (axis i t) m s ≠ 0 :=
    (hd s).continuousAt.eventually_ne (hn s)
  let a : ℝ → ℝ := fun t => spatialCut f p (axis i t) /
    (2 * (denominator p (axis i t) m 1 * denominator p (axis i t) m (-1)))
  have ha : ContDiffAt ℝ 2 a 0 := by
    exact (smooth_cut_axis f p i hf).div
      (contDiffAt_const.mul ((hd 1).mul (hd (-1)))) (by
        exact mul_ne_zero (by norm_num) (mul_ne_zero (hn 1) (hn (-1))))
  have heq : (fun t => regulatedSum f p (axis i t) m) =ᶠ[𝓝 0]
      (fun t => t ^ 2 * a t) := by
    filter_upwards [he 1, he (-1)] with t ht₁ ht₂
    rw [regulatedSum, three_kernel_identity p (axis i t) m ht₁ ht₂, square_axis]
    dsimp [a]
    ring
  change deriv (deriv (fun t => regulatedSum f p (axis i t) m)) 0 = _
  rw [heq.deriv.deriv_eq, second_square_mul ha]
  simp only [a, axis_zero, spatialCut, shifted_zero, denominator_zero]
  field_simp

/-- Universal pointwise Wess–Zumino cancellation for every C² spatial
regulator, including nonradial regulators, and in particular every m ≥ 0. -/
theorem regulated_wess_zumino_cancellation
    (f : SpatialMomentum → ℝ) (p : Momentum) (m : ℝ)
    (hf : ContDiffAt ℝ 2 f (spatial p)) (h0 : square p + m ^ 2 ≠ 0) :
    anisotropy (fun q => regulatedSum f p q m) = 0 := by
  unfold anisotropy
  rw [regulated_axis_second f p m hf h0 0,
    regulated_axis_second f p m hf h0 1,
    regulated_axis_second f p m hf h0 2,
    regulated_axis_second f p m hf h0 3]
  ring

/-- The sole exceptional internal point is p = 0 and m = 0. This is a
statement about the denominator, not a prescription for that singular kernel. -/
theorem zero_denominator_iff (p : Momentum) (m : ℝ) :
    square p + m ^ 2 = 0 ↔ p = 0 ∧ m = 0 := by
  constructor
  · intro h
    have he : (p 0) ^ 2 + (p 1) ^ 2 + (p 2) ^ 2 + (p 3) ^ 2 + m ^ 2 = 0 := by
      simpa [square, Fin.sum_univ_succ, ← add_assoc] using h
    have hm : m = 0 := by
      nlinarith [sq_nonneg (p 0), sq_nonneg (p 1),
        sq_nonneg (p 2), sq_nonneg (p 3), sq_nonneg m]
    refine ⟨?_, hm⟩
    ext j
    have hi : (p j) ^ 2 ≤ square p :=
      Finset.single_le_sum (fun k _ => sq_nonneg (p k)) (Finset.mem_univ j)
    have hj : (p j) ^ 2 = 0 := by
      nlinarith [sq_nonneg (p j), sq_nonneg m]
    exact sq_eq_zero_iff.mp hj
  · rintro ⟨rfl, rfl⟩
    simp [square]

/-- Second real derivative of a composition, proved from the local chain
rule rather than postulated as radial derivative data. -/
lemma second_comp {f g : ℝ → ℝ} {x : ℝ}
    (hf : ContDiffAt ℝ 2 f (g x)) (hg : ContDiffAt ℝ 2 g x) :
    deriv (deriv (fun t => f (g t))) x =
      deriv (deriv f) (g x) * (deriv g x) ^ 2 +
        deriv f (g x) * deriv (deriv g) x := by
  have hfd : DifferentiableAt ℝ (deriv f) (g x) :=
    (hf.derivWithin (m := 1) (by norm_num)).differentiableAt (by norm_num)
  have hgd : DifferentiableAt ℝ (deriv g) x :=
    (hg.derivWithin (m := 1) (by norm_num)).differentiableAt (by norm_num)
  have hdg := hg.differentiableAt (by norm_num)
  have heq : deriv (fun t => f (g t)) =ᶠ[𝓝 x]
      (fun t => deriv f (g t) * deriv g t) := by
    filter_upwards [hg.eventually (by norm_num),
      hg.continuousAt.eventually (hf.eventually (by norm_num))] with t ht hft
    exact deriv_comp t (hft.differentiableAt (by norm_num))
      (ht.differentiableAt (by norm_num))
  have hfdg : DifferentiableAt ℝ (fun t => deriv f (g t)) x := by
    simpa only [Function.comp_def] using hfd.comp x hdg
  have hchain : deriv (fun t => deriv f (g t)) x =
      deriv (deriv f) (g x) * deriv g x := by
    simpa only [Function.comp_def] using deriv_comp x hfd hdg
  rw [heq.deriv_eq, deriv_fun_mul hfdg hgd, hchain]
  ring

lemma affine_hasDerivAt (r s x : ℝ) :
    HasDerivAt (fun t : ℝ => r + s * t / 2) (s / 2) x := by
  simpa using (hasDerivAt_const x r).fun_add
    (((hasDerivAt_id x).const_mul s).div_const 2)

lemma affine_second (r s x : ℝ) :
    deriv (deriv (fun t : ℝ => r + s * t / 2)) x = 0 := by
  have heq : deriv (fun t : ℝ => r + s * t / 2) = fun _ => s / 2 := by
    funext t
    exact (affine_hasDerivAt r s t).deriv
  rw [heq, deriv_const]

lemma affine_comp_first {f : ℝ → ℝ} {r : ℝ} (s : ℝ)
    (hf : ContDiffAt ℝ 2 f r) :
    deriv (fun t => f (r + s * t / 2)) 0 = deriv f r * (s / 2) := by
  have h : HasDerivAt f (deriv f r) (r + s * 0 / 2) := by
    simpa using (hf.differentiableAt (by norm_num)).hasDerivAt
  simpa only [Function.comp_def, mul_zero, zero_div, add_zero] using
    (h.comp 0 (affine_hasDerivAt r s 0)).deriv

lemma affine_comp_second {f : ℝ → ℝ} {r : ℝ} (s : ℝ)
    (hf : ContDiffAt ℝ 2 f r) :
    deriv (deriv (fun t => f (r + s * t / 2))) 0 =
      deriv (deriv f) r * (s / 2) ^ 2 := by
  have hf' : ContDiffAt ℝ 2 f (r + s * 0 / 2) := by simpa using hf
  rw [second_comp (f := f) (g := fun t : ℝ => r + s * t / 2) hf' (by fun_prop),
    (affine_hasDerivAt r s 0).deriv, affine_second]
  simp

/-- Actual longitudinal two-leg regulator, centered at (r,0,0). -/
def longitudinalCut (f : ℝ → ℝ) (r t : ℝ) : ℝ :=
  f (Real.sqrt ((r + t / 2) ^ 2)) * f (Real.sqrt ((r - t / 2) ^ 2))

/-- Either actual transverse two-leg regulator, centered at (r,0,0).
Both shifted legs have this same radius, not the frozen radius r. -/
def transverseRadius (r t : ℝ) : ℝ := Real.sqrt (r ^ 2 + (t / 2) ^ 2)

def transverseCut (f : ℝ → ℝ) (r t : ℝ) : ℝ :=
  f (transverseRadius r t) * f (transverseRadius r t)

lemma longitudinal_eventually {r : ℝ} (hr : 0 < r) (f : ℝ → ℝ) :
    longitudinalCut f r =ᶠ[𝓝 0]
      (fun t => f (r + 1 * t / 2) * f (r + (-1) * t / 2)) := by
  have hpos (s : ℝ) : ∀ᶠ t in 𝓝 (0 : ℝ), 0 < r + s * t / 2 :=
    (show ContinuousAt (fun t : ℝ => r + s * t / 2) 0 by fun_prop).eventually
      (lt_mem_nhds (by simpa using hr))
  filter_upwards [hpos 1, hpos (-1)] with t hp hm
  dsimp [longitudinalCut]
  rw [Real.sqrt_sq (by simpa using hp.le), Real.sqrt_sq (by linarith)]
  congr 2 <;> ring

theorem longitudinal_derivatives {f : ℝ → ℝ} {r : ℝ}
    (hr : 0 < r) (hf : ContDiffAt ℝ 2 f r) :
    ContDiffAt ℝ 2 (longitudinalCut f r) 0 ∧
    deriv (longitudinalCut f r) 0 = 0 ∧
    deriv (deriv (longitudinalCut f r)) 0 =
      (f r * deriv (deriv f) r - (deriv f r) ^ 2) / 2 := by
  have heq := longitudinal_eventually hr f
  have hs (s : ℝ) : ContDiffAt ℝ 2 (fun t => f (r + s * t / 2)) 0 := by
    apply ContDiffAt.fun_comp (g := f) (f := fun t : ℝ => r + s * t / 2) 0
    · simpa using hf
    · fun_prop
  refine ⟨((hs 1).mul (hs (-1))).congr_of_eventuallyEq heq, ?_, ?_⟩
  · rw [heq.deriv_eq, deriv_fun_mul ((hs 1).differentiableAt (by norm_num))
      ((hs (-1)).differentiableAt (by norm_num)),
      affine_comp_first 1 hf, affine_comp_first (-1) hf]
    simp
    ring
  · rw [heq.deriv.deriv_eq, second_mul (hs 1) (hs (-1)),
      affine_comp_second 1 hf, affine_comp_second (-1) hf,
      affine_comp_first 1 hf, affine_comp_first (-1) hf]
    simp
    ring

lemma transverse_radius_positive {r : ℝ} (hr : 0 < r) (t : ℝ) :
    0 < r ^ 2 + (t / 2) ^ 2 := by
  nlinarith [sq_nonneg (t / 2)]

lemma transverse_radius_hasDerivAt {r : ℝ} (hr : 0 < r) (t : ℝ) :
    HasDerivAt (transverseRadius r)
      ((t / 2) / (2 * transverseRadius r t)) t := by
  have hid : HasDerivAt (fun u : ℝ => u) 1 t := hasDerivAt_id t
  have hpoly : HasDerivAt (fun u : ℝ => r ^ 2 + (u / 2) ^ 2) (t / 2) t := by
    convert (hasDerivAt_const t (r ^ 2)).fun_add
      ((hid.div_const 2).fun_pow 2) using 1
    ring
  exact hpoly.sqrt (ne_of_gt (transverse_radius_positive hr t))

theorem transverse_radius_derivatives {r : ℝ} (hr : 0 < r) :
    ContDiffAt ℝ 2 (transverseRadius r) 0 ∧
    transverseRadius r 0 = r ∧
    deriv (transverseRadius r) 0 = 0 ∧
    deriv (deriv (transverseRadius r)) 0 = 1 / (4 * r) := by
  have hz : transverseRadius r 0 = r := by
    simp [transverseRadius, Real.sqrt_sq hr.le]
  have hd : deriv (transverseRadius r) 0 = 0 := by
    simpa using (transverse_radius_hasDerivAt hr 0).deriv
  have heq : deriv (transverseRadius r) =
      (fun t => (t / 2) / (2 * transverseRadius r t)) := by
    funext t
    exact (transverse_radius_hasDerivAt hr t).deriv
  refine ⟨?_, hz, hd, ?_⟩
  · exact (show ContDiffAt ℝ 2 (fun t : ℝ => r ^ 2 + (t / 2) ^ 2) 0 by
      fun_prop).sqrt (ne_of_gt (transverse_radius_positive hr 0))
  · rw [heq]
    have h := ((hasDerivAt_id (0 : ℝ)).div_const 2).fun_div
      ((transverse_radius_hasDerivAt hr 0).const_mul 2) (by
        rw [hz]
        exact mul_ne_zero (by norm_num) (ne_of_gt hr))
    have h' := h.deriv
    simp only [id_eq] at h'
    rw [h']
    simp [hz]
    field_simp
    norm_num

theorem transverse_derivatives {f : ℝ → ℝ} {r : ℝ}
    (hr : 0 < r) (hf : ContDiffAt ℝ 2 f r) :
    ContDiffAt ℝ 2 (transverseCut f r) 0 ∧
    deriv (transverseCut f r) 0 = 0 ∧
    deriv (deriv (transverseCut f r)) 0 = f r * deriv f r / (2 * r) := by
  obtain ⟨hs, hz, hd, hdd⟩ := transverse_radius_derivatives hr
  have hf' : ContDiffAt ℝ 2 f (transverseRadius r 0) := by rw [hz]; exact hf
  have hc := hf'.fun_comp 0 hs
  have hc' : deriv (fun t => f (transverseRadius r t)) 0 = 0 := by
    have h := deriv_comp 0 (hf'.differentiableAt (by norm_num))
      (hs.differentiableAt (by norm_num))
    simpa only [Function.comp_def, hd, mul_zero] using h
  have hc'' : deriv (deriv (fun t => f (transverseRadius r t))) 0 =
      deriv f r / (4 * r) := by
    rw [second_comp (f := f) (g := transverseRadius r) hf' hs, hz, hd, hdd]
    ring
  refine ⟨hc.mul hc, ?_, ?_⟩
  · unfold transverseCut
    rw [deriv_fun_mul (hc.differentiableAt (by norm_num))
      (hc.differentiableAt (by norm_num)), hc']
    ring
  · unfold transverseCut
    rw [second_mul hc hc, hc', hc'', hz]
    ring

/-- A radial spatial regulator evaluated on the actual shifted spatial legs.
The center is (r,0,0); the transverse minus signs disappear only after squaring. -/
def radialCut (f : ℝ → ℝ) (r : ℝ) (q : Momentum) : ℝ :=
  f (Real.sqrt ((r + q 1 / 2) ^ 2 + (q 2 / 2) ^ 2 + (q 3 / 2) ^ 2)) *
  f (Real.sqrt ((r - q 1 / 2) ^ 2 + (q 2 / 2) ^ 2 + (q 3 / 2) ^ 2))

def radialRegulator (f : ℝ → ℝ) (v : SpatialMomentum) : ℝ :=
  f (Real.sqrt ((v 0) ^ 2 + (v 1) ^ 2 + (v 2) ^ 2))

/-- Bridge to the same two-leg regulator used by the universal kernel theorem. -/
theorem radialCut_eq_spatialCut (f : ℝ → ℝ) (r p₀ : ℝ) (q : Momentum) :
    radialCut f r q = spatialCut (radialRegulator f) ![p₀, r, 0, 0] q := by
  unfold radialCut spatialCut radialRegulator spatial shifted
  congr 2 <;> norm_num
  congr 1
  ring

lemma radialCut_time {r : ℝ} (hr : 0 < r) (f : ℝ → ℝ) :
    (fun t => radialCut f r (axis 0 t)) = (fun _ : ℝ => (f r) ^ 2) := by
  funext t
  simp [radialCut, axis, Real.sqrt_sq hr.le]
  ring

lemma radialCut_longitudinal (f : ℝ → ℝ) (r : ℝ) :
    (fun t => radialCut f r (axis 1 t)) = longitudinalCut f r := by
  funext t
  simp [radialCut, axis, longitudinalCut]

lemma radialCut_transverse_two (f : ℝ → ℝ) (r : ℝ) :
    (fun t => radialCut f r (axis 2 t)) = transverseCut f r := by
  funext t
  simp [radialCut, axis, transverseCut, transverseRadius]

lemma radialCut_transverse_three (f : ℝ → ℝ) (r : ℝ) :
    (fun t => radialCut f r (axis 3 t)) = transverseCut f r := by
  funext t
  simp [radialCut, axis, transverseCut, transverseRadius]

/-- Local smoothness and vanishing first derivatives are consequences of
the actual two shifted legs, including both transverse axes. -/
theorem radial_axis_first {f : ℝ → ℝ} {r : ℝ}
    (hr : 0 < r) (hf : ContDiffAt ℝ 2 f r) (i : Fin 4) :
    ContDiffAt ℝ 2 (fun t => radialCut f r (axis i t)) 0 ∧
      deriv (fun t => radialCut f r (axis i t)) 0 = 0 := by
  have hi : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
  rcases hi with rfl | rfl | rfl | rfl
  · rw [radialCut_time hr f]
    exact ⟨contDiffAt_const, deriv_const 0 ((f r) ^ 2)⟩
  · rw [radialCut_longitudinal]
    exact ⟨(longitudinal_derivatives hr hf).1, (longitudinal_derivatives hr hf).2.1⟩
  · rw [radialCut_transverse_two]
    exact ⟨(transverse_derivatives hr hf).1, (transverse_derivatives hr hf).2.1⟩
  · rw [radialCut_transverse_three]
    exact ⟨(transverse_derivatives hr hf).1, (transverse_derivatives hr hf).2.1⟩

/-- Negative one-third of the spatial Laplacian of the actual cutoff. -/
def radialH (f : ℝ → ℝ) (r : ℝ) : ℝ :=
  -(axisSecond (radialCut f r) 1 + axisSecond (radialCut f r) 2 +
      axisSecond (radialCut f r) 3) / 3

/-- Exact radial H_f, derived from one longitudinal and two transverse
real second derivatives. The hypothesis r > 0 is essential to this formula. -/
theorem radial_H_formula {f : ℝ → ℝ} {r : ℝ}
    (hr : 0 < r) (hf : ContDiffAt ℝ 2 f r) :
    radialH f r =
      -(f r * deriv (deriv f) r + 2 * f r * deriv f r / r - (deriv f r) ^ 2) / 6 := by
  unfold radialH axisSecond
  rw [radialCut_longitudinal, radialCut_transverse_two, radialCut_transverse_three,
    (longitudinal_derivatives hr hf).2.2, (transverse_derivatives hr hf).2.2]
  ring

lemma radialCut_zero {r : ℝ} (hr : 0 < r) (f : ℝ → ℝ) :
    radialCut f r 0 = (f r) ^ 2 := by
  have h := congrFun (radialCut_time hr f) 0
  simpa only [axis_zero] using h

lemma radialCut_time_second {r : ℝ} (hr : 0 < r) (f : ℝ → ℝ) :
    axisSecond (radialCut f r) 0 = 0 := by
  unfold axisSecond
  rw [radialCut_time hr f]
  simp

/-- Full two-leg Leibniz identity for the actual four-axis preferred-frame
operator and an arbitrary locally C² kernel. No derivative values of the
cutoff are hypotheses: they were proved from its shifted legs above. -/
theorem radial_leibniz {f : ℝ → ℝ} {r : ℝ}
    (hr : 0 < r) (hf : ContDiffAt ℝ 2 f r)
    (K : Momentum → ℝ)
    (hK : ∀ i : Fin 4, ContDiffAt ℝ 2 (fun t => K (axis i t)) 0) :
    anisotropy (fun q => radialCut f r q * K q) =
      (f r) ^ 2 * anisotropy K -
      ((f r * deriv (deriv f) r + 2 * f r * deriv f r / r -
        (deriv f r) ^ 2) / 6) * K 0 := by
  have hprod (i : Fin 4) :
      axisSecond (fun q => radialCut f r q * K q) i =
        axisSecond (radialCut f r) i * K 0 + (f r) ^ 2 * axisSecond K i := by
    unfold axisSecond
    rw [second_mul (radial_axis_first hr hf i).1 (hK i),
      (radial_axis_first hr hf i).2, axis_zero, radialCut_zero hr f]
    ring
  have hH := radial_H_formula hr hf
  have ht := radialCut_time_second hr f
  unfold radialH at hH
  unfold anisotropy
  rw [hprod 0, hprod 1, hprod 2, hprod 3, ht]
  linear_combination K 0 * hH

end Emergence.UVFrontiers.Wess

namespace Emergence.UVFrontiers.Collins

open Filter MeasureTheory Real Set Topology

/-! P269 §§1, 2.3. Start with the reduced, integrated-by-parts massless fermion
functional, not a limit exchange in the massive loop. For `x > 0`, `I₀ = -π/x`
and `P = -π/12`; retaining `-(f²)' P` is essential. -/

/-- Continuous radial expression for `x H_f`, including its value at zero. -/
def weightedH (f : ℝ → ℝ) (x : ℝ) : ℝ :=
  -(x * f x * deriv (deriv f) x + 2 * f x * deriv f x - x * deriv f x ^ 2) / 6

theorem weightedH_eq (f : ℝ → ℝ) {x : ℝ} (hx : 0 < x) :
    weightedH f x = x * (-(f x * deriv (deriv f) x + 2 * f x * deriv f x / x -
      deriv f x ^ 2) / 6) := by
  unfold weightedH
  field_simp

/-- Identify the radial weight in the integral with the derivative of the
same two shifted propagator cutoffs as in the pointwise calculation. -/
theorem weightedH_radial {f : ℝ → ℝ} {x : ℝ} (hx : 0 < x) (hf : ContDiffAt ℝ 2 f x) :
    weightedH f x = x * Wess.radialH f x := by
  rw [weightedH_eq f hx, Wess.radial_H_formula hx hf]

def raw (f : ℝ → ℝ) (R : ℝ) : ℝ :=
  ∫ x in (0 : ℝ)..R, -π * weightedH f x - deriv (fun t => f t ^ 2) x * (-π / 12)

/-- Four times the leading speed shift at upper integration endpoint `R`. -/
def xi (g : ℝ) (f : ℝ → ℝ) (R : ℝ) : ℝ :=
  4 * (-g ^ 2 / (4 * π ^ 3)) * raw f R

def boundary (f : ℝ → ℝ) (x : ℝ) : ℝ := x * f x * deriv f x + f x ^ 2

/-- Integration by parts before taking the upper endpoint to infinity. -/
theorem raw_eq {f : ℝ → ℝ} (hf : ContDiff ℝ 2 f) (R : ℝ) :
    raw f R = π / 6 * (boundary f R - f 0 ^ 2 - 2 * ∫ x in (0 : ℝ)..R, x * deriv f x ^ 2) := by
  have hd : ContDiff ℝ 1 (deriv f) := hf.deriv'
  have hf₁ : ContDiff ℝ 1 f := hf.of_le (by norm_num)
  have hb : ContDiff ℝ 1 (boundary f) :=
    ((contDiff_id.mul hf₁).mul hd).add (hf₁.pow 2)
  have hb' := (hb.continuous_deriv le_rfl).intervalIntegrable (μ := volume) 0 R
  have hi : Continuous (fun x => 2 * (x * deriv f x ^ 2)) :=
    continuous_const.mul (continuous_id.mul (hd.continuous.pow 2))
  have hpt (x : ℝ) : -π * weightedH f x - deriv (fun t => f t ^ 2) x * (-π / 12) =
      π / 6 * (deriv (boundary f) x - 2 * (x * deriv f x ^ 2)) := by
    have df := (hf₁.differentiable one_ne_zero x).hasDerivAt
    have ddf := (hd.differentiable one_ne_zero x).hasDerivAt
    have db := (((hasDerivAt_id' x).fun_mul df).fun_mul ddf).fun_add (df.fun_pow 2)
    unfold weightedH boundary
    rw [db.deriv, (df.fun_pow 2).deriv]
    ring
  unfold raw
  simp_rw [hpt]
  rw [intervalIntegral.integral_const_mul,
    intervalIntegral.integral_sub hb' (hi.intervalIntegrable 0 R),
    intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun x _ => (hb.differentiable one_ne_zero x).hasDerivAt) hb',
    intervalIntegral.integral_const_mul]
  simp [boundary]

/-- The universal `1` is the lower boundary contribution for a normalized cutoff. -/
theorem xi_limit {f : ℝ → ℝ} (hf : ContDiff ℝ 2 f) (h₀ : f 0 = 1)
    (htail : Tendsto (boundary f) atTop (𝓝 0))
    (hi : IntegrableOn (fun x => x * deriv f x ^ 2) (Ioi 0)) (g : ℝ) :
    Tendsto (xi g f) atTop
      (𝓝 (g ^ 2 / (6 * π ^ 2) * (1 + 2 * ∫ x in Ioi (0 : ℝ), x * deriv f x ^ 2))) := by
  have hI := intervalIntegral_tendsto_integral_Ioi 0 hi (b := fun R : ℝ => R) tendsto_id
  have h := (((htail.sub_const (f 0 ^ 2)).sub (hI.const_mul 2)).const_mul (π / 6)).const_mul
    (4 * (-g ^ 2 / (4 * π ^ 3)))
  unfold xi
  simp only [raw_eq hf]
  convert h using 2
  rw [h₀]
  field_simp
  ring

private theorem shape_integral {f F : ℝ → ℝ}
    (dF : ∀ x, HasDerivAt F (x * deriv f x ^ 2) x) (hF : Tendsto F atTop (𝓝 0)) :
    (∫ x in Ioi (0 : ℝ), x * deriv f x ^ 2) = -F 0 := by
  rw [integral_Ioi_of_hasDerivAt_of_nonneg' (fun x _ => dF x)
    (fun x hx => mul_nonneg (le_of_lt hx) (sq_nonneg _)) hF, zero_sub]

private theorem xi_of_integral {f : ℝ → ℝ} {I : ℝ} (hf : ContDiff ℝ 2 f) (h₀ : f 0 = 1)
    (htail : Tendsto (boundary f) atTop (𝓝 0))
    (hI : (∫ x in Ioi (0 : ℝ), x * deriv f x ^ 2) = I) (hne : I ≠ 0) (g : ℝ) :
    Tendsto (xi g f) atTop (𝓝 (g ^ 2 / (6 * π ^ 2) * (1 + 2 * I))) := by
  have hi : IntegrableOn (fun x => x * deriv f x ^ 2) (Ioi 0) := by
    by_contra hn
    exact hne (hI.symm.trans (integral_undef hn))
  rw [← hI]
  exact xi_limit hf h₀ htail hi g

private theorem exp_decay {u : ℝ → ℝ} (hu : Tendsto u atTop atTop) :
    Tendsto (fun x => u x * exp (-u x)) atTop (𝓝 0) := by
  simpa only [Function.comp_def, pow_one] using
    (tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp hu

def gaussian (x : ℝ) : ℝ := exp (-(x ^ 2))
def exponential (x : ℝ) : ℝ := exp (-x)
def rational (x : ℝ) : ℝ := (1 + x ^ 2)⁻¹

theorem gaussian_collins (g : ℝ) :
    (∫ x in Ioi (0 : ℝ), x * deriv gaussian x ^ 2) = 1 / 2 ∧
    Tendsto (xi g gaussian) atTop (𝓝 (g ^ 2 / (3 * π ^ 2))) := by
  have df (x : ℝ) := ((hasDerivAt_id' x).fun_pow 2).fun_neg.exp
  have ht : Tendsto (fun x : ℝ => x ^ 2) atTop atTop := tendsto_pow_atTop (by decide)
  have hf : Tendsto gaussian atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp ht
  have hx : Tendsto (fun x => x ^ 2 * gaussian x) atTop (𝓝 0) := exp_decay ht
  have hI : (∫ x in Ioi (0 : ℝ), x * deriv gaussian x ^ 2) = 1 / 2 := by
    let F := fun x => -(x ^ 2 + 1 / 2) * gaussian x ^ 2
    have dF (x : ℝ) : HasDerivAt F (x * deriv gaussian x ^ 2) x := by
      refine ((((hasDerivAt_id' x).fun_pow 2).add_const (1 / 2)).fun_neg.fun_mul
        ((df x).fun_pow 2)).congr_deriv ?_
      unfold gaussian
      rw [(df x).deriv]
      ring
    have hF : Tendsto F atTop (𝓝 0) := by
      have h := (hx.add (hf.div_const 2)).neg.mul hf
      norm_num at h
      exact Tendsto.congr (fun x => by dsimp [F]; ring) h
    rw [shape_integral dF hF]
    norm_num [F, gaussian]
  have hb : Tendsto (boundary gaussian) atTop (𝓝 0) := by
    have h := ((hx.const_mul (-2)).mul hf).add (hf.pow 2)
    norm_num at h
    refine Tendsto.congr (fun x => ?_) h
    unfold boundary gaussian
    rw [(df x).deriv]
    ring
  refine ⟨hI, ?_⟩
  have hc : ContDiff ℝ 2 gaussian := (contDiff_id.pow 2).neg.exp
  convert xi_of_integral hc (by simp [gaussian]) hb hI (by norm_num) g using 2
  ring

theorem exponential_collins (g : ℝ) :
    (∫ x in Ioi (0 : ℝ), x * deriv exponential x ^ 2) = 1 / 4 ∧
    Tendsto (xi g exponential) atTop (𝓝 (g ^ 2 / (4 * π ^ 2))) := by
  have df (x : ℝ) := (hasDerivAt_id' x).fun_neg.exp
  have hf : Tendsto exponential atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero
  have hx : Tendsto (fun x => x * exponential x) atTop (𝓝 0) := exp_decay tendsto_id
  have hI : (∫ x in Ioi (0 : ℝ), x * deriv exponential x ^ 2) = 1 / 4 := by
    let F := fun x => -(x / 2 + 1 / 4) * exponential x ^ 2
    have dF (x : ℝ) : HasDerivAt F (x * deriv exponential x ^ 2) x := by
      refine ((((hasDerivAt_id' x).div_const 2).add_const (1 / 4)).fun_neg.fun_mul
        ((df x).fun_pow 2)).congr_deriv ?_
      unfold exponential
      rw [(df x).deriv]
      ring
    have hF : Tendsto F atTop (𝓝 0) := by
      have h := ((hx.div_const 2).add (hf.div_const 4)).neg.mul hf
      norm_num at h
      exact Tendsto.congr (fun x => by dsimp [F]; ring) h
    rw [shape_integral dF hF]
    norm_num [F, exponential]
  have hb : Tendsto (boundary exponential) atTop (𝓝 0) := by
    have h := (hx.neg.mul hf).add (hf.pow 2)
    norm_num at h
    refine Tendsto.congr (fun x => ?_) h
    unfold boundary exponential
    rw [(df x).deriv]
    ring
  refine ⟨hI, ?_⟩
  have hc : ContDiff ℝ 2 exponential := contDiff_id.neg.exp
  convert xi_of_integral hc (by simp [exponential]) hb hI (by norm_num) g using 2
  ring

theorem rational_collins (g : ℝ) :
    (∫ x in Ioi (0 : ℝ), x * deriv rational x ^ 2) = 1 / 3 ∧
    Tendsto (xi g rational) atTop (𝓝 (5 * g ^ 2 / (18 * π ^ 2))) := by
  have hpos (x : ℝ) : 1 + x ^ 2 ≠ 0 := by positivity
  have df (x : ℝ) := (((hasDerivAt_id' x).fun_pow 2).const_add 1).fun_inv (hpos x)
  have hf : Tendsto rational atTop (𝓝 0) := tendsto_inv_atTop_zero.comp
    (tendsto_atTop_add_const_left atTop 1 (tendsto_pow_atTop (n := 2) (by decide)))
  have hI : (∫ x in Ioi (0 : ℝ), x * deriv rational x ^ 2) = 1 / 3 := by
    let F := fun x => 2 / 3 * rational x ^ 3 - rational x ^ 2
    have dF (x : ℝ) : HasDerivAt F (x * deriv rational x ^ 2) x := by
      refine ((((df x).fun_pow 3).const_mul (2 / 3)).fun_sub ((df x).fun_pow 2)).congr_deriv ?_
      unfold rational
      rw [(df x).deriv]
      norm_num
      field_simp
      ring
    have hF : Tendsto F atTop (𝓝 0) := by
      simpa [F] using ((hf.pow 3).const_mul (2 / 3)).sub (hf.pow 2)
    rw [shape_integral dF hF]
    norm_num [F, rational]
  have hb : Tendsto (boundary rational) atTop (𝓝 0) := by
    have h := ((hf.pow 3).const_mul 2).sub (hf.pow 2)
    norm_num at h
    refine Tendsto.congr (fun x => ?_) h
    unfold boundary rational
    rw [(df x).deriv]
    field_simp
    ring
  refine ⟨hI, ?_⟩
  have hc : ContDiff ℝ 2 rational := (contDiff_const.add (contDiff_id.pow 2)).inv hpos
  convert xi_of_integral hc (by simp [rational]) hb hI (by norm_num) g using 2
  ring

end Emergence.UVFrontiers.Collins

namespace Emergence.UVFrontiers.Wedge

open Finset Matrix Polynomial

local notation "t" => (X : ℝ[X])

abbrev Tetrad := Matrix (Fin 4) (Fin 4) ℝ

/-- Take precisely the columns in `s` from the minus coframe `M`. -/
def mixedColumns (P M : Tetrad) (s : Finset (Fin 4)) : Tetrad :=
  Matrix.of fun i j => if j ∈ s then M i j else P i j

/-- P270's normalized four-form in mixed-column notation. Each set of `n` minus
columns occurs once: permutations within the two blocks of the double epsilon
contraction give the same term and cancel the `n! (4-n)!` divisor. -/
def W (P M : Tetrad) (n : ℕ) : ℝ :=
  ∑ s ∈ powersetCard n univ, (mixedColumns P M s).det

/-- The elementary symmetric invariants, via the generating function det(I + t A).
This definition needs neither diagonalizability nor real eigenvalues. -/
def elementary (A : Tetrad) (n : ℕ) : ℝ :=
  (1 + t • C.mapMatrix A).det.coeff n

/-- Column multilinearity gives one monomial per subset, even for singular coframes. -/
theorem det_pencil (P M : Tetrad) :
    (C.mapMatrix P + t • C.mapMatrix M).det =
      ∑ s : Finset (Fin 4), C (mixedColumns P M s).det * t ^ s.card := by
  rw [add_comm, ← det_transpose, transpose_add]
  refine (detRowAlternating.map_add_univ (t • C.mapMatrix M)ᵀ (C.mapMatrix P)ᵀ).trans ?_
  refine sum_congr rfl fun s _ => ?_
  let v (j : Fin 4) := if j ∈ s then t else 1
  have hv : ∏ j, v j = t ^ s.card := by
    unfold v
    rw [prod_ite_mem univ s (fun _ => t), univ_inter, prod_const]
  rw [mul_comm, ← hv, RingHom.map_det, ← det_mul_row, ← det_transpose]
  apply congrArg detRowAlternating
  funext j i
  by_cases hj : j ∈ s <;> simp [Finset.piecewise, mixedColumns, v, hj]

/-- The wedge coefficient formula requires no inverse. -/
theorem wedge_eq_coeff (P M : Tetrad) (n : ℕ) :
    W P M n = (C.mapMatrix P + t • C.mapMatrix M).det.coeff n := by
  rw [det_pencil, finsetSum_coeff, W, powersetCard_eq_filter, powerset_univ, sum_filter]
  simp only [coeff_C_mul_X_pow, eq_comm (a := n)]

/-- Universal four-form equivalence. Only the plus coframe must be invertible. -/
theorem wedge_eq_det_mul_elementary (P M : Tetrad) (hP : P.det ≠ 0) (n : ℕ) :
    W P M n = P.det * elementary (P⁻¹ * M) n := by
  have factor : C.mapMatrix P + t • C.mapMatrix M =
      C.mapMatrix P * (1 + t • C.mapMatrix (P⁻¹ * M)) := by
    rw [mul_add, mul_one, Matrix.mul_smul, ← map_mul,
      P.mul_nonsing_inv_cancel_left M (isUnit_iff_ne_zero.mpr hP)]
  rw [wedge_eq_coeff, factor, det_mul, ← RingHom.map_det, coeff_C_mul, elementary]

/-- Ordered slots `S` carry the minus tetrad. This is the verifier's double
Levi-Civita contraction, with neither inverse nor factorials folded into a leg. -/
def epsilonSum (P M : Tetrad) (S : Finset (Fin 4)) : ℝ :=
  ∑ σ : Equiv.Perm (Fin 4), (↑(↑(Equiv.Perm.sign σ) : ℤ) : ℝ) *
    ∑ τ : Equiv.Perm (Fin 4), (↑(↑(Equiv.Perm.sign τ) : ℤ) : ℝ) *
      ∏ i, if i ∈ S then M (τ i) (σ i) else P (τ i) (σ i)

private theorem epsilon_columns (P M : Tetrad) (S : Finset (Fin 4)) :
    epsilonSum P M S =
      ∑ σ : Equiv.Perm (Fin 4), (mixedColumns P M (S.map σ.toEmbedding)).det := by
  refine sum_congr rfl fun σ _ => ?_
  let A := mixedColumns P M (S.map σ.toEmbedding)
  have hs : (↑(↑(Equiv.Perm.sign σ) : ℤ) : ℝ) * (A.submatrix id σ).det = A.det := by
    rw [det_permute']
    rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with h | h <;> simp [h]
  rw [det_apply'] at hs
  simpa [A, mixedColumns, mem_map_equiv] using hs

/-- Count the two free permutations of like slots by summing over all sets of
`n` minus slots, then interchanging that sum with the column permutation. -/
theorem epsilon_normalization (P M : Tetrad) (S : Finset (Fin 4)) :
    epsilonSum P M S / (S.card.factorial * (4-S.card).factorial : ℝ) = W P M S.card := by
  have hn : S.card ≤ 4 := by simpa using card_le_univ S
  have hi (T : Finset (Fin 4)) (hT : T ∈ powersetCard S.card univ) :
      epsilonSum P M T = epsilonSum P M S := by
    obtain ⟨ρ, hρ⟩ := Equiv.Perm.exists_map_finset_eq S T (mem_powersetCard.mp hT).2.symm
    rw [← hρ, epsilon_columns, epsilon_columns]
    refine Fintype.sum_equiv (Equiv.mulRight ρ) _ _ fun σ => ?_
    rw [Finset.map_map]
    rfl
  have ha (σ : Equiv.Perm (Fin 4)) :
      ∑ T ∈ powersetCard S.card univ, (mixedColumns P M (T.map σ.toEmbedding)).det =
        W P M S.card := by
    have h := powersetCard_map σ.toEmbedding S.card univ
    rw [map_univ_equiv] at h
    unfold W
    conv_rhs => rw [h, sum_map]
    rfl
  have hc : (↑(Nat.choose 4 S.card) : ℝ) * epsilonSum P M S =
      ↑(Nat.factorial 4) * W P M S.card := by
    have h := sum_congr rfl hi
    rw [sum_const, nsmul_eq_mul, card_powersetCard, card_univ, Fintype.card_fin] at h
    rw [← h]
    simp_rw [epsilon_columns]
    rw [Finset.sum_comm]
    simp [ha, Fintype.card_perm]
  have hid : (↑(Nat.choose 4 S.card) : ℝ) * S.card.factorial * (4-S.card).factorial =
      (Nat.factorial 4 : ℝ) := by exact_mod_cast Nat.choose_mul_factorial_mul_factorial hn
  rw [← hid] at hc
  apply (div_eq_iff (by positivity)).mpr
  apply mul_left_cancel₀ (show (↑(Nat.choose 4 S.card) : ℝ) ≠ 0 by
    exact_mod_cast (Nat.choose_pos hn).ne')
  rw [hc]
  ring

/-- P270 for the original double-epsilon form, including both endpoint degrees. -/
theorem four_form (P M : Tetrad) (hP : P.det ≠ 0) (S : Finset (Fin 4)) :
    epsilonSum P M S / (S.card.factorial * (4-S.card).factorial : ℝ) =
      P.det * elementary (P⁻¹ * M) S.card := by
  rw [epsilon_normalization, wedge_eq_det_mul_elementary P M hP]

end Emergence.UVFrontiers.Wedge

namespace Emergence.UVFrontiers.Lorentz

open Matrix Polynomial

/-! P270: Hessian of the potential V, not the action term −V. Work along the
antisymmetric directions of the two flat coframes, without kinetic terms. -/

abbrev Triple := Fin 3 → ℝ
/-- Independent lower-index entries in order (01,02,03), (12,13,23). -/
abbrev Six := Triple × Triple
abbrev Tangent := Six × Six
abbrev Frame := Matrix (Fin 4) (Fin 4) ℝ

def eta : Frame := diagonal ![-1, 1, 1, 1]

def skew (a : Six) : Frame :=
  !![0, a.1 0, a.1 1, a.1 2;
     -a.1 0, 0, a.2 0, a.2 1;
     -a.1 1, -a.2 0, 0, a.2 2;
     -a.1 2, -a.2 1, -a.2 2, 0]

theorem skew_transpose (a : Six) : (skew a)ᵀ = -skew a := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [skew]

theorem skew_of_transpose (A : Frame) (h : Aᵀ = -A) :
    skew (![A 0 1, A 0 2, A 0 3], ![A 1 2, A 1 3, A 2 3]) = A := by
  have he (i j : Fin 4) : A j i = -A i j := congrFun (congrFun h i) j
  have hd (i : Fin 4) : A i i = 0 := by linear_combination (he i i) / 2
  ext i j
  fin_cases i <;> fin_cases j <;> simp [skew, hd] <;> exact (he _ _).symm

def signedSquares (a : Six) : ℝ := (∑ i, a.1 i ^ 2) - ∑ i, a.2 i ^ 2

theorem trace_components (a : Six) :
    ((eta * skew a) ^ 2).trace = 2 * signedSquares a := by
  simp [sq, Matrix.trace, Matrix.mul_apply, Fin.sum_univ_four, eta, skew,
    signedSquares, Fin.sum_univ_three, diagonal_apply]
  ring

/-- The two undivided flat tadpole equations, so no division by a scale is needed. -/
structure Flat where
  p : ℝ
  m : ℝ
  β : Fin 5 → ℝ
  plus : p^3 * β 0 + 3*p^2*m * β 1 + 3*p*m^2 * β 2 + m^3 * β 3 = 0
  minus : p^3 * β 1 + 3*p^2*m * β 2 + 3*p*m^2 * β 3 + m^3 * β 4 = 0

def Flat.B (s : Flat) : ℝ :=
  s.p * s.m * (s.p^2 * s.β 1 + 2*s.p*s.m * s.β 2 + s.m^2 * s.β 3)

def weighted (β : Fin 5 → ℝ) (P : ℝ[X]) : ℝ := ∑ i : Fin 5, β i * P.coeff i

private theorem weighted_add (β : Fin 5 → ℝ) (P Q : ℝ[X]) :
    weighted β (P + Q) = weighted β P + weighted β Q := by
  simp [weighted, mul_add, Finset.sum_add_distrib]

private theorem weighted_sub (β : Fin 5 → ℝ) (P Q : ℝ[X]) :
    weighted β (P - Q) = weighted β P - weighted β Q := by
  simp [weighted, mul_sub, Finset.sum_sub_distrib]

private theorem weighted_C_mul (β : Fin 5 → ℝ) (u : ℝ) (P : ℝ[X]) :
    weighted β (C u * P) = u * weighted β P := by
  simp [weighted, coeff_C_mul, Finset.mul_sum, mul_left_comm]

def axis (p m : ℝ) : ℝ[X] := C p + C m * X

/-- One squared entry of Z, with the other two factors supplied by the diagonal.
After the tadpoles cancel, its coefficient depends only on the relative entry. -/
private theorem weighted_square (s : Flat) (x y : ℝ) :
    weighted s.β (axis s.p s.m ^ 2 * axis (s.p*x) (s.m*y) ^ 2) = -s.B * (x-y)^2 := by
  have expand (p m : ℝ) : axis p m ^ 2 * axis (p*x) (m*y) ^ 2 =
      C (p^4*x^2) * X^0 + C (2*p^3*m*(x^2+x*y)) * X^1 +
      C (p^2*m^2*(x^2+4*x*y+y^2)) * X^2 +
      C (2*p*m^3*(x*y+y^2)) * X^3 + C (m^4*y^2) * X^4 := by
    simp only [axis, map_add, map_mul, map_pow, map_ofNat]
    ring
  rw [expand]
  simp only [weighted, Fin.sum_univ_succ, coeff_add, coeff_C_mul_X_pow]
  norm_num [Flat.B]
  linear_combination s.p * x^2 * s.plus + s.m * y^2 * s.minus

/-- Pencil E₊ + t E₋. Its determinant coefficients are the five wedge densities. -/
def pencil (P M : Frame) : Matrix (Fin 4) (Fin 4) ℝ[X] :=
  fun i j => axis (P i j) (M i j)

def V (β : Fin 5 → ℝ) (P M : Frame) : ℝ := weighted β (pencil P M).det

/-- The potential that is differentiated below uses precisely the normalized
four-forms, including when either perturbed frame becomes singular. -/
theorem potential_eq_wedges (β : Fin 5 → ℝ) (P M : Frame) :
    V β P M = ∑ i : Fin 5, β i * Wedge.W P M i := by
  have hp : pencil P M = C.mapMatrix P + (X : ℝ[X]) • C.mapMatrix M := by
    ext i j : 1
    simp [pencil, axis]
  simp only [V, weighted, hp, Wedge.wedge_eq_coeff]

def frame (c u : ℝ) (a : Six) : Frame := c • (1 + u • (eta * skew a))

def along (s : Flat) (v : Tangent) (u : ℝ) : ℝ :=
  V s.β (frame s.p u v.1) (frame s.m u v.2)

private def block {R : Type} [CommRing R] (d u x y z r s t : R) :=
  !![d, -u*x, -u*y, -u*z;
     -u*x, d, u*r, u*s;
     -u*y, -u*r, d, u*t;
     -u*z, -u*s, -u*t, d]

private theorem block_det {R : Type} [CommRing R] (d u x y z r s t : R) :
    (block d u x y z r s t).det = d^4 - u^2 *
      (d^2*x^2 + d^2*y^2 + d^2*z^2 - (d^2*r^2 + d^2*s^2 + d^2*t^2)) -
        u^4 * (x*t - y*s + z*r)^2 := by
  rw [det_succ_row_zero, Fin.sum_univ_four]
  norm_num [det_fin_three, submatrix_apply, block, Fin.succAbove]
  ring

private theorem pencil_frame (s : Flat) (v : Tangent) (u : ℝ) :
    pencil (frame s.p u v.1) (frame s.m u v.2) =
    block (axis s.p s.m) (C u)
      (axis (s.p*v.1.1 0) (s.m*v.2.1 0)) (axis (s.p*v.1.1 1) (s.m*v.2.1 1))
      (axis (s.p*v.1.1 2) (s.m*v.2.1 2)) (axis (s.p*v.1.2 0) (s.m*v.2.2 0))
      (axis (s.p*v.1.2 1) (s.m*v.2.2 1)) (axis (s.p*v.1.2 2) (s.m*v.2.2 2)) := by
  ext i j : 1
  fin_cases i <;> fin_cases j <;>
    simp [pencil, frame, eta, skew, block, axis, diagonal_mul] <;> ring

/-- The determinant also has a quartic contribution, but no odd terms on this slice. -/
theorem along_expansion (s : Flat) (v : Tangent) :
    ∃ k : ℝ, ∀ u : ℝ, along s v u = along s v 0 +
      u^2 * (s.B / 2 * ((eta * skew (v.1 - v.2))^2).trace) + u^4 * k := by
  let b := fun i => axis (s.p*v.1.1 i) (s.m*v.2.1 i)
  let r := fun i => axis (s.p*v.1.2 i) (s.m*v.2.2 i)
  refine ⟨-weighted s.β ((b 0 * r 2 - b 1 * r 1 + b 2 * r 0)^2), ?_⟩
  intro u
  simp only [along, V, pencil_frame, block_det, ← map_pow C, weighted_sub,
    weighted_C_mul, weighted_add, weighted_square, trace_components, signedSquares,
    Fin.sum_univ_three, Prod.fst_sub, Prod.snd_sub, Pi.sub_apply, b, r]
  ring

/-- Second derivative of the actual beta potential, evaluated at the flat pair. -/
theorem second_variation (s : Flat) (v : Tangent) :
    HasDerivAt (deriv (along s v)) (2 * s.B * signedSquares (v.1 - v.2)) 0 := by
  obtain ⟨k, hk⟩ := along_expansion s v
  let q := s.B * signedSquares (v.1 - v.2)
  have h (u : ℝ) : HasDerivAt (along s v) (2*u*q + 4*u^3*k) u := by
    have f : along s v = fun t => along s v 0 + t^2 * q + t^4 * k := by
      funext t
      rw [hk t, trace_components]
      dsimp [q]
      ring
    rw [f]
    convert ((hasDerivAt_const u (along s v 0)).add
      (((hasDerivAt_id' u).fun_pow 2).mul_const q)).add
      (((hasDerivAt_id' u).fun_pow 4).mul_const k) using 1
    norm_num
  rw [show deriv (along s v) = fun u => 2*u*q + 4*u^3*k from funext fun u => (h u).deriv]
  convert (((hasDerivAt_id' (0 : ℝ)).const_mul 2).mul_const q).add
    ((((hasDerivAt_id' (0 : ℝ)).fun_pow 3).const_mul 4).mul_const k) using 1
  norm_num [q]
  ring

/-- Euclidean pairing in the twelve independent entries, not a spacetime contraction. -/
def pairing (v w : Tangent) : ℝ :=
  ∑ i, (v.1.1 i * w.1.1 i + v.1.2 i * w.1.2 i + v.2.1 i * w.2.1 i + v.2.2 i * w.2.2 i)

/-- In the original plus/minus coordinates, the opposite frame receives the
negative of the relative force. Boost and rotation entries have opposite signs. -/
def hessian (B : ℝ) : Tangent →ₗ[ℝ] Tangent where
  toFun v :=
    let out : Six := ((2*B) • (v.1.1 - v.2.1), (-2*B) • (v.1.2 - v.2.2))
    (out, -out)
  map_add' v w := by ext i <;> simp <;> ring
  map_smul' c v := by ext i <;> simp <;> ring

/-- Polarization of the directional derivatives identifies every Hessian entry. -/
theorem hessian_action (s : Flat) (v w : Tangent) :
    pairing (hessian s.B v) w =
      (deriv (deriv (along s (v+w))) 0 - deriv (deriv (along s v)) 0 -
        deriv (deriv (along s w)) 0) / 2 := by
  rw [(second_variation s (v+w)).deriv, (second_variation s v).deriv,
    (second_variation s w).deriv]
  simp [hessian, pairing, signedSquares, Fin.sum_univ_three]
  ring

/-- Relative rotations, diagonal Lorentz directions, relative boosts.
The inverse uses half-sums and half-differences; normalization is immaterial. -/
def modes : (Triple × Six × Triple) ≃ₗ[ℝ] Tangent where
  toFun z := ((z.2.1.1 + z.2.2, z.2.1.2 + z.1), (z.2.1.1 - z.2.2, z.2.1.2 - z.1))
  invFun v := ((2:ℝ)⁻¹ • (v.1.2 - v.2.2), (2:ℝ)⁻¹ • (v.1 + v.2),
    (2:ℝ)⁻¹ • (v.1.1 - v.2.1))
  left_inv z := by ext i <;> simp <;> ring
  right_inv v := by ext i <;> simp <;> ring
  map_add' z y := by ext i <;> simp <;> ring
  map_smul' c z := by ext i <;> simp <;> ring

theorem eigen_blocks (B : ℝ) (r : Triple) (c : Six) (b : Triple) :
    hessian B (modes (r, c, b)) = modes ((-4*B) • r, 0, (4*B) • b) := by
  ext i <;> simp [modes, hessian] <;> ring

theorem block_dimensions :
    Module.finrank ℝ Triple = 3 ∧ Module.finrank ℝ Six = 6 ∧ Module.finrank ℝ Tangent = 12 := by
  simp [Tangent, Six, Triple, Module.finrank_prod]

def benchmark : Flat where
  p := 1
  m := 6/5
  β := ![-342/125, 1, -1/5, 0, -35/216]
  plus := by norm_num
  minus := by norm_num

theorem benchmark_spectrum (r : Triple) (c : Six) (b : Triple) :
    benchmark.B = 78/125 ∧
    hessian benchmark.B (modes (r, c, b)) = modes ((-312/125:ℝ) • r, 0, (312/125:ℝ) • b) := by
  rw [eigen_blocks]
  norm_num [Flat.B, benchmark]

end Emergence.UVFrontiers.Lorentz

namespace Emergence.UVFrontiers.Detuning

/-! ### P270: trace detuning in the linear diagonal sector

`M = m_FP²`, `δ = 1 - c_trace` and `s = -q²`. The diagonal perturbation is
`diag(a,b,c,d)` with momentum along the last axis. This is a test of the supplied
quadratic dynamics, not the nonlinear Boulware–Deser constraint theorem. -/

open Matrix

/-- Einstein–Hilbert plus the detuned mass term in the diagonal variables. -/
def action (M δ s a b c d : ℝ) : ℝ :=
  let T := -a + b + c + d
  let N := a^2 + b^2 + c^2 + d^2
  (-s * (N - 2*d^2 + 2*d*T - T^2) + M * (N - (1-δ)*T^2)) / 2

def block (x y z : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![x, y, y, z; y, x, -y, -z; y, -y, x, -z; z, -z, -z, x]

def hessian (M δ s : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  block (M * δ) (M * (1-δ) - s) (M * (1-δ))

/-- The symmetric matrix is fixed by the full quadratic form, not its roots. -/
theorem hessian_form (M δ s a b c d : ℝ) :
    let v := ![a,b,c,d]
    v ⬝ᵥ (hessian M δ s *ᵥ v) = 2 * action M δ s a b c d := by
  simp [dotProduct, mulVec, Fin.sum_univ_four, hessian, block, action]
  ring

private theorem det_block (x y z : ℝ) :
    (block x y z).det = (x+y)^2 * ((x-2*y)*x - 3*z^2) := by
  rw [Matrix.det_succ_row_zero, Fin.sum_univ_four]
  norm_num [Matrix.det_fin_three, Fin.succAbove, block]
  ring

private theorem dust_cofactor (x y z : ℝ) :
    (block x y z).adjugate 0 0 = (x+y) * ((x-y)*x - 2*z^2) := by
  rw [Matrix.adjugate_fin_succ_eq_det_submatrix]
  norm_num [Matrix.det_fin_three, Fin.succAbove, block]
  ring

/-- The remaining scalar factor after extracting the double spin-two root. -/
def scalar (M δ s : ℝ) : ℝ := (3-4*δ)*M - 2*δ*s

theorem det_hessian (M δ s : ℝ) :
    (hessian M δ s).det = -M * (M-s)^2 * scalar M δ s := by
  unfold hessian scalar
  rw [det_block]
  ring

theorem tuned (M s : ℝ) (hM : 0 < M) : scalar M 0 s ≠ 0 := by
  simpa [scalar] using hM.ne'

/-- Only used for nonzero detuning. At `δ = 0` the scalar equation has no root. -/
def pole (M δ : ℝ) : ℝ := M * (3 - 4*δ) / (2*δ)

theorem scalar_root (M δ s : ℝ) (hδ : δ ≠ 0) :
    scalar M δ s = 0 ↔ s = pole M δ := by
  rw [pole, eq_div_iff (by positivity : 2*δ ≠ 0), scalar]
  constructor <;> intro h <;> linarith

/-- The two zeros coincide precisely at `c_trace = 1/2`. -/
theorem coincident (M δ : ℝ) (hM : 0 < M) (hδ : δ ≠ 0) :
    M = pole M δ ↔ δ = 1/2 := by
  rw [← scalar_root M δ M hδ]
  have fac : scalar M δ M = M * (3 - 6*δ) := by unfold scalar; ring
  rw [fac, mul_eq_zero, or_iff_right hM.ne']
  constructor <;> intro h <;> linarith

theorem pole_positive (M δ : ℝ) (hM : 0 < M) (hδ : 0 < δ) (ht : δ < 3/4) :
    0 < pole M δ :=
  div_pos (mul_pos hM (by linarith)) (by positivity)

theorem pole_zero (M : ℝ) : pole M (3/4) = 0 := by norm_num [pole]

theorem pole_tachyonic (M δ : ℝ) (hM : 0 < M) (ht : δ < 0 ∨ 3/4 < δ) :
    pole M δ < 0 := by
  rcases ht with h | h
  · exact div_neg_of_pos_of_neg (mul_pos hM (by linarith)) (by linarith)
  · exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hM (by linarith)) (by linarith)

/-- `w` is the positive relative kinetic weight. The verifier's bilinear
operator is `(w/2) H`. In the `R/(mass²-s)` convention the isolated scalar
residue is negative. At coincidence only the sum of the two terms is seen. -/
theorem dust_exchange (M δ s w : ℝ) (hM : 0 < M) (hδ : δ ≠ 0) (hw : 0 < w)
    (hs : s ≠ M) (hb : s ≠ pole M δ) :
    2 / w * (hessian M δ s)⁻¹ 0 0 =
      (4 / (3*w)) / (M-s) + (-1 / (3*w)) / (pole M δ-s) := by
  have hn := sub_ne_zero.mpr (Ne.symm hs)
  have hp := sub_ne_zero.mpr (Ne.symm hb)
  have he : scalar M δ s = 2 * δ * (pole M δ-s) := by
    unfold scalar pole
    field_simp
  have hc : (hessian M δ s).adjugate 0 0 = (M-s)*M*(δ*s + M*(3*δ-2)) := by
    unfold hessian
    rw [dust_cofactor]
    ring
  rw [Matrix.inv_def, Matrix.smul_apply, smul_eq_mul, Ring.inverse_eq_inv, hc, det_hessian, he]
  field_simp
  unfold pole
  field_simp
  ring

theorem residue_signs (w : ℝ) (hw : 0 < w) :
    0 < 4 / (3*w) ∧ -1 / (3*w) < 0 :=
  ⟨by positivity, div_neg_of_neg_of_pos (by norm_num) (by positivity)⟩

/-- Exact positive-detuning cutoff test for an arbitrary required squared mass `L`.
The inequality does not constrain negative detunings by absolute value. -/
theorem eft_bound (M δ L : ℝ) (hM : 0 < M) (hδ : 0 < δ) (hL : 0 ≤ L) :
    L ≤ pole M δ ↔ δ ≤ 3*M / (4*M + 2*L) := by
  rw [pole, le_div_iff₀ (by positivity), le_div_iff₀ (by positivity)]
  constructor <;> intro h <;> linarith

/-- P267 in cutoff units: `m_FP = 3`, safety threshold `10`. -/
theorem p267_bound (δ : ℝ) (hδ : 0 < δ) :
    10^2 ≤ pole (3^2) δ ↔ δ ≤ 27/236 := by
  rw [eft_bound _ _ _ (by norm_num) hδ (by norm_num)]
  norm_num

end Emergence.UVFrontiers.Detuning

end
end
