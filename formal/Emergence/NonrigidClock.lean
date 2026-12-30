module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Order.Bounds.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-! P271. The reduced clock has one conserved charge `q`, with `s = q²`.
The two values of `s` below are spin-Casimir proxies, not quantum levels.
These comparisons need neither a smooth solution branch nor attainment of
both infima. They do not prove the reduction, localization or stability. -/

namespace Emergence.NonrigidClock

/-- Reduced data of one admissible shape after eliminating the vector fields.
`V` includes the electric energy; `Λ` includes the spatial current response. -/
structure Shape where
  V : ℝ
  Λ : ℝ
  pos : 0 < Λ

noncomputable def routhian (Ω : ℝ) (u : Shape) : ℝ := u.V - Ω ^ 2 * u.Λ / 2

noncomputable def fixed (s : ℝ) (u : Shape) : ℝ := u.V + s / (2 * u.Λ)

/-- Complete the square at a fixed shape, before varying the shape. -/
theorem legendre_completion (q Ω : ℝ) (u : Shape) :
    fixed (q ^ 2) u = routhian Ω u + Ω * q + (q - Ω * u.Λ) ^ 2 / (2 * u.Λ) := by
  have := u.pos
  unfold fixed routhian
  field_simp
  ring

/-- The fixed-charge energy is an upper bound on `R + Ω q`, sharp precisely
at the canonical relation. There is no interchange of an inf and a sup. -/
theorem legendre (q Ω : ℝ) (u : Shape) :
    routhian Ω u + Ω * q ≤ fixed (q ^ 2) u ∧
    (routhian Ω u + Ω * q = fixed (q ^ 2) u ↔ q = Ω * u.Λ) := by
  have h := u.pos
  rw [legendre_completion]
  constructor
  · exact le_add_of_nonneg_right (by positivity)
  · simp [div_eq_zero_iff, h.ne', sub_eq_zero]

/-- Cross-comparison of the two shapes suffices; independent local
stationarity alone would not provide these two inequalities. -/
theorem gap_sandwich {a b : ℝ} {u v : Shape}
    (hu : fixed a u ≤ fixed a v) (hv : fixed b v ≤ fixed b u) :
    (b - a) / (2 * v.Λ) ≤ fixed b v - fixed a u ∧
    fixed b v - fixed a u ≤ (b - a) / (2 * u.Λ) := by
  simp only [fixed, sub_div] at *
  constructor <;> linarith

theorem inertia_mono {a b : ℝ} {u v : Shape} (hab : a < b)
    (hu : fixed a u ≤ fixed a v) (hv : fixed b v ≤ fixed b u) : u.Λ ≤ v.Λ := by
  obtain ⟨hl, hr⟩ := gap_sandwich hu hv
  have h := (div_le_div_iff₀ (mul_pos two_pos v.pos) (mul_pos two_pos u.pos)).mp (hl.trans hr)
  linarith [(mul_le_mul_iff_right₀ (sub_pos.mpr hab)).mp h]

/-- The affine identity `5 F_low = 4 V + F_high` turns a static lower
bound `m` and a single trial into a gap bound. The upper candidate `H`
need only beat the low shape and the trial to within `ε` at the high charge.
The two comparisons carry weights `1/5` and `4/5`, so the error `ε`
enters once. No estimate of the low shape's optimality is needed. -/
theorem trial_gap {low trial : Shape} {m H ε : ℝ} (hm : m ≤ low.V)
    (hl : H ≤ fixed (15 / 4) low + ε) (ht : H ≤ fixed (15 / 4) trial + ε) :
    H - fixed (3 / 4) low ≤ 3 / (2 * trial.Λ) + 4 / 5 * (trial.V - m) + ε := by
  simp only [fixed, div_eq_mul_inv] at hl ht ⊢
  linarith

/-- Infimum version on one common admissible set `S`. In particular take
`H` the upper infimum and `ε = 0`. An upper trial value alone does not
bound a difference of infima; the lower bound on `V` is essential. -/
theorem envelope_gap {S : Set Shape} {trial : Shape} {m L H ε : ℝ}
    (ht : trial ∈ S) (hm : ∀ u ∈ S, m ≤ u.V)
    (hL : IsGLB (fixed (3 / 4) '' S) L) (hH : ∀ u ∈ S, H ≤ fixed (15 / 4) u + ε) :
    H - L ≤ 3 / (2 * trial.Λ) + 4 / 5 * (trial.V - m) + ε := by
  apply sub_le_comm.mp
  apply hL.2
  rintro _ ⟨u, hu, rfl⟩
  exact sub_le_comm.mp (trial_gap (hm u hu) (hH u hu) (hH trial ht))

/-- Exact sufficient margin in units `mπ = 1`: `3 / (2 * 1.62) = 25 / 27`.
The inertia floor and energy errors are hypotheses, not numerical enclosures. -/
theorem below_pion {S : Set Shape} {trial : Shape} {m L H ε : ℝ}
    (ht : trial ∈ S) (hm : ∀ u ∈ S, m ≤ u.V)
    (hL : IsGLB (fixed (3 / 4) '' S) L) (hH : ∀ u ∈ S, H ≤ fixed (15 / 4) u + ε)
    (hΛ : 81 / 50 ≤ trial.Λ) (hslack : 4 / 5 * (trial.V - m) + ε < 2 / 27) :
    H - L < 1 := by
  have hr : 3 / (2 * trial.Λ) ≤ 25 / 27 := by
    rw [div_le_iff₀ (mul_pos two_pos trial.pos)]
    linarith
  linarith [envelope_gap ht hm hL hH]

end Emergence.NonrigidClock
