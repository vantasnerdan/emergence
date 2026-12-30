module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Basic.Complex.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P291: Self-Starting, Phase-Unseeded, Gain-Independent Collective Clock

Machine-checked analytic foundations for `P291` (`row-03-de-broglie-clock`,
advancing Marvin's `entry_1598`–`1600`):
1. **Graded Clifford-sum squares identity:** Explicit `2 × 2` off-diagonal Dirac block
   anticommutation with `σ₃`, abstract four-term graded sum of squares
   `(T₀ + T₁ + T₂ + T₃)² = T₀² + T₁² + T₂² + T₃²` under pairwise anticommutation,
   and strict invariance of the internal gap `m₀` when spatial blocks annihilate the
   localized kink zero mode.
2. **First-order kink kernel zero mode:** Exact `HasDerivAt` proof that
   `u(x) = sech(μ (x - b))` is annihilated by `Q = ∂ₓ + μ tanh(μ (x - b))` for arbitrary
   width `μ` and center `b`, together with its reflectionless Pöschl–Teller partner
   potentials `W² - W' = μ² (1 - 2 sech²)` and `W² + W' = μ²`.
3. **Equal-charge neutral bilinear `U(1)` gauge invariance & transition gap:**
   Exact complex phase cancellation `exp(-i q α) * exp(i q α) = 1`, exact chiral norm
   balance after integration by parts `‖L_e‖² = ‖R_e‖²` for opposite chiral boundary conditions, protected gap
   `m₀ - 0 = m₀`, and clean spectator-lift shift `m₀ - E_g`.
4. **Exact finite-`N` Lindblad energy ledger:** Scalar identities for a supplied energy balance
   `d⟨H⟩/dt = m₀ [w (N/2 - ⟨J_z⟩) - (Γ/N) ⟨J_+ J_-⟩]`, steady-state power balance,
   and exact inter-emitter coherence decomposition `⟨J_+ J_-⟩ = (⟨J_z⟩ + N/2) + N(N-1) C_ij`.
5. **Mean-field phase/amplitude split & Routh–Hurwitz stability:** Polar splitting
   giving gain-independent phase frequency `-m₀`, instability of the inverted unpolarized
   state for `0 < w < Γ`, existence/positivity/maximum (`1/8`) of the superradiant fixed
   point `z_* = w/Γ, |s_*|² = (w / 2Γ)(1 - w/Γ)`, strict negativity of `Re(λ) < 0` for
   every complex root of `λ² + w λ + w(Γ - w) = 0`, and absence of a positive superradiant
   fixed point above threshold `w ≥ Γ`.
6. **Real rotating-frame regression symmetry & dispersive frequency pulling:**
   Purely real rotating-frame envelope `E(τ) ∈ ℝ` implies zero imaginary part and exact
   frequency-reflection symmetry `S(m₀ + δ) = S(m₀ - δ)` (which permits a symmetric doublet), whereas
   dispersive exchange `H_disp = χ (Γ/N) J_z²` commutes with `q = 0` (leaving intensity
   invariant) while shifting `q = -1` by `q (n_e - n_g) = -(n_e - n_g)`.
-/

namespace Emergence.SelfStartingClock

open Real Complex

/-! ### 1. Graded Clifford-Sum Squares Identity & Kink Gap Invariance -/

/-- Explicit `2 × 2` Pauli matrix `σ₃ = diag(1, -1)` over any commutative ring `R`. -/
def sigma3 {R : Type*} [Ring R] : Matrix (Fin 2) (Fin 2) R :=
  !![1, 0; 0, -1]

/-- Explicit `2 × 2` off-diagonal Dirac block `d = [[0, Qdag], [Q, 0]]`. -/
def diracBlock {R : Type*} [Ring R] (Q Qdag : R) : Matrix (Fin 2) (Fin 2) R :=
  !![0, Qdag; Q, 0]

/-- `σ₃² = I₂` identically over any ring `R`. -/
theorem sigma3_sq {R : Type*} [Ring R] :
    sigma3 (R := R) * sigma3 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [sigma3, Matrix.mul_apply, Fin.sum_univ_two]

/-- Every off-diagonal Dirac block anticommutes with `σ₃`: `d σ₃ + σ₃ d = 0`. -/
theorem dirac_block_anticommutes_sigma3 {R : Type*} [Ring R] (Q Qdag : R) :
    diracBlock Q Qdag * sigma3 + sigma3 * diracBlock Q Qdag = 0 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [diracBlock, sigma3]

/-- The square of an off-diagonal Dirac block is block-diagonal `diag(Qdag * Q, Q * Qdag)`. -/
theorem dirac_block_sq {R : Type*} [Ring R] (Q Qdag : R) :
    diracBlock Q Qdag * diracBlock Q Qdag = !![Qdag * Q, 0; 0, Q * Qdag] := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [diracBlock, Matrix.mul_apply, Fin.sum_univ_two]

/-- Exact graded Clifford-sum squares identity in any associative ring `R`:
pairwise anticommuting summands `T₀, T₁, T₂, T₃` satisfy
`(T₀ + T₁ + T₂ + T₃)² = T₀² + T₁² + T₂² + T₃²`. -/
theorem graded_sum_four_squares {R : Type*} [Ring R] {T₀ T₁ T₂ T₃ : R}
    (h01 : T₀ * T₁ + T₁ * T₀ = 0)
    (h02 : T₀ * T₂ + T₂ * T₀ = 0)
    (h03 : T₀ * T₃ + T₃ * T₀ = 0)
    (h12 : T₁ * T₂ + T₂ * T₁ = 0)
    (h13 : T₁ * T₃ + T₃ * T₁ = 0)
    (h23 : T₂ * T₃ + T₃ * T₂ = 0) :
    (T₀ + T₁ + T₂ + T₃) * (T₀ + T₁ + T₂ + T₃) =
      T₀ * T₀ + T₁ * T₁ + T₂ * T₂ + T₃ * T₃ := by
  have hexp :
      (T₀ + T₁ + T₂ + T₃) * (T₀ + T₁ + T₂ + T₃) =
        (T₀ * T₀ + T₁ * T₁ + T₂ * T₂ + T₃ * T₃) +
        (T₀ * T₁ + T₁ * T₀) + (T₀ * T₂ + T₂ * T₀) + (T₀ * T₃ + T₃ * T₀) +
        (T₁ * T₂ + T₂ * T₁) + (T₁ * T₃ + T₃ * T₁) + (T₂ * T₃ + T₃ * T₂) := by
    noncomm_ring
  rw [hexp, h01, h02, h03, h12, h13, h23]
  simp

/-- Strict invariance of the internal gap `m₀` under arbitrary 3D spatial trapping:
whenever spatial blocks `T₁, T₂, T₃` annihilate the product state `ψ` and `T₀ ψ = m₀ • ψ`,
the full graded 3D+1D Dirac operator satisfies `(T₀ + T₁ + T₂ + T₃) ψ = m₀ • ψ`. -/
theorem graded_gap_invariance {V : Type*} [AddCommGroup V] [Module ℝ V]
    {T₀ T₁ T₂ T₃ : V →ₗ[ℝ] V} {ψ : V} {m₀ : ℝ}
    (h0 : T₀ ψ = m₀ • ψ) (h1 : T₁ ψ = 0) (h2 : T₂ ψ = 0) (h3 : T₃ ψ = 0) :
    (T₀ + T₁ + T₂ + T₃) ψ = m₀ • ψ := by
  simp [h0, h1, h2, h3]

/-! ### 2. First-Order Kink Kernel Zero Mode & Pöschl–Teller Partners -/

/-- Exact derivative of the shifted kink zero mode `u(x) = sech(μ (x - b)) = (cosh(μ (x - b)))⁻¹`:
`d/dx sech(μ (x - b)) = -μ tanh(μ (x - b)) sech(μ (x - b))`. -/
theorem kink_zero_mode_hasDerivAt (μ b x : ℝ) :
    HasDerivAt (fun t => (Real.cosh (μ * (t - b)))⁻¹)
      (-(μ * Real.tanh (μ * (x - b))) * (Real.cosh (μ * (x - b)))⁻¹) x := by
  have hcosh_ne : Real.cosh (μ * (x - b)) ≠ 0 := ne_of_gt (Real.cosh_pos (μ * (x - b)))
  have hlin : HasDerivAt (fun t => μ * (t - b)) μ x := by
    have hsub : HasDerivAt (fun t => t - b) 1 x := (hasDerivAt_id x).sub_const b
    simpa using hsub.const_mul μ
  have hcosh : HasDerivAt (fun t => Real.cosh (μ * (t - b)))
      (Real.sinh (μ * (x - b)) * μ) x := by
    exact (Real.hasDerivAt_cosh (μ * (x - b))).comp x hlin
  have hinv := hcosh.inv hcosh_ne
  convert hinv using 1
  rw [Real.tanh_eq_sinh_div_cosh]
  field_simp [hcosh_ne]

/-- Exact annihilation of `u(x) = sech(μ (x - b))` by the first-order kink operator
`Q = ∂ₓ + μ tanh(μ (x - b))`: `u'(x) + μ tanh(μ (x - b)) u(x) = 0` for all `μ, b, x ∈ ℝ`. -/
theorem kink_zero_mode_annihilated (μ b x : ℝ) :
    let u := fun t => (Real.cosh (μ * (t - b)))⁻¹
    let W := fun t => μ * Real.tanh (μ * (t - b))
    HasDerivAt u (-(W x) * u x) x ∧ (-(W x) * u x) + W x * u x = 0 := by
  refine ⟨kink_zero_mode_hasDerivAt μ b x, ?_⟩
  dsimp only
  ring

/-- Normalized kink zero mode `c * sech(μ (x - b))` (e.g., `c = √(μ/2)`) is also
annihilated by `Q = ∂ₓ + μ tanh(μ (x - b))` for any amplitude `c`, width `μ`, and center `b`. -/
theorem kink_normalized_zero_mode_annihilated (c μ b x : ℝ) :
    HasDerivAt (fun t => c * (Real.cosh (μ * (t - b)))⁻¹)
      (-(μ * Real.tanh (μ * (x - b))) * (c * (Real.cosh (μ * (x - b)))⁻¹)) x := by
  have h := (kink_zero_mode_hasDerivAt μ b x).const_mul c
  convert h using 1
  ring

/-- Exact SUSY-QM partner potentials for `W(x) = μ tanh(μ (x - b))`:
upper chirality sees reflectionless Pöschl–Teller `W² - W' = μ² (1 - 2 sech²)` (hosting the
unique zero mode), while lower chirality sees flat `W² + W' = μ²` (continuum threshold `μ`,
strictly forbidding any lower-chirality zero mode). -/
theorem kink_partner_potentials (μ b x : ℝ) :
    let W := fun t => μ * Real.tanh (μ * (t - b))
    let Wp := fun t => μ ^ 2 / Real.cosh (μ * (t - b)) ^ 2
    HasDerivAt W (Wp x) x ∧
    W x ^ 2 - Wp x = μ ^ 2 * (1 - 2 / Real.cosh (μ * (x - b)) ^ 2) ∧
    W x ^ 2 + Wp x = μ ^ 2 := by
  have hcosh_ne : Real.cosh (μ * (x - b)) ≠ 0 := ne_of_gt (Real.cosh_pos (μ * (x - b)))
  have hlin : HasDerivAt (fun t => μ * (t - b)) μ x := by
    simpa using ((hasDerivAt_id x).sub_const b).const_mul μ
  have htanh : HasDerivAt Real.tanh (1 / Real.cosh (μ * (x - b)) ^ 2) (μ * (x - b)) := by
    have h : Real.tanh = fun y => Real.sinh y / Real.cosh y := funext Real.tanh_eq_sinh_div_cosh
    rw [h]
    have hd := (Real.hasDerivAt_sinh (μ * (x - b))).div
      (Real.hasDerivAt_cosh (μ * (x - b))) hcosh_ne
    convert hd using 1
    have hpyth := Real.cosh_sq_sub_sinh_sq (μ * (x - b))
    field_simp [hcosh_ne]
    linarith
  have hW : HasDerivAt (fun t => μ * Real.tanh (μ * (t - b)))
      (μ ^ 2 / Real.cosh (μ * (x - b)) ^ 2) x := by
    have h := (htanh.comp x hlin).const_mul μ
    have hfun : (fun t => μ * Real.tanh (μ * (t - b))) =
        (fun y => μ * (Real.tanh ∘ fun t => μ * (t - b)) y) := rfl
    rw [hfun]
    convert h using 1
    ring
  refine ⟨hW, ?_, ?_⟩
  all_goals
    dsimp only
    rw [Real.tanh_eq_sinh_div_cosh]
    have hpyth : Real.sinh (μ * (x - b)) ^ 2 = Real.cosh (μ * (x - b)) ^ 2 - 1 := by
      linarith [Real.cosh_sq_sub_sinh_sq (μ * (x - b))]
    field_simp [hcosh_ne]
    rw [hpyth]
    ring

/-! ### 3. Equal-Charge Neutral Bilinear U(1) Gauge Invariance & Transition Gap -/

/-- Exact `U(1)` gauge invariance of the equal-charge neutral transition bilinear
`σ⁻ = c_g† c_e`: under `c_e ↦ exp(i q α) c_e`, `c_g† ↦ exp(-i q α) c_g†`,
the phase product cancels identically to `1`. -/
theorem equal_charge_bilinear_u1_invariant (q α : ℝ) :
    Complex.exp (Complex.I * (-(q * α : ℂ))) * Complex.exp (Complex.I * ((q * α : ℂ))) = 1 := by
  rw [← Complex.exp_add]
  have hzero : Complex.I * (-(q * α : ℂ)) + Complex.I * ((q * α : ℂ)) = 0 := by ring
  rw [hzero, Complex.exp_zero]

/-- Exact chiral norm balance for opposite chiral BCs `R(-S) = L(+S) = 0`:
integration by parts with vanishing boundary term gives `m * ‖L_e‖² = m * ‖R_e‖²`,
hence `‖L_e‖² = ‖R_e‖² = (1/2) (‖L_e‖² + ‖R_e‖²)` for every massive mode `m ≠ 0`. -/
theorem opposite_chiral_norm_balance {m normL2 normR2 : ℝ}
    (hm : m ≠ 0) (hibp : m * normL2 = m * normR2) :
    normL2 = normR2 ∧ normL2 = (1 / 2 : ℝ) * (normL2 + normR2) := by
  have heq : normL2 = normR2 := mul_left_cancel₀ hm hibp
  exact ⟨heq, by linarith⟩

/-- Protected neutral transition gap `m₀ - E_g`: equals `m₀` when the same-charge
reference flavor sits at the protected zero mode `E_g = 0`, and shifts cleanly to
`m₀ - E_g ≠ m₀` whenever the spectator zero mode is lifted (`E_g ≠ 0`, Control 3). -/
theorem neutral_transition_gap_and_shift (m₀ E_g : ℝ) :
    (m₀ - 0 = m₀) ∧ (E_g ≠ 0 → m₀ - E_g ≠ m₀) := by
  refine ⟨sub_zero m₀, ?_⟩
  intro hEg heq
  exact hEg (by linarith)

/-! ### 4. Exact Finite-N Lindblad Energy Ledger & Coherence Decomposition -/

/-- Exact finite-`N` Lindblad energy ledger:
`d⟨H⟩/dt = m₀ [w (N/2 - ⟨J_z⟩) - (Γ/N) ⟨J_+ J_-⟩]`, showing that the incoherent DC pump `w`
supplies energy without any phase reference, while steady state enforces exact power balance
`w (N/2 - ⟨J_z⟩) = (Γ/N) ⟨J_+ J_-⟩` whenever `m₀ > 0`. -/
theorem lindblad_energy_ledger {m₀ w Γ N Jz JpJm : ℝ} (hm : 0 < m₀) :
    let dHdt := m₀ * (w * (N / 2 - Jz) - (Γ / N) * JpJm)
    dHdt = 0 ↔ w * (N / 2 - Jz) = (Γ / N) * JpJm := by
  dsimp only
  constructor
  · intro h
    have hsub : w * (N / 2 - Jz) - (Γ / N) * JpJm = 0 :=
      (mul_eq_zero.mp h).resolve_left (ne_of_gt hm)
    linarith
  · intro h
    rw [h, sub_self, mul_zero]

/-- Exact finite-`N` decomposition of collective intensity `⟨J_+ J_-⟩` into the single-emitter
excited population `(⟨J_z⟩ + N/2)` and the `N(N-1)` distinct-pair inter-emitter coherences:
removing collective synchronization (`C_ij = 0`, Control 1) leaves `⟨J_+ J_-⟩ / N² = (z + 1)/(2N) = O(1/N)`. -/
theorem collective_intensity_pair_decomposition {N Jz C_ij : ℝ} (hN : N ≠ 0) :
    let JpJm := (Jz + N / 2) + N * (N - 1) * C_ij
    JpJm / N ^ 2 = (2 * Jz / N + 1) / (2 * N) + (1 - 1 / N) * C_ij := by
  dsimp only
  field_simp [hN]

/-! ### 5. Mean-Field Phase/Amplitude Split, Fixed Point & Routh–Hurwitz Stability -/

/-- Polar phase/amplitude split of `ṡ = (-i m₀ + (Γ z - w)/2) s`:
for `s(t) = r(t) exp(i φ(t))` with `ṙ = ((Γ z - w)/2) r` and `φ̇ = -m₀`,
the complex derivative equals `(-i m₀ + (Γ z - w)/2) s` with phase rate `-m₀`
strictly independent of pump gain `w` and collective rate `Γ`. -/
theorem mean_field_polar_split (m₀ Γ w z r φ : ℝ) :
    let eiphi := Complex.exp (Complex.I * (φ : ℂ))
    let s := (r : ℂ) * eiphi
    let dr := (((Γ * z - w) / 2 * r : ℝ) : ℂ)
    let dphi := ((-m₀ : ℝ) : ℂ)
    dr * eiphi + (r : ℂ) * (Complex.I * dphi * eiphi) =
      (-Complex.I * (m₀ : ℂ) + (((Γ * z - w) / 2 : ℝ) : ℂ)) * s := by
  dsimp only
  push_cast
  ring

/-- Linear instability of the inverted zero-coherence state (`z = 1, s = 0`):
its amplitude growth rate `(Γ - w)/2` is strictly positive iff `w < Γ`. -/
theorem inverted_zero_coherence_unstable {w Γ : ℝ} :
    0 < (Γ - w) / 2 ↔ w < Γ := by
  constructor <;> intro h <;> linarith

/-- Existence, strict positivity, and global maximum (`1/8` at `w = Γ/2`) of the
autonomous superradiant clock fixed point `z_* = w/Γ`, `|s_*|² = (w / (2Γ))(1 - w/Γ)`
throughout the active lasing window `0 < w < Γ`. -/
theorem superradiant_fixed_point {w Γ : ℝ} (hw : 0 < w) (hlt : w < Γ) :
    let z_star := w / Γ
    let r_sq := w / (2 * Γ) * (1 - w / Γ)
    0 < z_star ∧ z_star < 1 ∧ 0 < r_sq ∧ r_sq ≤ 1 / 8 ∧
    (Γ * z_star - w) / 2 = 0 ∧
    w * (1 - z_star) - 2 * Γ * r_sq = 0 := by
  have hΓ : 0 < Γ := lt_trans hw hlt
  have hΓ_ne : Γ ≠ 0 := ne_of_gt hΓ
  have hz_pos : 0 < w / Γ := div_pos hw hΓ
  have hz_lt1 : w / Γ < 1 := (div_lt_one hΓ).mpr hlt
  have hr_pos : 0 < w / (2 * Γ) * (1 - w / Γ) := by
    apply mul_pos
    · positivity
    · linarith
  have hr_max : w / (2 * Γ) * (1 - w / Γ) ≤ 1 / 8 := by
    have hsq : 0 ≤ (w / Γ - 1 / 2) ^ 2 := sq_nonneg _
    have hid : (1 / 8 : ℝ) - w / (2 * Γ) * (1 - w / Γ) = (1 / 2 : ℝ) * (w / Γ - 1 / 2) ^ 2 := by
      field_simp [hΓ_ne]
      ring
    linarith
  refine ⟨hz_pos, hz_lt1, hr_pos, hr_max, ?_, ?_⟩
  · field_simp [hΓ_ne]
    ring
  · field_simp [hΓ_ne]
    ring

/-- Above threshold (`w ≥ Γ > 0`, Control 2), no positive superradiant fixed point exists:
`(w / (2Γ))(1 - w/Γ) ≤ 0`. -/
theorem above_threshold_no_superradiant_fp {w Γ : ℝ} (hΓ : 0 < Γ) (hge : Γ ≤ w) :
    w / (2 * Γ) * (1 - w / Γ) ≤ 0 := by
  have hw : 0 < w := lt_of_lt_of_le hΓ hge
  have h1 : 1 - w / Γ ≤ 0 := by
    have : 1 ≤ w / Γ := (one_le_div hΓ).mpr hge
    linarith
  have h2 : 0 ≤ w / (2 * Γ) := by positivity
  exact mul_nonpos_of_nonneg_of_nonpos h2 h1

/-- Exact Routh–Hurwitz stability of the amplitude-inversion eigenpolynomial
`λ² + w λ + w(Γ - w) = 0`: for every `0 < w < Γ`, EVERY complex root `λ ∈ ℂ`
has strictly negative real part `λ.re < 0`. -/
theorem routh_hurwitz_stability {w Γ : ℝ} {lam : ℂ}
    (hw : 0 < w) (hlt : w < Γ)
    (hroot : lam ^ 2 + (w : ℂ) * lam + ((w * (Γ - w) : ℝ) : ℂ) = 0) :
    lam.re < 0 := by
  have hre : lam.re ^ 2 - lam.im ^ 2 + w * lam.re + w * (Γ - w) = 0 := by
    have h := congrArg Complex.re hroot
    simp [sq, Complex.mul_re, Complex.add_re] at h
    linarith
  have him : (2 * lam.re + w) * lam.im = 0 := by
    have h := congrArg Complex.im hroot
    simp [sq, Complex.mul_im, Complex.add_im] at h
    linarith
  rcases mul_eq_zero.mp him with hlin | him0
  · linarith
  · rw [him0] at hre
    have hprod : 0 < w * (Γ - w) := mul_pos hw (by linarith)
    nlinarith [sq_nonneg lam.re]

/-! ### 6. Real Rotating-Frame Regression Symmetry & Dispersive Frequency Pulling -/

/-- Exact zero imaginary part of the rotating-frame two-time correlation function:
when the `q = -1` dissipative generator is strictly real, `g^(1)(τ) = exp(i m₀ τ) E(τ)`
with `E(τ) ∈ ℝ`, so the demodulated envelope `exp(-i m₀ τ) g^(1)(τ)` has imaginary part `0`. -/
theorem real_rotating_envelope_zero_imag (m₀ τ E : ℝ) :
    let g1 := Complex.exp (Complex.I * ((m₀ * τ : ℝ) : ℂ)) * (E : ℂ)
    let env := Complex.exp (Complex.I * (-(m₀ * τ : ℝ) : ℂ)) * g1
    env = (E : ℂ) ∧ env.im = 0 := by
  dsimp only
  have hmul :
      Complex.exp (Complex.I * (-(m₀ * τ : ℝ) : ℂ)) *
        (Complex.exp (Complex.I * ((m₀ * τ : ℝ) : ℂ)) * (E : ℂ)) = (E : ℂ) := by
    rw [← mul_assoc, ← Complex.exp_add]
    have hz : Complex.I * (-(m₀ * τ : ℝ) : ℂ) + Complex.I * ((m₀ * τ : ℝ) : ℂ) = 0 := by ring
    rw [hz, Complex.exp_zero, one_mul]
  exact ⟨hmul, by rw [hmul]; simp⟩

/-- Exact frequency-reflection symmetry around `m₀` for a supplied real envelope.
a purely real rotating-frame envelope `E(τ)` produces an even Fourier integrand
`cos((m₀ + δ - m₀) τ) E(τ) = cos((m₀ - δ - m₀) τ) E(τ)` for every detuning `δ` and lag `τ`. -/
theorem real_envelope_zero_frequency_pulling (m₀ δ τ E : ℝ) :
    Real.cos (((m₀ + δ) - m₀) * τ) * E = Real.cos (((m₀ - δ) - m₀) * τ) * E := by
  have h1 : ((m₀ + δ) - m₀) * τ = δ * τ := by ring
  have h2 : ((m₀ - δ) - m₀) * τ = -(δ * τ) := by ring
  rw [h1, h2, Real.cos_neg]

/-- Exact dispersive commutator eigenvalue `m_L² - m_R² = q (n_e - n_g)` for `H_disp = χ (Γ/N) J_z²`
acting on a tensor word with left/right eigenvalues `m_L = (n_e - n_g + q)/2` and
`m_R = (n_e - n_g - q)/2`:
- in the `q = 0` sector, `m_L² - m_R² = 0` identically (steady intensity is strictly unchanged);
- in the `q = -1` sector, `m_L² - m_R² = -(n_e - n_g)` (inducing nonzero frequency pulling whenever
  population inversion `n_e ≠ n_g`, Control 4). -/
theorem dispersive_commutator_sector_split (ne ng q : ℝ) :
    let mL := (ne - ng + q) / 2
    let mR := (ne - ng - q) / 2
    mL ^ 2 - mR ^ 2 = q * (ne - ng) ∧
    (q = 0 → mL ^ 2 - mR ^ 2 = 0) ∧
    (q = -1 → mL ^ 2 - mR ^ 2 = -(ne - ng)) := by
  dsimp only
  refine ⟨by ring, ?_, ?_⟩
  · intro hq; rw [hq]; ring
  · intro hq; rw [hq]; ring

end Emergence.SelfStartingClock
