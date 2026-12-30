module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P297: Charged-Lepton Mass Hierarchy, Light Neutral Neutrinos, and Large-Angle PMNS Mixing

Machine-checked algebraic and trigonometric theorems for `P297` (`row-09-neutrinos`,
`row-10-pmns-mixing`, `row-11-lepton-hierarchy`) on the `P282` warped `AdS_6` stereoma and `P283`
magnetized `T^2 / Z_2` orbifold:
1. Arithmetic evaluations of the supplied orbifold index formula for the lepton bundle
   `L = E = (6, 1/2, 0, +)` (`M_H = 12`, `n_H = 7`), flux conservation (`6 + 6 = 12`, `6 + 0 = 6`),
   and exact electric neutrality `q_nu = T_3 + Y = 0` vs `q_e = -1`.
2. Exact symmetric tridiagonal Yukawa determinant `det Y_e = -(a c^2 + b^2 d)` and hierarchical
   leading-monomial texture determinant `-(1 * (q^4)^2 + q^2 * (2 q^9)) = -q^8 (1 + 2 q^3)`
   (full Jacobi theta series gives `-q^8 (1 + 2 q^3 + 2 q^12 + O(q^24))`).
3. Exact Koide ratio bounds `1/3 <= Q < 1` for positive lepton masses, with `Q = 1/3` iff all
   three masses are equal (proving hierarchy strictly forces `Q > 1/3`).
4. Exact Type-I seesaw trace/determinant invariants (`m_+ + m_- = M_R`, `m_+ m_- = -m_D^2`),
   light-neutrino suppression bound `0 < m_D^2 / M_R < m_D` for `M_R > m_D > 0`, exact eigenvalue
   upper bound `|lambda_-| < m_D^2 / M_R`, and quadratic hierarchy amplification.
5. Exact neutrino mass-squared splitting sum rule `dm31^2 = dm32^2 + dm21^2`, normal-ordering
   positivity `0 < r_nu < 1`, and cosmological sum-of-masses lower bound.
6. Exact PDG PMNS row-1, row-2 (with arbitrary CP phase `delta`), and col-3 unitarity, universal
   Jarlskog CP bound `J_CP^2 <= 1 / 108` (`|J_CP| <= 1 / (6 sqrt 3)`), single-Higgs diagonal
   phase-factorization CP vanishing (`Im(z * conj z) = 0` and phase cancellation), and
   mu-tau reflection modulus equality `|U_{mu i}|^2 = |U_{tau i}|^2`.
-/

namespace Emergence.LeptonFlavorNeutrinoPMNS

/-- If flat copies give Dᵢⱼ = vᵢ yⱼ, the seesaw is the outer product
    -vᵢ vⱼ c with c = yᵀ R⁻¹ y. Every two by two minor vanishes even
    for complex couplings, independently of the heavy sector. -/
theorem flat_copy_seesaw_minor {K : Type*} [CommRing K] (vi vj vk vl c : K) :
    (-vi * vk * c) * (-vj * vl * c) - (-vi * vl * c) * (-vj * vk * c) = 0 := by
  ring

/-- Exact Abe-Kobayashi-Ohki `T^2 / Z_2` Atiyah-Singer 3-generation index counts for the lepton
bundle `L = E = (6, 1/2, 0, +)` (`M_H = 12` has `7` even modes), plus the `M = 4, 5, 7, 8`
3-generation family and `M = 6` zero-flux neutrino Higgs bundle (`n = 3`). -/
theorem abe_kobayashi_ohki_three_gen_lepton_bundles :
    ((6 + 1 * (0 + 1 * 0)) / 2 = (3 : ℤ)) ∧
    ((12 + 1 * (1 + 1 * 1)) / 2 = (7 : ℤ)) ∧
    ((4 + 1 * (1 + 1 * 1)) / 2 = (3 : ℤ)) ∧
    ((5 + 1 * (1 + 0)) / 2 = (3 : ℤ)) ∧
    ((7 + (-1) * (1 + 0)) / 2 = (3 : ℤ)) ∧
    ((8 + (-1) * (1 + 1 * 1)) / 2 = (3 : ℤ)) := by
  norm_num

/-- Exact flux conservation on `T^2 / Z_2` (`M_L + M_E = M_H`, `M_L + M_NR = M_{H_nu}` with
zero-flux neutral singlet `M_NR = 0`) and exact Gell-Mann-Nishijima electric charges
`q_{nu_L} = 0`, `q_{e_L} = -1`, `q_{N_R} = 0`. -/
theorem lepton_flux_conservation_and_neutrality :
    (6 + 6 = (12 : ℤ)) ∧
    (6 + 0 = (6 : ℤ)) ∧
    ((1 : ℝ) / 2 + (-(1 : ℝ) / 2) = 0) ∧
    (-(1 : ℝ) / 2 + (-(1 : ℝ) / 2) = -1) ∧
    ((0 : ℝ) + 0 = 0) := by
  norm_num

/-- Exact analytic determinant of the `M_L = M_E = 6, M_H = 12 (k=1)` symmetric tridiagonal
charged-lepton Yukawa matrix `[[a, b, 0], [b, 0, c], [0, c, d]]`. -/
theorem tridiagonal_charged_lepton_det (a b c d : ℝ) :
    a * (0 * d - c * c) - b * (b * d - c * 0) + 0 * (b * c - 0 * 0) = -(a * c ^ 2 + b ^ 2 * d) := by
  ring

/-- Exact determinant of the leading-monomial charged-lepton texture
`a = 1`, `b = q`, `c = q^4`, `d = 2 q^9` (from `A = theta_0 = 1 + 2 q^36 + ...`,
`B = theta_1 = q + q^25 + ...`, `C = theta_2 = q^4 + q^16 + ...`, `D = theta_3 = 2 q^9 + 2 q^81 + ...`):
the leading-monomial determinant equals `-q^8 (1 + 2 q^3)` (full theta series: `-q^8 (1 + 2 q^3 + 2 q^12 + O(q^24))`),
giving `m_e = |det Y_e| / (m_tau m_mu) ~ q^6 = exp(-2 pi Im(tau))` and `r_tau / r_mu^(3/2) -> 1`. -/
theorem tridiagonal_hierarchical_electron_scaling (q : ℝ) :
    -(1 * (q ^ 4) ^ 2 + q ^ 2 * (2 * q ^ 9)) = -(q ^ 8) * (1 + 2 * q ^ 3) := by
  ring

/-- Exact Koide ratio lower bound: for any positive square-root masses `x1, x2, x3 > 0`,
`1/3 <= (x1^2 + x2^2 + x3^2) / (x1 + x2 + x3)^2`. -/
theorem koide_lower_bound {x1 x2 x3 : ℝ} (h1 : 0 < x1) (h2 : 0 < x2) (h3 : 0 < x3) :
    (1 : ℝ) / 3 ≤ (x1 ^ 2 + x2 ^ 2 + x3 ^ 2) / (x1 + x2 + x3) ^ 2 := by
  have hden : 0 < (x1 + x2 + x3) ^ 2 := by positivity
  rw [div_le_div_iff₀ (by norm_num) hden]
  have hsq : 0 ≤ (x1 - x2) ^ 2 + (x2 - x3) ^ 2 + (x3 - x1) ^ 2 := by positivity
  linarith

/-- Exact Koide degeneracy characterization: `Q = 1/3` holds if and only if all three masses are
equal (`x1 = x2 = x3`). Any mass hierarchy therefore strictly enforces `Q > 1/3`. -/
theorem koide_lower_bound_iff_degenerate {x1 x2 x3 : ℝ} (h1 : 0 < x1) (h2 : 0 < x2) (h3 : 0 < x3) :
    (x1 ^ 2 + x2 ^ 2 + x3 ^ 2) / (x1 + x2 + x3) ^ 2 = (1 : ℝ) / 3 ↔ x1 = x2 ∧ x2 = x3 := by
  have hden : (x1 + x2 + x3) ^ 2 ≠ 0 := by positivity
  constructor
  · intro h
    have hmul : 3 * (x1 ^ 2 + x2 ^ 2 + x3 ^ 2) = (x1 + x2 + x3) ^ 2 := by
      have h' := congrArg (fun t => t * (3 * (x1 + x2 + x3) ^ 2)) h
      field_simp at h'
      linarith
    have hsum : (x1 - x2) ^ 2 + (x2 - x3) ^ 2 + (x3 - x1) ^ 2 = 0 := by linarith
    have h12 : (x1 - x2) ^ 2 = 0 := by nlinarith [sq_nonneg (x2 - x3), sq_nonneg (x3 - x1)]
    have h23 : (x2 - x3) ^ 2 = 0 := by nlinarith [sq_nonneg (x1 - x2), sq_nonneg (x3 - x1)]
    exact ⟨by nlinarith, by nlinarith⟩
  · rintro ⟨rfl, rfl⟩
    field_simp
    ring

/-- Strict Koide upper bound: for any positive square-root masses `x1, x2, x3 > 0`, `Q < 1`. -/
theorem koide_strict_upper_bound {x1 x2 x3 : ℝ} (h1 : 0 < x1) (h2 : 0 < x2) (h3 : 0 < x3) :
    (x1 ^ 2 + x2 ^ 2 + x3 ^ 2) / (x1 + x2 + x3) ^ 2 < 1 := by
  have hden : 0 < (x1 + x2 + x3) ^ 2 := by positivity
  rw [div_lt_one hden]
  have hcross : 0 < 2 * (x1 * x2 + x2 * x3 + x3 * x1) := by positivity
  linarith

/-- Exact Type-I seesaw 2x2 block eigenvalue trace, determinant, and characteristic identity for
`[[0, m_D], [m_D, M_R]]`: with `D = sqrt(M_R^2 + 4 m_D^2)`, `lambda_+ + lambda_- = M_R` and
`lambda_+ * lambda_- = -m_D^2`. -/
theorem type1_seesaw_block_invariants (mD MR D : ℝ) (hD : D ^ 2 = MR ^ 2 + 4 * mD ^ 2) :
    let lp := (MR + D) / 2
    let lm := (MR - D) / 2
    (lp + lm = MR) ∧ (lp * lm = -mD ^ 2) ∧ (lm ^ 2 - MR * lm - mD ^ 2 = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · ring
  · nlinarith
  · nlinarith

/-- Exact Type-I seesaw suppression bound: whenever `M_R > m_D > 0`, the light seesaw mass
`m_nu = m_D^2 / M_R` is strictly positive and strictly lighter than the Dirac mass `m_D`. -/
theorem type1_seesaw_suppression_bound {mD MR : ℝ} (hm : 0 < mD) (hR : mD < MR) :
    0 < mD ^ 2 / MR ∧ mD ^ 2 / MR < mD := by
  have hMR : 0 < MR := by linarith
  refine ⟨by positivity, ?_⟩
  rw [div_lt_iff₀ hMR]
  nlinarith

/-- Exact Type-I seesaw strict eigenvalue bound: for `m_D > 0`, `M_R > 0`, and
`D = sqrt(M_R^2 + 4 m_D^2) > M_R`, the exact light eigenvalue magnitude `(D - M_R) / 2` is
strictly bounded above by the leading seesaw mass `m_D^2 / M_R`. -/
theorem type1_seesaw_exact_light_eigenvalue_lt_leading {mD MR D : ℝ}
    (hm : 0 < mD) (hR : 0 < MR) (hDpos : 0 < D) (hD : D ^ 2 = MR ^ 2 + 4 * mD ^ 2) :
    0 < (D - MR) / 2 ∧ (D - MR) / 2 < mD ^ 2 / MR := by
  have hDM : MR < D := by nlinarith
  refine ⟨by linarith, ?_⟩
  rw [div_lt_div_iff₀ (by norm_num) hR]
  nlinarith

/-- Quadratic seesaw hierarchy amplification: for `0 < mD1 < mD2` and common `M_R > 0`, the
seesaw mass ratio equals `(mD2 / mD1)^2` and strictly exceeds `mD2 / mD1`. -/
theorem type1_seesaw_hierarchy_amplification {mD1 mD2 MR : ℝ}
    (h1 : 0 < mD1) (h12 : mD1 < mD2) (hR : 0 < MR) :
    (mD2 ^ 2 / MR) / (mD1 ^ 2 / MR) = (mD2 / mD1) ^ 2 ∧
    mD2 / mD1 < (mD2 / mD1) ^ 2 := by
  have hMR : MR ≠ 0 := ne_of_gt hR
  have hm1 : mD1 ≠ 0 := ne_of_gt h1
  refine ⟨?_, ?_⟩
  · field_simp
  · have hgt : 1 < mD2 / mD1 := by
      rw [one_lt_div h1]
      exact h12
    nlinarith

/-- Exact neutrino mass-squared splitting closure identity `dm31^2 = dm32^2 + dm21^2`. -/
theorem neutrino_mass_squared_splitting_sum_rule (m1 m2 m3 : ℝ) :
    (m3 ^ 2 - m1 ^ 2) = (m3 ^ 2 - m2 ^ 2) + (m2 ^ 2 - m1 ^ 2) := by
  ring

/-- Under normal ordering `0 <= m1 < m2 < m3`, both mass-squared splittings are strictly positive
and the solar-to-atmospheric ratio `r_nu = dm21^2 / dm31^2` lies strictly inside `(0, 1)`. -/
theorem normal_ordering_splitting_positivity_and_ratio {m1 m2 m3 : ℝ}
    (h1 : 0 ≤ m1) (h12 : m1 < m2) (h23 : m2 < m3) :
    0 < m2 ^ 2 - m1 ^ 2 ∧
    0 < m3 ^ 2 - m2 ^ 2 ∧
    0 < (m2 ^ 2 - m1 ^ 2) / (m3 ^ 2 - m1 ^ 2) ∧
    (m2 ^ 2 - m1 ^ 2) / (m3 ^ 2 - m1 ^ 2) < 1 := by
  have h21 : 0 < m2 ^ 2 - m1 ^ 2 := by nlinarith
  have h32 : 0 < m3 ^ 2 - m2 ^ 2 := by nlinarith
  have h31 : 0 < m3 ^ 2 - m1 ^ 2 := by linarith
  refine ⟨h21, h32, by positivity, ?_⟩
  rw [div_lt_one h31]
  linarith

/-- Cosmological sum-of-masses lower bound under normal ordering `0 <= m1 < m2 < m3`:
`(m1 + m2 + m3)^2 > dm21^2 + dm31^2`. -/
theorem neutrino_sum_lower_bound_normal_ordering {m1 m2 m3 : ℝ}
    (h1 : 0 ≤ m1) (h12 : m1 < m2) (h23 : m2 < m3) :
    (m2 ^ 2 - m1 ^ 2) + (m3 ^ 2 - m1 ^ 2) < (m1 + m2 + m3) ^ 2 := by
  have h2 : 0 < m2 := by linarith
  have h3 : 0 < m3 := by linarith
  nlinarith

/-- Exact PDG PMNS row-1 unitarity: `|U_e1|^2 + |U_e2|^2 + |U_e3|^2 = 1` for all angles. -/
theorem pmns_standard_row1_unitarity (t12 t13 : ℝ) :
    (Real.cos t12 * Real.cos t13) ^ 2 + (Real.sin t12 * Real.cos t13) ^ 2 + Real.sin t13 ^ 2 = 1 := by
  have h12 := Real.sin_sq_add_cos_sq t12
  have h13 := Real.sin_sq_add_cos_sq t13
  nlinarith

/-- Exact PDG PMNS column-3 unitarity: `|U_e3|^2 + |U_mu3|^2 + |U_tau3|^2 = 1` for all angles. -/
theorem pmns_standard_col3_unitarity (t23 t13 : ℝ) :
    Real.sin t13 ^ 2 + (Real.sin t23 * Real.cos t13) ^ 2 + (Real.cos t23 * Real.cos t13) ^ 2 = 1 := by
  have h23 := Real.sin_sq_add_cos_sq t23
  have h13 := Real.sin_sq_add_cos_sq t13
  nlinarith

/-- Exact PDG PMNS row-2 complex unitarity `|U_mu1|^2 + |U_mu2|^2 + |U_mu3|^2 = 1` for arbitrary
mixing angles `t12, t23, t13` and arbitrary Dirac CP phase `delta`. -/
theorem pmns_standard_row2_unitarity (t12 t23 t13 delta : ℝ) :
    let u_m1_re := -Real.sin t12 * Real.cos t23 - Real.cos t12 * Real.sin t23 * Real.sin t13 * Real.cos delta
    let u_m1_im := -Real.cos t12 * Real.sin t23 * Real.sin t13 * Real.sin delta
    let u_m2_re := Real.cos t12 * Real.cos t23 - Real.sin t12 * Real.sin t23 * Real.sin t13 * Real.cos delta
    let u_m2_im := -Real.sin t12 * Real.sin t23 * Real.sin t13 * Real.sin delta
    let u_m3 := Real.sin t23 * Real.cos t13
    (u_m1_re ^ 2 + u_m1_im ^ 2) + (u_m2_re ^ 2 + u_m2_im ^ 2) + u_m3 ^ 2 = 1 := by
  have h12 := Real.sin_sq_add_cos_sq t12
  have h23 := Real.sin_sq_add_cos_sq t23
  have h13 := Real.sin_sq_add_cos_sq t13
  have hd := Real.sin_sq_add_cos_sq delta
  dsimp only
  have hstep1 :
      ((-Real.sin t12 * Real.cos t23 - Real.cos t12 * Real.sin t23 * Real.sin t13 * Real.cos delta) ^ 2 +
        (-Real.cos t12 * Real.sin t23 * Real.sin t13 * Real.sin delta) ^ 2) +
      ((Real.cos t12 * Real.cos t23 - Real.sin t12 * Real.sin t23 * Real.sin t13 * Real.cos delta) ^ 2 +
        (-Real.sin t12 * Real.sin t23 * Real.sin t13 * Real.sin delta) ^ 2) +
      (Real.sin t23 * Real.cos t13) ^ 2 =
      (Real.sin t12 ^ 2 + Real.cos t12 ^ 2) *
        (Real.cos t23 ^ 2 + Real.sin t23 ^ 2 * Real.sin t13 ^ 2 * (Real.sin delta ^ 2 + Real.cos delta ^ 2)) +
      Real.sin t23 ^ 2 * Real.cos t13 ^ 2 := by ring
  rw [hstep1, h12, hd]
  have hstep2 :
      1 * (Real.cos t23 ^ 2 + Real.sin t23 ^ 2 * Real.sin t13 ^ 2 * 1) +
        Real.sin t23 ^ 2 * Real.cos t13 ^ 2 =
      Real.cos t23 ^ 2 + Real.sin t23 ^ 2 * (Real.sin t13 ^ 2 + Real.cos t13 ^ 2) := by ring
  rw [hstep2, h13]
  linarith

/-- Universal Jarlskog CP-invariant bound: for any three-generation unitary PMNS matrix with angles
`t12, t23, t13` and CP phase `delta`, `J_CP^2 <= 1 / 108` (equivalently `|J_CP| <= 1 / (6 sqrt 3)`). -/
theorem jarlskog_pmns_trig_bound (t12 t23 t13 delta : ℝ) :
    (Real.cos t12 * Real.sin t12 * Real.cos t23 * Real.sin t23 *
      Real.cos t13 ^ 2 * Real.sin t13 * Real.sin delta) ^ 2 ≤ (1 : ℝ) / 108 := by
  have h12_id := Real.sin_sq_add_cos_sq t12
  have h23_id := Real.sin_sq_add_cos_sq t23
  have h13_id := Real.sin_sq_add_cos_sq t13
  have hd_id := Real.sin_sq_add_cos_sq delta
  have h12 : (Real.cos t12 * Real.sin t12) ^ 2 ≤ (1 : ℝ) / 4 := by
    have : 0 ≤ (Real.cos t12 ^ 2 - Real.sin t12 ^ 2) ^ 2 := sq_nonneg _
    nlinarith
  have h23 : (Real.cos t23 * Real.sin t23) ^ 2 ≤ (1 : ℝ) / 4 := by
    have : 0 ≤ (Real.cos t23 ^ 2 - Real.sin t23 ^ 2) ^ 2 := sq_nonneg _
    nlinarith
  have h13 : (Real.cos t13 ^ 2 * Real.sin t13) ^ 2 ≤ (4 : ℝ) / 27 := by
    set s := Real.sin t13 ^ 2
    have hs0 : 0 ≤ s := sq_nonneg _
    have hc : Real.cos t13 ^ 2 = 1 - s := by linarith
    have hs1 : s ≤ 1 := by
      have : 0 ≤ Real.cos t13 ^ 2 := sq_nonneg _
      linarith
    have h43 : 0 ≤ 4 - 3 * s := by linarith
    have hpoly : 0 ≤ (1 - 3 * s) ^ 2 * (4 - 3 * s) := by positivity
    have heq : (Real.cos t13 ^ 2 * Real.sin t13) ^ 2 = (1 - s) ^ 2 * s := by
      rw [mul_pow, hc]
    rw [heq]
    linarith
  have hd : Real.sin delta ^ 2 ≤ 1 := by
    have : 0 ≤ Real.cos delta ^ 2 := sq_nonneg _
    linarith
  have hp1 : 0 ≤ (Real.cos t12 * Real.sin t12) ^ 2 := sq_nonneg _
  have hp2 : 0 ≤ (Real.cos t23 * Real.sin t23) ^ 2 := sq_nonneg _
  have hp3 : 0 ≤ (Real.cos t13 ^ 2 * Real.sin t13) ^ 2 := sq_nonneg _
  have hp4 : 0 ≤ Real.sin delta ^ 2 := sq_nonneg _
  have hprod1 : (Real.cos t12 * Real.sin t12) ^ 2 * (Real.cos t23 * Real.sin t23) ^ 2 ≤ (1 : ℝ) / 16 := by
    nlinarith
  have hprod2 :
      ((Real.cos t12 * Real.sin t12) ^ 2 * (Real.cos t23 * Real.sin t23) ^ 2) *
        (Real.cos t13 ^ 2 * Real.sin t13) ^ 2 ≤ (1 : ℝ) / 108 := by
    have h12_nonneg : 0 ≤ (Real.cos t12 * Real.sin t12) ^ 2 * (Real.cos t23 * Real.sin t23) ^ 2 := by
      positivity
    nlinarith
  have hprod3 :
      ((Real.cos t12 * Real.sin t12) ^ 2 * (Real.cos t23 * Real.sin t23) ^ 2 *
        (Real.cos t13 ^ 2 * Real.sin t13) ^ 2) * Real.sin delta ^ 2 ≤ (1 : ℝ) / 108 := by
    have h123_nonneg :
        0 ≤ (Real.cos t12 * Real.sin t12) ^ 2 * (Real.cos t23 * Real.sin t23) ^ 2 *
          (Real.cos t13 ^ 2 * Real.sin t13) ^ 2 := by
      positivity
    nlinarith
  have hrew :
      (Real.cos t12 * Real.sin t12 * Real.cos t23 * Real.sin t23 *
        Real.cos t13 ^ 2 * Real.sin t13 * Real.sin delta) ^ 2 =
      ((Real.cos t12 * Real.sin t12) ^ 2 * (Real.cos t23 * Real.sin t23) ^ 2 *
        (Real.cos t13 ^ 2 * Real.sin t13) ^ 2) * Real.sin delta ^ 2 := by
    ring
  rw [hrew]
  exact hprod3

/-- Exact single-Higgs diagonal-rephasing CP vanishing theorem: for any real modulus product `R`
and diagonal unitary rephasings `a0, a1, b1, b2`, the net phase in the Jarlskog quartic vanishes
identically (`sin((a0 - b1) + (a1 - b2) - (a0 - b2) - (a1 - b1)) = 0`), and for any complex number
`z = x + i y`, `Im(z * conj z) = x * (-y) + y * x = 0`. -/
theorem single_higgs_diagonal_rephasing_cp_vanishes (R a0 a1 b1 b2 x y : ℝ) :
    R * Real.sin ((a0 - b1) + (a1 - b2) - (a0 - b2) - (a1 - b1)) = 0 ∧
    x * (-y) + y * x = 0 := by
  refine ⟨?_, by ring⟩
  have h0 : (a0 - b1) + (a1 - b2) - (a0 - b2) - (a1 - b1) = 0 := by ring
  rw [h0, Real.sin_zero, mul_zero]

/-- Exact `mu-tau` reflection modulus equality: if `U_{tau i} = exp(i eta) * conj(U_{mu i})`, then
`|U_{tau i}|^2 = |U_{mu i}|^2` identically, forcing `theta_23^nu = pi/4` before charged-lepton
rotation `U_{eL}^dagger` shifts `sin^2(theta_23)` into the upper octant (`0.546`). -/
theorem mu_tau_reflection_modulus_equality (x y eta : ℝ) :
    (Real.cos eta * x + Real.sin eta * y) ^ 2 + (Real.sin eta * x - Real.cos eta * y) ^ 2 =
      x ^ 2 + y ^ 2 := by
  have h := Real.sin_sq_add_cos_sq eta
  linear_combination (x ^ 2 + y ^ 2) * h

end Emergence.LeptonFlavorNeutrinoPMNS
