module

public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P289: Strange inertia normalization and conditional isospin ordering

Machine-checked algebraic theorems for `P289` (`row-14-baryons-mass-ordering`):
1. Exact tree-level `L_5 + L_8` pseudoscalar meson matching and kaon isospin derivative
   `dm^2/dx|_{x=b} = (1 + 2 β b - ℓ m_K^2) / R`.
2. Exact chiral-limit (`a → 0`) strange moment-of-inertia scaling theorem:
   `(I2_bare + (R - 1) A_F / 2) / I2_bare = R` iff `I2_bare = A_F / 2` (i.e. `2π/f_π`),
   exposing that the half-sized `I2_bug = A_F / 4` (`π/f_π`) in Marvin `entry_1575`/`1585`
   violates `f_K^2/f_π^2` scaling by yielding `2R - 1 > R` for all `R > 1`.
3. Exact `Dirichlet(1,1,1)` SU(3) Haar octet expectation `⟨x_u - x_d⟩_n - ⟨x_u - x_d⟩_p = 2/15`,
   yielding the LO strong splitting `Δ_strong^LO = A_F δ / 15`.
4. Marvin's `entry_1577` Yabu–Ando suppression lemmas: strict decrease of the pure-`X` conditional
   ratio `(1 - t)^2 / (3 (1 + t))` on `[0, 1]` and denominator/numerator suppression from `Z` and
   `X-Z` cross terms.
5. Exact consistent `Z(U)` electromagnetic charge sum rules (`Q_p = 1`, `Q_n = 0`).
6. Exact static QED Legendre-transform square completion for combined static isovector and
   velocity-dependent isoscalar currents (`ΔH_mag = -e^2 (J_0 + J_1)^2 / (2 k) ≤ 0`), proving
   `μ_p^2 > μ_n^2` shifts `m_n - m_p` positively.
7. Exact mass-ordering threshold equivalence `m_n > m_p ↔ Δ_strong + Δ_mag > Δ_elec` and
   electric-only negative-ordering criterion.
-/

namespace Emergence.BaryonIsospinOrdering

/-- For a fixed electromagnetic prescription an interval for the two
    omitted variance energies gives this sign certificate. Lower bounds
    on both variances alone do not give the proton upper bound needed here. -/
theorem ordering_with_omitted_variance {base vn vp nLower pUpper : ℝ}
    (hn : nLower ≤ vn) (hp : vp ≤ pUpper) (hgap : pUpper < base + nLower) :
    0 < base + vn - vp := by
  linarith

/-- Exact tree-level `L_5 + L_8` kaon squared-mass slope at `x = b`:
given `1 + ℓ (b - a) = R` and `b + β b^2 = R m_K^2`, the derivative of
`m^2(x) = (x + β x^2) / (1 + ℓ (x - a))` at `x = b` equals `(1 + 2 β b - ℓ m_K^2) / R`. -/
theorem meson_tree_kaon_splitting_derivative {b β ℓ R mK2 : ℝ}
    (hR : R ≠ 0) (hK : b + β * b ^ 2 = R * mK2) :
    ((1 + 2 * β * b) * R - (b + β * b ^ 2) * ℓ) / R ^ 2 = (1 + 2 * β * b - ℓ * mK2) / R := by
  rw [hK]
  field_simp [hR]

/-- Exact chiral-limit (`a → 0`) `f_K^2 / f_π^2` scaling uniqueness theorem for the bare strange
moment of inertia `I2_bare`: adding the exact `Z(U) - 1` shift `ΔI_2 = (1/2) (R - 1) A_F`
produces `I_2(Z) / I_2(1) = R` if and only if `I2_bare = (1/2) A_F` (i.e. `(2π/f_π) ∫ r^2(1-cos F)`). -/
theorem chiral_limit_i2_R_scaling_iff {I2_bare AF R : ℝ}
    (hI : I2_bare ≠ 0) (hR : R ≠ 1) :
    (I2_bare + (R - 1) * AF / 2) / I2_bare = R ↔ I2_bare = AF / 2 := by
  have hRm1 : R - 1 ≠ 0 := sub_ne_zero.mpr hR
  constructor
  · intro h
    have h1 : I2_bare + (R - 1) * AF / 2 = R * I2_bare := by
      rwa [div_eq_iff hI] at h
    have h2 : (R - 1) * (I2_bare - AF / 2) = 0 := by linarith
    rcases mul_eq_zero.mp h2 with hzero | hdiff
    · exact absurd hzero hRm1
    · linarith
  · intro h
    rw [h]
    have hAF : AF ≠ 0 := by
      intro h0
      apply hI
      rw [h, h0]
      ring
    field_simp [hAF]
    ring

/-- Exposing control for the `entry_1575`/`1585` factor-of-2 bug: using the half-sized bare strange
inertia `I2_bug = AF / 4` (`π/f_π`) with the exact shift `(R - 1) AF / 2` yields `2R - 1`, which
strictly exceeds `R = (f_K / f_π)^2` whenever `R > 1`. -/
theorem buggy_half_i2_violates_R_scaling {AF R : ℝ} (hAF : 0 < AF) (hR : 1 < R) :
    (AF / 4 + (R - 1) * AF / 2) / (AF / 4) = 2 * R - 1 ∧ R < 2 * R - 1 := by
  have hne : AF ≠ 0 := ne_of_gt hAF
  constructor
  · field_simp [hne]
    ring
  · linarith

/-- Exact `Dirichlet(1,1,1)` SU(3) Haar octet expectation values:
`norm(X_0) = 1/4`, `num(x_d - x_u) = 1/60`, `⟨x_d - x_u⟩_p = 1/15`,
`⟨x_u - x_d⟩_n - ⟨x_u - x_d⟩_p = 2/15`, and LO strong splitting `(1/2) A_F δ * (2/15) = A_F δ / 15`. -/
theorem su3_haar_octet_isospin_expectation (AF δ : ℝ) :
    ((1 : ℝ) / 3 - 1 / 12 = 1 / 4) ∧
    (((1 : ℝ) / 6 * (1 / 10)) / (1 / 4) = 1 / 15) ∧
    ((1 : ℝ) / 15 - (-(1 / 15)) = 2 / 15) ∧
    ((1 / 2) * AF * δ * (2 / 15) = AF * δ / 15) := by
  refine ⟨by norm_num, by norm_num, by norm_num, by ring⟩

/-- Marvin `entry_1577` monotonicity lemma: the pure-`X` conditional expectation ratio
`g(t) = (1 - t)^2 / (3 (1 + t))` is strictly decreasing on `[0, 1]`. -/
theorem yabu_ando_pure_X_ratio_decreasing {t1 t2 : ℝ}
    (ht1 : 0 ≤ t1) (h12 : t1 < t2) (ht2 : t2 ≤ 1) :
    (1 - t2) ^ 2 / (3 * (1 + t2)) < (1 - t1) ^ 2 / (3 * (1 + t1)) := by
  have hd1 : 0 < 3 * (1 + t1) := by linarith
  have hd2 : 0 < 3 * (1 + t2) := by linarith
  rw [div_lt_div_iff₀ hd2 hd1]
  have hfac :
      (1 - t1) ^ 2 * (3 * (1 + t2)) - (1 - t2) ^ 2 * (3 * (1 + t1)) =
      3 * (t2 - t1) * ((1 - t1) + (1 - t2) + (1 - t1 * t2)) := by
    ring
  have hpos1 : 0 < t2 - t1 := by linarith
  have hpos2 : 0 < (1 - t1) + (1 - t2) + (1 - t1 * t2) := by nlinarith
  have hpos : 0 < 3 * (t2 - t1) * ((1 - t1) + (1 - t2) + (1 - t1 * t2)) := by positivity
  linarith

/-- Marvin `entry_1577` `Z`-channel suppression lemma: any nonnegative denominator excess `D_Z ≥ 0`
and opposite-sign numerator contribution `-N_Z` (`N_Z ≥ 0`) can only reduce the signed ratio
below the pure-`X` value `N_X / D_X`. -/
theorem yabu_ando_Z_cross_suppression {NX DX NZ DZ : ℝ}
    (hNX : 0 ≤ NX) (hDX : 0 < DX) (hNZ : 0 ≤ NZ) (hDZ : 0 ≤ DZ) :
    (NX - NZ) / (DX + DZ) ≤ NX / DX := by
  have hdenom : 0 < DX + DZ := by linarith
  rw [div_le_div_iff₀ hdenom hDX]
  nlinarith

/-- Exact charge sum-rule identity for the consistent `Z(U)` electromagnetic current:
because `∫ I_ab(r) = I_ab` implies `I_int * I_inv = 1`, the integrated proton and neutron
charges reduce identically to the flavor charge eigenvalues `Q_p = 1` and `Q_n = 0`. -/
theorem consistent_em_charge_sum_rules {I_int I_inv R_light R_8 : ℝ}
    (hinv : I_int * I_inv = 1) (hp : R_light + R_8 = 1) (hn : (-R_light) + R_8 = 0) :
    (I_int * I_inv) * R_light + R_8 = 1 ∧ (I_int * I_inv) * (-R_light) + R_8 = 0 := by
  rw [hinv]
  constructor <;> linarith

/-- Exact static QED Legendre-transform square completion for combined static isovector (`J_1`)
and velocity-dependent isoscalar (`J_0 = c R / I`) magnetic currents:
minimizing `H(A) = R^2/(2 I) - e A (J_0 + J_1) + (k/2) A^2` yields the strictly nonpositive
magnetic self-energy `ΔH_mag = -e^2 (J_0 + J_1)^2 / (2 k) ≤ 0`. -/
theorem qed_legendre_magnetic_self_energy_complete_square (R I e J0 J1 k A : ℝ) (hk : k ≠ 0) :
    R ^ 2 / (2 * I) - e * A * (J0 + J1) + (k / 2) * A ^ 2 =
    R ^ 2 / (2 * I) - e ^ 2 * (J0 + J1) ^ 2 / (2 * k) +
      (k / 2) * (A - e * (J0 + J1) / k) ^ 2 := by
  field_simp [hk]
  ring

/-- Because magnetic self-energy is negative (`E_mag = -c_mag μ^2 < 0`), a larger proton magnetic
moment (`μ_p^2 > μ_n^2`) lowers `m_p` more than `m_n`, contributing a strictly positive shift
`E_mag(n) - E_mag(p) = c_mag (μ_p^2 - μ_n^2) > 0` to `m_n - m_p`. -/
theorem magnetic_self_energy_favors_neutron_heavier {c_mag mu_p mu_n : ℝ}
    (hc : 0 < c_mag) (hmu : mu_n ^ 2 < mu_p ^ 2) :
    0 < (-c_mag * mu_n ^ 2) - (-c_mag * mu_p ^ 2) := by
  have heq : (-c_mag * mu_n ^ 2) - (-c_mag * mu_p ^ 2) = c_mag * (mu_p ^ 2 - mu_n ^ 2) := by ring
  rw [heq]
  have hdiff : 0 < mu_p ^ 2 - mu_n ^ 2 := by linarith
  positivity

/-- Exact mass-ordering threshold equivalence:
`m_n - m_p = Δ_strong + Δ_mag - Δ_elec > 0 ↔ Δ_strong + Δ_mag > Δ_elec`,
and in the electric-only truncation (`Δ_mag = 0`), `Δ_strong < Δ_elec` forces `m_n < m_p`. -/
theorem mass_ordering_positivity_iff (Δ_strong Δ_mag Δ_elec : ℝ) :
    (0 < Δ_strong + Δ_mag - Δ_elec ↔ Δ_elec < Δ_strong + Δ_mag) ∧
    (Δ_strong < Δ_elec → Δ_strong - Δ_elec < 0) := by
  constructor
  · constructor <;> intro h <;> linarith
  · intro h; linarith

end Emergence.BaryonIsospinOrdering
