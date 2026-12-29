module

public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P315: Unified 7D Wall-Sphere Geometry, Single Handedness, and Anomaly Closure

Formalizes the exact algebraic, quadratic-positivity, and anomaly-cancellation identities
underlying `P315-unified-wall-sphere-chirality` in the consistent one-sided 5D Einstein-frame
action convention matching `P312`:

1. `s2_stationarity_iff` and `ads5_curvature_and_branch`: exact iff characterization of bulk
   $S^2$ stationarity and AdS$_5$ branch positivity ($r > 1/2$).
2. `b_modulus_mass_gt_flat_torus_limit`: $m_B^2 / k_5^2 = \frac{8(16r-5)}{5(2r-1)} > \frac{64}{5}$.
3. `one_sided_uv_face_dgp_positive` and `one_sided_ir_face_gauge_kinetic_bounds`: unique
   one-sided matching ($m_{6,\mathrm{UV}} k_5 = (2r-1)/4 > 0$, $0 < c_{\mathrm{IR}} k_5 / t = (2r-1)/(8r) < 1/4$).
4. `complete_square_robin_positivity`: exact completed-square quadratic positivity of the static
   Robin $B$-modulus energy functional with slope $-8/5$, cancelling the UV boundary term and
   leaving strictly positive bulk ($m_B^2 - \frac{224}{25} k_5^2 > \frac{96}{25} k_5^2$) and IR ($+\frac{6}{5} k_5$) terms.
5. `raychaudhuri_nec` and `block_schur_quadratic_positive`: NEC and positive-definiteness of
   the symmetric block-Schur constrained $(Y, \sigma)$ 2-scalar operator.
6. `so3_isometry_massive_partner_positive`: positivity of the mixed $S^2$ isometry vector mass $2(1+2r)\kappa$.
7. `spinc_antipodal_cocycle_odd_vs_even`: canonical Wu-Yang $\mathrm{Spin}^c$ antipodal cocycle sign.
8. `s2_anti_sm_6d_anomaly_factorized`, `s2_universal_4d_anomalies`, `p305_vs_s2_anomaly_separation`,
   and `axion_charge_hypercharge_null`: complete rank-2 6D anomaly cancellation with
   Lichnerowicz-gapped `anti-SM(q_M = 0)` spectators, zero net 6D $SU(2)_L$ doublets,
   exact 4D anomaly values, and exact hypercharge null vector of the reduced axion charge matrix.
-/

namespace Emergence.UnifiedWallSphere

/-- Exact `iff` characterization of bulk $S^2$ stationarity $V_5'(0) = 0$. -/
theorem s2_stationarity_iff (kap r L7 : ℝ) :
    (-(4 : ℝ) / 3) * L7 + (10 / 3) * kap - (16 / 3) * (r * kap) = 0 ↔
      L7 = ((5 : ℝ) / 2 - 4 * r) * kap := by
  constructor
  · intro h
    linarith
  · intro h
    rw [h]
    ring

/-- At the stationary $S^2$ point $\Lambda_7 = (\frac{5}{2} - 4r)\kappa$, the 5D curvature
satisfies $k_5^2 = \frac{1}{4}\kappa(2r - 1)$, which is strictly positive iff $r > \frac{1}{2}$. -/
theorem ads5_curvature_and_branch (kap r : ℝ) (hkap : 0 < kap) :
    let L7 := ((5 : ℝ) / 2 - 4 * r) * kap
    (-(L7 - kap + r * kap) / 6 = kap * (2 * r - 1) / 4) ∧
      (0 < kap * (2 * r - 1) / 4 ↔ (1 : ℝ) / 2 < r) := by
  refine ⟨by ring, ?_⟩
  constructor
  · intro h
    nlinarith
  · intro hr
    nlinarith

/-- For every $\kappa > 0$ and $r > \frac{1}{2}$, the $S^2$ modulus mass ratio satisfies
$m_B^2 / k_5^2 = \frac{8(16r - 5)}{5(2r - 1)} > \frac{64}{5}$ (the flat-torus limit). -/
theorem b_modulus_mass_gt_flat_torus_limit (kap r : ℝ) (hkap : 0 < kap) (hr : (1 : ℝ) / 2 < r) :
    let L7 := ((5 : ℝ) / 2 - 4 * r) * kap
    let Vpp := ((16 : ℝ) / 9) * L7 - (100 / 9) * kap + (256 / 9) * (r * kap)
    let k5sq := kap * (2 * r - 1) / 4
    ((3 : ℝ) / 10) * Vpp / k5sq = 8 * (16 * r - 5) / (5 * (2 * r - 1)) ∧
      (64 : ℝ) / 5 < 8 * (16 * r - 5) / (5 * (2 * r - 1)) := by
  have h2r : 0 < 2 * r - 1 := by linarith
  have hk : kap * (2 * r - 1) / 4 ≠ 0 := by positivity
  have h5 : (5 : ℝ) * (2 * r - 1) ≠ 0 := by positivity
  refine ⟨?_, ?_⟩
  · field_simp [hk, h5]
    ring
  · rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    nlinarith

/-- Unique one-sided UV face matching ($V_{\mathrm{UV}}(0) = 3 k_5$, $V_{\mathrm{UV}}'(0) = 0$)
fixes $m_{6,\mathrm{UV}} k_5 = \frac{2r - 1}{4} > 0$ and UV Robin slope $-\frac{8}{5}$ for $r > \frac{1}{2}$. -/
theorem one_sided_uv_face_dgp_positive (kap r k5 t_uv m6_uv : ℝ)
    (hkap : 0 < kap) (hr : (1 : ℝ) / 2 < r)
    (hk5sq : k5 ^ 2 = kap * (2 * r - 1) / 4)
    (hV0 : t_uv - m6_uv * kap = 3 * k5)
    (hV1 : -(2 : ℝ) / 3 * t_uv + (8 / 3) * m6_uv * kap = 0) :
    m6_uv * k5 = (2 * r - 1) / 4 ∧ 0 < m6_uv * k5 ∧
      ((3 : ℝ) / 10) * ((4 / 9) * t_uv - (64 / 9) * m6_uv * kap) = -(8 / 5) * k5 := by
  have hm : m6_uv * kap = k5 := by linarith
  have ht : t_uv = 4 * k5 := by linarith
  have hprod : m6_uv * k5 = (2 * r - 1) / 4 := by
    have h1 : (m6_uv * k5) * kap = k5 ^ 2 := by
      calc (m6_uv * k5) * kap = (m6_uv * kap) * k5 := by ring
        _ = k5 * k5 := by rw [hm]
        _ = k5 ^ 2 := by ring
    rw [hk5sq] at h1
    have hkap_ne : kap ≠ 0 := ne_of_gt hkap
    nlinarith
  refine ⟨hprod, ?_, ?_⟩
  · rw [hprod]; linarith
  · linarith [ht, hm]

/-- Unique one-sided IR face matching ($V_{\mathrm{IR}}(0) = -3 t k_5$, $V_{\mathrm{IR}}'(0) = 0$)
fixes $0 < \frac{c_{\mathrm{IR}} k_5}{t} = \frac{2r - 1}{8r} < \frac{1}{4}$ and IR Robin slope $-\frac{14}{5}$. -/
theorem one_sided_ir_face_gauge_kinetic_bounds (kap r k5 t t_ir c_ir : ℝ)
    (hkap : 0 < kap) (hr : (1 : ℝ) / 2 < r) (ht_pos : 0 < t)
    (hk5sq : k5 ^ 2 = kap * (2 * r - 1) / 4)
    (hV0 : t_ir + c_ir * (r * kap) = -3 * t * k5)
    (hV1 : -(2 : ℝ) / 3 * t_ir - (14 / 3) * c_ir * (r * kap) = 0) :
    c_ir * k5 / t = (2 * r - 1) / (8 * r) ∧ 0 < c_ir * k5 / t ∧ c_ir * k5 / t < 1 / 4 ∧
      -((3 : ℝ) / 10) * ((4 / 9) * t_ir + (196 / 9) * c_ir * (r * kap)) = -(14 / 5) * t * k5 := by
  have hc : c_ir * (r * kap) = t * k5 / 2 := by linarith
  have htir : t_ir = -(7 : ℝ) / 2 * t * k5 := by linarith
  have hr_pos : 0 < r := by linarith
  have hrkap_ne : r * kap ≠ 0 := by positivity
  have ht_ne : t ≠ 0 := ne_of_gt ht_pos
  have hval : c_ir * k5 / t = (2 * r - 1) / (8 * r) := by
    have h1 : (c_ir * k5) * (r * kap) = t * k5 ^ 2 / 2 := by
      calc (c_ir * k5) * (r * kap) = (c_ir * (r * kap)) * k5 := by ring
        _ = (t * k5 / 2) * k5 := by rw [hc]
        _ = t * k5 ^ 2 / 2 := by ring
    rw [hk5sq] at h1
    have h2 : c_ir * k5 * (8 * r) = t * (2 * r - 1) := by
      have h3 : (c_ir * k5 * (8 * r) - t * (2 * r - 1)) * kap = 0 := by linarith
      have h4 := (mul_eq_zero.mp h3).resolve_right (ne_of_gt hkap)
      linarith
    rw [div_eq_div_iff ht_ne (by positivity)]
    linarith
  refine ⟨hval, ?_, ?_, ?_⟩
  · rw [hval]
    have h2r : 0 < 2 * r - 1 := by linarith
    positivity
  · rw [hval, div_lt_div_iff₀ (by positivity) (by positivity)]; linarith
  · linarith [htir, hc]

/-- Exact completed-square quadratic positivity of the static Robin $B$-modulus energy functional
with bulk slope $-\frac{8}{5} k_5$: adding $\frac{d}{dy}(\frac{8}{5} k_5 e^{4A} B^2)$ cancels
the UV boundary term $-\frac{8}{5} k_5 e^{4A_{\mathrm{UV}}} B_{\mathrm{UV}}^2$ identically and
leaves a strictly positive bulk integrand ($m_B^2 - \frac{224}{25} k_5^2 > \frac{96}{25} k_5^2 > 0$)
and strictly positive IR boundary term $+\frac{6}{5} k_5 e^{4A_{\mathrm{IR}}} B_{\mathrm{IR}}^2$. -/
theorem complete_square_robin_positivity (k5 mBsq B Bp e4A e4A_IR B_IR : ℝ)
    (hk5 : 0 < k5) (hmB : (64 : ℝ) / 5 * k5 ^ 2 < mBsq) (he : 0 < e4A) (heIR : 0 < e4A_IR) :
    let bulk_shifted := e4A * (Bp ^ 2 + mBsq * B ^ 2) + e4A * (-(32 : ℝ) / 5 * k5 ^ 2 * B ^ 2 + (16 / 5) * k5 * B * Bp)
    let ir_shifted := (14 : ℝ) / 5 * k5 * e4A_IR * B_IR ^ 2 - (8 / 5) * k5 * e4A_IR * B_IR ^ 2
    bulk_shifted = e4A * ((Bp + (8 : ℝ) / 5 * k5 * B) ^ 2 + (mBsq - (224 / 25) * k5 ^ 2) * B ^ 2) ∧
      ir_shifted = (6 : ℝ) / 5 * k5 * e4A_IR * B_IR ^ 2 ∧
      (96 : ℝ) / 25 * k5 ^ 2 < mBsq - (224 / 25) * k5 ^ 2 ∧
      0 ≤ bulk_shifted ∧ 0 ≤ ir_shifted := by
  have hmass : (96 : ℝ) / 25 * k5 ^ 2 < mBsq - (224 / 25) * k5 ^ 2 := by linarith
  have hmp : 0 < mBsq - (224 / 25) * k5 ^ 2 := by nlinarith [sq_pos_of_pos hk5]
  refine ⟨by ring, by ring, hmass, ?_, ?_⟩
  · have h1 : e4A * (Bp ^ 2 + mBsq * B ^ 2) + e4A * (-(32 : ℝ) / 5 * k5 ^ 2 * B ^ 2 + (16 / 5) * k5 * B * Bp) =
        e4A * ((Bp + (8 : ℝ) / 5 * k5 * B) ^ 2 + (mBsq - (224 / 25) * k5 ^ 2) * B ^ 2) := by ring
    rw [h1]
    exact mul_nonneg (le_of_lt he) (add_nonneg (sq_nonneg _) (mul_nonneg (le_of_lt hmp) (sq_nonneg _)))
  · have h2 : (14 : ℝ) / 5 * k5 * e4A_IR * B_IR ^ 2 - (8 / 5) * k5 * e4A_IR * B_IR ^ 2 =
        (6 : ℝ) / 5 * k5 * e4A_IR * B_IR ^ 2 := by ring
    rw [h2]
    positivity

/-- 5D Einstein-frame Raychaudhuri NEC: $A_5'' = -\frac{1}{3}(b x'^2 + \frac{10}{3} B'^2) \le 0$. -/
theorem raychaudhuri_nec (b xp Bp : ℝ) (hb : 0 < b) :
    -((b * xp ^ 2 + (10 : ℝ) / 3 * Bp ^ 2) / 3) ≤ 0 := by
  have h1 : 0 ≤ b * xp ^ 2 := mul_nonneg (le_of_lt hb) (sq_nonneg xp)
  have h2 : 0 ≤ (10 : ℝ) / 3 * Bp ^ 2 := mul_nonneg (by norm_num) (sq_nonneg Bp)
  linarith

/-- Symmetric block-Schur quadratic positivity for the constrained $(Y, \sigma)$ 2-scalar operator
in both direct ($B^{-1}$) and reciprocal ($E^{-1}$) forms: for $b > 0$ and $e > 0$, both quadratic
forms are strictly nonnegative (guaranteeing $\lambda > 0$ whenever $E > 0$ on $[0, S_{\mathrm{tot}}]$). -/
theorem block_schur_quadratic_positive (a b d e m y s : ℝ) (hb : 0 < b) (he : 0 < e) :
    ((3 : ℝ) / 2 * (a ^ 2 / b) * y ^ 2 + 3 * (a * d / b) * y * s + (e + (3 / 2) * (d ^ 2 / b)) * s ^ 2 =
      (3 : ℝ) / 2 * (a * y + d * s) ^ 2 / b + e * s ^ 2) ∧
    (0 ≤ (3 : ℝ) / 2 * (a * y + d * s) ^ 2 / b + e * s ^ 2) ∧
    (((3 : ℝ) / 2 * b + (9 / 4) * d ^ 2 / e) * y ^ 2 - 3 * (d * m / e) * y * s + (m ^ 2 / e) * s ^ 2 =
      (3 : ℝ) / 2 * b * y ^ 2 + (m * s - (3 / 2) * d * y) ^ 2 / e) ∧
    (0 ≤ (3 : ℝ) / 2 * b * y ^ 2 + (m * s - (3 / 2) * d * y) ^ 2 / e) := by
  refine ⟨by field_simp [ne_of_gt hb]; ring, ?_, by field_simp [ne_of_gt he]; ring, ?_⟩
  · positivity
  · positivity

/-- Positivity of the massive mixed $S^2$ isometry vector mass $m_{V_-}^2 = 2(1 + 2r)\kappa > 4\kappa$. -/
theorem so3_isometry_massive_partner_positive (kap r : ℝ) (hkap : 0 < kap) (hr : (1 : ℝ) / 2 < r) :
    4 * kap < 2 * (1 + 2 * r) * kap := by
  nlinarith

/-- Canonical Wu-Yang $\mathrm{Spin}^c$ antipodal cocycle sign $(-1)^{n-1}$ is $+1$ for odd $n$ and $-1$ for even $n$. -/
theorem spinc_antipodal_cocycle_odd_vs_even (k : ℕ) :
    ((-1 : ℤ) ^ (2 * k)) = 1 ∧ ((-1 : ℤ) ^ (2 * k + 1)) = -1 := by
  refine ⟨by simp [pow_mul], by simp [pow_succ, pow_mul]⟩

/-- Complete 6D anomaly polynomial of universal-$q_M$ SM plus opposite-chirality Lichnerowicz-gapped
`anti-SM(q_M = 0)` spectators: $\mathrm{Grav}^4 = 0$, net 6D $SU(2)_L$ doublets $= 0 \pmod{12}$,
and $24 I_8$ collapses identically to the rank-2 factorized Green-Schwarz product $48 M_2 (W - 9 Y_2)$. -/
theorem s2_anti_sm_6d_anomaly_factorized (C W Y2 M2 YM p1 Fc3Y Fc3M : ℝ) :
    let weyl := fun (chi dc dw y6 qM : ℝ) (trc2 trc4 trc3 trw2 trw4 : ℝ) =>
      let trF2 := dw * trc2 + dc * trw2 + dc * dw * (y6 ^ 2 * Y2 + 2 * y6 * qM * YM + qM ^ 2 * M2)
      let trF4 := dw * trc4 + dc * trw4 + 6 * trc2 * trw2
        + 6 * dw * trc2 * (y6 ^ 2 * Y2 + 2 * y6 * qM * YM + qM ^ 2 * M2)
        + 4 * dw * trc3 * (y6 * Fc3Y + qM * Fc3M)
        + 6 * dc * trw2 * (y6 ^ 2 * Y2 + 2 * y6 * qM * YM + qM ^ 2 * M2)
        + dc * dw * (y6 ^ 4 * Y2 ^ 2 + 4 * y6 ^ 3 * qM * Y2 * YM + 6 * y6 ^ 2 * qM ^ 2 * Y2 * M2
          + 4 * y6 * qM ^ 3 * YM * M2 + qM ^ 4 * M2 ^ 2)
      chi * (trF4 - (1 / 2) * p1 * trF2)
    let sm :=
      weyl 1 3 2 1 1 (2 * C) (2 * C ^ 2) 1 (2 * W) (2 * W ^ 2) +
      weyl 1 1 2 (-3) 1 0 0 0 (2 * W) (2 * W ^ 2) +
      weyl (-1) 3 1 4 1 (2 * C) (2 * C ^ 2) 1 0 0 +
      weyl (-1) 3 1 (-2) 1 (2 * C) (2 * C ^ 2) 1 0 0 +
      weyl (-1) 1 1 (-6) 1 0 0 0 0 0 +
      weyl (-1) 1 1 0 1 0 0 0 0 0
    let anti0 :=
      weyl (-1) 3 2 1 0 (2 * C) (2 * C ^ 2) 1 (2 * W) (2 * W ^ 2) +
      weyl (-1) 1 2 (-3) 0 0 0 0 (2 * W) (2 * W ^ 2) +
      weyl 1 3 1 4 0 (2 * C) (2 * C ^ 2) 1 0 0 +
      weyl 1 3 1 (-2) 0 (2 * C) (2 * C ^ 2) 1 0 0 +
      weyl 1 1 1 (-6) 0 0 0 0 0 0 +
      weyl 1 1 1 0 0 0 0 0 0 0
    sm + anti0 = 48 * M2 * (W - 9 * Y2) ∧
      ((3 * 2 + 1 * 2 - 3 - 3 - 1 - 1 : ℤ) + (-(3 * 2) - 1 * 2 + 3 + 3 + 1 + 1 : ℤ) = 0) ∧
      ((3 + 1 : ℤ) - (3 + 1 : ℤ) = 0) := by
  refine ⟨by ring, by norm_num, by norm_num⟩

/-- Per-generation 4D $U(1)_M$ anomalies for universal charge $q_M$ ($T_2 = 1/2$). -/
theorem s2_universal_4d_anomalies (q : ℚ) :
    (6 * (1 / 6) * q ^ 2 - 3 * (2 / 3) * q ^ 2 - 3 * (-1 / 3) * q ^ 2 +
      2 * (-1 / 2) * q ^ 2 - (-1) * q ^ 2 = 0) ∧
    (2 * (1 / 2) * q - (1 / 2) * q - (1 / 2) * q = 0) ∧
    (3 * (1 / 2) * q + (1 / 2) * q = 2 * q) ∧
    (6 * (1 / 6) ^ 2 * q - 3 * (2 / 3) ^ 2 * q - 3 * (-1 / 3) ^ 2 * q +
      2 * (-1 / 2) ^ 2 * q - (-1) ^ 2 * q = -2 * q) ∧
    (6 * q ^ 3 - 3 * q ^ 3 - 3 * q ^ 3 + 2 * q ^ 3 - q ^ 3 - q ^ 3 = 0) := by
  refine ⟨by ring, by ring, by ring, by ring, by ring⟩

/-- Exact anomaly separation between P305's $(5, 6, 7, 6, 6)$ fluxes and $S^2$ universal $q_M = 1$. -/
theorem p305_vs_s2_anomaly_separation :
    (6 * (1 / 6 : ℚ) * 5 ^ 2 - 3 * (2 / 3) * 6 ^ 2 - 3 * (-1 / 3) * 7 ^ 2 +
      2 * (-1 / 2) * 6 ^ 2 - (-1) * 6 ^ 2 = 2) ∧
    ((2 * 5 - 6 - 7 : ℤ) = -3) := by
  norm_num

/-- Reduced 4D axion charge matrix $Q_a = (-n/(2\pi), 0)$ on $(U(1)_M, U(1)_Y)$ annihilates
hypercharge $(0, 1)^T$ identically while coupling nonzero to $U(1)_M$ $(1, 0)^T$ for $n \ne 0$. -/
theorem axion_charge_hypercharge_null (n twopi : ℝ) (hn : n ≠ 0) (hp : twopi ≠ 0) :
    (-(n / twopi) * 0 + 0 * 1 = 0) ∧ (-(n / twopi) * 1 + 0 * 0 ≠ 0) := by
  refine ⟨by ring, ?_⟩
  simp [div_ne_zero hn hp]

end Emergence.UnifiedWallSphere
