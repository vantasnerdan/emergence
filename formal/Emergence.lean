module

public import Emergence.DeclaredColorInput
public import Emergence.DynamicalGravityWall
public import Emergence.PureGaugeConfinement
public import Emergence.QcdMatching
public import Emergence.UnifiedWallSphere

-- Inspect the full declarations, including private helpers. In the public
-- interface alone Lean represents opaque theorem bodies as axiom stubs.
import all Emergence.DeclaredColorInput
import all Emergence.DynamicalGravityWall
import all Emergence.PureGaugeConfinement
import all Emergence.QcdMatching
import all Emergence.UnifiedWallSphere
meta import Lean.Util.CollectAxioms

/-! Audit the declarations of the imported project modules, regardless of
namespace. Use the same transitive dependency query as `#print axioms`;
checking source text would miss a dependency hidden behind a helper. -/

open Lean in
run_cmd do
  let env ← getEnv
  let permitted := #[``propext, ``Classical.choice, ``Quot.sound]
  for modName in env.header.moduleNames do
    unless (`Emergence).isPrefixOf modName do continue
    let some idx := env.getModuleIdx? modName | throwError "missing module {modName}"
    let mut count : Nat := 0
    for decl in env.header.moduleData[idx.toNat]!.constants do
      if decl.isAxiom then throwError "custom axiom {decl.name} in {modName}"
      if decl.isTheorem then count := count + 1
      for ax in ← collectAxioms decl.name do
        unless permitted.contains ax do
          throwError "{decl.name} depends on forbidden axiom {ax}"
    if count == 0 then throwError "no theorems in {modName}"
    logInfo m!"{modName}: checked axiom dependencies ({count} theorem declarations)"

#print axioms Emergence.DeclaredColorInput.anomalies_cancel
#print axioms Emergence.DeclaredColorInput.charges_unique
#print axioms Emergence.DeclaredColorInput.singlet_charge_integer
#print axioms Emergence.DeclaredColorInput.asymptotic_freedom
#print axioms Emergence.DeclaredColorInput.scale_condition
#print axioms Emergence.DynamicalGravityWall.swap_log_pos
#print axioms Emergence.DynamicalGravityWall.swap_log_le
#print axioms Emergence.DynamicalGravityWall.relic_mass_unique
#print axioms Emergence.DynamicalGravityWall.settled_energy
#print axioms Emergence.DynamicalGravityWall.hubble_ceiling
#print axioms Emergence.PureGaugeConfinement.sommer_cornell_iff
#print axioms Emergence.PureGaugeConfinement.coulomb_reduced_mass_2s_1s
#print axioms Emergence.PureGaugeConfinement.v_scheme_a1_su3_pos
#print axioms Emergence.PureGaugeConfinement.v_scheme_strictly_enhances_coupling
#print axioms Emergence.PureGaugeConfinement.two_loop_beta_pos
#print axioms Emergence.PureGaugeConfinement.weighted_continuum_intercept_exact
#print axioms Emergence.PureGaugeConfinement.weighted_continuum_det_pos
#print axioms Emergence.QcdMatching.massless_constant
#print axioms Emergence.QcdMatching.level_sum_mixed
#print axioms Emergence.QcdMatching.shift_le
#print axioms Emergence.QcdMatching.flux_closes
#print axioms Emergence.QcdMatching.det_phase_rotation
#print axioms Emergence.QcdMatching.charged_remainder
#print axioms Emergence.QcdMatching.det_link
#print axioms Emergence.QcdMatching.det_product_real
#print axioms Emergence.UnifiedWallSphere.s2_stationarity_iff
#print axioms Emergence.UnifiedWallSphere.ads5_curvature_and_branch
#print axioms Emergence.UnifiedWallSphere.b_modulus_mass_gt_flat_torus_limit
#print axioms Emergence.UnifiedWallSphere.one_sided_uv_face_dgp_positive
#print axioms Emergence.UnifiedWallSphere.one_sided_ir_face_gauge_kinetic_bounds
#print axioms Emergence.UnifiedWallSphere.complete_square_robin_positivity
#print axioms Emergence.UnifiedWallSphere.raychaudhuri_nec
#print axioms Emergence.UnifiedWallSphere.block_schur_quadratic_positive
#print axioms Emergence.UnifiedWallSphere.so3_isometry_massive_partner_positive
#print axioms Emergence.UnifiedWallSphere.spinc_antipodal_cocycle_odd_vs_even
#print axioms Emergence.UnifiedWallSphere.s2_anti_sm_6d_anomaly_factorized
#print axioms Emergence.UnifiedWallSphere.s2_universal_4d_anomalies
#print axioms Emergence.UnifiedWallSphere.p305_vs_s2_anomaly_separation
#print axioms Emergence.UnifiedWallSphere.axion_charge_hypercharge_null
