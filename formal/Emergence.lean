module

public import Emergence.Spin2Obstruction
public import Emergence.BimetricEmbedding
public import Emergence.Stage3ShearAndNJL
public import Emergence.Stage45StressAnomalySpeed
public import Emergence.WeightedTreeThermal
public import Emergence.UVFrontiers
public import Emergence.NonrigidClock
public import Emergence.StereomaUnification
public import Emergence.WallUVLorentz
public import Emergence.InducedTetradGravity
public import Emergence.Pack3GravityDMCosmo
public import Emergence.Pack1ElectronEMWaves
public import Emergence.Pack2BaryonsSpinMesons
public import Emergence.Pack4StrongWeakFlavor
public import Emergence.SingleMetricStereoma
public import Emergence.ZeroFitPredictions
public import Emergence.NECCleanStereoma
public import Emergence.FlavorAlignmentAndCurrents
public import Emergence.TwoFaceInducedGravity

-- Inspect the full declarations, including private helpers. In the public
-- interface alone Lean represents opaque theorem bodies as axiom stubs.
import all Emergence.Spin2Obstruction
import all Emergence.BimetricEmbedding
import all Emergence.Stage3ShearAndNJL
import all Emergence.Stage45StressAnomalySpeed
import all Emergence.WeightedTreeThermal
import all Emergence.UVFrontiers
import all Emergence.NonrigidClock
import all Emergence.StereomaUnification
import all Emergence.WallUVLorentz
import all Emergence.InducedTetradGravity
import all Emergence.Pack3GravityDMCosmo
import all Emergence.Pack1ElectronEMWaves
import all Emergence.Pack2BaryonsSpinMesons
import all Emergence.Pack4StrongWeakFlavor
import all Emergence.SingleMetricStereoma
import all Emergence.ZeroFitPredictions
import all Emergence.NECCleanStereoma
import all Emergence.FlavorAlignmentAndCurrents
import all Emergence.TwoFaceInducedGravity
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

#print axioms Emergence.Spin2Obstruction.single_metric_exchange
#print axioms Emergence.BimetricEmbedding.flat_lorentz_no_go
#print axioms Emergence.Stage3ShearAndNJL.integrated_shear
#print axioms Emergence.Stage45StressAnomalySpeed.projectedSources
#print axioms Emergence.WeightedTreeThermal.detailedBalance_iff_pairing
#print axioms Emergence.UVFrontiers.Detuning.dust_exchange
#print axioms Emergence.NonrigidClock.below_pion
#print axioms Emergence.StereomaUnification.dual_ground_eigenmode
#print axioms Emergence.StereomaUnification.u2_cartan_traces
#print axioms Emergence.StereomaUnification.kaplan_mass_strict_anti
#print axioms Emergence.WallUVLorentz.bps_kink_solves_bogomolnyi
#print axioms Emergence.WallUVLorentz.darboux_zero_mode_annihilated
#print axioms Emergence.WallUVLorentz.sequestering_below_one_ppm
#print axioms Emergence.InducedTetradGravity.so13_first_order_invariance
#print axioms Emergence.InducedTetradGravity.so13_second_order_invariance
#print axioms Emergence.InducedTetradGravity.double_coupled_breaks_lapse_linearity
#print axioms Emergence.Pack3GravityDMCosmo.cassini_gamma_cleared
#print axioms Emergence.Pack3GravityDMCosmo.hr_self_accel_higuchi_stable
#print axioms Emergence.Pack1ElectronEMWaves.sech2_first_deriv
#print axioms Emergence.Pack1ElectronEMWaves.klein_gordon_subluminal_and_product
#print axioms Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs
#print axioms Emergence.Pack2BaryonsSpinMesons.su3_gell_mann_okubo_exact
#print axioms Emergence.Pack4StrongWeakFlavor.anomaly_forces_fractional_quark_hypercharges
#print axioms Emergence.Pack4StrongWeakFlavor.wu_beta_asymmetry_negative_for_gt_one
#print axioms Emergence.SingleMetricStereoma.universal_ksrf2_lower_bound
#print axioms Emergence.SingleMetricStereoma.ads6_soliton_exact_nec
#print axioms Emergence.ZeroFitPredictions.kappa_invariant_gA_mu_product
#print axioms Emergence.ZeroFitPredictions.t2_z2_even_generation_counts
#print axioms Emergence.NECCleanStereoma.uv_cap_extrinsic_anisotropy_pos
#print axioms Emergence.FlavorAlignmentAndCurrents.minimally_gauged_muV_exceeds_rotor
#print axioms Emergence.FlavorAlignmentAndCurrents.jarlskog_diagonal_phase_cancellation
#print axioms Emergence.TwoFaceInducedGravity.spin_package_a0_cancellation
#print axioms Emergence.TwoFaceInducedGravity.spin_package_cR_cancellation
#print axioms Emergence.TwoFaceInducedGravity.transfer_log_det_pos
#print axioms Emergence.TwoFaceInducedGravity.odd_flip_cauchy_bound
#print axioms Emergence.TwoFaceInducedGravity.integrand_universal_upper_bound
#print axioms Emergence.TwoFaceInducedGravity.induced_gravity_pos_and_ceiling
#print axioms Emergence.TwoFaceInducedGravity.sign_flip_antigravity
#print axioms Emergence.TwoFaceInducedGravity.de_donder_equal_potentials_gamma_one
#print axioms Emergence.TwoFaceInducedGravity.einstein_light_bending_factor_two_vs_scalar_zero
