"""Regression tests for historical evidence and cross-proposal replay."""
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from verify_all import ROOT, check_evidence, compare_receipt


class EvidenceTests(unittest.TestCase):
    def test_exact_vector_and_channel_weights(self):
        attempt, = ROOT.glob("proposals/P307-*/attempts/0001")
        sys.path.insert(0, str(attempt))
        try:
            import beta
        finally:
            sys.path.pop(0)
        tree = beta.decay(1.29333236, 1.275, 1.)
        self.assertAlmostEqual(tree["tau_s"], 899.662363, places=5)
        self.assertEqual(beta.decay(beta.me, 1.)["rate_s_inv"], 0.)
        with self.assertRaises(AssertionError):
            beta.decay(1.293, 1., 1.01)

    def test_tiny_oscillator_receipt(self):
        with self.assertRaisesRegex(ValueError, "Omega_osc"):
            compare_receipt(1.55e-37, 0., "P308-test.warm.Omega_osc")

    def test_weak_leakage_direction_and_handoff(self):
        """A smaller muon amplitude raises M_W at fixed measured Gmu."""
        attempt, = ROOT.glob("proposals/P306-*/attempts/0003")
        sys.path.insert(0, str(attempt))
        try:
            import custodial
            import loops
        finally:
            sys.path.pop(0)
        small, large = [loops.leakage(p, .23122, 80.4, .501605)["measured_Gmu_M_W_shift_GeV"]
                        for p in (.9999, .999)]
        self.assertLess(0, small)
        self.assertLess(small, large)
        with self.assertRaises(AssertionError):
            loops.leakage(1.001, .23122, 80.4, .501605)
        custodial.split_check()
        # The comparator reads the consumed currents without changing them.
        new, old = [json.loads((attempt.parent / n / "results.json").read_text())
                    for n in ("0003", "0002")]
        self.assertEqual(new["inputs"]["G_max_GeV_m2"], old["W3"]["G_max_GeV_m2"])
        self.assertAlmostEqual(new["loops"]["tree_G_mu_over_ref_minus_1"] + 1,
                               old["current_closure"]["tree_Gmu_over_Gref"], places=9)

    def test_gravity_and_flavor_change_relic_inputs(self):
        """Exercise the actual P306 sources on changed P303 and P305 branches."""
        attempt, = ROOT.glob("proposals/P306-*/attempts/0002")
        sys.path.insert(0, str(attempt))
        from verify_p306_v2 import scalar_data, thermal_history, transmission, weak, check_spurion, load
        from frontier_inputs import B_CHI

        gravity, scalar = load("P303"), load("P305")
        g = gravity["transfer"]
        h = scalar["transfer"] | {k: scalar["flavor"][k] for k in ("charged_u_d_GeV", "ckm_abs")}
        raw = scalar["unmatched_quarks"]["flavor"]["charged_u_d_GeV"]
        original = gravity["cosmology"]["original"]
        with self.assertRaises(AssertionError):
            scalar_data(h | {"v_GeV": 246.22})
        with self.assertRaises(AssertionError):
            check_spurion(h | {"ud_MSbar_2GeV_MeV": [1000*row[0] for row in raw[1:]]})
        with self.assertRaises(AssertionError):
            transmission(g | {"L_chi": original["L"]})

        _, tower = weak(h, load("P304")["weak_inputs"])
        nominal = load("P306")["paired"]["thermal"]["Omega_h2_c1"]
        for updated in (g | {"D_GeV2": gravity["geometry"]["round_M_red_GeV"]**2},
                        g | {"L_chi": original["L"], "V_swap_GeV4": original["V_GeV4"]}):
            # Radiation domination implies Y proportional to sqrt(D) exp(-b L).
            hb, _ = transmission(updated)
            actual = thermal_history(updated, h, tower, hb, 2)["Omega_h2_c1"]
            ratio = (math.sqrt(updated["D_GeV2"]/g["D_GeV2"])
                     * math.exp(-B_CHI*(updated["L_chi"]-g["L_chi"])))
            self.assertLess(actual, nominal)
            self.assertAlmostEqual(actual/(nominal*ratio), 1.0, places=9)

    def test_frontier_handoffs(self):
        for attempt in ("0001", "0002"):
            with self.subTest(attempt=attempt):
                self.check_handoffs(attempt)

    def check_handoffs(self, attempt):
        def result(pid):
            path, = ROOT.glob(f"proposals/{pid}-*/attempts/{attempt}/results.json")
            return json.loads(path.read_text())

        # Exact identity for the stored transfers catches branch drift below
        # numerical replay tolerances, including the rounded shadow gap.
        gravity, baryons, scalar, weak = map(result, ("P303", "P304", "P305", "P306"))
        upstream = weak["upstream"]
        self.assertEqual(gravity["transfer"], upstream["P303"])
        self.assertEqual(baryons["weak_inputs"], upstream["P304"])
        if attempt == "0002":
            self.assertEqual(gravity["partners"], upstream["P303_partners"])
            self.assertEqual(baryons["weak_inputs_finite"], upstream["P304_finite"])
            for key in ("ckm_re", "ckm_im", "ckm_J"):
                self.assertEqual(scalar["flavor"][key], upstream["P305"][key])
            paired = weak["paired"]
            c = paired["c_matched"]
            self.assertEqual(c, weak["global_response"]["paired_c"])
            self.assertAlmostEqual(c**2 * paired["thermal"]["Omega_h2_c1"], .12, places=12)
        self.assertEqual(gravity["geometry"]["b"], weak["inputs"]["b"])
        for key, value in scalar["transfer"].items():
            if key != "mixing":
                self.assertEqual(value, upstream["P305"][key], key)
        for key in ("charged_u_d_GeV", "ckm_abs"):
            self.assertEqual(scalar["flavor"][key], upstream["P305"][key])
        vevs = scalar["transfer"]["vevs_GeV"]
        columns = zip(*scalar["transfer"]["mixing"], strict=True)
        for column, recorded in zip(columns, upstream["P305"]["projection"], strict=True):
            dot = math.fsum(x*y for x, y in zip(column, vevs, strict=True))
            self.assertAlmostEqual(abs(dot)/scalar["transfer"]["v_GeV"], recorded, places=14)

    def test_gpu_replay_compares_physics_across_hosts(self):
        reference = {"gpu": {"device": "reference", "projected": 2.48}}
        compare_receipt(reference, {"gpu": {"device": "other", "projected": 2.48}}, "P304-test")
        with self.assertRaisesRegex(ValueError, "projected"):
            compare_receipt(reference, {"gpu": {"device": "other", "projected": -2.48}}, "P304-test")

    def test_missing_and_corrupt_companions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for line in (ROOT / "scripts/v030_evidence.sha256").read_text().splitlines():
                _, name = line.split(maxsplit=1)
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
            check_evidence(root)
            receipt = next(root.glob("proposals/P285-*/attempts/0001/p285_gpu_results.json"))
            receipt.unlink()
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                check_evidence(root)
            receipt.write_text("{}")
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                check_evidence(root)

    def test_replay_requires_same_schema_and_values(self):
        reference = {"branch": [True, -7.93]}
        compare_receipt(reference, {"branch": [True, -7.93000001]}, "P300")
        for mutation in ({}, {"branch": [True]}, {"branch": [1, -7.93]},
                         {"branch": [False, -7.93]}, {"branch": [True, 7.93]},
                         {"branch": [True, float("nan")]}):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                compare_receipt(reference, mutation, "P300")

    def test_small_physical_rates_are_resolved(self):
        with self.assertRaisesRegex(ValueError, "triplet_s_inv"):
            compare_receipt({"triplet_s_inv": 1.4e-12}, {"triplet_s_inv": 0.0}, "P299")

    def test_small_frontier_scales_are_resolved(self):
        for name, scale in (("P303.transfer.V_swap_GeV4", 2.53e-47),
                            ("P303.partners.h_b", 4.626e-12),
                            ("P305.scalar.HLL_norm", 1.348e-11),
                            ("P306-weak.portal", 4.62e-12)):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "mismatch"):
                compare_receipt(scale, 0.0, name)


if __name__ == "__main__":
    unittest.main()
