"""Regression tests for verify_all manifest checks, receipt comparison, and matching helpers."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "matching")]

from verify_all import archived_proposal_ids, check_matching_libs, check_proposals, compare_receipt


class VerifyAllTests(unittest.TestCase):
    def test_quick_checks_pass(self):
        check_matching_libs(ROOT)
        selections = check_proposals(ROOT)
        self.assertEqual(set(selections.keys()), {"P286", "P309", "P312", "P315"})
        self.assertEqual(selections["P286"], "0003")

    def test_archive_index_covers_retired_proposals(self):
        archived = archived_proposal_ids(ROOT)
        for pid in ("P254", "P259", "P274", "P282", "P293", "P303", "P305", "P306", "P307", "P310", "P313"):
            self.assertIn(pid, archived)

    def test_replay_requires_same_schema_and_values(self):
        reference = {"branch": [True, -7.93]}
        compare_receipt(reference, {"branch": [True, -7.93000001]}, "P315")
        for mutation in (
            {},
            {"branch": [True]},
            {"branch": [1, -7.93]},
            {"branch": [False, -7.93]},
            {"branch": [True, 7.93]},
            {"branch": [True, float("nan")]},
        ):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                compare_receipt(reference, mutation, "P315")

    def test_small_physical_scales_are_resolved(self):
        for name, scale in (
            ("rate.triplet_s_inv", 1.4e-12),
            ("wall.V_swap_GeV4", 2.53e-47),
            ("sector.transfer.h_b", 4.626e-12),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "mismatch"):
                compare_receipt(scale, 0.0, name)

    def test_matching_helpers_import_and_run(self):
        import electroweak as E
        import running as Q

        m = Q.model()
        self.assertAlmostEqual(m["as4_2"], 0.3014957, places=5)
        self.assertAlmostEqual(E.MZ, 91.1876, places=4)


if __name__ == "__main__":
    unittest.main()
