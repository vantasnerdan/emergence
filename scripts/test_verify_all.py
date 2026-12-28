"""Regression tests for the v0.3.0 evidence and replay checks."""
import shutil
import tempfile
import unittest
from pathlib import Path

from verify_all import ROOT, check_evidence, compare_receipt


class EvidenceTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
