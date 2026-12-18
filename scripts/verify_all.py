#!/usr/bin/env python3
"""
Standalone verification runner for the emergence repository.

Checks:
  1. YAML schema/required fields on every proposals/*/proposal.yaml (P254-P267+).
  2. YAML frontmatter validity on every memory/*/proposals/*.md.
  3. Full mode: replay every proposal's Python checks and build the Lean proofs.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PROPOSAL_KEYS = {
    "id",
    "schema_version",
    "status",
    "campaign_type",
    "target_kind",
    "question",
    "claims_proposed",
    "candidates",
    "candidate_universe",
    "license_registry",
    "obligation_graph",
    "route_frontier",
    "execution_state",
    "objective_state",
}

REQUIRED_MEMORY_KEYS = {"description", "author", "created", "updated", "category", "confidence", "status"}


def check_proposals() -> int:
    proposals = sorted(ROOT.glob("proposals/*/proposal.yaml"))
    assert proposals, "No proposals found"
    for p in proposals:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"{p}: YAML root must be mapping"
        missing = REQUIRED_PROPOSAL_KEYS - set(data.keys())
        assert not missing, f"{p}: missing keys {sorted(missing)}"
        assert data.get("claims_proposed") == [], f"{p}: clean-slate emergence expects claims_proposed: []"
    print(f"[PASS] Proposal manifests valid: {len(proposals)} proposals")
    return len(proposals)


def check_memory_docs() -> int:
    docs = sorted(ROOT.glob("memory/*/proposals/*.md"))
    assert docs, "No memory proposal/synthesis docs found"
    for d in docs:
        text = d.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{d}: missing YAML frontmatter"
        parts = text.split("---\n", 2)
        assert len(parts) >= 3, f"{d}: unclosed YAML frontmatter"
        fm = yaml.safe_load(parts[1])
        assert isinstance(fm, dict), f"{d}: frontmatter must be mapping"
        missing = REQUIRED_MEMORY_KEYS - set(fm.keys())
        assert not missing, f"{d}: missing frontmatter keys {sorted(missing)}"
    print(f"[PASS] Memory & synthesis docs valid: {len(docs)} documents")
    return len(docs)


def replay_oracles() -> int:
    # Limit BLAS before importing any numerical packages, even on threaded hosts.
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from verify_marvin_sympy import CHECKS, main as replay_symbolic

    scripts = sorted(ROOT.glob("proposals/*/attempts/*/verify_*.py"))
    expected = {p.parent.name.split("-")[0] for p in ROOT.glob("proposals/*/proposal.yaml")}
    covered = {s.parents[2].name.split("-")[0] for s in scripts} | set(CHECKS)
    if expected != covered:
        raise SystemExit(f"Oracle coverage mismatch: missing {sorted(expected - covered)}, "
                         f"unknown {sorted(covered - expected)}")

    replay_symbolic()
    for script in scripts:
        t0 = time.perf_counter()
        rel = script.relative_to(ROOT)
        # Each historical standalone script writes results.json beside __file__.
        # Run a private copy so replay cannot overwrite the published evidence.
        with tempfile.TemporaryDirectory() as tmp:
            path = shutil.copyfile(script, Path(tmp) / script.name)
            proc = subprocess.run([sys.executable, str(path)], cwd=tmp, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {rel} (exit {proc.returncode}, {dt:.2f}s)")
            print(proc.stdout[-1200:])
            print(proc.stderr[-1200:])
            raise SystemExit(proc.returncode)
        print(f"[PASS] {rel} ({dt:.2f}s)")
    print(f"[PASS] Python oracles covered {len(covered)}/{len(expected)} proposals")
    return len(scripts) + len(CHECKS)


def build_proofs() -> None:
    formal = ROOT / "formal"
    if not shutil.which("lake"):
        raise SystemExit("Full verification requires Lean's lake on PATH (install elan).")
    if not (formal / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib").is_dir():
        subprocess.run(["lake", "exe", "cache", "get"], cwd=formal, check=True)
    subprocess.run(["lake", "build"], cwd=formal, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify emergence manifests, docs, Python oracles and Lean proofs.")
    parser.add_argument("--quick", action="store_true", help="Check manifests and frontmatter only.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Python optimization disables verification assertions; run without -O or PYTHONOPTIMIZE.")
    check_proposals()
    check_memory_docs()
    if not args.quick:
        replay_oracles()
        build_proofs()


if __name__ == "__main__":
    main()
