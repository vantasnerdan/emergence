#!/usr/bin/env python3
"""
Standalone verification runner for the emergence repository.

Checks:
  1. YAML schema/required fields on every proposals/*/proposal.yaml (P254-P267+).
  2. YAML frontmatter validity on every memory/*/proposals/*.md.
  3. Optional full replay of all standalone Python verification oracles (--quick skips oracle replay).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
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
    scripts = sorted(ROOT.glob("proposals/*/attempts/*/verify_*.py"))
    assert scripts, "No verification scripts found"
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    for s in scripts:
        t0 = time.perf_counter()
        rel = s.relative_to(ROOT)
        proc = subprocess.run([sys.executable, str(s)], cwd=str(ROOT), env=env, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {rel} (exit {proc.returncode}, {dt:.2f}s)")
            print(proc.stdout[-1200:])
            print(proc.stderr[-1200:])
            raise SystemExit(proc.returncode)
        print(f"[PASS] {rel} ({dt:.2f}s)")
    print(f"[PASS] All {len(scripts)} standalone Python verification oracles passed")
    return len(scripts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify emergence repository manifests, docs, and oracles.")
    parser.add_argument("--quick", action="store_true", help="Skip replaying Python numerical/symbolic oracles.")
    args = parser.parse_args()
    check_proposals()
    check_memory_docs()
    if not args.quick:
        replay_oracles()


if __name__ == "__main__":
    main()
