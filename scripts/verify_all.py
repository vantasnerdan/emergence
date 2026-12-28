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
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REVIEWED = {f"P{n}" for n in range(284, 303)}
FRONTIERS = {f"P{n}" for n in range(303, 307)}
CLOSURES = {"P307", "P308"}
# P307, P308 and the follow-up tests read this P306 attempt after a later selection.
CONSUMED = {"P306": "0002"}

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


def check_proposals() -> dict[str, str]:
    proposals = sorted(ROOT.glob("proposals/*/proposal.yaml"))
    assert proposals, "No proposals found"
    selections = {}
    for p in proposals:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"{p}: YAML root must be mapping"
        missing = REQUIRED_PROPOSAL_KEYS - set(data.keys())
        assert not missing, f"{p}: missing keys {sorted(missing)}"
        assert data.get("claims_proposed") == [], f"{p}: clean-slate emergence expects claims_proposed: []"
        pid = p.parent.name.split("-")[0]
        if pid in REVIEWED | FRONTIERS | CLOSURES:
            assert data["id"] == pid and pid not in selections, f"Invalid proposal ID in {p}"
            selected = data.get("selected_attempt")
            first = pid == "P308" and selected == "0001"
            assert first or (isinstance(selected, str) and selected.isdigit() and int(selected) >= 2), p
            selections[pid] = selected
            attempt = p.parent / "attempts" / selected
            assert (attempt / "derivation.md").is_file() and any(attempt.glob("verify_*.py")), attempt
            assert (attempt / "results.json").is_file(), attempt
            for source in data["candidate_universe"]["frozen_from"]:
                assert (ROOT / source).is_file(), (p, source)
            licenses = set()
            for item in data["license_registry"]:
                assert item["id"] not in licenses, (p, item["id"])
                licenses.add(item["id"])
                for field in ("evidence", "earned_by"):
                    assert (ROOT / item[field]).is_file(), (p, item[field])
            for node in data["obligation_graph"]["nodes"]:
                assert set(node["requires"] + node["pass_licenses"]) <= licenses, (p, node)
            assert bool(data["superseded_attempts"]) != first, p
            for old in data.get("superseded_attempts", []):
                assert old["attempt"] != selected and (ROOT / old["evidence"]).is_file(), (p, old)
                assert licenses.isdisjoint(old["withdrawn_licenses"]), (p, old)
    missing_proposals = (REVIEWED | FRONTIERS | CLOSURES) - selections.keys()
    assert not missing_proposals, f"Missing selected proposals: {missing_proposals}"
    print(f"[PASS] Proposal manifests valid: {len(proposals)} proposals")
    return selections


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


def check_evidence(root: Path) -> None:
    """Bind historical inputs to the release, independently of optional script fallbacks."""
    manifest = ROOT / "scripts/v030_evidence.sha256"
    expected = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[Path(name)] = digest
    found = {p.relative_to(root) for p in root.glob("proposals/*/attempts/0001/*.json")
             if p.parents[2].name.split("-")[0] in REVIEWED}
    if found != expected.keys():
        raise ValueError(f"Release evidence inventory mismatch: {found ^ expected.keys()}")
    for path, digest in expected.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Release evidence changed: {path}")
    print(f"[PASS] {len(found)} archived JSON files match v0.3.0 (GPU and discovery not regenerated)")


def compare_receipt(saved, replay, path: str) -> None:
    """Catch stale tables, including branch inputs. Physics gates live in the verifiers."""
    if type(saved) is not type(replay):
        raise ValueError(f"Receipt type mismatch at {path}")
    if (("P304-" in path and path.endswith((".gpu.device", ".gpu.cuda", ".gpu.cupy"))) or
            ("P307-" in path and path.endswith((".bulk.device", ".bulk.cupy",
                                                ".pair.device", ".pair.cupy", ".cross.GPU")))):
        # The receipt identifies the reference host. A replay on another GPU
        # must run the same CuPy calculation and match its numerical results.
        if not replay:
            raise ValueError(f"Missing GPU provenance at {path}")
        return
    if isinstance(saved, dict):
        if saved.keys() != replay.keys():
            raise ValueError(f"Receipt fields differ at {path}")
        for key in saved:
            compare_receipt(saved[key], replay[key], f"{path}.{key}")
    elif isinstance(saved, list):
        for i, (a, b) in enumerate(zip(saved, replay, strict=True)):
            compare_receipt(a, b, f"{path}[{i}]")
    elif isinstance(saved, float):
        # A round-off floor for near-zero residuals would swallow entire
        # capture rates of order 1e-12 / s. Compare those in relative units.
        # An absolute tolerance can hide the whole dark-energy density or
        # portal coupling. Preserve relative precision at these scales.
        floor = 0.0 if (path.endswith(("_s_inv", "_GeV4", ".ell", ".h_b", ".HLL_norm")) or
                        ".transfer." in path or "P306-" in path or "P308-" in path) else 1e-10
        if math.isfinite(saved) and math.isclose(saved, replay, rel_tol=1e-5, abs_tol=floor):
            return
        raise ValueError(f"Receipt mismatch at {path}: {saved} vs {replay}")
    elif saved != replay:
        raise ValueError(f"Receipt mismatch at {path}: {saved} vs {replay}")


def replay_oracles(selections: dict[str, str], jobs: int = 1) -> int:
    from concurrent.futures import ThreadPoolExecutor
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

    def replay(script, inputs=None):
        t0 = time.perf_counter()
        rel = script.relative_to(ROOT)
        # Preserve companion data and cross-proposal paths. Every process gets
        # pristine inputs, even if an earlier verifier wrote its own results.
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(ROOT / "proposals", Path(tmp) / "proposals",
                            ignore=shutil.ignore_patterns("__pycache__"))
            path = Path(tmp) / rel
            pid = script.parents[2].name.split("-")[0]
            selected = selections.get(pid)
            if pid in FRONTIERS | CLOSURES:
                (Path(tmp) / "scripts").mkdir()
                for name in ("frontier_inputs.py", "frontier_limits.py"):
                    shutil.copyfile(ROOT / "scripts" / name, Path(tmp) / "scripts" / name)
            if inputs is not None:
                # Run downstream physics against the newly computed inputs.
                # Each upstream replay has already passed its own comparison.
                for name, contents in inputs.items():
                    (Path(tmp) / name).write_text(contents)
            compare = script.parent.name in (selected, CONSUMED.get(pid))
            receipt = path.with_name("results.json")
            if compare:
                receipt.unlink()
            proc = subprocess.run([sys.executable, str(path)], cwd=tmp, capture_output=True, text=True)
            if compare and proc.returncode == 0:
                compare_receipt(json.loads(script.with_name("results.json").read_text()),
                                json.loads(receipt.read_text()), str(rel))
                if pid in FRONTIERS:
                    output = (rel.with_name("results.json"), receipt.read_text())
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {rel} (exit {proc.returncode}, {dt:.2f}s)")
            print(proc.stdout[-1200:])
            print(proc.stderr[-1200:])
            raise SystemExit(proc.returncode)
        historical = selected is not None and not compare
        print(f"[{'HISTORICAL' if historical else 'PASS'}] {rel} ({dt:.2f}s)")
        if compare and pid in FRONTIERS:
            return output

    # Parallelize independent subprocesses. Serialize GPU attempts by proposal
    # and feed only freshly checked upstream outputs into P306. Its consumed
    # attempt precedes the selected one, which reads those currents.
    downstream = [s for s in scripts if s.parents[2].name.startswith("P306-")
                  and s.parent.name in (CONSUMED["P306"], selections["P306"])]
    assert {s.parent.name for s in downstream} == {CONSUMED["P306"], selections["P306"]}
    groups, closures = {}, {}
    for script in scripts:
        if script.parents[2].name.split("-")[0] in CLOSURES:
            closures.setdefault(script.parents[2], []).append(script)
        elif script not in downstream:
            groups.setdefault(script.parents[2], []).append(script)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        runs = pool.map(lambda group: [replay(s) for s in group], groups.values())
        fresh = dict(item for group in runs for item in group if item is not None)
    for script in downstream:
        name, contents = replay(script, fresh)
        fresh[name] = contents
    # Both follow-ups consume the same regenerated P303–P306 transfers.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda group: [replay(s, fresh) for s in group], closures.values()))
    # The four follow-up tests use the new outputs in an isolated tree too.
    checks = ROOT / "memory/collab/proposals/v040-independent-checks.json"
    reports = json.loads(checks.read_text())
    assert set(reports) == {"limits", "chiral", "orientation", "isospectral"}
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)
        for folder in ("proposals", "scripts"):
            shutil.copytree(ROOT / folder, tree / folder, ignore=shutil.ignore_patterns("__pycache__"))
        for path, data in fresh.items():
            (tree / path).write_text(data)
        for test, reference in reports.items():
            name = f"frontier_{test}.py"
            result = subprocess.check_output([sys.executable, str(tree / "scripts" / name)],
                                             cwd=tree, text=True)
            compare_receipt(reference, json.loads(result), name)
            print(f"[PASS] {name}")
    print(f"[PASS] Python oracles covered {len(covered)}/{len(expected)} proposals")
    return len(scripts) + len(CHECKS) + len(reports)


def build_proofs() -> None:
    formal = ROOT / "formal"
    # Public imports alone leave private declarations out of the audit.
    lines = (formal / "Emergence.lean").read_text().splitlines()
    modules = {f"Emergence.{f.stem}" for f in (formal / "Emergence").glob("*.lean")}
    for prefix in ("public import ", "import all "):
        listed = {line.removeprefix(prefix) for line in lines if line.startswith(prefix)}
        if missing := modules - listed:
            raise SystemExit(f"Modules missing {prefix.strip()}: {sorted(missing)}")
    if not shutil.which("lake"):
        raise SystemExit("Full verification requires Lean's lake on PATH (install elan).")
    if not (formal / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib").is_dir():
        subprocess.run(["lake", "exe", "cache", "get"], cwd=formal, check=True)
    subprocess.run(["lake", "build"], cwd=formal, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify emergence manifests, docs, Python oracles and Lean proofs.")
    parser.add_argument("--quick", action="store_true", help="Check manifests, frontmatter and archived evidence.")
    parser.add_argument("--jobs", type=int, default=1, help="Independent proposal replays in parallel.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not __debug__:
        parser.error("Python optimization disables verification assertions; run without -O or PYTHONOPTIMIZE.")
    selections = check_proposals()
    check_memory_docs()
    check_evidence(ROOT)
    if not args.quick:
        replay_oracles(selections, args.jobs)
        build_proofs()


if __name__ == "__main__":
    main()
