#!/usr/bin/env python3
"""
Standalone verification runner for the trimmed Emergence repository (v0.7.0).

Checks:
  1. YAML schema, provenance, and archive references on every active proposals/*/proposal.yaml.
  2. Presence of ARCHIVE.md and shared matching libraries (scripts/matching/).
  3. Full mode: replay every active proposal's selected Python oracle in an isolated tree,
     compare receipts against committed results.json, and build/audit all Lean 4 proofs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ACTIVE_CORE = {"P286", "P309", "P312", "P315"}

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


def archived_proposal_ids(root: Path = ROOT) -> set[str]:
    """Read archived proposal IDs documented in ARCHIVE.md."""
    archive_doc = root / "ARCHIVE.md"
    assert archive_doc.is_file(), "Missing ARCHIVE.md index"
    text = archive_doc.read_text(encoding="utf-8")
    assert "v0.6.0-archive" in text, "ARCHIVE.md must reference v0.6.0-archive"
    ids = set(re.findall(r"\bP\d{3}\b", text))
    for start, end in re.findall(r"\bP(\d{3})`?[–-]`?P(\d{3})\b", text):
        for n in range(int(start), int(end) + 1):
            ids.add(f"P{n}")
    return ids


def check_matching_libs(root: Path = ROOT) -> None:
    for name in ("electroweak.py", "running.py"):
        path = root / "scripts" / "matching" / name
        assert path.is_file(), f"Missing shared matching helper: {path}"


def check_proposals(root: Path = ROOT) -> dict[str, str]:
    proposals = sorted(root.glob("proposals/*/proposal.yaml"))
    assert proposals, "No proposals found"
    archived = archived_proposal_ids(root)
    selections: dict[str, str] = {}
    for p in proposals:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"{p}: YAML root must be mapping"
        missing = REQUIRED_PROPOSAL_KEYS - set(data.keys())
        assert not missing, f"{p}: missing keys {sorted(missing)}"
        assert data.get("claims_proposed") == [], f"{p}: clean-slate emergence expects claims_proposed: []"
        pid = p.parent.name.split("-")[0]
        assert data["id"] == pid and pid not in selections, f"Invalid proposal ID in {p}"
        selected = data.get("selected_attempt")
        assert isinstance(selected, str) and selected.isdigit() and int(selected) >= 1, p
        selections[pid] = selected
        attempt = p.parent / "attempts" / selected
        assert (attempt / "derivation.md").is_file() and any(attempt.glob("verify_*.py")), attempt
        assert (attempt / "results.json").is_file(), attempt
        for source in data["candidate_universe"]["frozen_from"]:
            if not (root / source).is_file():
                ref_pid = Path(source).parts[1].split("-")[0] if len(Path(source).parts) > 1 else ""
                assert ref_pid in archived, (p, f"missing frozen_from not in ARCHIVE.md: {source}")
        licenses = set()
        for item in data["license_registry"]:
            assert item["id"] not in licenses, (p, item["id"])
            licenses.add(item["id"])
            for field in ("evidence", "earned_by"):
                assert (root / item[field]).is_file(), (p, item[field])
        for node in data["obligation_graph"]["nodes"]:
            assert set(node["requires"] + node["pass_licenses"]) <= licenses, (p, node)
        for old in data.get("superseded_attempts", []):
            assert old["attempt"] != selected and (root / old["evidence"]).is_file(), (p, old)
            assert licenses.isdisjoint(old["withdrawn_licenses"]), (p, old)
    missing_core = ACTIVE_CORE - selections.keys()
    assert not missing_core, f"Missing active core proposals: {sorted(missing_core)}"
    print(f"[PASS] Active proposal manifests valid: {len(proposals)} proposals ({', '.join(sorted(selections))})")
    return selections


def compare_receipt(saved, replay, path: str) -> None:
    """Catch stale receipts and schema drift. Physics gates live in the verifiers."""
    if type(saved) is not type(replay):
        raise ValueError(f"Receipt type mismatch at {path}")
    if isinstance(saved, dict):
        if saved.keys() != replay.keys():
            raise ValueError(f"Receipt fields differ at {path}")
        for key in saved:
            compare_receipt(saved[key], replay[key], f"{path}.{key}")
    elif isinstance(saved, list):
        for i, (a, b) in enumerate(zip(saved, replay, strict=True)):
            compare_receipt(a, b, f"{path}[{i}]")
    elif isinstance(saved, float):
        floor = 0.0 if (path.endswith(("_s_inv", "_GeV4", ".ell", ".h_b", ".HLL_norm")) or
                        ".transfer." in path) else 1e-10
        if math.isfinite(saved) and math.isclose(saved, replay, rel_tol=1e-5, abs_tol=floor):
            return
        raise ValueError(f"Receipt mismatch at {path}: {saved} vs {replay}")
    elif saved != replay:
        raise ValueError(f"Receipt mismatch at {path}: {saved} vs {replay}")


def replay_oracles(selections: dict[str, str], jobs: int = 1) -> int:
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    selected_scripts: dict[str, Path] = {}
    for pdir in sorted(ROOT.glob("proposals/*")):
        if not (pdir / "proposal.yaml").is_file():
            continue
        pid = pdir.name.split("-")[0]
        attempt = pdir / "attempts" / selections[pid]
        verifiers = sorted(attempt.glob("verify_*.py"))
        assert len(verifiers) == 1, f"Expected 1 verifier in {attempt}, found {verifiers}"
        selected_scripts[pid] = verifiers[0]

    def replay(pid: str, fresh: dict[str, tuple[Path, str]] | None = None) -> tuple[str, tuple[Path, str]]:
        script = selected_scripts[pid]
        t0 = time.perf_counter()
        rel = script.relative_to(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            shutil.copytree(ROOT / "proposals", tree / "proposals",
                            ignore=shutil.ignore_patterns("__pycache__"))
            if fresh:
                for up_pid, (up_rel, up_text) in fresh.items():
                    if up_pid != pid:
                        (tree / up_rel).write_text(up_text, encoding="utf-8")
            path = tree / rel
            receipt = path.with_name("results.json")
            receipt.unlink()
            env = os.environ.copy()
            matching_dir = str(ROOT / "scripts" / "matching")
            env["PYTHONPATH"] = (
                f"{matching_dir}{os.pathsep}{env['PYTHONPATH']}"
                if env.get("PYTHONPATH")
                else matching_dir
            )
            proc = subprocess.run([sys.executable, str(path)], cwd=tmp, env=env, capture_output=True, text=True)
            if proc.returncode == 0:
                replayed_text = receipt.read_text(encoding="utf-8")
                compare_receipt(
                    json.loads(script.with_name("results.json").read_text(encoding="utf-8")),
                    json.loads(replayed_text),
                    str(rel),
                )
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {rel} (exit {proc.returncode}, {dt:.2f}s)")
            print(proc.stdout[-1200:])
            print(proc.stderr[-1200:])
            raise SystemExit(proc.returncode)
        print(f"[PASS] {rel} ({dt:.2f}s)")
        return pid, (rel.with_name("results.json"), replayed_text)

    # Stage 1: upstream roots (P309, P312, plus any independent new proposals).
    downstream_order = {"P286", "P315"}
    roots = [pid for pid in sorted(selected_scripts) if pid not in downstream_order]
    downstream = [pid for pid in sorted(selected_scripts) if pid in downstream_order]

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        fresh = dict(pool.map(lambda pid: replay(pid), roots))
    if downstream:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            down_res = dict(pool.map(lambda pid: replay(pid, fresh), downstream))
        fresh.update(down_res)

    print(f"[PASS] Python oracles covered {len(selected_scripts)}/{len(selections)} active proposals")
    return len(selected_scripts)


def build_proofs() -> None:
    formal = ROOT / "formal"
    lines = (formal / "Emergence.lean").read_text(encoding="utf-8").splitlines()
    modules = {f"Emergence.{f.stem}" for f in (formal / "Emergence").glob("*.lean")}
    assert modules, "No Lean modules found in formal/Emergence"
    for prefix in ("public import ", "import all "):
        listed = {line.removeprefix(prefix) for line in lines if line.startswith(prefix)}
        if missing := modules - listed:
            raise SystemExit(f"Modules missing {prefix.strip()}: {sorted(missing)}")
        if extra := listed - modules:
            raise SystemExit(f"Stale {prefix.strip()} entries: {sorted(extra)}")
    if not shutil.which("lake"):
        raise SystemExit("Full verification requires Lean's lake on PATH (install elan).")
    if not (formal / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib").is_dir():
        subprocess.run(["lake", "exe", "cache", "get"], cwd=formal, check=True)
    subprocess.run(["lake", "build"], cwd=formal, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify active Emergence manifests, Python oracles, and Lean proofs.")
    parser.add_argument("--quick", action="store_true", help="Check manifests, matching helpers, and archive index.")
    parser.add_argument("--jobs", type=int, default=1, help="Independent proposal replays in parallel.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not __debug__:
        parser.error("Python optimization disables verification assertions; run without -O or PYTHONOPTIMIZE.")
    check_matching_libs(ROOT)
    selections = check_proposals(ROOT)
    if not args.quick:
        replay_oracles(selections, args.jobs)
        build_proofs()


if __name__ == "__main__":
    main()
