#!/usr/bin/env bash
# Extend the immutable 0001 suite with a B=2 pair in each filling.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
sed '/^    exch_specs = \[$/a\
        ("pair_B2_N64", Phi_64_B2, 64, 24, 3, "exch_1", +1),\
        ("pair_B2_N80", Phi_80_B2, 80, 24, 3, "exch_1", +1),\
        ("pair_B2_alt_N80", Phi_80_B2, 80, 24, 3, "altfill", +1),
' ../0001/run_p284_gpu.py > "$temp/suite.py"
grep -q pair_B2_alt_N80 "$temp/suite.py"
"${PYTHON:-python3}" "$temp/suite.py" --out "$temp/out.json"
cp "$temp/out.json" "${1:-exchange_replay.json}"
