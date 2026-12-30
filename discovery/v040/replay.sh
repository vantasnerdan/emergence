#!/usr/bin/env bash
# Opt-in. Run on the compute host from a checkout with the discovery dependencies.
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
py="$dir/../../.venv/bin/python"
mode=${1:-score}
[[ $mode == score || $mode == search ]] || { echo 'usage: bash replay.sh [score|search]' >&2; exit 2; }
out=$(mktemp -d)
echo "Run directory $out"
cd "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
export LD_LIBRARY_PATH="$(printf '%s:' "$HOME"/work/m13_2/.venv/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH:-}"
export CUDA_PATH="$HOME/work/m13_2/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime"
export PYTHONDONTWRITEBYTECODE=1
mkdir data
"$py" "$dir/p303.py"
"$py" "$dir/p304_arms.py" data
"$py" "$dir/p304_spectrum.py" data > p304_gpu.json
"$py" "$dir/p305.py"
"$py" "$dir/p306_strip.py"
for spec in p303_bulk:0 p303_pair:5 p303_difference:8 p304_arms:20 p304_spectrum:30 p305:40 p306_strip:60; do
    "$py" "$dir/partition.py" "${spec%:*}" "${spec#*:}"
done
if [[ $mode == search ]]; then
    touch fit/closed
    workers=${WORKERS:-9}
    for budget in 24 168; do
        jobs=()
        for ((i=0;i<workers;i++)); do
            "$py" "$dir/search.py" fit "$i" "$workers" "$budget" > "worker-$budget-$i.log" 2>&1 &
            jobs+=("$!")
        done
        for pid in "${jobs[@]}"; do wait "$pid"; done
    done
    "$py" "$dir/select_laws.py"
    sha256sum frozen.json > selection.sha256
else
    cp "$dir/frozen.json" .
    echo '65dfd26ec134d19605a869eba090e1723d9cac432c15bdd5420dd5dc483e4e28  frozen.json' > selection.sha256
fi
sha256sum -c selection.sha256
"$py" "$dir/score.py" frozen.json "$(cut -d' ' -f1 selection.sha256)" > scores.json
"$py" "$dir/p303_controls.py" > p303_checks.json
"$py" "$dir/p305.py" audit > p305_audit.json
"$py" "$dir/p304_dynamics.py" data > p304_dynamics.json
"$py" "$dir/p306_thermal_generate.py" thermal develop
"$py" "$dir/p306_thermal.py" thermal
sha256sum thermal/frozen.json > thermal.sha256
"$py" "$dir/p306_thermal_generate.py" thermal holdout
sha256sum -c thermal.sha256
"$py" "$dir/p306_thermal_score.py" thermal
cp thermal/p306_thermal.json .
"$py" "$dir/audit_design.py" > design.json
if [[ $mode == score ]]; then
    "$py" "$dir/results.py" . > results.md
    cmp "$dir/results.md" results.md
    for f in scores design p303_checks p304_gpu p304_dynamics p305_audit p306_thermal; do
        cmp "$dir/$f.json" "$f.json"
    done
fi
echo "Finished in $out"
