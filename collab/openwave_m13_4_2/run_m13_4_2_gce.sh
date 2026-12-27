#!/usr/bin/env bash
# Turnkey Spot A100 execution script for OpenWave M13.4.2 (Row 8 prospective fresh arm A_fast).
# Invoked strictly AFTER M13.4.2 pre-registration PR merges to openwave-labs/openwave:main.
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

WORK_DIR="${COLAB_WORK_DIR:-/content/work}"
OUT_ROOT="${COLAB_OUT_DIR:-/content/out}"
OUT_DIR="${OUT_ROOT}/m13_4_2_out"
DRIVE_REMOTE="${COLAB_DRIVE_REMOTE:-gdrive:emergence/m13_4_2}"
export COLAB_DRIVE_REMOTE="${DRIVE_REMOTE}"
COMMIT_PIN="${COMMIT_PIN:-UNPINNED}"

mkdir -p "${OUT_DIR}/raw" "${OUT_DIR}/ckpt"
cd "${WORK_DIR}"

sync_to_drive() {
    if command -v rclone >/dev/null 2>&1 && [ -n "${DRIVE_REMOTE}" ]; then
        echo "=== [M13.4.2 GCE] Syncing ${OUT_ROOT} -> ${DRIVE_REMOTE} ==="
        rclone copy "${OUT_ROOT}" "${DRIVE_REMOTE}" --transfers 4 --retries 3 || true
    fi
}
trap sync_to_drive EXIT

echo "=== [M13.4.2 GCE] Host, GPU & Pin Check (COMMIT_PIN=${COMMIT_PIN}) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 --version

if command -v rclone >/dev/null 2>&1; then
    echo "=== [M13.4.2 GCE] Checking Drive for resumable outputs ==="
    rclone copy "${DRIVE_REMOTE}/m13_4_2_out" "${OUT_DIR}" --transfers 4 || true
fi

if [ ! -x "${WORK_DIR}/.venv/bin/python" ]; then
    if ! python3 -m venv "${WORK_DIR}/.venv" 2>/dev/null; then
        rm -rf "${WORK_DIR}/.venv"
        sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip
        python3 -m venv "${WORK_DIR}/.venv"
    fi
    "${WORK_DIR}/.venv/bin/pip" install -q --upgrade pip
    "${WORK_DIR}/.venv/bin/pip" install -q numpy scipy cupy-cuda12x nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12
fi
PY="${WORK_DIR}/.venv/bin/python"
NV_LIBS=$("${PY}" -c "import glob, site; sp=site.getsitepackages()[0]; print(':'.join(glob.glob(sp+'/nvidia/*/lib')))")
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

echo "=== [M13.4.2 GCE] Step 1: Replay fixtures & Primary pre_exec ==="
"${PY}" -u m13_4_2_replay.py --run-fixtures
if [ ! -s "${OUT_DIR}/pre_exec.json" ]; then
    "${PY}" -u m13_4_2_runner.py --mode pre_exec --out-dir "${OUT_DIR}" --e1040-dir entry_1040
    sync_to_drive
fi

echo "=== [M13.4.2 GCE] Step 2: Primary prospective A_fast runs (R1, R2, dt2) ==="
for rk in R1_A_fast R2_A_fast dt2_A_fast; do
    if [ -s "${OUT_DIR}/raw/${rk}.json" ]; then
        echo "  [RESUME SKIP] ${rk}.json already exists"
        continue
    fi
    "${PY}" -u m13_4_2_runner.py --mode run --run-key "${rk}" --allow-registered-runs --out-dir "${OUT_DIR}" --e1040-dir entry_1040
    sync_to_drive
done

echo "=== [M13.4.2 GCE] Step 3: Clean-Room Independent Spatial-Operator G6_A_fast ==="
if [ ! -s "${OUT_DIR}/raw/G6_A_fast.json" ]; then
    "${PY}" -u m13_4_2_g6_indep.py --mode run --arm A_fast --grid 288 576 24 --R 31.5 --T 10.0 --dt 0.0025 \
        --run-key G6_A_fast --rung G6 --kk --with-unit-test --bvp-dir entry_1040 \
        --out "${OUT_DIR}" --allow-registered-runs
    sync_to_drive
fi

echo "=== [M13.4.2 GCE] Step 4: Build receipt & run hardened standalone replay ==="
"${PY}" -u m13_4_2_runner.py --mode receipt --out-dir "${OUT_DIR}" --commit-pin "${COMMIT_PIN}"
"${PY}" -u m13_4_2_replay.py --data-dir "${OUT_DIR}" --receipt-json "${OUT_DIR}/m13_4_2_receipt.json" --write-summary "${OUT_DIR}/m13_4_2_summary.json"
"${PY}" -u m13_4_2_replay.py --data-dir "${OUT_DIR}" --receipt-json "${OUT_DIR}/m13_4_2_receipt.json" --summary-json "${OUT_DIR}/m13_4_2_summary.json"
sync_to_drive
echo "=== [M13.4.2 GCE] COMPLETE ==="
ls -lh "${OUT_DIR}" "${OUT_DIR}/raw"
