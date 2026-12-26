#!/usr/bin/env bash
# Turnkey Spot A100/V100 execution script for OpenWave M13.4.1 (Row 8, 5D parent P282).
# Invoked strictly AFTER pre-registration PR #845 merged (9d38d133) and solver pinned on
# vantasnerdan/emergence branch collab/openwave-m13-4-1-p282.
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

WORK_DIR="${COLAB_WORK_DIR:-/content/work}"
OUT_ROOT="${COLAB_OUT_DIR:-/content/out}"
OUT_DIR="${OUT_ROOT}/m13_4_1_v3_out"
DRIVE_REMOTE="${COLAB_DRIVE_REMOTE:-gdrive:emergence/m13_4_1_v3}"
export COLAB_DRIVE_REMOTE="${DRIVE_REMOTE}"
COMMIT_PIN="${COMMIT_PIN:-UNPINNED}"
SKIP_PRECHECK="${SKIP_PRECHECK:-0}"

mkdir -p "${OUT_DIR}/raw" "${OUT_DIR}/ckpt"
cd "${WORK_DIR}"

sync_to_drive() {
    if command -v rclone >/dev/null 2>&1 && [ -n "${DRIVE_REMOTE}" ]; then
        echo "=== [M13.4.1 GCE] Syncing ${OUT_ROOT} -> ${DRIVE_REMOTE} ==="
        rclone copy "${OUT_ROOT}" "${DRIVE_REMOTE}" --transfers 4 --retries 3 || true
    fi
}
trap sync_to_drive EXIT

echo "=== [M13.4.1 GCE] Host, GPU & Pin Check (COMMIT_PIN=${COMMIT_PIN}) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 --version

# Pull any previously completed runs from Drive for seamless Spot preemption resume
if command -v rclone >/dev/null 2>&1; then
    echo "=== [M13.4.1 GCE] Checking Drive for resumable outputs ==="
    rclone copy "${DRIVE_REMOTE}/m13_4_1_v3_out" "${OUT_DIR}" --transfers 4 || true
fi

# Setup clean venv with numpy, scipy, and matching cupy wheel
if [ ! -x "${WORK_DIR}/.venv/bin/python" ]; then
    if ! python3 -m venv "${WORK_DIR}/.venv" 2>/dev/null; then
        rm -rf "${WORK_DIR}/.venv"
        sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip
        python3 -m venv "${WORK_DIR}/.venv"
    fi
    "${WORK_DIR}/.venv/bin/pip" install -q --upgrade pip
    CUDA_MAJ=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\..*/\1/p' | head -n 1 || true)
    if [ "${CUDA_MAJ}" = "11" ]; then
        CUPY_PKG="cupy-cuda11x"
    else
        CUPY_PKG="cupy-cuda12x"
    fi
    echo "Installing numpy scipy ${CUPY_PKG} (detected CUDA major=${CUDA_MAJ:-12})..."
    "${WORK_DIR}/.venv/bin/pip" install -q numpy scipy "${CUPY_PKG}" nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12
fi
PY="${WORK_DIR}/.venv/bin/python"
# Ensure pip-installed NVIDIA CUDA shared libs (nvrtc, cublas, cufft) are on LD_LIBRARY_PATH
NV_LIBS=$("${PY}" -c "import glob, site; sp=site.getsitepackages()[0]; print(':'.join(glob.glob(sp+'/nvidia/*/lib')))")
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
"${PY}" -c "import cupy as cp; m = cp.RawModule(code='extern \"C\" __global__ void k(double* x){x[0]+=1.0;}'); x = cp.ones(4, dtype=cp.float64); m.get_function('k')((1,),(1,),(x,)); print('CuPy+NVRTC OK:', cp.__version__, 'dev:', cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), 'x0=', float(x[0]))"

if [ "${SKIP_PRECHECK}" != "1" ]; then
    echo "=== [M13.4.1 GCE] Step 1: Pre-exec unit checks, synthetic KK test & G6 static audit ==="
    "${PY}" -u test_m13_4_1_kk_synth.py
    "${PY}" -u m13_4b_replay.py --run-fixtures
    "${PY}" -u test_m13_4b_observables.py
    "${PY}" -u m13_4b_runner.py --mode pre_exec --out-dir "${OUT_DIR}" --e1040-dir entry_1040
    "${PY}" -u m13_4b_g6_audit.py --mode write_audit --out-dir "${OUT_DIR}"
    sync_to_drive
fi

if [ -n "${PRIMARY_KEYS_OVERRIDE:-}" ]; then
    read -r -a PRIMARY_KEYS <<< "${PRIMARY_KEYS_OVERRIDE}"
else
    PRIMARY_KEYS=(
        R1_A_far
        R1_A_close
        R1_C_rebound
        R1_S_single
        R2_A_far
        R2_A_close
        R2_C_rebound
        R2_y_A_close
        dt2_A_close
        R3_A_close
    )
fi
echo "=== [M13.4.1 GCE] Step 2: Primary runs (${PRIMARY_KEYS[*]}) ==="
for rk in "${PRIMARY_KEYS[@]}"; do
    [ "${rk}" = "NONE" ] && continue
    if [ -s "${OUT_DIR}/raw/${rk}.json" ]; then
        echo "  [RESUME SKIP] ${rk}.json already exists ($(stat -c%s "${OUT_DIR}/raw/${rk}.json") bytes)"
        continue
    fi
    "${PY}" -u m13_4b_runner.py --mode run --run-key "${rk}" --allow-registered-runs --out-dir "${OUT_DIR}" --e1040-dir entry_1040
    sync_to_drive
done

if [ -n "${G6_KEYS_OVERRIDE:-}" ]; then
    read -r -a G6_KEYS <<< "${G6_KEYS_OVERRIDE}"
else
    G6_KEYS=(G6_A_close G6_C_rebound)
fi
echo "=== [M13.4.1 GCE] Step 3: Independent G6 runs (${G6_KEYS[*]}) ==="
for gk in "${G6_KEYS[@]}"; do
    [ "${gk}" = "NONE" ] && continue
    if [ -s "${OUT_DIR}/raw/${gk}.json" ]; then
        echo "  [RESUME SKIP] ${gk}.json already exists ($(stat -c%s "${OUT_DIR}/raw/${gk}.json") bytes)"
        continue
    fi
    "${PY}" -u m13_4b_g6_audit.py --mode run --run-key "${gk}" --allow-registered-runs --out-dir "${OUT_DIR}" --e1040-dir entry_1040
    sync_to_drive
done

if [ -z "${PRIMARY_KEYS_OVERRIDE:-}" ] && [ -z "${G6_KEYS_OVERRIDE:-}" ]; then
    echo "=== [M13.4.1 GCE] Step 4: Build receipt & run hardened standalone replay ==="
    "${PY}" -u m13_4b_runner.py --mode receipt --out-dir "${OUT_DIR}" --commit-pin "${COMMIT_PIN}"
    cp "${OUT_DIR}/m13_4b_receipt.json" "${OUT_DIR}/m13_4_1_receipt.json"
    "${PY}" -u m13_4b_replay.py --data-dir "${OUT_DIR}" --receipt-json "${OUT_DIR}/m13_4b_receipt.json" --write-summary "${OUT_DIR}/m13_4_1_summary.json"
    "${PY}" -u m13_4b_replay.py --data-dir "${OUT_DIR}" --receipt-json "${OUT_DIR}/m13_4b_receipt.json" --summary-json "${OUT_DIR}/m13_4_1_summary.json"
    sync_to_drive
fi

echo "=== [M13.4.1 GCE] COMPLETE ==="
ls -lh "${OUT_DIR}" "${OUT_DIR}/raw"
