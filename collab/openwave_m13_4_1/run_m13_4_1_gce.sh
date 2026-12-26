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
OUT_DIR="${OUT_ROOT}/m13_4_1_v2_out"
DRIVE_REMOTE="${COLAB_DRIVE_REMOTE:-gdrive:emergence/m13_4_1_v2}"
COMMIT_PIN="${COMMIT_PIN:-UNPINNED}"

mkdir -p "${OUT_DIR}/raw"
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
    rclone copy "${DRIVE_REMOTE}/m13_4_1_v2_out" "${OUT_DIR}" --transfers 4 || true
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

echo "=== [M13.4.1 GCE] Step 1: Pre-exec unit checks, synthetic KK test & G6 static audit ==="
"${PY}" -u test_m13_4_1_kk_synth.py
"${PY}" -u m13_4b_replay.py --run-fixtures
"${PY}" -u test_m13_4b_observables.py
"${PY}" -u m13_4b_runner.py --mode pre_exec --out-dir "${OUT_DIR}" --e1040-dir entry_1040
"${PY}" -u m13_4b_g6_audit.py --mode write_audit --out-dir "${OUT_DIR}"
sync_to_drive

echo "=== [M13.4.1 GCE] Step 1b: Fast 20-step CFL & VRAM pre-check on R2_y (288x576x48) & R2 (360x720x24) ==="
"${PY}" -u - <<'PYEOF'
import pathlib, time
import cupy as cp
from m13_4b_seed import StaticCoreProfile, build_lattice_seed, F_CIGAR, M_CIGAR, KAPPA, NC
from m13_4b_gpu_engine import M134bGPUEngine
prof = StaticCoreProfile(pathlib.Path("entry_1040"))
d_close = 1.20 / F_CIGAR
specs = [(-0.5 * d_close, +0.25, +1), (+0.5 * d_close, -0.25, -1)]
for tag, nr, nz, ny in [("R2_y", 288, 576, 48), ("R2", 360, 720, 24)]:
    t0 = time.time()
    sd = build_lattice_seed(prof, nr, nz, ny, 31.5, specs, w_sign=-1.0)
    eng = M134bGPUEngine(nr, nz, ny, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"], KAPPA, F_CIGAR, M_CIGAR, NC)
    eng.load_state_from_cpu(sd["u"], sd["b"], sd["X"], sd["chi"], sd["a3_z"], sd["a3_y"], sd["Ustar"],
                            sd["vu"], sd["bt"], sd["xv"], sd["hv"])
    p0 = eng.project_gauss(eng.base, rtol=1e-10, use_warm=False)
    _, _, _, H0 = eng.compute_energy(eng.base)
    q_ref = max(float(p0["q_norm"]), 1e-30)
    dt_cig = 0.005 / F_CIGAR
    for s in range(20):
        eng.step_rkmk4(dt_cig, project=True, rtol=1e-6, atol_q=1e-11, q_ref_floor=1e-2*q_ref)
    _, _, _, H1 = eng.compute_energy(eng.base)
    free_gb, tot_gb = [b / 1e9 for b in cp.cuda.runtime.memGetInfo()]
    dH = abs(H1 - H0) / H0
    print(f"  [CFL OK] {tag} ({nr}x{nz}x{ny}): 20 steps in {time.time()-t0:.1f}s | dH/H0={dH:.3e} | VRAM used={tot_gb-free_gb:.2f}/{tot_gb:.1f} GB", flush=True)
    assert dH < 1e-3, f"CFL instability on {tag}: dH/H0={dH}"
    del eng
    cp.get_default_memory_pool().free_all_blocks()
PYEOF

echo "=== [M13.4.1 GCE] Step 2: Primary 10-run suite (hardest R1_A_far first, per-run Drive checkpointing) ==="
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
for rk in "${PRIMARY_KEYS[@]}"; do
    if [ -s "${OUT_DIR}/raw/${rk}.json" ]; then
        echo "  [RESUME SKIP] ${rk}.json already exists ($(stat -c%s "${OUT_DIR}/raw/${rk}.json") bytes)"
        continue
    fi
    "${PY}" -u m13_4b_runner.py --mode run --run-key "${rk}" --allow-registered-runs --out-dir "${OUT_DIR}" --e1040-dir entry_1040
    sync_to_drive
done

echo "=== [M13.4.1 GCE] Step 3: Independent G6 2-run suite (per-run Drive checkpointing) ==="
for gk in G6_A_close G6_C_rebound; do
    if [ -s "${OUT_DIR}/raw/${gk}.json" ]; then
        echo "  [RESUME SKIP] ${gk}.json already exists ($(stat -c%s "${OUT_DIR}/raw/${gk}.json") bytes)"
        continue
    fi
    "${PY}" -u m13_4b_g6_audit.py --mode run --run-key "${gk}" --allow-registered-runs --out-dir "${OUT_DIR}" --e1040-dir entry_1040
    sync_to_drive
done

echo "=== [M13.4.1 GCE] Step 4: Build receipt & run hardened standalone replay ==="
"${PY}" -u m13_4b_runner.py --mode receipt --out-dir "${OUT_DIR}" --commit-pin "${COMMIT_PIN}"
cp "${OUT_DIR}/m13_4b_receipt.json" "${OUT_DIR}/m13_4_1_receipt.json"
"${PY}" -u m13_4b_replay.py --data-dir "${OUT_DIR}" --receipt-json "${OUT_DIR}/m13_4b_receipt.json" --write-summary "${OUT_DIR}/m13_4_1_summary.json"
"${PY}" -u m13_4b_replay.py --data-dir "${OUT_DIR}" --receipt-json "${OUT_DIR}/m13_4b_receipt.json" --summary-json "${OUT_DIR}/m13_4_1_summary.json"
sync_to_drive

echo "=== [M13.4.1 GCE] COMPLETE ==="
ls -lh "${OUT_DIR}" "${OUT_DIR}/raw"
