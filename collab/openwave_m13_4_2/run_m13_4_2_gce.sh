#!/usr/bin/env bash
# Turnkey Spot A100 execution script for OpenWave M13.4.2 (Row 8 prospective fresh arm A_fast).
# Invoked strictly AFTER M13.4.2 pre-registration PR merges to openwave-labs/openwave:main.
# Requires BOTH explicit COMMIT_PIN (40-hex SHA) AND RELEASE_M13_4_2=YES.
# Never silently overwrites failed pre_exec or mismatched restored outputs; binds restored state to COMMIT_PIN.
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

WORK_DIR="${COLAB_WORK_DIR:-/content/work}"
OUT_ROOT="${COLAB_OUT_DIR:-/content/out}"
OUT_DIR="${OUT_ROOT}/m13_4_2_out"
DRIVE_REMOTE="${COLAB_DRIVE_REMOTE:-gdrive:emergence/m13_4_2}"
export COLAB_DRIVE_REMOTE="${DRIVE_REMOTE}"
COMMIT_PIN="${COMMIT_PIN:-}"
RELEASE_M13_4_2="${RELEASE_M13_4_2:-NO}"

if [ "${RELEASE_M13_4_2}" != "YES" ]; then
    echo "ERROR: Refusing registered A_fast execution without RELEASE_M13_4_2=YES (wait for pre-reg PR merge!)." >&2
    exit 2
fi
if [ -z "${COMMIT_PIN}" ] || ! echo "${COMMIT_PIN}" | grep -Eq '^[0-9a-f]{40}$'; then
    echo "ERROR: COMMIT_PIN must be set to the exact 40-hex pinned solver commit SHA." >&2
    exit 2
fi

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

if command -v rclone >/dev/null 2>&1 && [ -n "${DRIVE_REMOTE}" ]; then
    echo "=== [M13.4.2 GCE] Checking Drive for resumable outputs ==="
    rclone copy "${DRIVE_REMOTE}/m13_4_2_out" "${OUT_DIR}" --transfers 4 || true
fi

# Bind restored directory strictly to COMMIT_PIN (stop on mismatch, never mix commits!)
PIN_STAMP="${OUT_DIR}/.commit_pin"
if [ -f "${PIN_STAMP}" ]; then
    RESTORED_PIN="$(cat "${PIN_STAMP}" | tr -d '[:space:]')"
    if [ "${RESTORED_PIN}" != "${COMMIT_PIN}" ]; then
        echo "ERROR: Restored output pin (${RESTORED_PIN}) != requested COMMIT_PIN (${COMMIT_PIN}). Aborting without overwrite." >&2
        exit 3
    fi
else
    printf '%s\n' "${COMMIT_PIN}" > "${PIN_STAMP}"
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

check_pre_exec_json() {
    "${PY}" -c "
import pathlib, sys
import m13_4_2_replay as R
p = pathlib.Path(sys.argv[1])
if not p.is_file(): sys.exit(1)
errs = R.validate_pre_exec(R.strict_json_load_file(p))
if errs:
    print('pre_exec validation errors:', errs, file=sys.stderr)
    sys.exit(1)
" "$1"
}

check_existing_run_identity() {
    "${PY}" -c "
import pathlib, sys
import m13_4_2_replay as R
rk, p = sys.argv[1], pathlib.Path(sys.argv[2])
obj = R.strict_json_load_file(p)
res = R.validate_single_run(rk, obj)
bad_id = [r for r in res['g1_reasons'] if ('bad_header' in r or 'bad_instrument_' in r or 'bad_grid_' in r or 'bad_arm_' in r)]
if not res['valid_schema'] or bad_id:
    print(f'ERROR: existing {rk}.json failed identity/schema check: {res[\"g1_reasons\"]}', file=sys.stderr)
    sys.exit(1)
" "$1" "$2"
}

echo "=== [M13.4.2 GCE] Step 1: Replay fixtures & Primary pre_exec ==="
"${PY}" -u m13_4_2_replay.py --run-fixtures
if [ ! -f "${OUT_DIR}/pre_exec.json" ]; then
    "${PY}" -u m13_4_2_runner.py --mode pre_exec --out-dir "${OUT_DIR}" --e1040-dir entry_1040
    sync_to_drive
else
    echo "  [PRESERVE] Existing pre_exec.json found; not overwriting."
fi

if ! check_pre_exec_json "${OUT_DIR}/pre_exec.json"; then
    echo "WARNING: pre_exec.json failed preflight! Preserving artifact and routing honestly to P1 via replay." >&2
    "${PY}" -u m13_4_2_runner.py --mode receipt --out-dir "${OUT_DIR}" --commit-pin "${COMMIT_PIN}"
    "${PY}" -u m13_4_2_replay.py --data-dir "${OUT_DIR}" --receipt-json "${OUT_DIR}/m13_4_2_receipt.json" --write-summary "${OUT_DIR}/m13_4_2_summary.json"
    sync_to_drive
    exit 0
fi

echo "=== [M13.4.2 GCE] Step 2: Primary prospective A_fast runs (R1, R2, dt2) ==="
for rk in R1_A_fast R2_A_fast dt2_A_fast; do
    if [ -f "${OUT_DIR}/raw/${rk}.json" ]; then
        check_existing_run_identity "${rk}" "${OUT_DIR}/raw/${rk}.json"
        echo "  [RESUME PRESERVE] ${rk}.json exists and matches frozen identity; preserving (never regenerating)."
        continue
    fi
    "${PY}" -u m13_4_2_runner.py --mode run --run-key "${rk}" --allow-registered-runs --out-dir "${OUT_DIR}" --e1040-dir entry_1040
    sync_to_drive
done

echo "=== [M13.4.2 GCE] Step 3: Clean-Room Independent Spatial-Operator G6_A_fast ==="
if [ -f "${OUT_DIR}/raw/G6_A_fast.json" ] && [ -f "${OUT_DIR}/g6_audit.json" ]; then
    check_existing_run_identity "G6_A_fast" "${OUT_DIR}/raw/G6_A_fast.json"
    echo "  [RESUME PRESERVE] G6_A_fast.json & g6_audit.json exist and match frozen identity; preserving."
elif [ -f "${OUT_DIR}/raw/G6_A_fast.json" ] && [ ! -f "${OUT_DIR}/g6_audit.json" ]; then
    echo "ERROR: raw/G6_A_fast.json exists without g6_audit.json; refusing partial mismatch." >&2
    exit 3
else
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
