#!/usr/bin/env bash
# COLMAP SfM pipeline for a 3DGRUT scene captured with Intel RealSense D455.
#
# Produces sparse/0/{cameras,images,points3D}.bin under the scene directory,
# which is the layout expected by configs/apps/colmap_3dgut.yaml.
#
# Usage:
#   scripts/run_colmap.sh <scene_name>
#   scripts/run_colmap.sh <scene_name> --intrinsics fx,fy,cx,cy
#
# Examples:
#   scripts/run_colmap.sh kitchen
#   scripts/run_colmap.sh kitchen --intrinsics 638.5,638.5,638.0,360.0
#
# Environment overrides:
#   DATA_ROOT       Scene data root (default: ./data)
#   CAMERA_MODEL    COLMAP camera model (default: PINHOLE)
#   MATCHER         exhaustive | sequential (default: exhaustive)
#   THREADS         CPU threads for COLMAP (default: nproc)
#   USE_GPU         1 to enable SiftGPU / GPU matching (default: 1)

set -euo pipefail

usage() {
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

if [ $# -lt 1 ] || [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
fi

SCENE_NAME="$1"
shift

INTRINSICS=""
while [ $# -gt 0 ]; do
    case "$1" in
        --intrinsics)
            INTRINSICS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            ;;
    esac
done

DATA_ROOT="${DATA_ROOT:-./data}"
CAMERA_MODEL="${CAMERA_MODEL:-PINHOLE}"
MATCHER="${MATCHER:-exhaustive}"
THREADS="${THREADS:-$(nproc)}"
USE_GPU="${USE_GPU:-1}"

SCENE_DIR="${DATA_ROOT}/${SCENE_NAME}"
IMAGES_DIR="${SCENE_DIR}/images"
DATABASE_PATH="${SCENE_DIR}/database.db"
SPARSE_DIR="${SCENE_DIR}/sparse"

# Preconditions
if ! command -v colmap >/dev/null 2>&1; then
    echo "ERROR: 'colmap' is not on PATH. Install with: sudo apt install colmap" >&2
    exit 1
fi

if [ ! -d "${IMAGES_DIR}" ]; then
    echo "ERROR: images directory not found: ${IMAGES_DIR}" >&2
    echo "Expected layout: ${SCENE_DIR}/images/*.png" >&2
    exit 1
fi

IMG_COUNT=$(find "${IMAGES_DIR}" -maxdepth 1 -type f \
    \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) | wc -l)
if [ "${IMG_COUNT}" -lt 10 ]; then
    echo "ERROR: only ${IMG_COUNT} images found in ${IMAGES_DIR}." >&2
    echo "COLMAP needs at least ~10 frames with sufficient overlap." >&2
    exit 1
fi

echo "=========================================="
echo "COLMAP SfM pipeline"
echo "=========================================="
echo "  scene        : ${SCENE_NAME}"
echo "  scene_dir    : ${SCENE_DIR}"
echo "  images       : ${IMG_COUNT} frames"
echo "  camera_model : ${CAMERA_MODEL}"
echo "  matcher      : ${MATCHER}"
echo "  threads      : ${THREADS}"
echo "  use_gpu      : ${USE_GPU}"
echo "  intrinsics   : ${INTRINSICS:-<auto>}"
echo ""

# Refuse to silently reuse a stale database — the user should opt in explicitly.
if [ -f "${DATABASE_PATH}" ]; then
    echo "ERROR: ${DATABASE_PATH} already exists." >&2
    echo "Delete it to rerun from scratch, or move it aside to keep the previous run." >&2
    exit 1
fi

mkdir -p "${SPARSE_DIR}"

# Step 1: Feature extraction
# single_camera=1 is appropriate for a fixed-intrinsics RealSense capture.
echo "[1/3] Feature extraction..."
colmap feature_extractor \
    --database_path "${DATABASE_PATH}" \
    --image_path "${IMAGES_DIR}" \
    --ImageReader.camera_model "${CAMERA_MODEL}" \
    --ImageReader.single_camera 1 \
    --SiftExtraction.use_gpu "${USE_GPU}" \
    --SiftExtraction.num_threads "${THREADS}"

# Step 1b: If intrinsics were provided, overwrite the auto-detected camera params.
# RealSense D455 intrinsics are known and far more reliable than COLMAP's guess.
if [ -n "${INTRINSICS}" ]; then
    if ! command -v sqlite3 >/dev/null 2>&1; then
        echo "ERROR: sqlite3 not found, cannot inject intrinsics. Install with: sudo apt install sqlite3" >&2
        exit 1
    fi
    if [ "${CAMERA_MODEL}" != "PINHOLE" ]; then
        echo "ERROR: --intrinsics fx,fy,cx,cy is only valid with CAMERA_MODEL=PINHOLE (got ${CAMERA_MODEL})" >&2
        exit 1
    fi
    IFS=',' read -r FX FY CX CY <<< "${INTRINSICS}"
    if [ -z "${FX:-}" ] || [ -z "${FY:-}" ] || [ -z "${CX:-}" ] || [ -z "${CY:-}" ]; then
        echo "ERROR: --intrinsics expects 'fx,fy,cx,cy' (got '${INTRINSICS}')" >&2
        exit 1
    fi
    echo "  Injecting RealSense intrinsics: fx=${FX} fy=${FY} cx=${CX} cy=${CY}"
    # COLMAP stores params as a little-endian float64 blob in cameras.params.
    # We update via a Python one-liner so we don't depend on hex-encoding details.
    python3 - "${DATABASE_PATH}" "${FX}" "${FY}" "${CX}" "${CY}" <<'PY'
import sqlite3
import struct
import sys

db_path, fx, fy, cx, cy = sys.argv[1], *map(float, sys.argv[2:6])
params_blob = struct.pack("<4d", fx, fy, cx, cy)
con = sqlite3.connect(db_path)
cur = con.cursor()
cur.execute(
    "UPDATE cameras SET params = ?, prior_focal_length = 1 WHERE camera_id = 1",
    (params_blob,),
)
if cur.rowcount != 1:
    raise SystemExit(f"expected to update 1 camera row, updated {cur.rowcount}")
con.commit()
con.close()
PY
fi

# Step 2: Feature matching
echo "[2/3] Feature matching (${MATCHER})..."
case "${MATCHER}" in
    exhaustive)
        colmap exhaustive_matcher \
            --database_path "${DATABASE_PATH}" \
            --SiftMatching.use_gpu "${USE_GPU}" \
            --SiftMatching.num_threads "${THREADS}"
        ;;
    sequential)
        colmap sequential_matcher \
            --database_path "${DATABASE_PATH}" \
            --SiftMatching.use_gpu "${USE_GPU}" \
            --SiftMatching.num_threads "${THREADS}"
        ;;
    *)
        echo "ERROR: unknown MATCHER='${MATCHER}' (expected 'exhaustive' or 'sequential')" >&2
        exit 1
        ;;
esac

# Step 3: Sparse reconstruction
echo "[3/3] Sparse reconstruction (mapper)..."
colmap mapper \
    --database_path "${DATABASE_PATH}" \
    --image_path "${IMAGES_DIR}" \
    --output_path "${SPARSE_DIR}" \
    --Mapper.num_threads "${THREADS}"

# Verify mapper output
if [ ! -f "${SPARSE_DIR}/0/cameras.bin" ]; then
    echo "ERROR: mapper did not produce ${SPARSE_DIR}/0/cameras.bin" >&2
    echo "Common causes: insufficient overlap between frames, low texture, or motion blur." >&2
    exit 1
fi

REG_COUNT=$(colmap model_analyzer --path "${SPARSE_DIR}/0" 2>&1 \
    | awk -F': ' '/Registered images/ {print $2}' || true)

echo ""
echo "=========================================="
echo "COLMAP done"
echo "  output   : ${SPARSE_DIR}/0/"
echo "  registered images: ${REG_COUNT:-?} / ${IMG_COUNT}"
echo "=========================================="
echo ""
echo "Next: train 3DGRUT"
echo "  python train.py --config-name apps/colmap_3dgut.yaml \\"
echo "    path=${SCENE_DIR} out_dir=runs experiment_name=${SCENE_NAME}_3dgut \\"
echo "    dataset.downsample_factor=2"
