#!/usr/bin/env bash
# Sync local q4x repository to 192.168.0.102:~/ai/qwen4/q4x and optionally build/test with CUDA.
# Usage:
#   ./scripts/sync-build-102.sh              # rsync + cargo build --release --features cuda
#   ./scripts/sync-build-102.sh --sync-only  # rsync only
#   ./scripts/sync-build-102.sh --test       # rsync + cargo test --workspace
#   ./scripts/sync-build-102.sh --crate q4x-server  # build a single package
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REMOTE_HOST="${Q4X_REMOTE_HOST:-192.168.0.102}"
REMOTE_DIR="${Q4X_REMOTE_DIR:-~/ai/qwen4/q4x}"

SYNC_ONLY=0
RUN_TEST=0
NO_CUDA=0
CRATE=""
EXTRA_CARGO_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sync-only)
            SYNC_ONLY=1
            shift
            ;;
        --test)
            RUN_TEST=1
            shift
            ;;
        --no-cuda)
            NO_CUDA=1
            shift
            ;;
        --crate|-p)
            CRATE="$2"
            shift 2
            ;;
        --)
            shift
            EXTRA_CARGO_ARGS+=("$@")
            break
            ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0
            ;;
        *)
            EXTRA_CARGO_ARGS+=("$1")
            shift
            ;;
    esac
done

echo "[sync-build-102] Ensuring remote directory ${REMOTE_HOST}:${REMOTE_DIR} ..."
ssh -o BatchMode=yes "${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}"

echo "[sync-build-102] Syncing ${ROOT_DIR} -> ${REMOTE_HOST}:${REMOTE_DIR} ..."
rsync -az \
    --exclude '/target/' \
    --exclude '/.git/' \
    --exclude '/.venv/' \
    --exclude '__pycache__/' \
    --exclude '*.fatbin' \
    --exclude '*.ptx' \
    --exclude '*.o' \
    --exclude '*.so' \
    "${ROOT_DIR}/" "${REMOTE_HOST}:${REMOTE_DIR}/"

if [[ "${SYNC_ONLY}" -eq 1 ]]; then
    echo "[sync-build-102] Sync complete (--sync-only)."
    exit 0
fi

CARGO_CMD="cargo"
if [[ "${RUN_TEST}" -eq 1 ]]; then
    CARGO_SUB="test"
else
    CARGO_SUB="build --release"
fi

PKG_FLAGS=""
if [[ -n "${CRATE}" ]]; then
    PKG_FLAGS="-p ${CRATE}"
else
    PKG_FLAGS="--workspace"
fi

FEAT_FLAGS=""
if [[ "${NO_CUDA}" -eq 0 ]]; then
    FEAT_FLAGS="--features cuda"
fi

EXTRA_STR=""
if [[ ${#EXTRA_CARGO_ARGS[@]} -gt 0 ]]; then
    printf -v EXTRA_STR '%q ' "${EXTRA_CARGO_ARGS[@]}"
fi

REMOTE_BUILD_CMD="export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"; cd ${REMOTE_DIR} && ${CARGO_CMD} ${CARGO_SUB} ${PKG_FLAGS} ${FEAT_FLAGS} ${EXTRA_STR}"
echo "[sync-build-102] Running on ${REMOTE_HOST}: ${REMOTE_BUILD_CMD}"
exec ssh -o BatchMode=yes "${REMOTE_HOST}" "bash -lc $(printf '%q' "${REMOTE_BUILD_CMD}")"
