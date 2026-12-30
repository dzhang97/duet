#!/usr/bin/env bash
# Launch the standalone RTX 3070 Ti (sm_86) KV15 disaggregated prefill worker daemon.
#
# Environment overrides (or pass any gl-prefill-worker flags directly on the CLI):
#   MODEL_PATH      Path to Muse-Glimmer-1.5-30B-NVFP4.gguf
#   LISTEN_ADDR     Bind address:port (default: 0.0.0.0:19000)
#   IDLE_RELEASE_S  Idle seconds before releasing CUDA context to 0 MiB VRAM (default: 20)
#   MIN_FREE_MB     Minimum free VRAM MiB required to accept a job (default: 2560)
#   GEMM_MODE       auto | fp32 | fp16-tiled (default: auto)
#   CUDA_LIB_DIR    CUDA shared library directory (auto-detected if unset)
#   WORKER_BIN      Path to gl-prefill-worker binary (auto-detected if unset)
#
# Usage examples:
#   ./scripts/start_prefill_worker.sh
#   ./scripts/start_prefill_worker.sh --listen 0.0.0.0:19080 --idle-release-s 15
#   ./scripts/start_prefill_worker.sh --build --model /path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-}"
LISTEN_ADDR="${LISTEN_ADDR:-0.0.0.0:19000}"
IDLE_RELEASE_S="${IDLE_RELEASE_S:-20}"
MIN_FREE_MB="${MIN_FREE_MB:-2560}"
GEMM_MODE="${GEMM_MODE:-auto}"
CUDA_LIB_DIR="${CUDA_LIB_DIR:-}"
WORKER_BIN="${WORKER_BIN:-}"

DO_BUILD=0
EXTRA_ARGS=()
USER_SET_MODEL=0
USER_SET_LISTEN=0
USER_SET_IDLE=0
USER_SET_MIN_FREE=0
USER_SET_GEMM=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build)
            DO_BUILD=1
            shift
            ;;
        --model)
            USER_SET_MODEL=1
            EXTRA_ARGS+=("$1" "${2:?missing argument for --model}")
            shift 2
            ;;
        --listen)
            USER_SET_LISTEN=1
            EXTRA_ARGS+=("$1" "${2:?missing argument for --listen}")
            shift 2
            ;;
        --idle-release-s)
            USER_SET_IDLE=1
            EXTRA_ARGS+=("$1" "${2:?missing argument for --idle-release-s}")
            shift 2
            ;;
        --min-free-mb)
            USER_SET_MIN_FREE=1
            EXTRA_ARGS+=("$1" "${2:?missing argument for --min-free-mb}")
            shift 2
            ;;
        --gemm-mode)
            USER_SET_GEMM=1
            EXTRA_ARGS+=("$1" "${2:?missing argument for --gemm-mode}")
            shift 2
            ;;
        -h|--help)
            sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
            echo ""
            echo "Additional script flag:"
            echo "  --build         Build build/gl-prefill-worker via CMake before starting"
            echo ""
            echo "All other flags are forwarded directly to gl-prefill-worker."
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# Auto-detect CUDA lib64 directory for libcublas / libcudart
if [[ -z "${CUDA_LIB_DIR}" ]]; then
    for cand in /opt/cuda/lib64 /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu; do
        if [[ -d "${cand}" ]] && compgen -G "${cand}/libcublas.so*" >/dev/null 2>&1; then
            CUDA_LIB_DIR="${cand}"
            break
        fi
    done
fi

if [[ -n "${CUDA_LIB_DIR}" ]]; then
    export LD_LIBRARY_PATH="${CUDA_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# Locate or build gl-prefill-worker binary
if [[ -z "${WORKER_BIN}" ]]; then
    if [[ -x "${REPO_ROOT}/build/gl-prefill-worker" ]]; then
        WORKER_BIN="${REPO_ROOT}/build/gl-prefill-worker"
    elif [[ -x "${REPO_ROOT}/build-worker/gl-prefill-worker" ]]; then
        WORKER_BIN="${REPO_ROOT}/build-worker/gl-prefill-worker"
    else
        WORKER_BIN="${REPO_ROOT}/build/gl-prefill-worker"
    fi
fi

if [[ "${DO_BUILD}" -eq 1 || ! -x "${WORKER_BIN}" ]]; then
    echo "[start_prefill_worker] Building gl-prefill-worker (sm_86)..."
    NVCC_BIN="$(command -v nvcc || true)"
    if [[ -z "${NVCC_BIN}" && -x /opt/cuda/bin/nvcc ]]; then
        NVCC_BIN="/opt/cuda/bin/nvcc"
    elif [[ -z "${NVCC_BIN}" && -x /usr/local/cuda/bin/nvcc ]]; then
        NVCC_BIN="/usr/local/cuda/bin/nvcc"
    fi
    if [[ -z "${NVCC_BIN}" ]]; then
        echo "error: nvcc not found in PATH, /opt/cuda/bin, or /usr/local/cuda/bin" >&2
        exit 1
    fi
    CMAKE_ARGS=(-B "${REPO_ROOT}/build" -S "${REPO_ROOT}" -DDUET_WORKER_ONLY=ON "-DCMAKE_CUDA_COMPILER=${NVCC_BIN}")
    if command -v g++-15 >/dev/null 2>&1; then
        CMAKE_ARGS+=("-DCMAKE_CUDA_HOST_COMPILER=$(command -v g++-15)")
    elif command -v g++-14 >/dev/null 2>&1; then
        CMAKE_ARGS+=("-DCMAKE_CUDA_HOST_COMPILER=$(command -v g++-14)")
    fi
    cmake "${CMAKE_ARGS[@]}"
    cmake --build "${REPO_ROOT}/build" --target gl-prefill-worker -j
    WORKER_BIN="${REPO_ROOT}/build/gl-prefill-worker"
fi

# Auto-detect GGUF model path if not explicitly provided
if [[ "${USER_SET_MODEL}" -eq 0 && -z "${MODEL_PATH}" ]]; then
    for cand in \
        "${HOME}/Documents/Muse-Glimmer-1.5-30B-NVFP4.gguf" \
        "${REPO_ROOT}/Muse-Glimmer-1.5-30B-NVFP4.gguf" \
        "${HOME}/models/Muse-Glimmer-1.5-30B-NVFP4.gguf"; do
        if [[ -f "${cand}" ]]; then
            MODEL_PATH="${cand}"
            break
        fi
    done
fi

CMD=("${WORKER_BIN}")
if [[ "${USER_SET_MODEL}" -eq 0 ]]; then
    if [[ -z "${MODEL_PATH}" || ! -f "${MODEL_PATH}" ]]; then
        echo "error: GGUF model not found. Pass --model /path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf or set MODEL_PATH." >&2
        exit 1
    fi
    CMD+=(--model "${MODEL_PATH}")
fi
if [[ "${USER_SET_LISTEN}" -eq 0 ]]; then
    CMD+=(--listen "${LISTEN_ADDR}")
fi
if [[ "${USER_SET_IDLE}" -eq 0 ]]; then
    CMD+=(--idle-release-s "${IDLE_RELEASE_S}")
fi
if [[ "${USER_SET_MIN_FREE}" -eq 0 ]]; then
    CMD+=(--min-free-mb "${MIN_FREE_MB}")
fi
if [[ "${USER_SET_GEMM}" -eq 0 ]]; then
    CMD+=(--gemm-mode "${GEMM_MODE}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[start_prefill_worker] Launching: ${CMD[*]}"
exec "${CMD[@]}"
