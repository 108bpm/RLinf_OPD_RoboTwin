#!/usr/bin/env bash

set -euo pipefail

opd_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
opd_repo_path="$(cd "${opd_script_dir}/../.." && pwd)"
opd_venv_path="${opd_repo_path}/.venv_opd"

if [[ ! -x "${opd_venv_path}/bin/python" ]]; then
    echo "Missing ${opd_venv_path}/bin/python; create the .venv_opd environment first." >&2
    exit 1
fi

source "${opd_venv_path}/bin/activate"

export RLINF_OPD_MODEL_DIR="${RLINF_OPD_MODEL_DIR:-${opd_repo_path}/model}"
export RLINF_OPD_ACTOR_ACCELERATORS="${RLINF_OPD_ACTOR_ACCELERATORS:-0-6}"
export RLINF_OPD_ENV_ACCELERATORS="${RLINF_OPD_ENV_ACCELERATORS:-0-6}"
export RLINF_OPD_ROLLOUT_ACCELERATORS="${RLINF_OPD_ROLLOUT_ACCELERATORS:-0-6}"
opd_config_name="${RLINF_OPD_CONFIG_NAME:-libero_spatial_opd_openvlaoft_7gpu}"

# /dev/shm is only 64 MiB on the target node. Use NCCL's network path and avoid
# CUDA allocator fragmentation at the measured 44.4-GiB actor peak.
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export NCCL_ALGO="${NCCL_ALGO:-Ring}"
export TORCH_NCCL_AVOID_RECORD_STREAMS="${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"
export USE_TF="${USE_TF:-0}"
export USE_FLAX="${USE_FLAX:-0}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
# Limit per-process glibc arenas so repeated 15-GiB checkpoint reconstruction
# cannot accumulate hundreds of GiB of unreleased allocator pages.
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-1}"
export RLINF_NODE_RANK="${RLINF_NODE_RANK:-0}"

cd "${opd_repo_path}"

echo "OPD 7-GPU placement: rollout=${RLINF_OPD_ROLLOUT_ACCELERATORS}, actor=${RLINF_OPD_ACTOR_ACCELERATORS}, env=${RLINF_OPD_ENV_ACCELERATORS}"
echo "Models: ${RLINF_OPD_MODEL_DIR}"

opd_started_ray=0
opd_ray_temp_dir=""

cleanup_opd_ray() {
    if [[ "${opd_started_ray}" -eq 1 ]]; then
        ray stop >/dev/null 2>&1 || true
    fi
    if [[ -n "${opd_ray_temp_dir}" && "${opd_ray_temp_dir}" == /tmp/rlinf-opd-ray.* ]]; then
        rm -rf -- "${opd_ray_temp_dir}"
    fi
}
trap cleanup_opd_ray EXIT

if ! ray status >/dev/null 2>&1; then
    opd_ray_temp_dir="$(mktemp -d /tmp/rlinf-opd-ray.XXXXXX)"
    opd_object_store_bytes="${RLINF_OPD_RAY_OBJECT_STORE_BYTES:-4294967296}"
    echo "Starting local Ray with an ${opd_object_store_bytes}-byte object store."
    ray start \
        --head \
        --port="${RLINF_OPD_RAY_PORT:-6379}" \
        --object-store-memory="${opd_object_store_bytes}" \
        --temp-dir="${opd_ray_temp_dir}"
    opd_started_ray=1
fi

bash examples/embodiment/run_embodiment.sh \
    "${opd_config_name}"
