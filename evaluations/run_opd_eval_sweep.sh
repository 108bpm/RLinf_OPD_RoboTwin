#!/usr/bin/env bash

set -euo pipefail

opd_eval_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
opd_eval_repo_path="$(cd "${opd_eval_script_dir}/.." && pwd)"
opd_eval_venv_path="${opd_eval_repo_path}/.venv_opd"

if [[ ! -x "${opd_eval_venv_path}/bin/python" ]]; then
    echo "Missing ${opd_eval_venv_path}/bin/python." >&2
    exit 1
fi

# The project-local activation hook extends PYTHONPATH without a default and
# detached tmux sessions may not inherit that variable.
export PYTHONPATH="${PYTHONPATH:-}"
source "${opd_eval_venv_path}/bin/activate"

opd_eval_egl_env="${RLINF_NVIDIA_EGL_ENV:-/private/nvidia-egl/570.172.08/env.sh}"
if [[ ! -f "${opd_eval_egl_env}" ]]; then
    echo "Missing NVIDIA EGL environment file: ${opd_eval_egl_env}" >&2
    exit 1
fi
# Ray captures this environment when it starts, so EGL must be configured first.
source "${opd_eval_egl_env}"

export EVALUATIONS_PATH="${opd_eval_script_dir}"
export REPO_PATH="${opd_eval_repo_path}"
export EMBODIED_PATH="${opd_eval_repo_path}/examples/embodiment"
export PYTHONPATH="${opd_eval_repo_path}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1

export RLINF_OPD_MODEL_DIR="${RLINF_OPD_MODEL_DIR:-${opd_eval_repo_path}/model}"
export RLINF_OPD_EVAL_ACCELERATORS="${RLINF_OPD_EVAL_ACCELERATORS:-0-6}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"
export USE_TF="${USE_TF:-0}"
export USE_FLAX="${USE_FLAX:-0}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-1}"
export RLINF_NODE_RANK="${RLINF_NODE_RANK:-0}"

opd_eval_train_name="20260731-14:41:47-libero_spatial_opd_openvlaoft_7gpu"
opd_eval_default_ckpt_root="${opd_eval_repo_path}/logs/${opd_eval_train_name}/libero_spatial_opd_openvlaoft_7gpu/checkpoints"
opd_eval_ckpt_root="${RLINF_OPD_CHECKPOINT_ROOT:-${opd_eval_default_ckpt_root}}"
opd_eval_student_path="${RLINF_OPD_STUDENT_MODEL_PATH:-${RLINF_OPD_MODEL_DIR}/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora}"
opd_eval_teacher_path="${RLINF_OPD_TEACHER_MODEL_PATH:-${RLINF_OPD_MODEL_DIR}/RLinf-OpenVLAOFT-LIBERO-130}"
opd_eval_num_envs="${RLINF_OPD_EVAL_NUM_ENVS:-126}"
opd_eval_max_steps="${RLINF_OPD_EVAL_MAX_STEPS:-960}"
opd_eval_config_name="${RLINF_OPD_EVAL_CONFIG_NAME:-libero_spatial_opd_openvlaoft_eval}"

if (( opd_eval_num_envs % 7 != 0 )); then
    echo "RLINF_OPD_EVAL_NUM_ENVS must be divisible by 7, got ${opd_eval_num_envs}." >&2
    exit 1
fi
if (( opd_eval_max_steps % 240 != 0 )); then
    echo "RLINF_OPD_EVAL_MAX_STEPS must be a multiple of 240, got ${opd_eval_max_steps}." >&2
    exit 1
fi
if (( opd_eval_num_envs * opd_eval_max_steps / 240 < 500 )); then
    echo "Evaluation provides fewer than 500 episode slots." >&2
    exit 1
fi

for opd_eval_required_path in \
    "${opd_eval_student_path}" \
    "${opd_eval_teacher_path}" \
    "${opd_eval_ckpt_root}"; do
    if [[ ! -e "${opd_eval_required_path}" ]]; then
        echo "Missing evaluation input: ${opd_eval_required_path}" >&2
        exit 1
    fi
done

opd_eval_timestamp="$(date +'%Y%m%d-%H%M%S')"
opd_eval_sweep_dir="${RLINF_OPD_EVAL_ROOT:-${opd_eval_repo_path}/logs/eval/opd_spatial_${opd_eval_timestamp}}"
mkdir -p "${opd_eval_sweep_dir}"

exec > >(tee -a "${opd_eval_sweep_dir}/sweep.log") 2>&1

echo "OPD evaluation root: ${opd_eval_sweep_dir}"
echo "Placement: ${RLINF_OPD_EVAL_ACCELERATORS}; envs=${opd_eval_num_envs}; horizon=${opd_eval_max_steps}"
echo "EGL root: ${NVIDIA_EGL_ROOT:-unknown}"
echo "Checkpoint root: ${opd_eval_ckpt_root}"

opd_eval_started_ray=0
opd_eval_ray_temp_dir=""

cleanup_opd_eval_ray() {
    if [[ "${opd_eval_started_ray}" -eq 1 ]]; then
        ray stop >/dev/null 2>&1 || true
    fi
    if [[ -n "${opd_eval_ray_temp_dir}" && "${opd_eval_ray_temp_dir}" == /tmp/rlinf-opd-eval-ray.* ]]; then
        rm -rf -- "${opd_eval_ray_temp_dir}"
    fi
}
trap cleanup_opd_eval_ray EXIT

if ! ray status >/dev/null 2>&1; then
    opd_eval_ray_temp_dir="$(mktemp -d /tmp/rlinf-opd-eval-ray.XXXXXX)"
    opd_eval_object_store_bytes="${RLINF_OPD_EVAL_RAY_OBJECT_STORE_BYTES:-4294967296}"
    ray start \
        --head \
        --port="${RLINF_OPD_EVAL_RAY_PORT:-6379}" \
        --object-store-memory="${opd_eval_object_store_bytes}" \
        --temp-dir="${opd_eval_ray_temp_dir}" \
        --include-dashboard=false
    opd_eval_started_ray=1
fi

# The retained-worker driver avoids rebuilding 126 LIBERO simulators for every
# checkpoint. Keep the legacy one-process-per-target path as a diagnostic
# fallback; a sweep already running with this variable unset is unaffected.
if [[ "${RLINF_OPD_EVAL_IN_PROCESS:-0}" == "1" ]]; then
    export RLINF_OPD_CHECKPOINT_ROOT="${opd_eval_ckpt_root}"
    opd_eval_sweep_cmd=(
        python "${opd_eval_script_dir}/eval_opd_sweep.py"
        --config-path "${opd_eval_script_dir}/libero/"
        --config-name "${opd_eval_config_name}"
        "runner.logger.log_path=${opd_eval_sweep_dir}"
        "rollout.model.model_path=${opd_eval_student_path}"
        "env.eval.total_num_envs=${opd_eval_num_envs}"
        "env.eval.max_steps_per_rollout_epoch=${opd_eval_max_steps}"
    )
    printf 'Command:'
    printf ' %q' "${opd_eval_sweep_cmd[@]}"
    printf '\n'
    "${opd_eval_sweep_cmd[@]}" 2>&1 | tee "${opd_eval_sweep_dir}/in_process.log"
    exit "${PIPESTATUS[0]}"
fi

opd_eval_labels=(baseline teacher)
opd_eval_model_paths=("${opd_eval_student_path}" "${opd_eval_teacher_path}")
opd_eval_checkpoint_paths=(null null)

while IFS= read -r opd_eval_checkpoint_dir; do
    opd_eval_label="$(basename "${opd_eval_checkpoint_dir}")"
    opd_eval_full_weights="${opd_eval_checkpoint_dir}/actor/model_state_dict/full_weights.pt"
    if [[ ! -s "${opd_eval_full_weights}" ]]; then
        echo "Incomplete checkpoint (missing full_weights.pt): ${opd_eval_checkpoint_dir}" >&2
        exit 1
    fi
    opd_eval_labels+=("${opd_eval_label}")
    opd_eval_model_paths+=("${opd_eval_student_path}")
    opd_eval_checkpoint_paths+=("${opd_eval_full_weights}")
done < <(find "${opd_eval_ckpt_root}" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' -print | sort -V)

if (( ${#opd_eval_labels[@]} <= 2 )); then
    echo "No global_step_* checkpoints found under ${opd_eval_ckpt_root}." >&2
    exit 1
fi

opd_eval_only="${RLINF_OPD_EVAL_ONLY:-}"
for opd_eval_index in "${!opd_eval_labels[@]}"; do
    opd_eval_label="${opd_eval_labels[opd_eval_index]}"
    if [[ -n "${opd_eval_only}" && ",${opd_eval_only}," != *",${opd_eval_label},"* ]]; then
        continue
    fi

    opd_eval_target_dir="${opd_eval_sweep_dir}/${opd_eval_label}"
    if [[ -f "${opd_eval_target_dir}/COMPLETED" ]]; then
        echo "Skipping completed target: ${opd_eval_label}"
        continue
    fi
    mkdir -p "${opd_eval_target_dir}"
    rm -f -- "${opd_eval_target_dir}/FAILED"

    opd_eval_model_path="${opd_eval_model_paths[opd_eval_index]}"
    opd_eval_checkpoint_path="${opd_eval_checkpoint_paths[opd_eval_index]}"
    echo "[$(date --iso-8601=seconds)] Starting ${opd_eval_label}"

    opd_eval_cmd=(
        python "${opd_eval_script_dir}/eval_embodied_agent.py"
        --config-path "${opd_eval_script_dir}/libero/"
        --config-name "${opd_eval_config_name}"
        "runner.logger.log_path=${opd_eval_target_dir}"
        "runner.logger.experiment_name=${opd_eval_label}"
        "runner.ckpt_path=${opd_eval_checkpoint_path}"
        "rollout.model.model_path=${opd_eval_model_path}"
        "env.eval.total_num_envs=${opd_eval_num_envs}"
        "env.eval.max_steps_per_rollout_epoch=${opd_eval_max_steps}"
    )
    printf 'Command:'
    printf ' %q' "${opd_eval_cmd[@]}"
    printf '\n'

    if "${opd_eval_cmd[@]}" 2>&1 | tee "${opd_eval_target_dir}/run.log"; then
        touch "${opd_eval_target_dir}/COMPLETED"
        echo "[$(date --iso-8601=seconds)] Completed ${opd_eval_label}"
    else
        opd_eval_status="${PIPESTATUS[0]}"
        touch "${opd_eval_target_dir}/FAILED"
        python "${opd_eval_script_dir}/summarize_opd_eval.py" "${opd_eval_sweep_dir}" || true
        echo "Evaluation failed for ${opd_eval_label} (exit ${opd_eval_status})." >&2
        exit "${opd_eval_status}"
    fi
    python "${opd_eval_script_dir}/summarize_opd_eval.py" "${opd_eval_sweep_dir}"
done

python "${opd_eval_script_dir}/summarize_opd_eval.py" "${opd_eval_sweep_dir}"
echo "All requested OPD evaluations completed: ${opd_eval_sweep_dir}/summary.csv"
