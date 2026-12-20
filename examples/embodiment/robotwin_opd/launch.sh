#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export REPO_PATH="$PWD"
: "${RUN_ROOT:?Set the original SFT RUN_ROOT}"
: "${CUDA_VISIBLE_DEVICES:?Set assigned GPU IDs}"
export RUN_ROOT="$(realpath "$RUN_ROOT")"
export OPD_ID="${OPD_ID:-easy50-seed11-v1}"
[[ "$OPD_ID" =~ ^[a-zA-Z0-9_-]+$ ]]
export OPD_ROOT="$RUN_ROOT/opd/$OPD_ID"
mkdir -p "$OPD_ROOT"
exec 8>"$OPD_ROOT/launch.lock"
flock -n 8
exec >>"$OPD_ROOT/launch.log" 2>&1
export ROBOTWIN_PATH="${ROBOTWIN_PATH:-$RUN_ROOT/RoboTwin}"
export ASSETS_PATH="$ROBOTWIN_PATH"
export EMBODIED_PATH="$PWD/examples/sft"
export ROBOTWIN_SFT_INPUTS="$RUN_ROOT/inputs"
export PYTHONPATH="$PWD:$ROBOTWIN_PATH:${PYTHONPATH:-}"
export PI05_BASE="${PI05_BASE:-$RUN_ROOT/pi05/fp32}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$RUN_ROOT/openpi-data}"
export AIM_SOURCE="${AIM_SOURCE:-$RUN_ROOT/AIM}"
export AIM_PYTHON="${AIM_PYTHON:-$RUN_ROOT/aim-env/bin/python}"
export AIM_CHECKPOINT="${AIM_CHECKPOINT:-$RUN_ROOT/aim-model/uni-checkpoints/checkpoint_step_4500}"
export WAN22_PRETRAINED_MODEL_PATH="${WAN22_PRETRAINED_MODEL_PATH:-$RUN_ROOT/wan}"
export AIM_STEPS=25 ROBOTWIN_RENDER_DEVICE=cuda:0 TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=11 PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false GIT_TERMINAL_PROMPT=0
export OPD_REMOTE="${OPD_REMOTE:-git@github.com:108bpm/RLinf_OPD_RoboTwin.git}"
export OPD_COMMIT="$(git rev-parse HEAD)"
python_bin="${RLINF_PYTHON:-$RUN_ROOT/rlinf-env/bin/python}"
export PATH="$(dirname "$python_bin"):$PATH"
dir=examples/embodiment/robotwin_opd
if [[ "${1:-}" != "--publish-only" ]]; then
    git var GIT_AUTHOR_IDENT
    git var GIT_COMMITTER_IDENT
    git push --dry-run "$OPD_REMOTE" "HEAD:refs/heads/results/robotwin-opd-$OPD_ID"
    "$python_bin" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
    "$python_bin" "$dir/run.py"
fi
exec "$python_bin" "$dir/publish.py"
