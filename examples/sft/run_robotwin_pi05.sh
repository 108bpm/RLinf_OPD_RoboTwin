#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export REPO_PATH="$PWD"
export RUN_ROOT="${RUN_ROOT:-$PWD/.venv/robotwin-pi05}"
mkdir -p "$RUN_ROOT"
export RUN_ROOT="$(realpath "$RUN_ROOT")"
exec 9>"$RUN_ROOT/launch.lock"
flock -n 9 || { echo "Another launch owns $RUN_ROOT" >&2; exit 1; }
exec > >(tee -a "$RUN_ROOT/queue.log") 2>&1

export ROBOTWIN_PATH="${ROBOTWIN_PATH:-$RUN_ROOT/RoboTwin}"
export ROBOTWIN_DATA="${ROBOTWIN_DATA:-$RUN_ROOT/downloads/dataset}"
export PI05_BASE="${PI05_BASE:-$RUN_ROOT/pi05/fp32}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$RUN_ROOT/openpi-data}"
export AIM_SOURCE="${AIM_SOURCE:-$RUN_ROOT/AIM}"
export AIM_PYTHON="${AIM_PYTHON:-$RUN_ROOT/aim-env/bin/python}"
export AIM_CHECKPOINT="${AIM_CHECKPOINT:-$RUN_ROOT/aim-model/uni-checkpoints/checkpoint_step_4500}"
export WAN22_PRETRAINED_MODEL_PATH="${WAN22_PRETRAINED_MODEL_PATH:-$RUN_ROOT/wan}"
export AIM_STEPS=25
export RAY_ADDRESS="${RAY_ADDRESS:-local}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export ROBOTWIN_RENDER_DEVICE=cuda:0
export RLINF_PYTHON="${RLINF_PYTHON:-$RUN_ROOT/rlinf-env/bin/python}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the GPU allocation}"
baseline_only=false
for arg in "$@"; do
    if [[ "$arg" == --baseline-only ]]; then baseline_only=true; fi
done

if [[ "${SKIP_SETUP:-0}" != 1 ]]; then
    command -v uv
    if [[ ! -f "$RUN_ROOT/rlinf-ready" ]]; then
        if [[ "$RLINF_PYTHON" == "$RUN_ROOT/rlinf-env/bin/python" ]]; then
            bash requirements/install.sh embodied --model openpi --env robotwin \
                --venv "$RUN_ROOT/rlinf-env" --no-root --no-flash-attn --no-apex
            uv pip install --python "$RLINF_PYTHON" h5py
        fi
        "$RLINF_PYTHON" -c 'import h5py, torch, openpi, sapien, mplib, ray, torchdata'
        touch "$RUN_ROOT/rlinf-ready"
    fi
    if [[ ! -d "$ROBOTWIN_PATH" ]]; then
        git clone -b RLinf_support https://github.com/RoboTwin-Platform/RoboTwin.git "$ROBOTWIN_PATH"
        git -C "$ROBOTWIN_PATH" checkout dca9ec682688821c42944eacd7f5dd9bfb15396f
    fi
    if [[ ! -f "$RUN_ROOT/assets-ready" ]]; then
        (
            cd "$ROBOTWIN_PATH"
            export PATH="$(dirname "$RLINF_PYTHON"):$PATH"
            bash script/_download_assets.sh
        )
        touch "$RUN_ROOT/assets-ready"
    fi
    if [[ "$PI05_BASE" == "$RUN_ROOT/pi05/fp32" ]]; then
        uvx --from huggingface_hub hf download samithva/pi05_true_base_starvla --include 'fp32/*' --local-dir "$RUN_ROOT/pi05"
    fi
    if [[ "$ROBOTWIN_DATA" == "$RUN_ROOT/downloads/dataset" ]]; then
        uvx --from huggingface_hub hf download TianxingChen/RoboTwin2.0 --repo-type dataset \
            --include 'dataset/*/aloha-agilex_clean_50.zip' --local-dir "$RUN_ROOT/downloads"
    fi
    if ! "$baseline_only"; then
        if [[ ! -d "$AIM_SOURCE" ]]; then
            git clone https://github.com/Agentic-Intelligence-Lab/AIM.git "$AIM_SOURCE"
            git -C "$AIM_SOURCE" checkout 3e6814b95f0b2f3f98a5eba3a0154cf98b17b045
        fi
        if [[ "$AIM_PYTHON" == "$RUN_ROOT/aim-env/bin/python" && ! -f "$RUN_ROOT/aim-ready" ]]; then
            if [[ ! -x "$AIM_PYTHON" ]]; then uv venv "$RUN_ROOT/aim-env" --python 3.11; fi
            uv pip install --python "$AIM_PYTHON" 'torch==2.6.0' 'torchvision==0.21.0' \
                'diffusers==0.35.2' 'transformers==4.55.4' 'accelerate<2' 'sympy==1.13.1' \
                safetensors easydict einops 'numpy<2' scipy pillow tqdm packaging pyyaml wandb \
                websockets msgpack matplotlib imageio imageio-ffmpeg toppra transforms3d \
                typing_extensions av sentencepiece -r "$AIM_SOURCE/requirements/lerobot.txt"
            uv pip install --python "$AIM_PYTHON" --no-deps 'lerobot==0.3.2'
            touch "$RUN_ROOT/aim-ready"
        fi
        if [[ "$AIM_CHECKPOINT" == "$RUN_ROOT/aim-model/uni-checkpoints/checkpoint_step_4500" ]]; then
            uvx --from huggingface_hub hf download AUTMOEN999/AIM --include 'uni-checkpoints/checkpoint_step_4500/transformer/*' \
                --local-dir "$RUN_ROOT/aim-model"
        fi
        if [[ "$WAN22_PRETRAINED_MODEL_PATH" == "$RUN_ROOT/wan" ]]; then
            uvx --from huggingface_hub hf download robbyant/lingbot-va-posttrain-robotwin --include 'vae/*' 'tokenizer/*' 'text_encoder/*' \
                --local-dir "$WAN22_PRETRAINED_MODEL_PATH"
        fi
    fi
fi

export PATH="$(dirname "$RLINF_PYTHON"):$PATH"
export PYTHONPATH="$REPO_PATH:$ROBOTWIN_PATH:${PYTHONPATH:-}"
"$RLINF_PYTHON" -c 'import os, torch
assert torch.cuda.device_count() == len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")), "Check GPU visibility"
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Check CUDA and BF16 support"
from openpi.models.tokenizer import PaligemmaTokenizer
PaligemmaTokenizer()'
exec "$RLINF_PYTHON" examples/sft/run_robotwin_pi05.py "$@"
