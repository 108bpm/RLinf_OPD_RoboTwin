# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Evaluate a Pi0.5 checkpoint on the full RoboTwin demo_clean task list."""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import yaml

from rlinf.models.embodiment.openpi import get_model


def load_policy(checkpoint: Path, mode: str) -> torch.nn.Module:
    """Reconstruct the SFT policy and require complete weights for either arm."""
    directory = Path(__file__).resolve().parents[2] / "examples/sft/config"
    with hydra.initialize_config_dir(config_dir=str(directory), version_base="1.1"):
        model = hydra.compose(config_name="robotwin_pi05_sft").actor.model
    model.model_path = str(checkpoint)
    model.openpi.aim_value_mode = "off" if mode == "baseline" else mode
    if not (checkpoint / "actor/model_state_dict/full_weights.pt").is_file():
        raise FileNotFoundError(checkpoint)
    return get_model(model, strict=True).to("cuda:0").eval()


@torch.inference_mode()
def episode(policy: torch.nn.Module, config: dict, seed: int) -> bool:
    """Use the same reset, prompt and action-noise sequence across policy modes."""
    from robotwin.envs.vector_env import VectorEnv

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = VectorEnv(config.copy(), n_envs=1, env_seeds=[seed], instruction_type="seen")
    try:
        slot = env.envs[0]
        slot.reset()
        if config["task_name"] == "open_laptop":
            slot.task.get_info()
        row = slot.get_obs()
        limit = config["step_lim"]
        for offset in range(0, limit, 32):
            wrists = np.stack((row["left_wrist_image"], row["right_wrist_image"]))
            obs = {
                "main_images": torch.from_numpy(np.stack([row["full_image"]])),
                "wrist_images": torch.from_numpy(wrists[None]),
                "extra_view_images": None,
                "states": torch.as_tensor(
                    np.asarray(row["state"], dtype=np.float32)[None]
                ),
                "task_descriptions": [str(row["instruction"])],
                "aim_seeds": np.asarray([seed * 10000 + offset]),
            }
            torch.manual_seed(seed * 10000 + offset)
            actions, _ = policy.predict_action_batch(
                obs, mode="eval", compute_values=False
            )
            if torch.is_tensor(actions):
                actions = actions.detach().float().cpu().numpy()
            if actions.shape != (1, 32, 14) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid RoboTwin actions {actions.shape}")
            result = slot.step(actions[0, : min(32, limit - offset)])
            if result["info"]["success"]:
                return True
            if result["terminated"][0] or result["truncated"][0]:
                break
            row = result["obs"]
        return False
    finally:
        env.env_thread_pool.shutdown()
        env.close(clear_cache=True)


def evaluate(args: argparse.Namespace, policy: Any) -> None:
    """Commit each completed episode independently for preemptible workers."""
    tasks = json.loads(args.protocol.read_text())["tasks"]
    clean = yaml.safe_load(Path("task_config/demo_clean.yml").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for name in sorted(tasks)[args.rank :: args.world_size]:
        spec = tasks[name]
        config = {
            **clean,
            "task_name": name,
            "step_lim": spec["limit"],
            "planner_backend": "mplib",
            "collect_data": False,
            "eval_video_log": False,
        }
        path = args.output / f"{name}.json"
        results = json.loads(path.read_text()) if path.exists() else {}
        for seed in spec["seeds"]:
            if str(seed) in results:
                continue
            results[str(seed)] = episode(policy, config, seed)
            partial = path.with_suffix(".tmp")
            partial.write_text(json.dumps(results))
            partial.replace(path)
            print(
                args.mode,
                args.checkpoint.name,
                name,
                len(results),
                sum(results.values()),
                flush=True,
            )


def main() -> None:
    """Run one task partition on the assigned GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("baseline", "online", "masked"), required=True
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not 0 <= args.rank < args.world_size:
        parser.error("Expected one visible GPU and a valid partition")
    policy = load_policy(args.checkpoint.resolve(), args.mode)
    args.output = args.output.resolve()
    args.protocol = args.protocol.resolve()
    os.chdir(os.environ["ROBOTWIN_PATH"])
    try:
        evaluate(args, policy)
    finally:
        if getattr(policy, "aim_client", None) is not None:
            policy.aim_client.close()


if __name__ == "__main__":
    main()
