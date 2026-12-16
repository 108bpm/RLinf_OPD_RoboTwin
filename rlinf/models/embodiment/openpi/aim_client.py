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


"""Persistent, isolated AIM inference shared by cache generation and evaluation."""

import json
import os
import select
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


class AimClient:
    """Own one AIM worker on the rollout GPU, independent of the policy RNG."""

    def __init__(self, device: torch.device) -> None:
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu = visible.split(",")[index] if visible else str(index)
        env = dict(
            os.environ, PYTHONPATH=os.environ["AIM_SOURCE"], CUDA_VISIBLE_DEVICES=gpu
        )
        command = [
            env["AIM_PYTHON"],
            "-u",
            str(Path(__file__).with_name("aim_worker.py")),
        ]
        self.worker = subprocess.Popen(
            command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self.rng = np.random.default_rng(42)

    def close(self) -> None:
        """Release the subprocess even if a request failed mid-inference."""
        self.worker.stdin.close()
        self.worker.stdout.close()
        try:
            self.worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()

    def predict(self, obs: dict, seeds: np.ndarray | None = None) -> torch.Tensor:
        """Compute future mask latents per current observation in environment order."""
        head = torch.as_tensor(obs["main_images"]).cpu().numpy()
        wrists = torch.as_tensor(obs["wrist_images"]).cpu().numpy()
        tasks = list(obs["task_descriptions"])
        batch = len(tasks)
        if (
            head.ndim != 4
            or head.shape[0] != batch
            or head.shape[-1] != 3
            or wrists.ndim != 5
            or wrists.shape[:2] != (batch, 2)
            or wrists.shape[-1] != 3
            or head.dtype != np.uint8
            or wrists.dtype != np.uint8
        ):
            raise ValueError(
                "AIM requires uint8 head and two wrist RGB views per instruction"
            )
        if seeds is None:
            seeds = obs.get("aim_seeds")
        if seeds is None:
            seeds = self.rng.integers(0, 2**32, size=batch)
        with tempfile.TemporaryDirectory(prefix="aim-") as directory:
            path = Path(directory) / "obs.npz"
            np.savez(
                path,
                primary=head,
                wrist=wrists[:, 0],
                right_wrist=wrists[:, 1],
                seed=seeds,
            )
            output = path.with_suffix(".npy")
            request = json.dumps(
                {"input": str(path), "output": str(output), "tasks": tasks}
            )
            try:
                self.worker.stdin.write(request + "\n")
                self.worker.stdin.flush()
                if not select.select([self.worker.stdout], [], [], 900)[0]:
                    raise TimeoutError("Timed out waiting for AIM values")
                response = self.worker.stdout.readline()
                if not response:
                    raise RuntimeError("AIM worker exited without returning V")
                if response.strip() != "ready":
                    raise RuntimeError("Unexpected AIM response")
                values = np.load(output, allow_pickle=False)
                if (
                    values.shape != (batch, 48, 1, 24, 20)
                    or values.dtype != np.float16
                    or not np.isfinite(values).all()
                ):
                    raise ValueError("Invalid AIM mask latents")
                return torch.from_numpy(values)
            except Exception:
                self.close()
                raise
