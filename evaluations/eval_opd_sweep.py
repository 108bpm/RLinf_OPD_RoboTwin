# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluate an OPD checkpoint sweep while retaining LIBERO environment workers."""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch.multiprocessing as mp
from omegaconf import open_dict

from evaluations.summarize_opd_eval import collect_rows, write_summaries
from rlinf.config import validate_cfg
from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.scheduler import Cluster
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import print_metrics_table
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

mp.set_start_method("spawn", force=True)


@dataclass(frozen=True)
class EvalTarget:
    """One model state in an OPD evaluation sweep."""

    label: str
    model_path: Path
    checkpoint_path: Path | None = None


def _discover_targets() -> list[EvalTarget]:
    model_root = Path(os.environ.get("RLINF_OPD_MODEL_DIR", "./model")).resolve()
    checkpoint_root = Path(os.environ["RLINF_OPD_CHECKPOINT_ROOT"]).resolve()
    student_path = Path(
        os.environ.get(
            "RLINF_OPD_STUDENT_MODEL_PATH",
            model_root / "RLinf-OpenVLAOFT-LIBERO-130-Base-Lora",
        )
    ).resolve()
    teacher_path = Path(
        os.environ.get(
            "RLINF_OPD_TEACHER_MODEL_PATH",
            model_root / "RLinf-OpenVLAOFT-LIBERO-130",
        )
    ).resolve()

    targets = [EvalTarget("baseline", student_path)]
    checkpoint_dirs = sorted(
        checkpoint_root.glob("global_step_*"),
        key=lambda path: int(path.name.rsplit("_", 1)[-1]),
    )
    for checkpoint_dir in checkpoint_dirs:
        full_weights = checkpoint_dir / "actor/model_state_dict/full_weights.pt"
        if not full_weights.is_file() or full_weights.stat().st_size == 0:
            raise FileNotFoundError(f"Incomplete checkpoint: {full_weights}")
        targets.append(
            EvalTarget(checkpoint_dir.name, student_path, full_weights.resolve())
        )
    targets.append(EvalTarget("teacher", teacher_path))

    only_labels = {
        label.strip()
        for label in os.environ.get("RLINF_OPD_EVAL_ONLY", "").split(",")
        if label.strip()
    }
    if only_labels:
        targets = [target for target in targets if target.label in only_labels]
    if not targets:
        raise ValueError("No OPD evaluation targets were selected")
    for target in targets:
        if not target.model_path.exists():
            raise FileNotFoundError(f"Missing model path: {target.model_path}")
    return targets


def _json_metric(value: Any) -> float | int:
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, np.generic):
        value = value.item()
    return value


def _write_target_metrics(
    cfg,
    target: EvalTarget,
    target_dir: Path,
    metrics: dict[str, Any],
    elapsed_seconds: float,
) -> None:
    target_cfg = copy.deepcopy(cfg)
    with open_dict(target_cfg.runner):
        target_cfg.runner.ckpt_path = (
            str(target.checkpoint_path) if target.checkpoint_path else None
        )
    with open_dict(target_cfg.runner.logger):
        target_cfg.runner.logger.log_path = str(target_dir)
        target_cfg.runner.logger.experiment_name = target.label
    with open_dict(target_cfg.rollout.model):
        target_cfg.rollout.model.model_path = str(target.model_path)

    metric_logger = MetricLogger(target_cfg)
    metric_logger.log(step=0, data=metrics)
    metric_logger.finish()
    print_metrics_table(
        step=0,
        total_steps=1,
        start_time=time.time() - elapsed_seconds,
        metrics=metrics,
        log_path=str(target_dir),
    )

    result = {
        "label": target.label,
        "model_path": str(target.model_path),
        "checkpoint_path": str(target.checkpoint_path)
        if target.checkpoint_path
        else None,
        "elapsed_seconds": elapsed_seconds,
        "metrics": {key: _json_metric(value) for key, value in metrics.items()},
    }
    result_path = target_dir / "eval_metrics.json"
    with result_path.open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2, ensure_ascii=False)
        result_file.write("\n")


@hydra.main(
    version_base="1.1",
    config_path="libero",
    config_name="libero_spatial_opd_openvlaoft_eval",
)
def main(cfg) -> None:
    cfg.runner.task_type = "embodied_eval"
    cfg = validate_cfg(cfg)
    sweep_dir = Path(cfg.runner.logger.log_path).resolve()
    sweep_dir.mkdir(parents=True, exist_ok=True)
    targets = _discover_targets()

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)
    rollout_group = MultiStepRolloutWorker.create_group(cfg).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=component_placement.get_strategy("rollout"),
    )
    env_group = EnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=component_placement.get_strategy("env"),
    )
    runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout_group, env=env_group)
    runner.init_workers()

    for target_index, target in enumerate(targets):
        target_dir = sweep_dir / target.label
        completed_path = target_dir / "COMPLETED"
        if completed_path.is_file():
            print(f"Skipping completed target: {target.label}")
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        failed_path = target_dir / "FAILED"
        failed_path.unlink(missing_ok=True)
        print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] Starting {target.label}")

        try:
            rollout_group.load_eval_model(
                checkpoint_path=str(target.checkpoint_path)
                if target.checkpoint_path
                else None,
                model_path=str(target.model_path),
            ).wait()
            rollout_group.reset_eval_rng(seed=0).wait()
            start_time = time.time()
            eval_metrics = runner.evaluate()
            elapsed_seconds = time.time() - start_time
            metrics = {f"eval/{key}": value for key, value in eval_metrics.items()}
            runner.metric_logger.log(step=target_index, data=metrics)
            _write_target_metrics(
                cfg, target, target_dir, metrics, elapsed_seconds=elapsed_seconds
            )
            completed_path.touch()
            write_summaries(sweep_dir, collect_rows(sweep_dir))
            print(
                f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] "
                f"Completed {target.label} in {elapsed_seconds:.1f}s"
            )
        except BaseException:
            failed_path.touch()
            write_summaries(sweep_dir, collect_rows(sweep_dir))
            raise

    runner.metric_logger.finish()
    write_summaries(sweep_dir, collect_rows(sweep_dir))
    print(f"OPD sweep complete: {sweep_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
