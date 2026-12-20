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

"""Single GPU worker for the fixed RoboTwin OPD experiment."""

import os
import random
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluations.robotwin.eval_pi05_easy import load_policy
from examples.embodiment.robotwin_opd.run import (
    EVAL,
    SEED,
    STEPS,
    TEACHERS,
    TRAIN,
    WEIGHTS,
    cases,
    checkpoint,
    read,
    write,
)


def policy(root: Path, name: str) -> torch.nn.Module:
    """Strictly restore the correct model family."""
    mode = {"M": "masked", "O": "online"}.get(name[-1], "baseline")
    model = load_policy(checkpoint(root, name), mode)
    cfg = model.config
    if (cfg.action_chunk, cfg.action_env_dim, cfg.noise_method, cfg.joint_logprob) != (
        32,
        14,
        "flow_sde",
        False,
    ):
        raise ValueError("Unexpected flow-SDE settings")
    return model


def seed_all(seed: int) -> None:
    """Use independent, reproducible streams per simulator episode."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextmanager
def scene(task: str, limit: int, seed: int):
    """Use the pinned VectorEnv configuration without its silent seed substitution."""
    from robotwin.envs.vector_env import (
        VectorEnv,
        class_decorator,
        generate_episode_descriptions,
    )

    class ConfigOnly(VectorEnv):
        def _init_envs(self):
            pass

    seed_all(seed)
    config = yaml.safe_load(Path("task_config", EVAL["config"] + ".yml").read_text())
    config.update(
        task_name=task, step_lim=limit, planner_backend="mplib", collect_data=False
    )
    env = ConfigOnly(config, n_envs=1)
    sim = class_decorator(task)
    try:
        sim.setup_demo(now_ep_num=seed, seed=seed, **env.args)
        sim.step_lim = limit
        sim.run_steps = sim.reward_step = 0
        prompt = generate_episode_descriptions(task, [sim.get_info()], 1, seed)[0][
            "seen"
        ][0]
        sim.set_instruction(prompt)
        yield sim, prompt
    finally:
        env.env_thread_pool.shutdown()
        sim.close_env(clear_cache=True)


def observe(sim, prompt: str, noise: int) -> dict:
    """Pack the current camera views in the SFT order."""
    from robotwin.envs.vector_env import update_obs

    row = update_obs(sim.get_obs())
    wrists = np.stack([row["left_wrist_image"], row["right_wrist_image"]])
    return {
        "main_images": torch.tensor(np.stack([row["full_image"]])),
        "wrist_images": torch.tensor(wrists[None]),
        "extra_view_images": None,
        "states": torch.tensor(np.asarray(row["state"], dtype=np.float32)[None]),
        "task_descriptions": [prompt],
        "aim_seeds": np.asarray([noise]),
    }


def prepare(root: Path, task: str, limit: int) -> None:
    """Freeze the first 50 stable easy resets, without expert-success filtering."""
    from robotwin.envs.vector_env import UnStableError

    path = root / "cases" / f"{task}.json"
    plan = read(path) if path.exists() else {}
    for seed in range(EVAL["first_seed"], 200000):
        if len(plan) >= 50:
            break
        if str(seed) in plan:
            continue
        try:
            with scene(task, limit, seed) as (sim, prompt):
                observe(sim, prompt, seed)
        except UnStableError:
            continue
        plan[str(seed)] = prompt
        write(path, plan)
    cases(root, task)


@torch.no_grad()
def act(model, obs: dict, training: bool) -> tuple:
    """Sample one student chunk and retain its actual diffusion trajectory."""
    noise = int(obs["aim_seeds"][0])
    random.seed(noise)
    torch.manual_seed(noise)
    actions, info = model.predict_action_batch(
        obs, mode="train" if training else "eval", compute_values=False
    )
    if torch.is_tensor(actions):
        actions = actions.cpu().numpy()
    if actions.shape != (1, 32, 14) or not np.isfinite(actions).all():
        raise ValueError("Invalid Pi0.5 actions")
    return actions[0], info


@torch.no_grad()
def evaluate(root: Path, name: str, tasks: dict) -> None:
    """Persist every completed boolean outcome separately from simulator errors."""
    model = policy(root, name)
    try:
        for task, limit in sorted(tasks.items()):
            path = root / "easy" / name / f"{task}.json"
            results = read(path) if path.exists() else {}
            plan = cases(root, task)
            for key, expected in sorted(plan.items()):
                if key in results:
                    continue
                seed = int(key)
                with scene(task, limit, seed) as (sim, prompt):
                    if prompt != expected:
                        raise RuntimeError(f"Instruction mismatch {task} {seed}")
                    for offset in range(0, limit, 32):
                        obs = observe(sim, prompt, seed * 10000 + offset)
                        action, _ = act(model, obs, False)
                        _, done, truncated, info = sim.gen_sparse_reward_data(
                            action[: limit - offset]
                        )
                        if info["success"] or done[0] or truncated[0]:
                            break
                    results[key] = bool(info["success"])
                write(path, results)
            print(name, task, len(results), "complete")
    finally:
        if getattr(model, "aim_client", None) is not None:
            model.aim_client.close()


def collect(
    student, teacher, task: str, limit: int, step: int, stream: int, client
) -> list:
    """Gather ten full chunks, starting new scenes after early termination."""
    from robotwin.envs.vector_env import UnStableError

    samples = []
    start = 200000 + (step * 2 + stream) * 1000 + SEED * 1000000
    for seed in range(start, start + 1000):
        try:
            with scene(task, limit, seed) as (sim, prompt):
                for offset in range(0, limit - 31, 32):
                    obs = observe(sim, prompt, seed * 10000 + offset)
                    action, info = act(student, obs, True)
                    inputs = info["forward_inputs"]
                    old = info["prev_logprobs"].float()
                    with torch.no_grad():
                        latent = client.predict(obs) if client else None
                        score = teacher.default_forward(inputs, aim_value=latent)[
                            "logprobs"
                        ].float()
                        if score.shape != old.shape or tuple(old.shape) != (1, 32, 14):
                            raise ValueError("Unaligned teacher scores")
                        advantage = score - old
                    _, done, truncated, stats = sim.gen_sparse_reward_data(action)
                    samples.append((inputs, advantage))
                    if len(samples) == 10:
                        return samples
                    if stats["success"] or done[0] or truncated[0]:
                        break
        except UnStableError:
            continue
    raise RuntimeError(f"Unable to initialize {task}")


def expert_data():
    """Use the same frozen normalization and demonstration transforms as SFT."""
    import hydra
    from omegaconf import OmegaConf

    from rlinf.data.datasets.robotwin_aim import build_aim_loader
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    with hydra.initialize_config_dir(
        config_dir=os.environ["EMBODIED_PATH"] + "/config", version_base="1.1"
    ):
        cfg = hydra.compose(config_name="robotwin_pi05_sft")
    cfg.data.num_workers = 0
    model = cfg.actor.model
    config = get_openpi_config(
        model.openpi.config_name,
        model_path=model.model_path,
        data_kwargs=OmegaConf.to_container(model.openpi_data, resolve=True),
    )
    loader, _ = build_aim_loader(cfg, config, 0, 1)
    selection = read(Path(cfg.data.train_data_paths) / "selection.json")
    groups = defaultdict(list)
    for index, (_, _, episode) in enumerate(loader.dataset.samples):
        groups[selection[str(episode)]["task"]].append(index)
    return loader.dataset, groups


def update(student, teacher, arm: str, step: int, tasks: dict, client, expert) -> dict:
    """Accumulate one balanced update without any intermediate model selection."""
    from rlinf.data.datasets.robotwin_aim import _collate

    seed_all(SEED + step)
    rng = random.Random(SEED + step)
    stats = torch.zeros(3, device="cuda")
    for task, limit in sorted(tasks.items()):
        if arm == "G":
            dataset, groups = expert
            for i in rng.sample(groups[task], 20):
                loss = student.sft_forward(_collate([dataset[i]]))
                (loss / 1000).backward()
                stats[0] += loss.detach()
        else:
            rows = collect(student, teacher, task, limit, step, 0, client) + collect(
                student, teacher, task, limit, step, 1, client
            )
            pairing = list(range(20))
            if arm == "F":
                pairing = rng.sample(range(10, 20), 10) + rng.sample(range(10), 10)
            for i, (inputs, _) in enumerate(rows):
                adv = rows[pairing[i]][1]
                logp = student.default_forward(inputs)["logprobs"].float()
                loss = -(adv * logp).mean()
                (loss / 1000).backward()
                stats += torch.stack([loss.detach(), adv.mean(), adv.abs().mean()])
        print(arm, step, task, "accumulated")
    if not torch.isfinite(stats).all():
        raise ValueError("Nonfinite training signal")
    return dict(zip(["loss", "adv_mean", "adv_abs"], (stats / 1000).tolist()))


def train(root: Path, arm: str, tasks: dict) -> None:
    """Keep full-precision AdamW master parameters and moments on CPU."""
    from rlinf.models.embodiment.openpi.aim_client import AimClient

    directory = root / arm
    directory.mkdir(exist_ok=True)
    resume = directory / "resume.pt"
    saved = (
        torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if resume.exists()
        else None
    )
    start = saved["step"] if saved else 0
    if start == STEPS[-1]:
        return
    seed_all(SEED)
    student = policy(root, "P12")
    params = [p for p in student.parameters() if p.requires_grad]
    masters = [p.detach().to("cpu", dtype=torch.float32, copy=True) for p in params]
    optimizer = torch.optim.AdamW(
        masters, lr=TRAIN["lr"], betas=(0.9, 0.95), weight_decay=0, foreach=False
    )
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        with torch.no_grad():
            for p, m, x in zip(params, masters, saved["masters"], strict=True):
                m.copy_(x)
                p.copy_(m)
        del saved
    teacher = policy(root, TEACHERS[arm]).requires_grad_(False) if arm != "G" else None
    expert = expert_data() if arm == "G" else None
    client = AimClient(torch.device("cuda:0")) if arm == "C" else None
    try:
        for step in range(start + 1, STEPS[-1] + 1):
            student.zero_grad(set_to_none=True)
            metrics = update(student, teacher, arm, step, tasks, client, expert)
            for p, m in zip(params, masters, strict=True):
                m.grad = (
                    p.grad.detach().to("cpu", dtype=torch.float32)
                    if p.grad is not None
                    else None
                )
                p.grad = None
            metrics["grad_norm"] = float(
                torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for p, m in zip(params, masters, strict=True):
                    p.copy_(m)
            write(directory / f"step_{step}.json", metrics)
            if step in STEPS:
                weights = checkpoint(root, f"{arm}_{step}") / WEIGHTS
                weights.parent.mkdir(exist_ok=True, parents=True)
                tmp = weights.with_suffix(".tmp")
                torch.save(student.state_dict(), tmp)
                tmp.replace(weights)
                tmp = resume.with_suffix(".tmp")
                torch.save(
                    {
                        "step": step,
                        "optimizer": optimizer.state_dict(),
                        "masters": masters,
                    },
                    tmp,
                )
                tmp.replace(resume)
    finally:
        if client:
            client.close()


def smoke(root: Path, tasks: dict) -> None:
    """Verify real SFT transforms and diffusion replay before launching the arms."""
    from rlinf.data.datasets.robotwin_aim import _collate
    from rlinf.models.embodiment.openpi.aim_client import AimClient

    student = policy(root, "P12")
    dataset, groups = expert_data()
    task = sorted(tasks)[0]
    if set(groups) != set(tasks) or min(map(len, groups.values())) < 20:
        raise ValueError("Missing expert data")
    with torch.no_grad():
        loss = student.sft_forward(_collate([dataset[groups[task][0]]]))
        if not torch.isfinite(loss):
            raise ValueError("Invalid SFT loss")
    with scene(task, tasks[task], int(min(cases(root, task)))) as (sim, prompt):
        obs = observe(sim, prompt, SEED)
        action, info = act(student, obs, True)
        sim.gen_sparse_reward_data(action)
    inputs = info["forward_inputs"]
    score = student.default_forward(inputs)["logprobs"]
    torch.testing.assert_close(
        score.detach(), info["prev_logprobs"], atol=1e-3, rtol=1e-3
    )
    score.mean().backward()
    if not any(
        p.grad is not None and p.grad.abs().max().item() > 0
        for p in student.parameters()
    ):
        raise RuntimeError("Missing OPD gradients")
    student.zero_grad(set_to_none=True)
    teacher = policy(root, "V12O").requires_grad_(False)
    client = AimClient(torch.device("cuda:0"))
    try:
        with torch.no_grad():
            score = teacher.default_forward(inputs, aim_value=client.predict(obs))[
                "logprobs"
            ]
            if score.shape != (1, 32, 14) or not torch.isfinite(score).all():
                raise ValueError("Invalid AIM teacher scores")
    finally:
        client.close()


def main() -> None:
    """Dispatch one resumable work item."""
    phase, job = sys.argv[1:]
    root = Path(os.environ["OPD_ROOT"])
    tasks = read(root / "protocol.json")["tasks"]
    os.chdir(os.environ["ROBOTWIN_PATH"])
    if phase == "prepare":
        prepare(root, job, tasks[job])
    elif phase == "smoke":
        smoke(root, tasks)
    elif phase == "train":
        train(root, job, tasks)
    elif phase == "eval":
        evaluate(root, job, tasks)
    else:
        raise ValueError(phase)
    write(root / "done" / f"{phase}_{job}.json", {"ok": True})


if __name__ == "__main__":
    main()
