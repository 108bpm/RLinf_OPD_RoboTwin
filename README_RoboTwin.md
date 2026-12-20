# RoboTwin 2.0 交接手册 · π₀.₅ 普通 SFT 与 AIM V 对照实验

本轮弱教强实验请直接使用 [OPD 单次启动与自动上传指南](docs/robotwin_opd/README.md)。

训练与测评完成后，请按 [提交指南](提交.md) 发布模型和详细结果。

## 给协作者

在包含本文件的仓库根目录打开 agent，复制下面整段。实验在协作者分配的机器上运行。已有计算队列时，先在调度器中申请资源，再在分配的计算节点执行。

> 请阅读并执行 README_RoboTwin.md。先检查机器、调度器和持久化空间，自行选择可用 GPU、环境路径和 micro-batch。完成安装、下载、预检和排队，优先完成普通 SFT 及全部 10 个检查点的 easy 测评，再用相同专家轨迹自行生成 AIM V 缓存，训练带 V 的 π₀.₅，逐检查点完成 online 和 masked 两种 easy 测评。持续监控直到通过文末验收。遇到环境、依赖、显存、下载、渲染或代码问题，请查日志、修复、复测、从完整断点继续，记录修复和进度。遇到权限、资源配额或必须改变实验协议的问题再询问我。保留完整检查点、逐回合结果、运行配置和汇总表。请先报告普通组结果，再报告三组结果。

## 一键启动

需要 Linux、Bash、Git、uv、flock、unzip、可用的 NVIDIA CUDA 工具链、支持 BF16 的 GPU，以及 SAPIEN 所需的 NVIDIA Vulkan 图形驱动。检查 `nvidia-smi`、`nvcc --version`、`vulkaninfo --summary`、`df -h`、`df -i`、`/dev/shm` 和作业时限。容器需开放图形能力。建议先按 20 份完整模型、优化器分片、数据与缓存预留 TB 级持久化空间，用首次保存实测修正估算。

在仓库根目录运行。下面给出单机 4 卡示例，调度器已设置 `CUDA_VISIBLE_DEVICES` 时沿用它。把 `RUN_ROOT` 换成可写的持久化绝对路径，路径避开空格和逗号。中断后用原目录和同一训练卡数重跑。

```bash
export RUN_ROOT=/mnt/experiments/robotwin-pi05-v1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
bash examples/sft/run_robotwin_pi05.sh --micro-batch 1 --cache-batch 2
```

启动器在前台串行运行各阶段。用集群作业、tmux 或持久终端托管。先看 `$RUN_ROOT/queue.log`，用 `tail -F "$RUN_ROOT/queue.log"` 跟踪。单独抢跑普通组可在命令后加 `--baseline-only`，完成后去掉该参数重跑即可接续。AIM 下载或安装受阻时也按此处理。两组都从同一份 π₀.₅ 基座开始。

## 固定实验协议

| 项目 | 两组共用设置 |
| --- | --- |
| 训练数据 | RoboTwin 2.0 官方 50 个任务，每任务 50 条 ALOHA AgileX clean 专家轨迹，共 2,500 条 |
| 输入 | 头部、左腕、右腕 RGB，14 维状态，专家指令 `seen[0]` |
| 训练 | 全量 SFT，seed 42，global batch 128，action chunk 和 horizon 均为 32 |
| 优化 | AdamW，峰值学习率 2.5e-5，预热 1,000 步，余弦衰减，训练 30,000 个优化步 |
| 保存 | 3,000、6,000、9,000、12,000、15,000、18,000、21,000、24,000、27,000、30,000 |
| 测评 | 仅 easy（`demo_clean`），每个任务 50 回合，任务上限取 `task_config/_eval_step_limit.yml` |

训练配置见 [robotwin_pi05_sft.yaml](examples/sft/config/robotwin_pi05_sft.yaml)。在同一台机器启动一个训练入口，RLinf/Ray 负责 FSDP。卡数 × 每卡 micro-batch × 梯度累积次数 = 128。默认每卡 1，4 卡时累积 32 次，8 卡时累积 16 次。可用卡数无法整除 128 时选择可整除的子集。两组沿用同一分配、micro-batch、数据顺序和归一化统计。独立设置的 `--cache-batch` 只控制 AIM 推理批量。

1. **普通组** 使用 `aim_value_mode=off`。训练完成后先测完全部 10 个检查点。
2. **带 V 组** 使用冻结的 AIM 对相同专家数据逐帧推理，缓存完成后启用 `aim_value_mode=train`。每个检查点先后覆盖两种模式。**online** 在每个动作块开始前将当前三相机画面和任务指令发给 AIM，实时计算 V。**masked** 加载同一份带 V 权重，绕过 V 编码器和全部 V 残差，只执行 VLA。训练阶段默认按样本以 0.3 概率屏蔽 V。

## 环境和数据来源

[启动脚本](examples/sft/run_robotwin_pi05.sh) 先在独立目录安装环境并下载资产，再调用 [运行队列](examples/sft/run_robotwin_pi05.py)。默认目录均位于 `RUN_ROOT`。已有安装时，在启动前导出下表相应的绝对路径。全部准备好后可设置 `SKIP_SETUP=1` 离线重启，仍会检查 CUDA 和 tokenizer。

| 变量 | 内容 |
| --- | --- |
| `RLINF_PYTHON` | RLinf + OpenPI + RoboTwin 的 Python，默认由 `requirements/install.sh embodied --model openpi --env robotwin` 安装 |
| `ROBOTWIN_PATH` | [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) 的 RLinf_support 源码根目录，版本 `dca9ec682688821c42944eacd7f5dd9bfb15396f`，包含 assets 和 task_config |
| `ROBOTWIN_DATA` | [TianxingChen/RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) 的 dataset 目录，保留 `<task>/aloha-agilex_clean_50.zip`。50 个压缩包约 23.8 GB |
| `PI05_BASE` | [samithva/pi05_true_base_starvla](https://huggingface.co/samithva/pi05_true_base_starvla) 的 `fp32/` 目录，内含 model.safetensors |
| `OPENPI_DATA_HOME` | 包含 `big_vision/paligemma_tokenizer.model` 的 OpenPI 缓存目录 |
| `AIM_SOURCE`、`AIM_PYTHON` | [AIM](https://github.com/Agentic-Intelligence-Lab/AIM) 源码 `3e6814b95f0b2f3f98a5eba3a0154cf98b17b045` 和单独的 Python 环境 |
| `AIM_CHECKPOINT` | [AUTMOEN999/AIM](https://huggingface.co/AUTMOEN999/AIM) 的 `uni-checkpoints/checkpoint_step_4500`，内含 transformer |
| `WAN22_PRETRAINED_MODEL_PATH` | [Wan 冻结组件](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) 的父目录，包含 vae、tokenizer 和 text_encoder |

[数据准备](examples/sft/prepare_robotwin_aim_v.py) 从 HDF5 读取每个有后继动作的时刻 t，用接下来 32 个关节目标作标签，末尾重复最后姿态补齐。两组共享 `inputs/selection.json`、`manifest.json`、逐轨迹 NPZ 和 `norm_stats.json`。[缓存脚本](examples/sft/cache_robotwin_aim_v.py) 和在线测评共用 [AIM 推理](rlinf/models/embodiment/openpi/aim_worker.py)。每次仅输入当前观测和指令，25 步去噪后取 AIM 的 mask 分支输出，跳过 VAE 解码。固定的 RoboTwin 配置生成两个 latent 时间片，去掉当前片后，保留一个未来片。每个观测对应的 V 形状为 `[48, 1, 24, 20]`（通道、时间、高、宽），上方左右为双腕，下方为主相机。每个未来片编码多个视频帧，和 32 步动作块没有逐帧对应关系。

[V 适配器](rlinf/models/embodiment/openpi/aim_value.py) 将每个 2×2 空间块投影为一个 256 维 token，加入可学习位置编码，共 120 个 token。π₀.₅ 的视觉和语言前缀作为查询，V token 提供键和值。四头交叉注意力的输出通过零初始化的可学习门控加回有效前缀。两种测评都使用 [Pi0.5 推理入口](rlinf/models/embodiment/openpi/openpi_action_model.py)。

**从旧版升级** 可沿用原 RUN_ROOT 中的普通组、专家数据和评测协议。队列将新版带 V 实验放在 `aim_latent_v1/`，自动重新缓存并从基座训练。旧标量缓存、带 V 检查点和测评结果均不兼容。缓存位于 `aim_latent_v1/cache/`，按轨迹存储 FP16 NPY，校验轨迹编号和帧号，按需内存映射读取。每个观测约 45 KiB，50 万个观测约 21.5 GiB。更换数据、预处理、AIM 权重或去噪参数时要使用新的运行目录。

## Agent 运行和故障恢复

- **启动前** 记录代码提交、GPU 型号与分配、驱动、CUDA、Python 和依赖版本。确认只使用获分配的 GPU，Ray 看到的卡数与分配一致。运行 `python -m pytest -q tests/unit_tests/test_robotwin_aim_v.py`。检查基座参数映射、三相机顺序、动作范围、首批 loss 有限、首个检查点可严格加载。用独立目录做短程冒烟测试，正式结果只计完整协议。
- **部署差异** 可自行修复 Python 包、GPU 架构、Torch/CUDA、NumPy ABI、Vulkan ICD、SAPIEN、MPLib 和资产路径。AIM 和 OpenPI 分开安装。新架构不支持默认 Torch 时，在兼容的独立环境验证后导出对应 Python 路径。确认每个渲染进程和策略落在其分配的同一张物理卡。
- **训练中断** 检查 `pi05_baseline/checkpoints/` 和 `aim_latent_v1/pi05_aim_v/checkpoints/`。队列检查完整权重、DCP 元数据、data.pt、rng.pt，从连续的最后完整步恢复。保留原始分片。部分写入或文件损坏时先隔离和核查，避免复用受影响的缓存或测评。遇到 OOM，优先降低 micro-batch、数据加载并发或 AIM cache batch，保持全局 batch 和正式实验条件。恢复训练时沿用原卡数与 micro-batch。
- **运行监控** 检查作业状态、最新 step、日志时间、磁盘和显存。下载失败时续传并校验压缩包。检查点之间出现缺口时先找回缺失文件。若 AIM 无响应、返回非有限值或帧错位，修复后续跑。禁止静默填零或把失败的在线推理记为 masked 结果。
- **仿真故障** [全任务评测器](evaluations/robotwin/eval_pi05_easy.py) 按任务分卡，逐回合原子保存。所有组共享 `protocol.json` 的请求种子 `101 + 100 × i`，i 为 0 到 49，使用 seen 指令。检查仿真重置日志，记录不稳定场景触发的实际换种；如发生替换，核对三组实际场景配对后再汇总。个别任务异常时保留日志、修复并重跑缺失项。仿真崩溃、超时或缺失回合不能按失败计分。逐项记录修复，涉及实验定义的修改先取得负责人确认。

## 验收和交付

| 检查点来源 | 结果表 | 检查点数 | easy 回合数 |
| --- | --- | ---: | ---: |
| 普通 SFT | `easy/baseline.csv` | 10 | 25,000 |
| 带 V SFT，实时 AIM | `aim_latent_v1/easy/online.csv` | 10 | 25,000 |
| 同一批带 V 权重，仅 VLA | `aim_latent_v1/easy/masked.csv` | 复用 10 | 25,000 |

共 20 个独立检查点、30 次全套评测、75,000 个有效回合。每份 CSV 应有 10 行，包含 step、mean_success 和 50 个任务的成功率，范围为 0 到 1。逐回合结果在各组 CSV 所属实验目录下的 `easy/<mode>/global_step_<step>/<task>.json`，每个文件应有 50 个不同种子及布尔结果。队列只在所有任务填齐后写该步的汇总。

普通组完成即交付第一张表。最终提供三张表、三个模式各自最佳步与末步、同一步 online−masked 和 masked−baseline 的成功率差（百分点）、运行目录、配置版本、异常和修复记录。只在目标机器保留模型、专家数据、缓存、日志和实验结果。
