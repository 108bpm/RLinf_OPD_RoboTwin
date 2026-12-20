# RoboTwin Easy 弱教师实验交接与自动发布

目标是检验独立闭环成功率较低的冻结教师，能否通过学生自己采样的去噪轨迹，提升初始更强的普通 π₀.₅。主要对照是**同一学生、相同更新预算、不同评分来源**。正式实验使用全部 50 个 Easy 任务。历史 33 任务只用于预先选型。

## 选型依据

此前《What makes a good teacher?》中，LIBERO-10 的学生起点 42.0%，教师 37.8%，学生峰值 56.6%。后续 LIBERO-40 中弱教师常在 10–20 步见峰，80 步可能回落。普通 P6 和先验 Z8 的曲线相似，部分同权重实验缺少同协议第 0 步。这里预先固定早期和末期，另设打乱信号和继续 SFT 对照。

[ModelScope 原始数据](https://www.modelscope.cn/models/re798love/RoboTwin_PI05/files) 中的 20261219 归档用于设计和验证。核对了 990 份 rollout，每个模型状态有 1,650 个固定种子与指令配对。P 指普通 SFT，V 指 AIM latent SFT，数字以千步计。M 为关闭先验，O 为实时 AIM。下表最后两列是两种模型在同一回合的独占成功数，并非 OPD 后的提升。

|模型|历史成功率|仅该模型成功|仅 P12 成功|
|---|---:|---:|---:|
|P12 学生|45.03%|0|0|
|V12-M|41.09%|161|226|
|P6|40.55%|160|234|
|V12-O|42.24%|159|205|
|P3|30.48%|115|355|
|V9-M|48.55%|227|169|

选 P12 是为了沿用普通学生、先验教师的方向，并保留同训练步数的 V12。V12-M 比 P12 低 3.94 个百分点，仍独占 161 个成功案例。P6 和 V12-M 只差 0.55 点，两者独占成功数也几乎相同。不能据此断言它们擅长相同状态。见 [逐任务配对](historical_pairs.csv)。V9-M 是历史强教师参考，不能单靠这一组推断教师强度的因果效应。

## 一次排队的矩阵

[queue.csv](queue.csv) 固定 8 组，共用训练种子 11。每组独立重置 P12 和优化器。训练 60 步，每 10 步保存一次，全部测评。中途不分析分数，不切换教师，不早停。

|组|冻结教师或目标|回答的问题|
|---|---|---|
|A 主实验|V12-M|同训练步、较弱的先验模型能否教强学生|
|B 匹配复现|P6|没有 AIM 训练经历的弱教师能否复现|
|C 先验开关|V12-O|与 A 共用权重，实时先验是否增加收益|
|D 大差距|P3|落后约 14.55 点时是否仍有早期收益|
|E 强教师参考|V9-M|较强教师是否更能维持后期收益|
|F 置乱|V12-M，打乱优势|A 的收益是否依赖评分与当前样本匹配|
|G 继续 SFT|原专家数据，无教师|同样更新 80 步能否获得相近提升|
|H 自蒸馏|冻结 P12|同权重评分和数值漂移对照|

## 协作者复制给 Agent 的启动指令

> 请在原 RoboTwin 训练服务器使用最新 main 的干净工作树，按本文件完成启动准备。自动定位上一轮 SFT 的完整 RUN_ROOT、RLinf 和 AIM 环境及模型路径，核查所有 5 份权重、数据、仿真资产、磁盘、内存、显存和 GitHub 推送权限。使用已分配的设备，在能覆盖整个实验的持久作业里运行下方命令。可在启动前排除环境故障。启动后只返回作业号、日志位置和预定结果分支。不要在中途根据指标决策、改变配置、人工跳过任务或要求确认。由脚本自行完成全部训练、全量测评、验收、分析和发布。

### 启动前准备

1. 沿用 [原 SFT 交接手册](../../README_RoboTwin.md) 中的 Linux、CUDA、Vulkan、RoboTwin 和 AIM 运行环境。使用当时的 RoboTwin 版本 dca9ec682688821c42944eacd7f5dd9bfb15396f。需要 GPU 支持 BF16。用绝对路径，保留原有环境变量覆盖。若目录不同，先在独立运行根目录按下表建立符号链接，避免改动原始文件。
2. 每张可见 GPU 同时运行一个独立作业，每个训练进程需要放下学生、冻结教师、反向传播和仿真，其中 C 还常驻 AIM。AdamW 的 FP32 主权重和动量在 CPU。按每个训练进程 80 GB 级显存、至少 96 GiB 主存做初始规划，实际峰值需在服务器核实。主存不足时启动前减少并发卡数。为 48 个模型和每组最新恢复状态另预留约 1.5 TB 持久空间。该入口不依赖 Ray。
3. 使用有 GitHub 分支写权限的协作者账号，配置 Git 姓名、邮箱和非交互 SSH 或 HTTPS 登录。不要把密钥写进命令、仓库或日志。启动脚本先做 Git dry-run。每轮固定一个全新 OPD_ID，重启用原 ID 和原代码。保持目录及软链接目标不变。

| RUN_ROOT 相对路径 | 必备内容 |
|---|---|
| pi05_baseline/checkpoints/global_step_{3000,6000,12000} | 每个目录下的 actor/model_state_dict/full_weights.pt |
| aim_latent_v1/pi05_aim_v/checkpoints/global_step_{9000,12000} | 同上，使用空间 latent 版 |
| inputs | 原 2,500 条专家 NPZ、manifest.json、selection.json、norm_stats.json |
| RoboTwin、rlinf-env、openpi-data、pi05/fp32 | 或设置 ROBOTWIN_PATH、RLINF_PYTHON、OPENPI_DATA_HOME、PI05_BASE |
| AIM、aim-env、aim-model、wan | 或设置 AIM_SOURCE、AIM_PYTHON、AIM_CHECKPOINT、WAN22_PRETRAINED_MODEL_PATH |

### 一次启动

在已分配的计算节点、仓库根目录执行。以下路径为示例，调度器已配置显卡时沿用其设置。长作业应在持久终端或批处理作业中运行。启动器在前台执行到完成。

```bash
export RUN_ROOT=/mnt/experiments/robotwin-pi05-v1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OPD_ID=easy50-seed11-v1
bash examples/embodiment/robotwin_opd/launch.sh
```

入口见 [launch.sh](../../examples/embodiment/robotwin_opd/launch.sh) 和 [experiment.yaml](../../examples/embodiment/robotwin_opd/experiment.yaml)。脚本在 `$RUN_ROOT/opd/$OPD_ID` 下写入 launch.log、各作业日志、protocol.json、逐步指标、检查点、逐任务结果和发布回执。若使用 HTTPS，启动前设置 `OPD_REMOTE=https://github.com/108bpm/RLinf_OPD_RoboTwin.git`。

## 运行协议

锁定场景后，程序先读取真实 SFT 样本，完成一次仿真动作、学生去噪 logprob 重算一致性检查、反向传播和在线 AIM 教师评分。预检不更新权重、不计入正式成绩。

- **场景** 使用 demo_clean、mplib、seen 指令、三视角和原任务步数上限。按任务从 105000 起递增，固定前 50 个可稳定初始化并取得观测的场景及指令，种子小于 200000。跳过仿真报告的 UnStableError。正式评测使用完全相同的实际种子与指令，禁止重置时隐式换种。此次不以专家轨迹成功作为入选条件，因此与旧版 33 任务专家筛选子集分开报告。某些稳定场景的专家可解性未经验证。
- **训练** 每组 60 次全参数更新。AdamW 学习率 2e-6，betas=(0.9,0.95)，weight decay 为 0，梯度裁剪 1.0。50 任务各 20 个完整动作块，每步 1,000 块，微批 1，动作块 32×14。每任务两条独立采样流各 10 块，早终止则重开，场景种子从 200000 以上派生。训练种子 11 决定固定随机计划。G 每任务抽 20 个专家样本，使用原 SFT 损失。
- **评分** 使用单独的 OpenPI 入口。学生用 flow-SDE 采样，教师对相同 chains 和 denoise_inds 重评分。优势为教师与旧学生逐元素 logprob 之差，损失为负的停止梯度优势与当前学生 logprob 乘积的均值。无奖励混入和优势归一化。F 在同任务两条独立采样流间交换整块优势。H 使用冻结的 P12。C 每块调用一次 AIM，输入当前图像和指令，25 步去噪。A、E、F 关闭先验，学生全程不使用 AIM。此处 AIM 没有接收学生候选动作，属于条件 OPD。
- **全量验收** 所有训练结束后，重测 P12、P6、P3、V12M、V12O、V9M 和 8×6 个训练检查点。共 54 个模型状态 × 50 任务 × 50 回合 = 135,000 条结果。每项必须包含精确配对的 50 个布尔结果。异常、缺行和额外种子均不能充当失败回合。全部通过后才汇总。
- **判据** 第 20 步为主要时间点，教师独立分数低于初始 P12，且学生第 20 步超过 P12，才按点估计判定弱教强。第 60 步检查保留情况。报告全部时间点、逐任务结果、相对 P12 新增和丢失的成功数，比较 A 与 B、C、F、G、H。单种子结论仅描述本次训练，不推断跨训练种子的稳定性。

## 自动上传与恢复

脚本从目标 GitHub 的 main 建立独立结果分支 `results/robotwin-opd-$OPD_ID`，提交到 `experiment_results/robotwin_opd/$OPD_ID/`。成功后检查远端 SHA，把链接写到 `published.json`。结果分支独立保留，不自动合并 main。上传白名单包含 README.md、protocol.json、training.csv（480 行）、scores.csv（54 行和各任务列）、episodes.csv（135,000 行）和 50 份 cases/*.json。权重、优化器、日志、缓存与本地路径留在训练服务器。OPD 结果不执行根目录旧 SFT 的模型发布流程。

子任务自动重试 3 次，训练从最近 10 步的完整主权重和 AdamW 状态恢复，随机数按步和场景重新初始化。评测每回合落盘，重跑跳过已有记录。Git 网络故障自动退避重试。机器断电或调度器回收需配置外部作业重排，重启命令相同。持续缺资产、权限不足或不可恢复的仿真异常会返回非零退出码，禁止发布部分结果。仅发布失败时可单独运行：

```bash
bash examples/embodiment/robotwin_opd/launch.sh --publish-only
```

本地回归测试使用模拟数据和临时 Git 仓库。正式的全量 GPU 训练、AIM 推理和 SAPIEN 场景验收在协作者机器上完成。
