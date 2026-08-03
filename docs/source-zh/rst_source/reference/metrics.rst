训练指标
========

使用本页准确解读终端 ``Metric Table`` 和 TensorBoard 标量。RLinf 通过
:doc:`MetricLogger <../guides/logger>` 记录 ``train/``、``rollout/``、
``env/``、``eval/`` 和 ``time/`` 命名空间。下面还列出了 7 卡 OPD 配置实际
输出的全部字段。

读取终端 Metric Table
---------------------

终端按区块显示指标，并省略最外层命名空间；TensorBoard 保留完整 tag。

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - 终端区块
     - 终端示例
     - TensorBoard 完整 tag
   * - ``Time``
     - ``step``
     - ``time/step``
   * - ``Environment``
     - ``success_once``
     - ``env/success_once``
   * - ``Rollout``
     - ``advantages_mean``
     - ``rollout/advantages_mean``
   * - ``Training/Actor``
     - ``actor/opd_reverse_kl``
     - ``train/actor/opd_reverse_kl``

终端和 ``metrics.log`` 会用省略号截断过长字段，但 TensorBoard tag 不会改变。
例如 ``actor/actor/compute_opd_teacher_logpro…`` 的完整字段是
``time/actor/actor/compute_opd_teacher_logprobs``。

进度字段
~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 字段
     - 含义
   * - ``Global Step``
     - 已完成的 runner step 数与 ``runner.max_steps``。恢复训练时继续使用全局
       step。
   * - ``Progress``
     - ``Global Step / runner.max_steps`` 的百分比和进度条。
   * - ``Elapsed``
     - 本次进程进入训练循环后的墙钟时间；恢复后的新进程会重新计时。
   * - ``ETA``
     - 按本次启动以来的平均 step 时间估算剩余时间。模型保存、评测和首步开销
       都会影响估算。
   * - ``Step Time``
     - 本次启动以来的平均 step 时间，即 Elapsed 除以已完成 step 数，不是最新
       一个 step 的耗时。最新 step 请看 ``time/step``。

聚合口径
~~~~~~~~

- 环境指标先拼接各 Env Worker 的轨迹，再对轨迹求均值；
  ``num_trajectories`` 是计数，不取均值。
- rollout 指标仅统计 ``loss_mask`` 中的有效元素，并在 actor rank 间归并。
- actor 指标先在 micro-batch 和 optimizer update 间取平均，再在 actor rank 间
  取平均。
- worker 时间会在每个 rank 内累加同名调用，Metric Table 显示各 rank 的最大值；
  因此它代表最慢 rank。runner 时间是主进程测得的墙钟时间。

.. warning::

   ``time/*`` 中包含嵌套和并发计时，不能把所有行直接相加。例如
   ``time/generate_rollouts`` 已包含并发执行的 env、rollout 和 teacher preload；
   ``time/rollout/predict`` 又包含在 rollout worker 的 generate 计时中。

.. _opd-metric-table:

OPD 训练指标
------------

OPD 在 student 自己采样的 action token 上定义逐 token 优势：

.. math::

   A_{\mathrm{OPD}}
   = \log \pi_{\mathrm{teacher}}(a \mid s)
   - \log \pi_{\mathrm{student,rollout}}(a \mid s)

``loss_mask`` 会删除成功或终止后的无效 action token。精确的 on-policy 期望满足
``E[A_OPD] = -KL(student || teacher)``，因此 ``opd_reward`` 为负通常是正常
现象，而 ``opd_reverse_kl`` 通常为正。

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Metric Table 字段
     - 含义
   * - ``actor/opd_reward``
     - 有效 token 上 ``A_OPD`` 的均值。越接近 0，表示 student 在当前
       on-policy 状态分布上越接近 teacher。
   * - ``actor/opd_reverse_kl``
     - ``-A_OPD`` 的均值，即
       ``log π_student,rollout - log π_teacher`` 的采样估计。代码中它与
       ``opd_reward`` 严格互为相反数。有限 batch 下它不保证始终非负。
   * - ``actor/policy_loss``
     - 使用当前训练模型 log probability 计算的 OPD 策略损失：
       ``-log π_student,current × stop_grad(A_OPD)``。具身训练还使用
       ``loss_mask_sum / max_episode_steps`` 做长度重加权。损失为负本身不表示
       训练异常。
   * - ``actor/entropy_loss``
     - 有效 token 上的策略熵。只有 ``algorithm.entropy_bonus > 0`` 时才计算；
       当前 OPD 配置将该值写为 0，因此 0 不代表策略已经确定化。
   * - ``actor/total_loss``
     - 实际送入每次 backward 的缩放损失：策略损失减去 entropy bonus，再加上
       可选 SFT loss，最后除以 ``gradient_accumulation``。它不能直接与未缩放的
       ``policy_loss`` 比较。
   * - ``actor/grad_norm``
     - optimizer step 前、梯度裁剪前的总梯度范数，并在本 step 的各次 update
       间取平均。若该值高于 ``actor.optim.clip_grad``，说明裁剪已生效，而不是
       裁剪失败。
   * - ``actor/lr``
     - 当前 optimizer update 使用的 actor 学习率。

当前 7 卡配置的
``gradient_accumulation = 5040 / (40 × 7) = 18``，且
``algorithm.entropy_bonus: 0``、未启用 SFT co-training。因此
``actor/total_loss ≈ actor/policy_loss / 18``。例如日志中的
``-4.615 / 18 ≈ -0.256`` 是预期结果。该配置还设置
``actor.optim.clip_grad: 1.0``；日志中大于 1 的 ``grad_norm`` 是裁剪前范数。

Rollout 指标
------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Metric Table 字段
     - 含义
   * - ``advantages_mean``
     - 所有有效 action token 上优势的均值。OPD 中它是 ``A_OPD`` 的 batch
       均值，通常接近 ``actor/opd_reward``；两者的 micro-batch 聚合方式不同，
       因而可能有小幅差异。
   * - ``advantages_max``
     - 所有有效 action token 上 ``A_OPD`` 的最大值。正值表示 teacher 给该
       student token 的 log probability 更高。
   * - ``advantages_min``
     - 所有有效 action token 上 ``A_OPD`` 的最小值。较大的负值表示 teacher
       对个别 student token 的置信度显著更低。
   * - ``rewards``
     - ``loss_mask`` 有效位置上的环境训练 reward 均值。OPD 的 advantage
       只由 teacher/student log probability 差计算，因此该字段是任务表现诊断，
       不直接进入 OPD actor loss。

LIBERO 环境指标
---------------

除 ``num_trajectories`` 外，下列值均为本 runner step 内记录轨迹的均值。

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Metric Table 字段
     - 含义
   * - ``success_once``
     - 一条轨迹内是否至少成功一次的布尔值均值，也就是未归一化成功率。判断策略
       任务表现时优先看该指标。
   * - ``return``
     - 每条轨迹累计的环境 reward 均值。LIBERO 实现只累计到首次成功。
   * - ``reward``
     - 每条轨迹的 return 除以有效 episode 长度，再对轨迹取平均。成功轨迹使用
       首次成功步数，失败轨迹使用当前 elapsed steps；它不是原始 simulator
       单步 reward。
   * - ``episode_len``
     - 记录指标时的 elapsed environment steps 均值。关闭 ``auto_reset`` 并跑满
       horizon 时，即使中途已成功，该字段仍可为 240。
   * - ``num_trajectories``
     - 本 runner step 汇总的轨迹条数。当前 7 卡配置为
       ``56 envs × 9 rollout epochs = 504``。

当前配置使用 ``reward_coef: 5.0``、``use_rel_reward: true`` 且不使用 step
penalty。成功轨迹通常得到 ``return=5``，失败轨迹得到 0，因此
``env/return ≈ 5 × env/success_once``；例如 ``success_once=0.75`` 时
``return=3.75``。``env/reward`` 还反映成功速度，所以不会简单等于
``return / env/episode_len``。它与 ``rollout/rewards`` 的聚合分母也不同。

7 卡 OPD 时间指标
-----------------

所有值的单位都是秒。带 ``actor/``、``rollout/`` 或 ``env/`` 的 worker
计时取最慢 rank；同一 runner step 内重复调用会累加。字段中的
``actor/actor`` 不是笔误：前一个 ``actor`` 是 worker group 前缀，后一个来自
计时器标签。

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Metric Table 字段
     - 计时范围
   * - ``step``
     - 最新 runner step 的完整墙钟时间，包括权重同步、rollout、OPD
       advantage、actor 训练，以及该 step 触发的评测或 checkpoint。
   * - ``sync_weights``
     - runner 同时发起 actor 发送与 rollout 接收后等待两侧完成的墙钟时间。
   * - ``actor/actor/sync_model_to_rollout``
     - actor 侧聚合 state dict、按 bucket 发送权重并按配置 offload 的最慢 rank
       时间。
   * - ``rollout/sync_model_from_actor``
     - rollout 侧重建或准备模型、接收并应用 actor 权重的最慢 rank 时间。
   * - ``generate_rollouts``
     - runner 从启动 env interaction，到 actor trajectory receive、rollout
       generate、可选 reward worker 和 OPD teacher preload 全部完成的关键路径
       墙钟时间。env interaction 的主体位于这条数据依赖路径上，但外层 env
       收尾可在该计时之后完成。
   * - ``actor/actor/recv_traj``
     - actor 从开始等待到收到全部 trajectory shard、合并并转换成训练 batch 的
       时间。它包含等待 rollout/env 的时间，不是纯网络传输时间。
   * - ``actor/actor/preload_opd_teacher``
     - rollout 期间在 CPU 构建并加载 OPD teacher 的时间。当前
       ``opd_teacher_load_concurrency: 1`` 会按 rank 依次加载，并可隐藏在长
       rollout 后面。
   * - ``rollout/rollout/prepare_for_generate``
     - OPD preload 前确保 rollout 模型存在，并将其从 CPU 移到 GPU 的时间；
       模型上一阶段被销毁时还包含重建。
   * - ``rollout/rollout/generate``
     - rollout worker 的完整 generate 调用，包括模型 reload、所有 rollout
       epoch、等待 env，以及结束后的 offload 或销毁。
   * - ``rollout/generate_one_epoch``
     - 单个 rollout epoch 的收发与推理时间；一个 runner step 内多个 epoch 的
       调用会累加。
   * - ``rollout/predict``
     - 所有 rollout action 推理调用的累计时间，包括模型 forward 与动作
       后处理；它嵌套在 ``generate_one_epoch`` 中。
   * - ``env/interact``
     - Env Worker 的完整训练 interaction，包括 rollout epoch 循环、等待
       rollout 输出、环境执行、轨迹发送和结束 offload。
   * - ``env/run_interact_once``
     - ``env/interact`` 内部的主 interaction 循环；通常与 ``env/interact``
       接近，但不含外层收尾。
   * - ``env/env/bootstrap_step``
     - reset 环境并准备每个 rollout epoch 首个 observation 的累计时间。启用
       ``overlap_env_bootstrap`` 后，下一 step 的预取 reset 可能与 actor 训练
       重叠。
   * - ``env/env_interact_step``
     - action 转换、执行一个 action chunk、收集 observation/reward/done 和环境
       指标的累计时间。
   * - ``env/compute_bootstrap_rewards``
     - 将环境 reward 与可选 reward-model 输出、value bootstrap 合并的累计
       时间。当前无 critic、无 reward model 的 OPD 配置主要执行复制和形状处理。
   * - ``env/env/send_rollout_trajectories``
     - 将收集结果拆成 actor shard、写入 channel 并清理临时 trajectory 的累计
       时间。
   * - ``cal_adv_and_returns``
     - runner 等待 actor 计算 advantage/return 与 rollout 统计的墙钟时间。
   * - ``actor/actor/compute_adv``
     - actor 侧完整 advantage 计算时间；OPD 中包含 teacher 打分。
   * - ``actor/actor/compute_opd_teacher_logprobs``
     - 将 teacher 移到 GPU、按 micro-batch 对已保存 student token 打分、收集
       log probability，并按配置释放 teacher 的累计时间。该字段嵌套在
       ``compute_adv`` 中。
   * - ``actor_training``
     - runner 等待 actor 训练完成的墙钟阶段。启用
       ``overlap_env_bootstrap`` 时还会等待并发预取的下一次 env reset，因此
       可能大于 ``actor/run_training``。
   * - ``actor/run_training``
     - 最慢 actor rank 的完整训练时间，包括 forward、backward、梯度同步、
       optimizer update、按需从 CPU onload 参数与 optimizer，以及 batch 清理。

当前配置设置 ``runner.skip_initial_weight_sync: true``。因此全新训练第一个 step
的 ``sync_weights`` 接近 0，且不会出现两侧 worker 的 sync 字段；从第二个 step
开始才会记录完整权重同步。

其他常见指标
------------

非 OPD 算法还可能输出以下字段。

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - TensorBoard tag
     - 含义
   * - ``train/actor/approx_kl``
     - 新旧策略之间的近似 KL 散度。
   * - ``train/actor/clip_fraction``
     - 概率比更新被裁剪的比例。
   * - ``train/actor/clipped_ratio``
     - 裁剪后概率比的均值。
   * - ``train/critic/value_loss``
     - 价值函数损失。
   * - ``train/critic/value_clip_ratio``
     - 价值目标更新被裁剪的比例。
   * - ``train/critic/explained_variance``
     - 价值预测的可解释方差；越接近 1 越好。
   * - ``eval/success_once``
     - 验证或评测轨迹中至少成功一次的比例，聚合方式与
       ``env/success_once`` 相同。

日志后端（TensorBoard、Weights & Biases、SwanLab）和
``runner.logger`` 配置参见 :doc:`日志 <../guides/logger>`。
