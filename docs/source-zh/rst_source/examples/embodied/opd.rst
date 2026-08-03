OPD：OpenVLA-OFT 在线策略蒸馏
========================================

.. |huggingface| image:: /_static/svg/hf-logo.svg
   :width: 16px
   :height: 16px
   :class: inline-icon

OPD（On-Policy Distillation）使用 student 自己的 on-policy rollout 训练
student。student 与环境交互并保存动作 token；rollout 结束后，teacher 对同一批
token 计算逐 token 的 dense log probability。teacher 在 rollout 期间不生成动作。

优化后的 7 卡配置将 rollout、teacher 打分和 FSDP 训练按阶段共置在每张 GPU
上。rollout 执行时，teacher 权重会与 rollout 重叠地逐个预加载到主存；每个阶段
结束后，不再需要的模型副本会被销毁。该方案使用大容量主存作为阶段缓冲区，让
7 张 48 GB 级别 GPU 在每个计算阶段都得到充分利用。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 算法
      :text-align: center

      OPD

   .. grid-item-card:: 模型
      :text-align: center

      OpenVLA-OFT student 和 teacher

   .. grid-item-card:: 环境 / 数据
      :text-align: center

      LIBERO-Spatial on-policy rollout

   .. grid-item-card:: 训练
      :text-align: center

      FSDP · 单节点 · 7 张 GPU

| **你将完成：** 下载 student 和 teacher -> 检查 ``unnorm_key`` -> 启动 7 卡优化配置 -> 监控成功率和 OPD 指标。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · :doc:`LIBERO 环境 <libero>` · 7 张 48 GB 级别 GPU；优化配置至少需要 400 GiB 可用主存。

OPD 工作原理
------------

OPD 的训练信号来自 teacher 与 student 对同一条 student action-token 序列给出的
相对 log probability：

.. math::

   A_{OPD} = \log \pi_{teacher}(a_{student} \mid s) - \operatorname{stop\_grad}(\log \pi_{student}(a_{student} \mid s))

实现遵循以下规则：

- student rollout 是唯一的环境交互来源。
- rollout 结束后，teacher 对保存的
  ``forward_inputs.action_tokens`` 打分，而不是重新采样动作。
- OPD loss 使用 ``loss_mask`` 屏蔽成功或终止后的无效 token。

下载模型
--------

.. list-table:: **LIBERO-Spatial OPD 使用的权重**
   :header-rows: 1
   :widths: 18 42 26 28

   * - 角色
     - Hugging Face 权重
     - 配置字段
     - ``unnorm_key``
   * - Student
     - |huggingface| `RLinf/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora <https://huggingface.co/RLinf/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora>`_
     - ``actor.model.model_path`` / ``rollout.model.model_path``
     - ``libero_130_no_noops_trajall``
   * - Teacher
     - |huggingface| `RLinf/RLinf-OpenVLAOFT-LIBERO-130 <https://huggingface.co/RLinf/RLinf-OpenVLAOFT-LIBERO-130>`_
     - ``rollout.expert_model.model_path``
     - ``libero_130_no_noops_trajall``

将两个权重下载到默认的 ``./model`` 目录：

.. code-block:: bash

   mkdir -p ./model
   hf download RLinf/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora \
     --local-dir ./model/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora
   hf download RLinf/RLinf-OpenVLAOFT-LIBERO-130 \
     --local-dir ./model/RLinf-OpenVLAOFT-LIBERO-130

也可以使用 Git LFS 克隆两个仓库。如果权重位于其他目录，将
``RLINF_OPD_MODEL_DIR`` 设置为它们的父目录。

.. note::

   Student 与 teacher 必须使用一致的 ``unnorm_key``。本示例中的两个权重都使用
   ``libero_130_no_noops_trajall``。

配置
----

通用示例为
``examples/embodiment/config/libero_spatial_opd_openvlaoft.yaml``；7 卡吞吐优化
配置为
``examples/embodiment/config/libero_spatial_opd_openvlaoft_7gpu.yaml``。

优化配置的关键参数如下：

.. code-block:: yaml

   cluster:
     component_placement:
       actor: 0-6
       env: 0-6
       rollout: 0-6

   env:
     train:
       total_num_envs: 56
       rollout_epoch: 9
       max_steps_per_rollout_epoch: 240
       reuse_env_on_reset: true

   actor:
     micro_batch_size: 40
     global_batch_size: 5040
     rollout_state_dict_full_cpu: true
     opd_teacher_preload_during_rollout: true
     opd_teacher_micro_batch_size: 40
     opd_teacher_load_concurrency: 1

   rollout:
     enable_offload: true
     release_model_after_generate: true

   weight_syncer:
     type: bucket
     bucket:
       bucket_device: cpu
       bucket_dtype: bf16

每个 runner step 采集 ``56 × 9 = 504`` 条轨迹。每条轨迹包含 240 个环境步，
每个 action chunk 包含 8 个动作，因此总计得到 15,120 个 actor 样本。三个
大小为 5,040 的 global batch 可用 ``micro_batch_size: 40`` 在 7 个 actor
rank 上整除。

运行
----

使用以下命令启动通用共置方案：

.. code-block:: bash

   source .venv_opd/bin/activate
   export RLINF_OPD_ACCELERATORS=0-3
   bash examples/embodiment/run_embodiment.sh \
     libero_spatial_opd_openvlaoft

单节点有 7 张 L20 GPU 和大容量主存时，使用以下命令直接启动优化后的 200-step
训练：

.. code-block:: bash

   STEPS=200 SAVE_INTER=5 \
     bash examples/embodiment/run_opd_7gpu.sh

启动脚本会激活 ``.venv_opd``，从 ``./model`` 读取权重，并且只在 Ray
尚未运行时启动本地 Ray。默认 Ray object store 为 4 GiB。脚本还会选择 EGL
渲染；当 ``/dev/shm`` 过小时，会配置 NCCL 避开共享内存传输。

7 卡执行顺序如下：

#. 在 GPU 0–6 上运行 56 个 LIBERO 环境和 7 个 rollout 副本。
#. rollout 运行期间，按 rank 逐个将 7 份 CPU teacher 权重预加载到主存。
#. 销毁 rollout 副本，将 teacher 移到 GPU 0–6 并执行打分。
#. 销毁 teacher，使用 7-rank FSDP actor 训练。
#. 仅在 actor rank 0 聚合一份完整 CPU state dict，重建 rollout 副本，并密集
   同步更新后的权重。

这些阶段需要依次执行，因为每个阶段都会占用大部分显存；但每个计算密集阶段都
使用全部 7 张 GPU。优化配置关闭训练视频录制；需要视频时请使用独立评估。

快速端到端检查
~~~~~~~~~~~~~~

使用三个短 runner step 验证 rollout、teacher 打分、反向传播、optimizer 更新、
多次模型释放/重建以及更新后的权重同步：

.. code-block:: bash

   RLINF_EXTRA_OVERRIDES='env.train.rollout_epoch=1 env.train.max_episode_steps=8 env.train.max_steps_per_rollout_epoch=8 actor.micro_batch_size=8 actor.global_batch_size=56 actor.opd_teacher_micro_batch_size=8' \
   STEPS=3 SAVE_INTER=-1 bash examples/embodiment/run_opd_7gpu.sh

该检查让每个环境只执行一个 action chunk，并形成一个完整 global batch。应使用
``STEPS=3``：全新运行的第一步会跳过无意义的初始同步；第二、三步验证重复重建、
主存清理和密集权重同步。

在目标 7 卡 L20 节点上，最终三步检查无 OOM 完成。第三次同步期间采样到的 cgroup
主存约为 341 GiB，低于修复前 459.16 GB 的失败点。第三步记录的
``time/step=507.9s``、``time/sync_weights=75.8s``。短 rollout 无法隐藏逐 rank
CPU teacher 预加载，因此这些数据用于验证生命周期和通信路径，不代表完整 episode
的吞吐。

可视化与结果
------------

在第二个终端启动 TensorBoard：

.. code-block:: bash

   source .venv_opd/bin/activate
   tensorboard --logdir ./logs --host 0.0.0.0 --port 6006

优先关注 ``env/success_once``。终端 ``Metric Table`` 的完整字段、TensorBoard
tag、OPD 正负号关系、loss 缩放和时间计时层级见
:ref:`OPD Metric Table 指标说明 <opd-metric-table>`。

已发布的早期 LIBERO-Spatial 结果如下：

.. list-table:: **LIBERO-Spatial 成功率**
   :header-rows: 1
   :widths: 40 24 36

   * - 模型 / 训练阶段
     - 成功率
     - 备注
   * - OpenVLA-OFT LIBERO-130 Base-Lora student
     - 约 67%
     - OPD 训练前的 student baseline。
   * - OPD training, 30 steps
     - 96%+
     - 使用 ``libero_spatial_opd_openvlaoft`` 得到的早期结果。
