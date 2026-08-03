OPD for OpenVLA-OFT on LIBERO
=================================

.. |huggingface| image:: /_static/svg/hf-logo.svg
   :width: 16px
   :height: 16px
   :class: inline-icon

OPD (On-Policy Distillation) trains a student on its own on-policy rollouts.
The student interacts with the environment and stores action tokens. After
rollout, the teacher scores those same tokens with dense token-level log
probabilities. The teacher never generates actions during rollout.

The optimized seven-GPU profile phase-collocates rollout, teacher scoring, and
FSDP training on every GPU. It preloads teachers into host memory while rollout
is running, destroys phase-scoped model replicas when they are no longer
needed, and uses host memory to keep the seven 48 GB-class GPUs busy during
each compute phase.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Algorithm
      :text-align: center

      OPD

   .. grid-item-card:: Models
      :text-align: center

      OpenVLA-OFT student and teacher

   .. grid-item-card:: Environment / Data
      :text-align: center

      LIBERO-Spatial on-policy rollouts

   .. grid-item-card:: Training
      :text-align: center

      FSDP · 1 node · 7 GPUs

| **You'll do:** download the student and teacher -> verify ``unnorm_key`` -> run the seven-GPU profile -> monitor success and OPD metrics.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · :doc:`LIBERO setup <libero>` · seven 48 GB-class GPUs and at least 400 GiB of available host memory for the optimized profile.

How OPD Works
-------------

OPD uses the relative log probability assigned by the teacher and student to
the same student action-token sequence:

.. math::

   A_{OPD} = \log \pi_{teacher}(a_{student} \mid s) - \operatorname{stop\_grad}(\log \pi_{student}(a_{student} \mid s))

The implementation follows three rules:

- Student rollout is the only source of environment interaction.
- After rollout, the teacher scores saved
  ``forward_inputs.action_tokens`` instead of sampling actions.
- The OPD loss uses ``loss_mask`` to exclude invalid tokens after success or
  termination.

Download the Models
-------------------

.. list-table:: **Checkpoints used by LIBERO-Spatial OPD**
   :header-rows: 1
   :widths: 18 42 26 28

   * - Role
     - Hugging Face checkpoint
     - Config field
     - ``unnorm_key``
   * - Student
     - |huggingface| `RLinf/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora <https://huggingface.co/RLinf/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora>`_
     - ``actor.model.model_path`` / ``rollout.model.model_path``
     - ``libero_130_no_noops_trajall``
   * - Teacher
     - |huggingface| `RLinf/RLinf-OpenVLAOFT-LIBERO-130 <https://huggingface.co/RLinf/RLinf-OpenVLAOFT-LIBERO-130>`_
     - ``rollout.expert_model.model_path``
     - ``libero_130_no_noops_trajall``

Download both checkpoints into the default ``./model`` directory:

.. code-block:: bash

   mkdir -p ./model
   hf download RLinf/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora \
     --local-dir ./model/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora
   hf download RLinf/RLinf-OpenVLAOFT-LIBERO-130 \
     --local-dir ./model/RLinf-OpenVLAOFT-LIBERO-130

Alternatively, clone both repositories with Git LFS. If the checkpoints live
elsewhere, set ``RLINF_OPD_MODEL_DIR`` to their parent directory.

.. note::

   Student and teacher must use the same ``unnorm_key``. Both checkpoints in
   this recipe use ``libero_130_no_noops_trajall``.

Configuration
-------------

The general example is
``examples/embodiment/config/libero_spatial_opd_openvlaoft.yaml``. The
throughput-optimized seven-GPU profile is
``examples/embodiment/config/libero_spatial_opd_openvlaoft_7gpu.yaml``.

The optimized profile uses:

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

Each runner step collects ``56 × 9 = 504`` trajectories. With 240 environment
steps and eight actions per chunk, this produces 15,120 actor samples. Three
global batches of 5,040 divide exactly across seven actor ranks with
``micro_batch_size: 40``.

Run It
------

For a general collocated run, launch the reference configuration:

.. code-block:: bash

   source .venv_opd/bin/activate
   export RLINF_OPD_ACCELERATORS=0-3
   bash examples/embodiment/run_embodiment.sh \
     libero_spatial_opd_openvlaoft

For one node with seven L20 GPUs and large host memory, launch the optimized
200-step run:

.. code-block:: bash

   STEPS=200 SAVE_INTER=5 \
     bash examples/embodiment/run_opd_7gpu.sh

The launcher activates ``.venv_opd``, reads checkpoints from ``./model``, and
starts a local Ray instance only when one is not already running. Its default
Ray object store is 4 GiB. It also selects EGL rendering and configures NCCL
for systems whose ``/dev/shm`` is too small for NCCL shared-memory transport.

The seven-GPU execution sequence is:

#. Run 56 LIBERO environments and seven rollout replicas on GPUs 0–6.
#. While rollout runs, preload the seven CPU teachers one rank at a time.
#. Destroy rollout replicas, move teachers to GPUs 0–6, and score actions.
#. Destroy teachers and train the seven-rank FSDP actor.
#. Gather one full CPU state dict on actor rank 0, rebuild rollout replicas,
   and densely synchronize the updated weights.

The phases are sequential because each consumes most of a GPU, but every
compute-heavy phase uses all seven GPUs. Training video recording is disabled;
use standalone evaluation when videos are required.

Fast End-to-End Check
~~~~~~~~~~~~~~~~~~~~~

Use three short runner steps to validate rollout, teacher scoring, backward,
optimizer update, repeated model release/rebuild, and post-update weight sync:

.. code-block:: bash

   RLINF_EXTRA_OVERRIDES='env.train.rollout_epoch=1 env.train.max_episode_steps=8 env.train.max_steps_per_rollout_epoch=8 actor.micro_batch_size=8 actor.global_batch_size=56 actor.opd_teacher_micro_batch_size=8' \
   STEPS=3 SAVE_INTER=-1 bash examples/embodiment/run_opd_7gpu.sh

This check uses one action chunk per environment and one complete global batch.
Use ``STEPS=3``: the first fresh step intentionally skips a redundant initial
sync, while the second and third steps validate repeated reconstruction,
host-memory cleanup, and dense weight synchronization.

On the target seven-L20 node, the final three-step check completed without an
OOM. During the third sync, sampled cgroup memory was about 341 GiB, down from
the 459.16 GB failure point before host-memory cleanup. The third step reported
``time/step=507.9s`` and ``time/sync_weights=75.8s``. The short rollout cannot
hide sequential CPU teacher preloading, so these values validate lifecycle and
communication behavior rather than full-episode throughput.

Visualization and Results
-------------------------

Start TensorBoard in a second terminal:

.. code-block:: bash

   source .venv_opd/bin/activate
   tensorboard --logdir ./logs --host 0.0.0.0 --port 6006

Watch ``env/success_once`` first. See the
:ref:`OPD Metric Table reference <opd-metric-table>` for every terminal field,
its full TensorBoard tag, OPD sign conventions, loss scaling, and timing
hierarchy.

The published early LIBERO-Spatial result is:

.. list-table:: **LIBERO-Spatial success rate**
   :header-rows: 1
   :widths: 40 24 36

   * - Model / training stage
     - Success rate
     - Notes
   * - OpenVLA-OFT LIBERO-130 Base-Lora student
     - ~67%
     - Student baseline before OPD training.
   * - OPD training, 30 steps
     - 96%+
     - Early result with ``libero_spatial_opd_openvlaoft``.
