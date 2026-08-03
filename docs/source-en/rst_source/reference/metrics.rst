Training Metrics
================

Use this page to interpret the terminal ``Metric Table`` and TensorBoard
scalars precisely. RLinf records the ``train/``, ``rollout/``, ``env/``,
``eval/``, and ``time/`` namespaces through the
:doc:`MetricLogger <../guides/logger>`. This page also covers every field
reported by the seven-GPU OPD profile.

Reading the Terminal Metric Table
---------------------------------

The terminal groups metrics into sections and removes the outer namespace.
TensorBoard keeps the full tag.

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - Terminal section
     - Terminal example
     - Full TensorBoard tag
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

The terminal and ``metrics.log`` truncate long fields with an ellipsis, but the
TensorBoard tag remains intact. For example,
``actor/actor/compute_opd_teacher_logpro…`` is the displayed form of
``time/actor/actor/compute_opd_teacher_logprobs``.

Progress Fields
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Field
     - Meaning
   * - ``Global Step``
     - Completed runner steps and ``runner.max_steps``. A resumed run continues
       from the restored global step.
   * - ``Progress``
     - ``Global Step / runner.max_steps`` as a percentage and progress bar.
   * - ``Elapsed``
     - Wall-clock time since this process entered the training loop. A resumed
       process starts a new elapsed-time measurement.
   * - ``ETA``
     - Remaining time estimated from the mean step time since this launch.
       Checkpointing, validation, and first-step overhead affect this estimate.
   * - ``Step Time``
     - Mean step time since this launch, computed as elapsed time divided by
       completed steps. It is not the latest step duration; use ``time/step``
       for the latest step.

Aggregation Rules
~~~~~~~~~~~~~~~~~

- Environment metrics concatenate trajectories from every Env Worker and then
  average over trajectories. ``num_trajectories`` is a count.
- Rollout metrics include only values selected by ``loss_mask`` and are reduced
  across actor ranks.
- Actor metrics are averaged over micro-batches and optimizer updates, then
  averaged across actor ranks.
- Worker timers accumulate repeated calls on each rank. The Metric Table takes
  the maximum across ranks, so it represents the slowest rank. Runner timers
  are wall-clock measurements in the driver process.

.. warning::

   Do not add all ``time/*`` rows. Timers are nested and some phases overlap.
   For example, ``time/generate_rollouts`` already covers concurrent env,
   rollout, and teacher-preload work, while ``time/rollout/predict`` is nested
   inside the rollout worker's generate timing.

.. _opd-metric-table:

OPD Training Metrics
--------------------

OPD defines a token-level advantage on action tokens sampled by the student:

.. math::

   A_{\mathrm{OPD}}
   = \log \pi_{\mathrm{teacher}}(a \mid s)
   - \log \pi_{\mathrm{student,rollout}}(a \mid s)

``loss_mask`` removes invalid action tokens after success or termination. The
exact on-policy expectation satisfies
``E[A_OPD] = -KL(student || teacher)``. A negative ``opd_reward`` and a positive
``opd_reverse_kl`` are therefore usually expected.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Metric Table field
     - Meaning
   * - ``actor/opd_reward``
     - Mean ``A_OPD`` over valid tokens. Values closer to zero indicate that the
       student is closer to the teacher on the current on-policy state
       distribution.
   * - ``actor/opd_reverse_kl``
     - Mean ``-A_OPD``, or the sample estimate of
       ``log π_student,rollout - log π_teacher``. The implementation makes it
       exactly the negative of ``opd_reward``. A finite batch does not guarantee
       that it is always nonnegative.
   * - ``actor/policy_loss``
     - OPD policy loss computed with current-model log probabilities:
       ``-log π_student,current × stop_grad(A_OPD)``. Embodied training also
       reweights it with ``loss_mask_sum / max_episode_steps``. A negative loss
       does not by itself indicate a failure.
   * - ``actor/entropy_loss``
     - Policy entropy over valid tokens. RLinf computes it only when
       ``algorithm.entropy_bonus > 0``. The current OPD profile writes zero
       without computing entropy, so zero does not mean the policy is
       deterministic.
   * - ``actor/total_loss``
     - Scaled loss passed to each backward call: policy loss minus the entropy
       bonus, plus optional SFT loss, divided by ``gradient_accumulation``. Do
       not compare it directly with the unscaled ``policy_loss``.
   * - ``actor/grad_norm``
     - Total gradient norm before clipping and before the optimizer step,
       averaged over updates in the runner step. A value above
       ``actor.optim.clip_grad`` means clipping was applied; it does not mean
       clipping failed.
   * - ``actor/lr``
     - Actor learning rate used by the current optimizer update.

For the seven-GPU profile,
``gradient_accumulation = 5040 / (40 × 7) = 18``. The profile sets
``algorithm.entropy_bonus: 0`` and disables SFT co-training, so
``actor/total_loss ≈ actor/policy_loss / 18``. For example,
``-4.615 / 18 ≈ -0.256`` is expected. The profile also sets
``actor.optim.clip_grad: 1.0``; a logged ``grad_norm`` above 1 is the
pre-clipping norm.

Rollout Metrics
---------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Metric Table field
     - Meaning
   * - ``advantages_mean``
     - Mean advantage over all valid action tokens. For OPD this is the batch
       mean of ``A_OPD`` and is usually close to ``actor/opd_reward``. Their
       micro-batch aggregation differs, so small differences are expected.
   * - ``advantages_max``
     - Maximum ``A_OPD`` over valid action tokens. A positive value means the
       teacher assigned a higher log probability to that student token.
   * - ``advantages_min``
     - Minimum ``A_OPD`` over valid action tokens. A large negative value means
       the teacher assigned much less probability to an individual student
       token.
   * - ``rewards``
     - Mean environment training reward at positions selected by ``loss_mask``.
       OPD derives its advantage only from the teacher-student log-probability
       gap, so this is a task-performance diagnostic and does not directly enter
       the OPD actor loss.

LIBERO Environment Metrics
--------------------------

Except for ``num_trajectories``, these fields are means over trajectories
recorded during the runner step.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Metric Table field
     - Meaning
   * - ``success_once``
     - Mean boolean indicating whether each trajectory succeeded at least once;
       this is the unnormalized success rate and the primary task-performance
       signal.
   * - ``return``
     - Mean cumulative environment reward per trajectory. The LIBERO
       implementation stops accumulating after the first success.
   * - ``reward``
     - Mean per-trajectory return divided by effective episode length. A
       successful trajectory uses its first-success step, while a failed
       trajectory uses its current elapsed steps. This is not the raw simulator
       step reward.
   * - ``episode_len``
     - Mean elapsed environment steps when metrics are recorded. With
       ``auto_reset`` disabled and a fixed horizon, it can remain 240 even when
       the task succeeded earlier.
   * - ``num_trajectories``
     - Number of trajectories aggregated in this runner step. The seven-GPU
       profile reports ``56 envs × 9 rollout epochs = 504``.

The current profile uses ``reward_coef: 5.0``, ``use_rel_reward: true``, and no
step penalty. A successful trajectory therefore normally has ``return=5`` and
a failed trajectory has zero, so
``env/return ≈ 5 × env/success_once``. For example,
``success_once=0.75`` gives ``return=3.75``. ``env/reward`` also captures how
quickly success occurred, so it is not simply
``return / env/episode_len``. It also uses a different aggregation denominator
from ``rollout/rewards``.

Seven-GPU OPD Timing Metrics
----------------------------

Every value is in seconds. Worker timings prefixed with ``actor/``,
``rollout/``, or ``env/`` use the slowest rank and accumulate repeated calls
within one runner step. ``actor/actor`` is not a typo: the first ``actor`` is
the worker-group prefix and the second comes from the timer label.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Metric Table field
     - Timed scope
   * - ``step``
     - Latest runner-step wall time, including weight sync, rollout, OPD
       advantage computation, actor training, and any validation or checkpoint
       triggered by that step.
   * - ``sync_weights``
     - Driver wall time from launching actor send and rollout receive
       concurrently until both sides finish.
   * - ``actor/actor/sync_model_to_rollout``
     - Slowest-rank actor time to gather the state dict, send weight buckets,
       and offload according to the profile.
   * - ``rollout/sync_model_from_actor``
     - Slowest-rank rollout time to rebuild or prepare the model, receive actor
       weights, and apply them.
   * - ``generate_rollouts``
     - Critical-path driver wall time from starting env interaction until actor
       trajectory receive, rollout generation, optional reward work, and OPD
       teacher preload have all completed. Most env interaction lies on this
       data-dependency path, but outer env cleanup can finish after this timer.
   * - ``actor/actor/recv_traj``
     - Time from when an actor starts waiting until it has received all
       trajectory shards and converted them into a training batch. It includes
       waiting for rollout and env work; it is not pure network-transfer time.
   * - ``actor/actor/preload_opd_teacher``
     - CPU construction and loading of the OPD teacher during rollout. With
       ``opd_teacher_load_concurrency: 1``, ranks load sequentially and this work
       can be hidden behind a long rollout.
   * - ``rollout/rollout/prepare_for_generate``
     - Time to ensure the rollout model exists and move it from CPU to GPU
       before teacher preload. It also includes reconstruction when the previous
       phase destroyed the model.
   * - ``rollout/rollout/generate``
     - Complete rollout-worker generate call, including model reload, every
       rollout epoch, waiting for env work, and final offload or destruction.
   * - ``rollout/generate_one_epoch``
     - Send, receive, and inference time for one rollout epoch. Calls from all
       epochs in a runner step are accumulated.
   * - ``rollout/predict``
     - Cumulative action-inference time, including model forward and action
       post-processing. It is nested inside ``generate_one_epoch``.
   * - ``env/interact``
     - Complete Env Worker training interaction, including rollout-epoch loops,
       waits for rollout outputs, environment execution, trajectory send, and
       final offload.
   * - ``env/run_interact_once``
     - Main interaction loop inside ``env/interact``. It is usually close to
       ``env/interact`` but excludes the outer cleanup.
   * - ``env/env/bootstrap_step``
     - Cumulative time to reset environments and prepare the first observation
       of each rollout epoch. With ``overlap_env_bootstrap``, a prefetched reset
       for the next step can overlap actor training.
   * - ``env/env_interact_step``
     - Cumulative time for action conversion, one action-chunk execution, and
       collection of observations, rewards, dones, and environment metrics.
   * - ``env/compute_bootstrap_rewards``
     - Cumulative time to combine environment reward with optional reward-model
       output and value bootstrap. The current OPD profile has no critic or
       reward model, so this mostly performs copying and shape handling.
   * - ``env/env/send_rollout_trajectories``
     - Cumulative time to split results into actor shards, enqueue them on the
       channel, and clear temporary trajectory objects.
   * - ``cal_adv_and_returns``
     - Driver wall time waiting for actor advantage/return computation and
       rollout-statistic reduction.
   * - ``actor/actor/compute_adv``
     - Complete actor-side advantage computation. For OPD it includes teacher
       scoring.
   * - ``actor/actor/compute_opd_teacher_logprobs``
     - Cumulative time to move the teacher to GPU, score saved student tokens in
       micro-batches, collect log probabilities, and release the teacher as
       configured. It is nested inside ``compute_adv``.
   * - ``actor_training``
     - Driver wall-clock actor-training phase. With
       ``overlap_env_bootstrap``, it also waits for the concurrently prefetched
       next env reset, so it can exceed ``actor/run_training``.
   * - ``actor/run_training``
     - Complete training time on the slowest actor rank, including forward,
       backward, gradient synchronization, optimizer updates, on-demand
       parameter and optimizer loading from CPU, and batch cleanup.

The profile sets ``runner.skip_initial_weight_sync: true``. The first step of a
fresh run therefore reports a near-zero ``sync_weights`` and omits both worker
sync fields. Full weight-sync timings appear from the second step onward.

Other Common Metrics
--------------------

Non-OPD algorithms can report these additional fields.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - TensorBoard tag
     - Meaning
   * - ``train/actor/approx_kl``
     - Approximate KL divergence between old and new policies.
   * - ``train/actor/clip_fraction``
     - Fraction of probability-ratio updates that were clipped.
   * - ``train/actor/clipped_ratio``
     - Mean clipped probability ratio.
   * - ``train/critic/value_loss``
     - Value-function loss.
   * - ``train/critic/value_clip_ratio``
     - Fraction of value-target updates that were clipped.
   * - ``train/critic/explained_variance``
     - Explained variance of value predictions; values closer to 1 are better.
   * - ``eval/success_once``
     - Fraction of validation or evaluation trajectories that succeeded at
       least once, aggregated like ``env/success_once``.

See :doc:`Logger <../guides/logger>` for TensorBoard, Weights & Biases,
SwanLab, and ``runner.logger`` configuration.
