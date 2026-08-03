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

"""Tests for LIBERO simulator lifecycle decisions."""

import pytest

from rlinf.envs.libero.lifecycle import should_reconfigure_on_reset


@pytest.mark.parametrize("is_eval", [False, True])
def test_task_change_always_reconfigures(is_eval):
    """A different task requires a different BDDL environment."""
    assert should_reconfigure_on_reset(
        task_changed=True,
        is_eval=is_eval,
        reuse_env_on_reset=True,
        variant="standard",
    )


def test_standard_training_can_reuse_unchanged_task():
    """Standard LIBERO can reset state without rebuilding the same task."""
    assert not should_reconfigure_on_reset(
        task_changed=False,
        is_eval=False,
        reuse_env_on_reset=True,
        variant="standard",
    )


@pytest.mark.parametrize("variant", ["pro", "plus"])
def test_augmented_variants_keep_training_reconfiguration(variant):
    """Variant-specific BDDL randomization still rebuilds training environments."""
    assert should_reconfigure_on_reset(
        task_changed=False,
        is_eval=False,
        reuse_env_on_reset=True,
        variant=variant,
    )
