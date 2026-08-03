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

"""Lifecycle decisions for LIBERO simulator processes."""


def should_reconfigure_on_reset(
    *,
    task_changed: bool,
    is_eval: bool,
    reuse_env_on_reset: bool,
    variant: str,
) -> bool:
    """Return whether a reset must rebuild the underlying LIBERO environment."""
    can_reuse = reuse_env_on_reset and variant == "standard"
    return task_changed or (not is_eval and not can_reuse)
