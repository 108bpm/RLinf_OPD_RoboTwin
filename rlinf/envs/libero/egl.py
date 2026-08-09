# Copyright 2025 The RLinf Authors.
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

"""EGL device selection helpers for LIBERO subprocesses."""

import os


def normalize_mujoco_egl_device_id() -> None:
    """Normalize an EGL device selection to a node-local NVIDIA device ID.

    Robosuite 1.4 validates ``MUJOCO_EGL_DEVICE_ID`` against the node-local IDs
    in ``CUDA_VISIBLE_DEVICES`` while importing. Its EGL context then indexes
    ``eglQueryDevicesEXT()``, which exposes node-local physical devices even
    when CUDA visibility is restricted. Preserve a scheduler-provided physical
    ID, or translate a process-local fallback index back to that physical ID.
    """
    if os.environ.get("MUJOCO_GL", "").strip().lower() != "egl":
        return

    visible_devices = [
        device.strip()
        for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if device.strip()
    ]
    if not visible_devices:
        return

    selected_device = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if selected_device in visible_devices:
        node_local_id = selected_device
    elif (
        selected_device is not None
        and selected_device.isdigit()
        and int(selected_device) < len(visible_devices)
    ):
        node_local_id = visible_devices[int(selected_device)]
    else:
        node_local_id = visible_devices[0]

    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(node_local_id)
