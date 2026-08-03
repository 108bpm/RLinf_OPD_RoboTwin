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
    """Convert a node-local EGL device ID to its process-local CUDA index.

    Robosuite 1.4 validates ``MUJOCO_EGL_DEVICE_ID`` against the node-local IDs
    in ``CUDA_VISIBLE_DEVICES`` while importing, but its EGL context later uses
    the value as an index into the process-visible device list. RLinf therefore
    keeps the node-local value through import and normalizes it only inside the
    spawned LIBERO environment process before an EGL context is created.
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
        process_local_id = visible_devices.index(selected_device)
    elif (
        selected_device is not None
        and selected_device.isdigit()
        and int(selected_device) < len(visible_devices)
    ):
        process_local_id = int(selected_device)
    else:
        process_local_id = 0

    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(process_local_id)
