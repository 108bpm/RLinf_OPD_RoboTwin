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

"""Tests for LIBERO EGL device normalization."""

import os

import pytest

from rlinf.envs.libero.egl import normalize_mujoco_egl_device_id


@pytest.mark.parametrize(
    ("visible_devices", "selected_device", "expected_device"),
    [
        ("1", "1", "0"),
        ("3,5", "5", "1"),
        ("3,5", "1", "1"),
        ("1", None, "0"),
    ],
)
def test_normalizes_egl_device_to_process_local_index(
    monkeypatch, visible_devices, selected_device, expected_device
):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)
    if selected_device is None:
        monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    else:
        monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", selected_device)

    normalize_mujoco_egl_device_id()

    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == expected_device


@pytest.mark.parametrize(
    ("mujoco_gl", "visible_devices"),
    [
        ("osmesa", "1"),
        ("egl", ""),
    ],
)
def test_leaves_egl_device_unchanged_when_mapping_does_not_apply(
    monkeypatch, mujoco_gl, visible_devices
):
    monkeypatch.setenv("MUJOCO_GL", mujoco_gl)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "7")

    normalize_mujoco_egl_device_id()

    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "7"
