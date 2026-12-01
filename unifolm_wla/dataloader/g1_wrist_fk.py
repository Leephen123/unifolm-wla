"""Dual wrist FK from G1 joint feedback and yaw-removed IMU, using Phase-4 MJCF constants.

Input (..., 35): joint29 + IMU rot6d. Output (..., 18):
[pL(3), pR(3), xL(3), xR(3), yL(3), yR(3)].
Positions are meters, axes unit vectors, origin at pelvis with IMU tilt retained.
"""
from __future__ import annotations

import numpy as np
import torch


def _quat_wxyz_to_mat_const(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


# Each link tuple: (pos_xyz, body_quat_mat_3x3_or_None, axis_char, qpos_index)
# Shared waist chain from pelvis -> torso_link:
_WAIST_CHAIN = (
    (np.array([0.0, 0.0, 0.0], dtype=np.float64), None, "z", 12),          # waist_yaw_link
    (np.array([-0.0039635, 0.0, 0.035], dtype=np.float64), None, "x", 13), # waist_roll_link
    (np.array([0.0, 0.0, 0.019], dtype=np.float64), None, "y", 14),        # torso_link
)

_LEFT_ARM_CHAIN = (
    (
        np.array([0.0039563, 0.10022, 0.23778], dtype=np.float64),
        _quat_wxyz_to_mat_const(0.990264, 0.139201, 1.38722e-05, -9.86868e-05),
        "y",
        15,
    ),  # left_shoulder_pitch_link
    (
        np.array([0.0, 0.038, -0.013831], dtype=np.float64),
        _quat_wxyz_to_mat_const(0.990268, -0.139172, 0.0, 0.0),
        "x",
        16,
    ),  # left_shoulder_roll_link
    (np.array([0.0, 0.00624, -0.1032], dtype=np.float64), None, "z", 17),      # left_shoulder_yaw_link
    (np.array([0.015783, 0.0, -0.080518], dtype=np.float64), None, "y", 18),   # left_elbow_link
    (np.array([0.1, 0.00188791, -0.01], dtype=np.float64), None, "x", 19),     # left_wrist_roll_link
    (np.array([0.038, 0.0, 0.0], dtype=np.float64), None, "y", 20),            # left_wrist_pitch_link
    (np.array([0.046, 0.0, 0.0], dtype=np.float64), None, "z", 21),            # left_wrist_yaw_link
)

_RIGHT_ARM_CHAIN = (
    (
        np.array([0.0039563, -0.10021, 0.23778], dtype=np.float64),
        _quat_wxyz_to_mat_const(0.990264, -0.139201, 1.38722e-05, 9.86868e-05),
        "y",
        22,
    ),  # right_shoulder_pitch_link
    (
        np.array([0.0, -0.038, -0.013831], dtype=np.float64),
        _quat_wxyz_to_mat_const(0.990268, 0.139172, 0.0, 0.0),
        "x",
        23,
    ),  # right_shoulder_roll_link
    (np.array([0.0, -0.00624, -0.1032], dtype=np.float64), None, "z", 24),     # right_shoulder_yaw_link
    (np.array([0.015783, 0.0, -0.080518], dtype=np.float64), None, "y", 25),   # right_elbow_link
    (np.array([0.1, -0.00188791, -0.01], dtype=np.float64), None, "x", 26),    # right_wrist_roll_link
    (np.array([0.038, 0.0, 0.0], dtype=np.float64), None, "y", 27),            # right_wrist_pitch_link
    (np.array([0.046, 0.0, 0.0], dtype=np.float64), None, "z", 28),            # right_wrist_yaw_link
)


def _rot_axis_np(axis: str, theta: np.ndarray) -> np.ndarray:
    c = np.cos(theta)
    s = np.sin(theta)
    z = np.zeros_like(c)
    o = np.ones_like(c)
    if axis == "x":
        return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)
    if axis == "y":
        return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def compute_wrist_fk18_np(arm_state: np.ndarray) -> np.ndarray:
    """Compute 18-D wrist FK features from `arm_state` of shape `(..., 35)`."""
    arr = np.asarray(arm_state, dtype=np.float64)
    orig_shape = arr.shape[:-1]
    assert arr.shape[-1] == 35, f"Expected (..., 35) arm_state, got {arr.shape}"
    flat = arr.reshape(-1, 35)
    q = flat[:, :29]

    a = flat[:, 29:32]
    b = flat[:, 32:35]
    a = a / np.clip(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9, None)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.clip(np.linalg.norm(b, axis=-1, keepdims=True), 1e-9, None)
    R_w = np.stack([a, b, np.cross(a, b)], axis=-1)
    p_w = np.zeros((len(flat), 3), dtype=np.float64)

    for pos, bR, axis, jidx in _WAIST_CHAIN:
        if np.any(pos):
            p_w = p_w + R_w @ pos
        if bR is not None:
            R_w = R_w @ bR
        R_w = R_w @ _rot_axis_np(axis, q[:, jidx])

    outs = []
    for chain in (_LEFT_ARM_CHAIN, _RIGHT_ARM_CHAIN):
        p = p_w.copy()
        R = R_w.copy()
        for pos, bR, axis, jidx in chain:
            p = p + R @ pos
            if bR is not None:
                R = R @ bR
            R = R @ _rot_axis_np(axis, q[:, jidx])
        outs.append((p, R[:, :, 0], R[:, :, 1]))

    (pL, fwdL, sideL), (pR, fwdR, sideR) = outs
    fk12 = np.concatenate([pL, pR, fwdL, fwdR, sideL, sideR], axis=-1).astype(np.float32)
    return fk12.reshape(*orig_shape, 18)


_TORCH_CHAINS = tuple(tuple((tuple(pos.tolist()), None if rot is None else tuple(map(tuple, rot.tolist())), axis, idx)
                            for pos, rot, axis, idx in chain)
                      for chain in (_WAIST_CHAIN, _LEFT_ARM_CHAIN, _RIGHT_ARM_CHAIN))


def _rot_axis_torch(axis: str, theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    if axis == "x":
        return torch.stack([torch.stack([o, z, z], -1), torch.stack([z, c, -s], -1), torch.stack([z, s, c], -1)], -2)
    if axis == "y":
        return torch.stack([torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1)], -2)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def compute_wrist_fk18_torch(arm_state: torch.Tensor) -> torch.Tensor:
    """CUDA-Graph & torch.compile(fullgraph=True) compatible PyTorch wrist FK."""
    orig_shape = arm_state.shape[:-1]
    flat = arm_state.reshape(-1, arm_state.shape[-1])[:, :35].float()
    q = flat[:, :29]

    a = flat[:, 29:32]
    b = flat[:, 32:35]
    a = a / torch.linalg.norm(a, dim=-1, keepdim=True).clamp(min=1e-9)
    b = b - (a * b).sum(dim=-1, keepdim=True) * a
    b = b / torch.linalg.norm(b, dim=-1, keepdim=True).clamp(min=1e-9)
    R_w = torch.stack([a, b, torch.linalg.cross(a, b, dim=-1)], dim=-1)
    p_w = torch.zeros((flat.shape[0], 3), device=flat.device, dtype=torch.float32)

    for pos_np, bR_np, axis, jidx in _TORCH_CHAINS[0]:
        pos = flat.new_tensor(pos_np)
        p_w = p_w + torch.matmul(R_w, pos)
        if bR_np is not None:
            R_w = torch.matmul(R_w, flat.new_tensor(bR_np))
        R_w = torch.matmul(R_w, _rot_axis_torch(axis, q[:, jidx]))

    outs = []
    for chain in _TORCH_CHAINS[1:]:
        p = p_w.clone()
        R = R_w.clone()
        for pos_np, bR_np, axis, jidx in chain:
            p = p + torch.matmul(R, flat.new_tensor(pos_np))
            if bR_np is not None:
                R = torch.matmul(R, flat.new_tensor(bR_np))
            R = torch.matmul(R, _rot_axis_torch(axis, q[:, jidx]))
        outs.append((p, R[:, :, 0], R[:, :, 1]))

    (pL, fwdL, sideL), (pR, fwdR, sideR) = outs
    fk12 = torch.cat([pL, pR, fwdL, fwdR, sideL, sideR], dim=-1)
    return fk12.reshape(*orig_shape, 18)
