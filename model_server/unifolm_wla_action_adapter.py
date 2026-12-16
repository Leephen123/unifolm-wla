import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

_WORKSPACE_ROOT = str(Path(__file__).resolve().parents[1])
if _WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, _WORKSPACE_ROOT)

from unifolm_wla.dataloader.multi_source_dataset.action_mapping import SLICES, STATE_SLICES, map_state  # noqa: E402
from unifolm_wla.dataloader.multi_source_dataset.se3_utils import (  # noqa: E402
    matrix_to_rot6d, matrix_to_rotvec, pose_to_se3, se3_inverse, rotvec_to_matrix,
)

_ACTIVE_SLOT_SPECS: List[Tuple[str, "str | Tuple[str, ...]", Optional[str], bool]] = [
    ("left_ee", "left_xyz_rotvec", "left_xyz_rot6d", True),
    ("left_gripper", "left_gripper", None, False),
    ("right_ee", "right_xyz_rotvec", "right_xyz_rot6d", True),
    ("right_gripper", "right_gripper", None, False),
    ("waist_joint", "waist_joint", None, False),
    ("base_command", ("base_vx_vy", "base_vw", "height"), None, False),
    ("left_leg_joint", "left_leg_joint", None, False),
    ("right_leg_joint", "right_leg_joint", None, False),
]


def _raw_width(raw_key: "str | Tuple[str, ...]") -> int:
    keys = raw_key if isinstance(raw_key, tuple) else (raw_key,)
    return sum(SLICES[k].stop - SLICES[k].start for k in keys)


def _gather_raw(unnorm: np.ndarray, raw_key: "str | Tuple[str, ...]") -> np.ndarray:
    """Concatenate one or more (possibly non-contiguous) SLICES columns of a
    (T, 54) unified action chunk into one (T, width) block, in `raw_key` order."""
    keys = raw_key if isinstance(raw_key, tuple) else (raw_key,)
    return np.concatenate([unnorm[:, SLICES[k]] for k in keys], axis=1)


def build_active_rot6d_layout() -> List[Tuple[str, int, int, bool]]:
    """Column layout of the active-rot6d intermediate representation.

    Returns [(name, c_start, c_end, is_rot9d), ...].
    """
    layout = []
    col = 0
    for name, raw_key, _state_key, is_rot9d in _ACTIVE_SLOT_SPECS:
        width = 9 if is_rot9d else _raw_width(raw_key)
        layout.append((name, col, col + width, is_rot9d))
        col += width
    return layout


ACTIVE_DIM = build_active_rot6d_layout()[-1][2]
_ACTIVE_LAYOUT = build_active_rot6d_layout()
_ACTIVE_LAYOUT_MAP = {name: (c0, c1) for name, c0, c1, _ in _ACTIVE_LAYOUT}


def build_unitree_fullbody_action_mask() -> np.ndarray:
    mask = np.zeros(SLICES["right_leg_joint"].stop, dtype=bool)
    for _name, raw_key, _state_key, _is_rot9d in _ACTIVE_SLOT_SPECS:
        for k in (raw_key if isinstance(raw_key, tuple) else (raw_key,)):
            mask[SLICES[k]] = True
    return mask


def _rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """(...,6) rot6d -> (...,3,3) via Gram-Schmidt (same convention as
    `se3_utils.matrix_to_rot6d`'s inverse)."""
    shape = rot6d.shape[:-1]
    r = rot6d.reshape(-1, 6)
    a1, a2 = r[:, 0:3], r[:, 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=1, keepdims=True) + 1e-8)
    dot = np.sum(b1 * a2, axis=1, keepdims=True)
    b2 = a2 - dot * b1
    b2 = b2 / (np.linalg.norm(b2, axis=1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2, axis=1)
    R = np.stack([b1, b2, b3], axis=-1)
    return R.reshape(*shape, 3, 3)


def _compose_ee9(anchor_9: np.ndarray, rel_6_chunk: np.ndarray) -> np.ndarray:
    """Compose a (T,6) xyz+rotvec relative action chunk onto a (9,) xyz+rot6d
    absolute state anchor (EE convention: STATE_SLICES["*_xyz_rot6d"]).

    Returns (T,9) absolute xyz+rot6d.
    """
    xyz_curr = anchor_9[:3]
    R_curr = _rot6d_to_matrix(anchor_9[3:9].reshape(1, 6))[0]
    T_curr = pose_to_se3(xyz_curr, R_curr)  # (4,4)

    R_rel = rotvec_to_matrix(rel_6_chunk[:, 3:6])  # (T,3,3)
    T_rel = pose_to_se3(rel_6_chunk[:, :3], R_rel)  # (T,4,4)
    T_abs = T_curr @ T_rel  # (T,4,4) broadcast

    xyz_abs = T_abs[:, :3, 3]
    rot6d_abs = matrix_to_rot6d(T_abs[:, :3, :3])
    return np.concatenate([xyz_abs, rot6d_abs], axis=1).astype(np.float32)  # (T,9)


def _compose_base9(anchor_6: np.ndarray, rel_6_chunk: np.ndarray) -> np.ndarray:
    """Same as `_compose_ee9`, but the state anchor is xyz+rotvec (6,) — unlike
    the EE slots, `map_state` stores the base pose as xyz+rotvec (via
    `pose_to_xyz_rotvec_from_format(..., "xyz_quat")`), NOT xyz+rot6d.

    Returns (T,9) absolute xyz+rot6d.
    """
    xyz_curr = anchor_6[:3]
    R_curr = rotvec_to_matrix(anchor_6[3:6].reshape(1, 3))[0]
    T_curr = pose_to_se3(xyz_curr, R_curr)

    R_rel = rotvec_to_matrix(rel_6_chunk[:, 3:6])
    T_rel = pose_to_se3(rel_6_chunk[:, :3], R_rel)
    T_abs = T_curr @ T_rel

    xyz_abs = T_abs[:, :3, 3]
    rot6d_abs = matrix_to_rot6d(T_abs[:, :3, :3])
    return np.concatenate([xyz_abs, rot6d_abs], axis=1).astype(np.float32)


def normalized_chunk_to_active_rot6d(
    pred_norm: np.ndarray,      # (T, 54) normalized unified action
    state_unnorm: np.ndarray,   # (60,) unnormalized unified state
    offset: np.ndarray,         # (54,) action norm offset
    scale: np.ndarray,          # (54,) action norm scale
) -> np.ndarray:
    """Unnormalize -> relative-to-absolute compose (EE/base) -> active-rot6d layout.

    Returns (T, ACTIVE_DIM) float32.
    """
    unnorm = (pred_norm * scale + offset).astype(np.float32)  # (T, 54)
    T = unnorm.shape[0]
    layout = _ACTIVE_LAYOUT
    out = np.zeros((T, ACTIVE_DIM), dtype=np.float32)

    for (name, raw_key, state_key, is_rot9d), (_, c0, c1, _) in zip(_ACTIVE_SLOT_SPECS, layout):
        chunk = _gather_raw(unnorm, raw_key)
        if not is_rot9d:
            out[:, c0:c1] = chunk
            continue
        anchor = state_unnorm[STATE_SLICES[state_key]]
        out[:, c0:c1] = _compose_base9(anchor, chunk) if name == "base" else _compose_ee9(anchor, chunk)
    return out


def active_rot6d_to_wbc50(active: np.ndarray) -> np.ndarray:
    layout = _ACTIVE_LAYOUT_MAP
    T = active.shape[0]
    out = np.zeros((T, 50), dtype=np.float32)

    def _ee9_to_xyzrpy(c0: int, c1: int) -> np.ndarray:
        blk = active[:, c0:c1]
        xyz = blk[:, :3]
        rpy = Rotation.from_matrix(_rot6d_to_matrix(blk[:, 3:9])).as_euler("xyz")
        return np.concatenate([xyz, rpy], axis=1)

    c0, c1 = layout["left_ee"]
    out[:, 0:6] = _ee9_to_xyzrpy(c0, c1)
    c0, c1 = layout["left_fig6d"]
    out[:, 6:12] = active[:, c0:c1]
    c0, c1 = layout["right_ee"]
    out[:, 12:18] = _ee9_to_xyzrpy(c0, c1)
    c0, c1 = layout["right_fig6d"]
    out[:, 18:24] = active[:, c0:c1]
    c0, c1 = layout["waist_joint"]
    out[:, 24:27] = active[:, c0:c1]
    # [27:31] left as zero padding — client does not read these dims.
    c0, c1 = layout["base"]
    blk = active[:, c0:c1]
    out[:, 31:34] = blk[:, :3]
    out[:, 34:38] = Rotation.from_matrix(_rot6d_to_matrix(blk[:, 3:9])).as_quat()  # xyzw
    c0, c1 = layout["left_leg_joint"]
    out[:, 38:44] = active[:, c0:c1]
    c0, c1 = layout["right_leg_joint"]
    out[:, 44:50] = active[:, c0:c1]
    return out

# ---------------------------------------------------------------------------
# Observation adapter: wbc client `state_dict` payload -> unified 60-dim state.
# ---------------------------------------------------------------------------

@dataclass
class _MinimalSourceConfig:
    """Just enough of `DatasetSourceConfig` for `map_state` (dual_with_legs branch)."""
    arm_type: str = "dual_with_legs"
    ee_format: str = "xyz_rpy"


_WBC_STATE_KEY_MAP: Dict[str, str] = {
    "observation.state.left_ee_pose_gripper_base": "left_ee_pose",
    "observation.state.right_ee_pose_gripper_base": "right_ee_pose",
    "observation.state.state_base_pose": "base_pose",
    "observation.state.left_fig6d": "left_fig6d",
    "observation.state.right_fig6d": "right_fig6d",
    "observation.state.waist_state_joint": "waist_joint",
    "observation.state.left_leg": "left_leg",
    "observation.state.right_leg": "right_leg",
}

WBC_IMAGE_ROLES = ["head_left", "cam_wrist_left", "cam_wrist_right"]
WBC_STEREO_IMAGE_ROLES = ["head_left", "head_right", "cam_wrist_left", "cam_wrist_right"]
WBC_IMAGE_KEY_ROLE_PAIRS: List[Tuple[str, str]] = [
    ("observation.images.cam_left_high", "head_left"),
    ("observation.images.cam_right_high", "head_right"),
    ("observation.images.cam_left_wrist", "cam_wrist_left"),
    ("observation.images.cam_right_wrist", "cam_wrist_right"),
]


def pad_resize_rgb_array(
    img_rgb: np.ndarray,
    target_size_wh: Tuple[int, int] = (448, 320),
) -> np.ndarray:
    """Apply the exact same center-pad + bilinear resize as training (`full_pipeline.pad_resize`)."""
    from PIL import Image
    from unifolm_wla.dataloader.full_pipeline import pad_resize

    pil = Image.fromarray(np.asarray(img_rgb, dtype=np.uint8), mode="RGB")
    resized = pad_resize(pil, size=(int(target_size_wh[0]), int(target_size_wh[1])))
    return np.asarray(resized, dtype=np.uint8)


def extract_wbc_images_and_roles(
    obs: dict,
    *,
    input_bgr: bool = True,
    target_size_wh: Optional[Tuple[int, int]] = (448, 320),
) -> Tuple[List[np.ndarray], List[str], List[int]]:
    """Pair present observation image keys directly with roles and PRoPE camera_ids.

    Preserves the legacy 3-camera contract when `cam_right_high` is absent
    (`[head_left, cam_wrist_left, cam_wrist_right]`, `camera_ids=[0, 0, 0]`) and
    supports explicit 4-camera stereo input when `cam_right_high` is provided
    (`[head_left, head_right, cam_wrist_left, cam_wrist_right]`, `camera_ids=[1, 2, 0, 0]`).
    """
    from unifolm_wla.model.modules.vlm.prope import default_camera_ids_for_roles

    images: List[np.ndarray] = []
    roles: List[str] = []
    for key, role in WBC_IMAGE_KEY_ROLE_PAIRS:
        if key not in obs or obs[key] is None:
            continue
        arr = np.asarray(obs[key])
        if arr.ndim == 4:
            arr = arr[-1]
        if input_bgr:
            arr = arr[..., ::-1].copy()
        if target_size_wh is not None and (arr.shape[1], arr.shape[0]) != (
            int(target_size_wh[0]),
            int(target_size_wh[1]),
        ):
            arr = pad_resize_rgb_array(arr, target_size_wh=target_size_wh)
        images.append(np.asarray(arr, dtype=np.uint8))
        roles.append(role)
    camera_ids = default_camera_ids_for_roles(roles)
    return images, roles, camera_ids


def build_state_dict_from_wbc_obs(payload: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Map the wbc client's `state_dict` payload to the unified 60-dim state.

    Returns (state_unnorm, state_mask), both (60,) — NOT normalized; caller is
    responsible for normalization via the checkpoint's own norm stats.
    """
    state_dict_raw = payload["state_dict"]
    mapped = {}
    for wbc_key, field_name in _WBC_STATE_KEY_MAP.items():
        if wbc_key in state_dict_raw:
            mapped[field_name] = np.asarray(state_dict_raw[wbc_key], dtype=np.float32)
    state_unnorm, state_mask = map_state(_MinimalSourceConfig(), mapped)
    return state_unnorm, state_mask


# ---------------------------------------------------------------------------
# Online Root-Ray pelvis->RGB pose computation, strict sync guard & 47/114 protocol
# ---------------------------------------------------------------------------
_LEGACY_KNOWN_ROOT_SNS = {"5", "6", "8"}
_WAIST_TO_TORSO_XYZ = np.array([-0.0039635, 0.0, 0.044], dtype=np.float64)


def _rot_axis(axis: int, angle: float) -> np.ndarray:
    c, s = float(np.cos(angle)), float(np.sin(angle))
    r = np.eye(3, dtype=np.float64)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r[i, i] = r[j, j] = c
    r[i, j], r[j, i] = -s, s
    return r


def _normalize_robot_sn(value) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None
    s = str(value).strip()
    if not s:
        return None
    return str(int(s)) if s.isdigit() else s


def _parse_strict_bool(value) -> Tuple[bool, Optional[bool]]:
    """Accept ONLY real bool / np.bool_; reject strings like 'False', ints, or arbitrary objects."""
    if isinstance(value, (bool, np.bool_)):
        return True, bool(value)
    return False, None


def compute_root_from_rgb_3x4(
    waist_rad,
    *,
    calibration: dict,
    root_sn: Optional[str] = None,
) -> np.ndarray:
    """Compute [3, 4] float32 T_pelvis_from_RGB from raw waist (yaw, roll, pitch) in radians."""
    w = np.asarray(waist_rad, dtype=np.float64).ravel()
    if w.size == 29:
        w = w[12:15]
    if w.shape != (3,) or not np.isfinite(w).all():
        raise ValueError(f"Expected finite 3-dim waist or 29-dim G1 joint positions, got shape {w.shape}")
    yaw, roll, pitch = float(w[0]), float(w[1]), float(w[2])
    mount_xyz = np.asarray(calibration["mount_xyz"], dtype=np.float64)
    mount_rpy = np.asarray(calibration["original_mount_rpy"], dtype=np.float64)
    norm_sn = _normalize_robot_sn(root_sn)
    if norm_sn is not None:
        by_sn = {_normalize_robot_sn(k): v for k, v in (calibration.get("mount_rpy_by_sn") or {}).items()}
        if norm_sn in by_sn:
            mount_rpy = np.asarray(by_sn[norm_sn], dtype=np.float64)
    optical_offset = np.asarray(calibration["optical_offset"], dtype=np.float64)
    optical_axes = np.asarray(calibration["optical_axes"], dtype=np.float64)

    rz = _rot_axis(2, yaw)
    torso = rz @ _rot_axis(0, roll) @ _rot_axis(1, pitch)
    r_mount = _rot_axis(2, float(mount_rpy[2])) @ _rot_axis(1, float(mount_rpy[1])) @ _rot_axis(0, float(mount_rpy[0]))
    center = mount_xyz + r_mount @ optical_offset
    T = np.zeros((3, 4), dtype=np.float64)
    T[:3, :3] = torso @ r_mount @ optical_axes
    T[:3, 3] = rz @ _WAIST_TO_TORSO_XYZ + torso @ center
    return T.astype(np.float32)


def _quat_wxyz_to_standardized_imu_6d(quat_wxyz: np.ndarray) -> np.ndarray:
    """Exact match to mpds_to_delta_yaw.compute_imu_standardized_6d for a single wxyz quaternion."""
    q = np.asarray(quat_wxyz, dtype=np.float64).ravel()
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError(f"Expected finite wxyz quaternion (4,), got {q.shape}")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("Zero-norm IMU quaternion")
    w, x, y, z = q / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    yaw_inv = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_std = yaw_inv @ R
    return np.concatenate([R_std[:, 0], R_std[:, 1]], axis=0).astype(np.float32)


def assemble_raw_state47(obs: dict) -> np.ndarray:
    """Assemble training-order raw 47-dim state: body_joint(29) + imu_6d(6) + hand_state(12).

    Refuses to zero-pad when client sends only legacy EE/gripper keys.
    """
    bj = obs.get("observation.state.body_joint")
    hs = obs.get("observation.state.hand_state")
    imu6 = obs.get("observation.state.imu_6d")
    imu_q = obs.get("observation.state.imu_quat_wxyz")
    if bj is None or hs is None or (imu6 is None and imu_q is None):
        raise ValueError(
            "Full-pipeline 47-dim checkpoint requires raw observation.state.body_joint (29), "
            "observation.state.hand_state (12), and observation.state.imu_6d (6) or imu_quat_wxyz (4); "
            "refusing to fabricate missing joints from legacy EE/gripper keys."
        )
    bj_arr = np.asarray(bj, dtype=np.float64)
    if bj_arr.ndim >= 2:
        bj_arr = bj_arr[-1]
    bj_arr = bj_arr.ravel()
    hs_arr = np.asarray(hs, dtype=np.float64)
    if hs_arr.ndim >= 2:
        hs_arr = hs_arr[-1]
    hs_arr = hs_arr.ravel()
    if bj_arr.shape != (29,) or not np.isfinite(bj_arr).all():
        raise ValueError(f"Expected finite 29-dim body_joint, got {bj_arr.shape}")
    if hs_arr.shape != (12,) or not np.isfinite(hs_arr).all():
        raise ValueError(f"Expected finite 12-dim hand_state, got {hs_arr.shape}")
    if imu6 is not None:
        imu_arr = np.asarray(imu6, dtype=np.float64)
        if imu_arr.ndim >= 2:
            imu_arr = imu_arr[-1]
        imu_arr = imu_arr.ravel()
        if imu_arr.shape != (6,) or not np.isfinite(imu_arr).all():
            raise ValueError(f"Expected finite 6-dim imu_6d, got {imu_arr.shape}")
    else:
        q_arr = np.asarray(imu_q, dtype=np.float64)
        if q_arr.ndim >= 2:
            q_arr = q_arr[-1]
        imu_arr = _quat_wxyz_to_standardized_imu_6d(q_arr)
    state47 = np.concatenate([bj_arr, imu_arr, hs_arr], axis=0).astype(np.float32)
    assert state47.shape == (47,) and np.isfinite(state47).all()
    return state47


class SessionStateHistoryBuffer:
    """Per-session timestamped 47-dim state history buffer (50 frames @ 10Hz = [-5.0..-0.1]s)."""

    def __init__(self, history_frames: int = 50, step_sec: float = 0.1) -> None:
        self.history_frames = int(history_frames)
        self.step_sec = float(step_sec)
        self._times: List[float] = []
        self._states: List[np.ndarray] = []

    def reset(self) -> None:
        self._times.clear()
        self._states.clear()

    def push_and_query(self, timestamp_s: float, state47: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Push current (timestamp_s, state47) and return (hist_raw [50,47], hist_valid [50] bool)."""
        ts = float(timestamp_s)
        if not np.isfinite(ts):
            raise ValueError(f"Non-finite observation timestamp: {timestamp_s!r}")
        if self._times and ts < self._times[-1]:
            # Non-monotonic timestamp indicates a session reset or clock jump: clear buffer safely.
            self.reset()
        st = np.asarray(state47, dtype=np.float32).copy()
        if st.shape != (47,) or not np.isfinite(st).all():
            raise ValueError(f"Invalid state47 shape/values: {st.shape}")
        self._times.append(ts)
        self._states.append(st)
        # Trim entries older than (history_frames + 5) * step_sec
        cutoff = ts - (self.history_frames + 10) * self.step_sec
        while len(self._times) > 1 and self._times[0] < cutoff:
            self._times.pop(0)
            self._states.pop(0)

        t_arr = np.asarray(self._times, dtype=np.float64)
        offsets = np.arange(-self.history_frames, 0, dtype=np.float64) * self.step_sec
        targets = ts + offsets
        pos = np.searchsorted(t_arr, targets, side="right") - 1
        hist_valid = pos >= 0
        hist_raw = np.zeros((self.history_frames, 47), dtype=np.float32)
        for i, (ok, p_idx) in enumerate(zip(hist_valid, pos)):
            if ok:
                hist_raw[i] = self._states[int(p_idx)]
        return hist_raw, hist_valid

    def build_standard_inputs(
        self, timestamp_s: float, state47: np.ndarray, state_offset: np.ndarray, state_scale: np.ndarray
    ) -> Dict[str, np.ndarray]:
        from unifolm_wla.dataloader.full_pipeline import pack_state
        from unifolm_wla.dataloader.state_history import pack_history

        hist_raw, hist_valid = self.push_and_query(timestamp_s, state47)
        so = np.asarray(state_offset, dtype=np.float32)
        ss = np.asarray(state_scale, dtype=np.float32)
        assert so.shape == ss.shape == (47,), f"Expected 47-dim state stats, got {so.shape}/{ss.shape}"
        state60, state_mask60 = pack_state((state47 - so) / ss)
        hist60, hist_mask60 = pack_history(hist_raw, hist_valid, so, ss)
        return {
            "state": state60,
            "state_mask": state_mask60,
            "state_history": hist60,
            "state_history_mask": hist_mask60,
            "raw_states_51x47": np.concatenate([hist_raw, state47[None]], axis=0),
            "history_valid_51": np.concatenate([hist_valid.astype(np.float32), np.array([1.0], dtype=np.float32)]),
        }


def decode_action114(
    pred_norm: np.ndarray,
    action_offset: np.ndarray,
    action_scale: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Unnormalize [50, 114] action114 in exact mpds_backend field order with geometric validation."""
    pn = np.asarray(pred_norm, dtype=np.float64)
    ao = np.asarray(action_offset, dtype=np.float64)
    asc = np.asarray(action_scale, dtype=np.float64)
    if pn.ndim != 2 or pn.shape[1] != 114 or not np.isfinite(pn).all():
        raise ValueError(f"Expected finite [T, 114] action prediction, got {pn.shape}")
    if ao.shape != (114,) or asc.shape != (114,):
        raise ValueError(f"Expected 114-dim action stats, got {ao.shape}/{asc.shape}")
    unnorm = (pn * asc + ao).astype(np.float32)
    T = unnorm.shape[0]
    root_delta_prev_yaw = unnorm[:, 0:3]                     # [T, 3]
    body_11kp_xyz = unnorm[:, 3:36].reshape(T, 11, 3)        # [T, 11, 3]
    body_11kp_rot6d = unnorm[:, 36:102].reshape(T, 11, 6)    # [T, 11, 6]
    # Validate 6D rotations produce valid SO(3) matrices
    rotmats = np.empty((T, 11, 3, 3), dtype=np.float32)
    for t_i in range(T):
        for k_i in range(11):
            rm = _rot6d_to_matrix(body_11kp_rot6d[t_i, k_i])
            if not np.isfinite(rm).all() or abs(float(np.linalg.det(rm)) - 1.0) > 1e-3:
                raise ValueError(f"Invalid SO(3) rotation at step {t_i} kp {k_i}")
            rotmats[t_i, k_i] = rm
    hand_cmd = unnorm[:, 102:114]                            # [T, 12] = left(6) + right(6)
    return {
        "action.raw_114": unnorm[None],
        "action.root_delta_prev_yaw": root_delta_prev_yaw[None],
        "action.body_11kp_xyz": body_11kp_xyz[None],
        "action.body_11kp_rot6d": body_11kp_rot6d[None],
        "action.body_11kp_rotmat": rotmats[None],
        "action.left_hand_cmd": hand_cmd[:, 0:6][None],
        "action.right_hand_cmd": hand_cmd[:, 6:12][None],
    }


def encode_action114(decoded: Dict[str, np.ndarray], action_offset: np.ndarray, action_scale: np.ndarray) -> np.ndarray:
    """Inverse of decode_action114 for roundtrip verification."""
    root_d = np.asarray(decoded["action.root_delta_prev_yaw"][0], dtype=np.float32)
    xyz = np.asarray(decoded["action.body_11kp_xyz"][0], dtype=np.float32).reshape(len(root_d), 33)
    rot6d = np.asarray(decoded["action.body_11kp_rot6d"][0], dtype=np.float32).reshape(len(root_d), 66)
    lh = np.asarray(decoded["action.left_hand_cmd"][0], dtype=np.float32)
    rh = np.asarray(decoded["action.right_hand_cmd"][0], dtype=np.float32)
    unnorm = np.concatenate([root_d, xyz, rot6d, lh, rh], axis=-1)
    return ((unnorm - np.asarray(action_offset, dtype=np.float32)) / np.asarray(action_scale, dtype=np.float32)).astype(np.float32)


class OnlineRootRayPoseResolver:
    """Strict causal pelvis->RGB pose resolver for online serving (Section 5.2).

    Decision order:
      1. Explicit `geometry_valid` (and explicit `extrinsics.valid` alias ONLY);
         rejects strings/wrong types/conflicts/False WITHOUT falling back to waist FK.
      2. Pre-synced `T_root_from_rgb` validation (shape 3x4 or 4x4 with bottom [0,0,0,1],
         finite, max|R^T R - I| < 1e-4, |det(R) - 1| < 1e-4, optional calibration_id check);
         malformed matrix returns False WITHOUT falling back to waist FK.
      3. Causal online waist FK ONLY when no pre-synced matrix is present:
         requires verified robot_sn in {5,6,8}, head image, finite raw waist(3),
         and strictly causal timestamp diff 0 <= head_ts - waist_ts <= max_sync_gap_ms.
    """

    def __init__(
        self,
        calibration_path: str,
        *,
        default_robot_sn: Optional[str] = None,
        max_sync_gap_ms: float = 50.0,
        head_role: str = "head_left",
        allow_online_fk: bool = True,
        consecutive_disable_alarm: int = 20,
    ) -> None:
        import json
        from collections import Counter
        from pathlib import Path

        self.calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        self.calibration_id = str(self.calibration.get("version", "legacy-rgb-root-v2"))
        self.default_robot_sn = _normalize_robot_sn(default_robot_sn)
        self.max_sync_gap_ms = float(max_sync_gap_ms)
        self.head_role = str(head_role)
        self.allow_online_fk = bool(allow_online_fk)
        self.consecutive_disable_alarm = int(consecutive_disable_alarm)
        self.consecutive_disabled = 0
        self.stats: Dict[str, int] = Counter()

    def _disable(self, reason: str) -> Tuple[np.ndarray, bool, str]:
        self.stats[f"disabled_{reason.split(':')[0]}"] += 1
        self.consecutive_disabled += 1
        return np.eye(3, 4, dtype=np.float32), False, reason

    def _accept(self, T: np.ndarray, reason: str) -> Tuple[np.ndarray, bool, str]:
        self.stats[f"valid_{reason.split(':')[0]}"] += 1
        self.consecutive_disabled = 0
        return T.astype(np.float32), True, reason

    def resolve(self, obs: dict, image_roles: List[str]) -> Tuple[np.ndarray, bool, str]:
        self.stats["total"] += 1
        if self.head_role not in image_roles:
            return self._disable("missing_head_image")

        # Step 1: Strict geometry_valid check BEFORE any pose/FK fallback.
        # Only accept `extrinsics["valid"]` as alias from an explicit extrinsics payload (never generic obs["valid"]).
        ext_dict = obs.get("extrinsics") if isinstance(obs.get("extrinsics"), dict) else None
        has_gv = "geometry_valid" in obs and obs["geometry_valid"] is not None
        has_ext_v = ext_dict is not None and "valid" in ext_dict and ext_dict["valid"] is not None

        gv_val: Optional[bool] = None
        if has_gv:
            ok_type, parsed = _parse_strict_bool(obs["geometry_valid"])
            if not ok_type:
                return self._disable("invalid_geometry_valid_type")
            gv_val = parsed
        if has_ext_v:
            ok_type, parsed_ext = _parse_strict_bool(ext_dict["valid"])
            if not ok_type:
                return self._disable("invalid_extrinsics_valid_type")
            if gv_val is not None and gv_val != parsed_ext:
                return self._disable("conflicting_geometry_valid")
            gv_val = parsed_ext

        if gv_val is False:
            return self._disable("explicit_geometry_valid_false")

        # Check optional calibration_id mismatch if client declared one
        req_cal = obs.get("root_ray_calibration_id") or (ext_dict.get("calibration_id") if ext_dict else None)
        if req_cal is not None and str(req_cal) != self.calibration_id:
            return self._disable(f"calibration_id_mismatch:{req_cal}")

        # Step 2: Pre-synced T_root_from_rgb validation (if key is present, NEVER fall back to FK on error!)
        has_presync = ("T_root_from_rgb" in obs and obs["T_root_from_rgb"] is not None) or (
            ext_dict is not None and "T_root_from_rgb" in ext_dict and ext_dict["T_root_from_rgb"] is not None
        )
        if has_presync:
            raw_T = obs["T_root_from_rgb"] if ("T_root_from_rgb" in obs and obs["T_root_from_rgb"] is not None) else ext_dict["T_root_from_rgb"]
            try:
                T_arr = np.asarray(raw_T, dtype=np.float64)
            except Exception:
                return self._disable("unparseable_presynced_pose")
            if T_arr.ndim != 2 or T_arr.shape not in ((3, 4), (4, 4)):
                return self._disable("bad_shape_presynced_pose")
            if not np.isfinite(T_arr).all():
                return self._disable("nonfinite_presynced_pose")
            if T_arr.shape == (4, 4):
                if not np.allclose(T_arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-4):
                    return self._disable("bad_bottom_row_presynced_pose")
                T_arr = T_arr[:3, :4]
            R = T_arr[:3, :3]
            ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
            det_err = abs(float(np.linalg.det(R)) - 1.0)
            if ortho_err >= 1e-4 or det_err >= 1e-4:
                return self._disable(f"invalid_so3_presynced_pose:ortho={ortho_err:.2e},det_err={det_err:.2e}")
            return self._accept(T_arr, "presynced_pose")

        # Step 3: Causal online waist FK (only when no pre-synced pose is provided)
        if not self.allow_online_fk:
            return self._disable("online_fk_disabled")

        sn = _normalize_robot_sn(obs.get("robot_sn") or obs.get("root_sn") or self.default_robot_sn)
        if sn is None:
            return self._disable("missing_robot_sn")
        if sn not in _LEGACY_KNOWN_ROOT_SNS:
            return self._disable(f"unknown_robot_sn:{sn}")

        head_ts = obs.get("head_image_timestamp_ns")
        waist_ts = obs.get("waist_state_timestamp_ns")
        if head_ts is None or waist_ts is None:
            return self._disable("missing_sync_timestamps")
        try:
            if isinstance(head_ts, bool) or isinstance(waist_ts, bool):
                raise TypeError("bool timestamp")
            delta_ms = (float(head_ts) - float(waist_ts)) / 1e6
        except Exception:
            return self._disable("invalid_timestamps")
        if not np.isfinite(delta_ms):
            return self._disable("nonfinite_timestamps")
        if delta_ms < 0.0:
            # Causal guard: reject future waist state (waist_ts > head_ts)!
            return self._disable(f"future_waist_timestamp:{delta_ms:.2f}ms")
        if delta_ms > self.max_sync_gap_ms:
            return self._disable(f"sync_gap_exceeded:{delta_ms:.2f}ms")

        waist = obs.get("observation.state.waist_raw")
        if waist is None and obs.get("observation.state.body_joint") is not None:
            bj = np.asarray(obs["observation.state.body_joint"], dtype=np.float64)
            if bj.ndim >= 2:
                bj = bj[-1]
            if bj.ravel().size == 29:
                waist = bj.ravel()[12:15]
        if waist is None and obs.get("observation.state.lower_body") is not None:
            lb = np.asarray(obs["observation.state.lower_body"], dtype=np.float64)
            if lb.ndim >= 2:
                lb = lb[-1]
            if lb.ravel().size >= 15:
                waist = lb.ravel()[12:15]
        if waist is None:
            return self._disable("missing_waist_state")
        try:
            w_arr = np.asarray(waist, dtype=np.float64).ravel()
        except Exception:
            return self._disable("invalid_waist_state")
        if w_arr.shape != (3,) or not np.isfinite(w_arr).all():
            return self._disable("invalid_waist_state")
        T = compute_root_from_rgb_3x4(w_arr, calibration=self.calibration, root_sn=sn)
        return self._accept(T, f"online_waist:gap={delta_ms:.2f}ms")
