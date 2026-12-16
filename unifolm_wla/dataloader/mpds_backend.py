"""High-performance MPDS episode reader for UnifoLM-WLA full-pipeline training.

Supports three layouts:
  1. ``packed`` episodes: each frame stores pre-packed long-history state
     (100 or 200 slots of arm_state 35 + hand_state 12), state_valid,
     50-step packed actions (arm_actions 5100 + hand_actions 600), and action_valid.
  2. ``single_frame`` episodes: each frame stores per-frame state (arm 35 + hand 12,
     or combined 47) and per-frame or 50-step packed actions, supporting both
     synchronous and asynchronous multi-rate sensor timestamps.
  3. ``delta_yaw_v2`` episodes (WR1 Data Spec v1 + ``mpds_to_delta_yaw`` two-stage):
     reads pre-extracted Freeze-V2 previous-root-yaw 6D numeric features cached from
     ``data_root_relative_prev_yaw_6D_v2.json`` and decodes exact camera frames
     directly from the original ``.mpds.mp4`` / ``.mpds`` / ``.mp4`` container without
     video re-encoding or copying.
"""

from __future__ import annotations

from collections import OrderedDict
from fractions import Fraction
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from PIL import Image

# Default candidate stream names in MPDS containers (WR1 v1, WLA, and openpi conventions).
MPDS_CAMERA_CANDIDATES: dict[str, tuple[str, ...]] = {
    "front_head": (
        "camera.front_head.rgb",
        "camera.front_head",
        "camera/front/rgb",
        "observation/images/front_head",
        "front_head",
    ),
    "fov_head": (
        "camera.fov_head.rgb",
        "camera.fov_head",
        "camera/fov/rgb",
        "observation/images/fov_head",
        "fov_head",
    ),
    "head_left": (
        "camera.head_left.rgb",
        "camera.head_left",
        "camera/head_left/rgb",
        "observation/images/head_left",
        "head_left",
    ),
    "head_right": (
        "camera.head_right.rgb",
        "camera.head_right",
        "camera/head_right/rgb",
        "observation/images/head_right",
        "head_right",
    ),
    "left_hand": (
        "camera.left_hand.rgb",
        "camera.left_hand",
        "camera/left/rgb",
        "observation/images/left_hand",
        "left_hand",
    ),
    "right_hand": (
        "camera.right_hand.rgb",
        "camera.right_hand",
        "camera/right/rgb",
        "observation/images/right_hand",
        "right_hand",
    ),
}

MPDS_FEATURE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "arm_state": ("robot/g1/arm_state", "robot/dualpiper/dof_positions", "arm_state"),
    "hand_state": ("robot/g1/hand_state", "robot/dualpiper/hand_state", "hand_state"),
    "state": ("robot/g1/state", "state"),
    "arm_actions": ("robot/g1/arm_actions", "robot/g1/arm_action", "robot/dualpiper/actions", "arm_actions", "arm_action"),
    "hand_actions": ("robot/g1/hand_actions", "robot/g1/hand_action", "robot/dualpiper/hand_actions", "hand_actions", "hand_action"),
    "actions": ("robot/g1/actions", "robot/g1/action", "actions", "action"),
    "state_valid": ("robot/g1/state_valid", "state_valid"),
    "action_valid": ("robot/g1/action_valid", "action_valid"),
    "prompt": ("task_description", "prompt/texts", "prompt", "task"),
}

ACTION_STEPS = 50
HISTORY_FRAMES = 50
HISTORY_STEP_SEC = 0.1  # 10 Hz history (-5.0s .. -0.1s)
PARQUET_HISTORY_SLOTS = {
    100: slice(-51, -1),
    200: slice(-101, -1, 2),
}

# Constants aligned bit-for-bit with wr/.agents/skills/mpds_to_delta_yaw & V2 long-history converter.
DELTA_YAW_JSON_FILENAME = "data_root_relative_prev_yaw_6D_v2.json"
DELTA_YAW_MARKER_FIELD = "mocap_freeze_marker_v2"
SELECT_11_INDICES = (0, 2, 3, 6, 7, 9, 10, 11, 12, 13, 14)

# Per-worker bounded LRU caches (spawn-safe).
_mpds_handles: OrderedDict[str, tuple[Any, dict[str, str], dict[str, Fraction]]] = OrderedDict()
_mpds_numeric_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
_mpds_delta_yaw_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
_HANDLE_CACHE_SIZE = 32
_NUMERIC_CACHE_SIZE = 32
_DELTA_YAW_CACHE_SIZE = 64


def _fraction_from_meta(meta_entry: dict[str, Any], default: Fraction = Fraction(1, 20)) -> Fraction:
    tb = meta_entry.get("time_base")
    if tb is None:
        return default
    return Fraction(tb)


def resolve_camera_roles(
    head_camera: str = "front_head",
    camera_roles: tuple[str, ...] | list[str] | None = None,
) -> tuple[str, ...]:
    """Resolve ordered MPDS camera stream roles for an episode."""
    if camera_roles is not None:
        roles = tuple(str(r) for r in camera_roles)
        if not roles:
            raise ValueError("camera_roles must be non-empty")
        if len(set(roles)) != len(roles):
            raise ValueError(f"Duplicate camera roles are forbidden: {roles!r}")
        return roles
    return (head_camera, "left_hand", "right_hand")


def resolve_mpds_schema(
    metadata: dict[str, Any],
    head_camera: str = "front_head",
    feature_map: dict[str, str] | None = None,
    *,
    camera_roles: tuple[str, ...] | list[str] | None = None,
    require_state_action: bool = True,
) -> dict[str, str]:
    """Resolve logical WLA roles to concrete MPDS feature stream names."""
    features = metadata.get("features", {})
    available = set(features.keys())
    overrides = dict(feature_map or {})
    resolved: dict[str, str] = {}

    def pick(role: str, candidates: tuple[str, ...], required: bool = False) -> None:
        if role in overrides and overrides[role]:
            key = overrides[role]
            if key not in available:
                raise KeyError(f"Configured MPDS feature {role}={key!r} not found in {sorted(available)}")
            resolved[role] = key
            return
        for cand in candidates:
            if cand in available:
                resolved[role] = cand
                return
        if required:
            raise KeyError(
                f"MPDS episode lacks required feature for role {role!r}; "
                f"tried {candidates}, available={sorted(available)}"
            )

    roles = resolve_camera_roles(head_camera, camera_roles)
    for cam_role in roles:
        pick(cam_role, MPDS_CAMERA_CANDIDATES.get(cam_role, (cam_role,)), required=True)
    # Reject accidental duplicate stream bindings (e.g. stereo left/right aliasing one stream).
    cam_stream_names = [resolved[r] for r in roles]
    if len(set(cam_stream_names)) != len(cam_stream_names):
        raise ValueError(
            f"Distinct camera roles {roles!r} resolved to duplicate MPDS streams: {cam_stream_names!r}"
        )

    for role, cands in MPDS_FEATURE_CANDIDATES.items():
        pick(role, cands, required=False)

    # Support split openpi-style naming where arm stream is named `state`/`action` alongside `hand_state`/`hand_action`.
    if "state" in resolved and "hand_state" in resolved and "arm_state" not in resolved:
        resolved["arm_state"] = resolved.pop("state")
    if "actions" in resolved and "hand_actions" in resolved and "arm_actions" not in resolved:
        resolved["arm_actions"] = resolved.pop("actions")

    if require_state_action:
        has_state = ("state" in resolved) or ("arm_state" in resolved and "hand_state" in resolved)
        has_actions = ("actions" in resolved) or ("arm_actions" in resolved and "hand_actions" in resolved)
        if not has_state:
            raise KeyError(f"MPDS episode lacks state streams; available={sorted(available)}")
        if not has_actions:
            raise KeyError(f"MPDS episode lacks action streams; available={sorted(available)}")

    return resolved


def _open_mpds(
    path: str,
    head_camera: str = "front_head",
    feature_map: dict[str, str] | None = None,
    *,
    camera_roles: tuple[str, ...] | list[str] | None = None,
    require_state_action: bool = True,
):
    """Return a cached (MPDataset, schema, time_bases) tuple with single-threaded FFmpeg decoding."""
    roles = resolve_camera_roles(head_camera, camera_roles)
    cache_key = f"{path}|{roles}|{sorted((feature_map or {}).items())}|{int(require_state_action)}"
    cached = _mpds_handles.get(cache_key)
    if cached is not None:
        _mpds_handles.move_to_end(cache_key)
        return cached

    if len(_mpds_handles) >= _HANDLE_CACHE_SIZE:
        _, (old_ds, _, _) = _mpds_handles.popitem(last=False)
        try:
            old_ds.close()
        except Exception:
            pass

    from mpds.dataset import MPDataset
    from mpds.device import mp_use_device

    with mp_use_device(num_threads=1):
        ds = MPDataset.open(str(path))
        meta = ds.metadata
        schema = resolve_mpds_schema(
            meta,
            head_camera=head_camera,
            feature_map=feature_map,
            camera_roles=roles,
            require_state_action=require_state_action,
        )
        time_bases = {
            k: _fraction_from_meta(meta["features"][k])
            for k in meta["features"]
        }
    entry = (ds, schema, time_bases)
    _mpds_handles[cache_key] = entry
    return entry


def clear_mpds_caches() -> None:
    """Close all cached MPDS handles and clear numeric caches."""
    while _mpds_handles:
        _, (ds, _, _) = _mpds_handles.popitem(last=False)
        try:
            ds.close()
        except Exception:
            pass
    _mpds_numeric_cache.clear()
    _mpds_delta_yaw_cache.clear()


def _extract_prompt(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)) and val:
        return str(val[0])
    if isinstance(val, dict):
        for k in ("prompt", "text", "task", "lang"):
            if k in val and val[k]:
                return str(val[k])
    return str(val)


def _read_stream_all(ds, key: str) -> tuple[np.ndarray, list[Any]]:
    """Read all (timestamp, value) pairs for a single non-video stream."""
    ts_list: list[float] = []
    vals: list[Any] = []
    for t, item in ds.select([key]).enumerate():
        ts_list.append(float(t))
        vals.append(item[key])
    return np.asarray(ts_list, dtype=np.float64), vals


def _read_single_frame_at_time(ds, key: str, t: Fraction, dt: Fraction):
    """Read the sample in [t, t + dt) for stream key via non-deprecated traverse."""
    from mpds._utils.interval import Interval

    window = Interval(t, t + dt)
    for _, _, val in ds.select([key]).traverse(time_range=window):
        return val
    # Fallback: expand slightly for minor timestamp rounding differences
    eps = dt / 2
    best_dist = None
    best_val = None
    for ts, _, val in ds.select([key]).traverse(time_range=Interval(max(Fraction(0), t - eps), t + dt + eps)):
        dist = abs(float(ts - t))
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_val = val
    if best_val is None:
        raise IndexError(f"No sample found for MPDS feature {key!r} near time={t} ({float(t):.4f}s)")
    return best_val


def _parse_state_sample(
    arm_val: Any | None,
    hand_val: Any | None,
    combined_val: Any | None,
    sv_val: Any | None,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Normalize a state sample into (states_2d_or_1d, state_valid_or_None, is_packed)."""
    if combined_val is not None:
        arr = np.asarray(combined_val, dtype=np.float64)
        if arr.ndim == 1 and arr.size == 47:
            return arr, None, False
        if arr.ndim == 2 and arr.shape[1] == 47 and arr.shape[0] in PARQUET_HISTORY_SLOTS:
            sv = np.ones(arr.shape[0], dtype=bool) if sv_val is None else np.asarray(sv_val, dtype=bool).ravel()
            return arr, sv, True
        if arr.ndim == 1 and (arr.size // 47) in PARQUET_HISTORY_SLOTS and arr.size % 47 == 0:
            steps = arr.size // 47
            sv = np.ones(steps, dtype=bool) if sv_val is None else np.asarray(sv_val, dtype=bool).ravel()
            return arr.reshape(steps, 47), sv, True
        raise ValueError(f"Unsupported combined state shape: {arr.shape}")

    arm = np.asarray(arm_val, dtype=np.float64)
    hand = np.asarray(hand_val, dtype=np.float64)
    if arm.ndim == 1 and arm.size == 35 and hand.ndim == 1 and hand.size == 12:
        return np.concatenate((arm, hand), axis=-1), None, False

    # Packed long-history state (100 or 200 slots)
    if arm.ndim == 2 and arm.shape[1] == 35 and hand.ndim == 2 and hand.shape == (arm.shape[0], 12):
        steps = arm.shape[0]
        if steps in PARQUET_HISTORY_SLOTS:
            sv = np.ones(steps, dtype=bool) if sv_val is None else np.asarray(sv_val, dtype=bool).ravel()
            return np.concatenate((arm, hand), axis=-1), sv, True
    if arm.ndim == 1 and arm.size % 35 == 0 and hand.ndim == 1 and hand.size % 12 == 0:
        steps = arm.size // 35
        if steps in PARQUET_HISTORY_SLOTS and hand.size // 12 == steps:
            sv = np.ones(steps, dtype=bool) if sv_val is None else np.asarray(sv_val, dtype=bool).ravel()
            return np.concatenate((arm.reshape(steps, 35), hand.reshape(steps, 12)), axis=-1), sv, True
    raise ValueError(f"Unsupported arm/hand state shapes: arm={arm.shape}, hand={hand.shape}")


def _parse_action_sample(
    arm_val: Any | None,
    hand_val: Any | None,
    combined_val: Any | None,
) -> tuple[np.ndarray, bool]:
    """Normalize an action sample into (action_array, is_packed_50x114)."""
    if combined_val is not None:
        arr = np.asarray(combined_val, dtype=np.float64)
        if arr.shape == (ACTION_STEPS, 114):
            return arr, True
        if arr.ndim == 1 and arr.size == ACTION_STEPS * 114:
            return arr.reshape(ACTION_STEPS, 114), True
        if arr.ndim == 1 and arr.size == 114:
            return arr, False
        raise ValueError(f"Unsupported combined action shape: {arr.shape}")

    arm = np.asarray(arm_val, dtype=np.float64)
    hand = np.asarray(hand_val, dtype=np.float64)
    if arm.shape == (ACTION_STEPS, 102) and hand.shape == (ACTION_STEPS, 12):
        return np.concatenate((arm, hand), axis=-1), True
    if arm.ndim == 1 and arm.size == ACTION_STEPS * 102 and hand.ndim == 1 and hand.size == ACTION_STEPS * 12:
        return np.concatenate((arm.reshape(ACTION_STEPS, 102), hand.reshape(ACTION_STEPS, 12)), axis=-1), True
    if arm.ndim == 1 and arm.size == 102 and hand.ndim == 1 and hand.size == 12:
        return np.concatenate((arm, hand), axis=-1), False
    raise ValueError(f"Unsupported arm/hand action shapes: arm={arm.shape}, hand={hand.shape}")


def load_mpds_numeric_streams(
    path: str,
    head_camera: str = "front_head",
    feature_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Load and cache all lightweight numeric streams of an MPDS episode in RAM."""
    cache_key = f"{path}|{head_camera}|{sorted((feature_map or {}).items())}"
    cached = _mpds_numeric_cache.get(cache_key)
    if cached is not None:
        _mpds_numeric_cache.move_to_end(cache_key)
        return cached

    if len(_mpds_numeric_cache) >= _NUMERIC_CACHE_SIZE:
        _mpds_numeric_cache.popitem(last=False)

    ds, schema, time_bases = _open_mpds(path, head_camera=head_camera, feature_map=feature_map)
    head_key = schema[head_camera]
    head_tb = time_bases[head_key]

    # Collect head camera timestamps (fast packet/timeline scan without video decode)
    head_ts = list(ds.select([head_key]).timeline)

    out: dict[str, Any] = {
        "schema": schema,
        "head_time_base": head_tb,
        "head_timestamps": head_ts,
        "head_ts_f64": np.asarray([float(t) for t in head_ts], dtype=np.float64),
    }

    # State stream(s)
    if "state" in schema:
        st_ts, st_vals = _read_stream_all(ds, schema["state"])
        first_arr, _, state_packed = _parse_state_sample(None, None, st_vals[0], None)
        out["state_packed"] = state_packed
        out["state_ts"] = st_ts
        if not state_packed:
            out["state_arr"] = np.stack([np.asarray(v, dtype=np.float64).reshape(47) for v in st_vals], axis=0)
    else:
        arm_ts, arm_vals = _read_stream_all(ds, schema["arm_state"])
        hand_ts, hand_vals = _read_stream_all(ds, schema["hand_state"])
        _, _, state_packed = _parse_state_sample(arm_vals[0], hand_vals[0], None, None)
        out["state_packed"] = state_packed
        out["state_ts"] = arm_ts
        if not state_packed:
            arm_arr = np.stack([np.asarray(v, dtype=np.float64).reshape(35) for v in arm_vals], axis=0)
            hand_arr = np.stack([np.asarray(v, dtype=np.float64).reshape(12) for v in hand_vals], axis=0)
            if len(arm_ts) == len(hand_ts) and np.allclose(arm_ts, hand_ts, atol=1e-6):
                out["state_arr"] = np.concatenate((arm_arr, hand_arr), axis=-1)
            else:
                # Align hand_state onto arm_state timeline via previous-value hold
                idx = np.clip(np.searchsorted(hand_ts, arm_ts + 1e-6, side="right") - 1, 0, len(hand_ts) - 1)
                out["state_arr"] = np.concatenate((arm_arr, hand_arr[idx]), axis=-1)

    # Action stream(s)
    if "actions" in schema:
        act_ts, act_vals = _read_stream_all(ds, schema["actions"])
        _, act_packed = _parse_action_sample(None, None, act_vals[0])
        out["action_packed"] = act_packed
        out["action_ts"] = act_ts
        if not act_packed:
            out["action_arr"] = np.stack([np.asarray(v, dtype=np.float64).reshape(114) for v in act_vals], axis=0)
        else:
            out["action_arr"] = np.stack(
                [np.asarray(v, dtype=np.float64).reshape(ACTION_STEPS, 114) for v in act_vals], axis=0
            )
    else:
        a_ts, a_vals = _read_stream_all(ds, schema["arm_actions"])
        h_ts, h_vals = _read_stream_all(ds, schema["hand_actions"])
        _, act_packed = _parse_action_sample(a_vals[0], h_vals[0], None)
        out["action_packed"] = act_packed
        out["action_ts"] = a_ts
        if not act_packed:
            a_arr = np.stack([np.asarray(v, dtype=np.float64).reshape(102) for v in a_vals], axis=0)
            h_arr = np.stack([np.asarray(v, dtype=np.float64).reshape(12) for v in h_vals], axis=0)
            if len(a_ts) == len(h_ts) and np.allclose(a_ts, h_ts, atol=1e-6):
                out["action_arr"] = np.concatenate((a_arr, h_arr), axis=-1)
            else:
                idx = np.clip(np.searchsorted(h_ts, a_ts + 1e-6, side="right") - 1, 0, len(h_ts) - 1)
                out["action_arr"] = np.concatenate((a_arr, h_arr[idx]), axis=-1)
        else:
            a_arr = np.stack([np.asarray(v, dtype=np.float64).reshape(ACTION_STEPS, 102) for v in a_vals], axis=0)
            h_arr = np.stack([np.asarray(v, dtype=np.float64).reshape(ACTION_STEPS, 12) for v in h_vals], axis=0)
            out["action_arr"] = np.concatenate((a_arr, h_arr), axis=-1)

    # Optional validity & prompt streams
    if "action_valid" in schema:
        av_ts, av_vals = _read_stream_all(ds, schema["action_valid"])
        out["action_valid_ts"] = av_ts
        out["action_valid"] = np.asarray([bool(np.asarray(v).ravel()[0]) for v in av_vals], dtype=bool)
    if "state_valid" in schema and not out["state_packed"]:
        sv_ts, sv_vals = _read_stream_all(ds, schema["state_valid"])
        out["state_valid_ts"] = sv_ts
        out["state_valid"] = np.asarray([bool(np.asarray(v).ravel()[0]) for v in sv_vals], dtype=bool)
    if "prompt" in schema:
        p_ts, p_vals = _read_stream_all(ds, schema["prompt"])
        out["prompt_ts"] = p_ts
        out["prompt_vals"] = [_extract_prompt(v) for v in p_vals]

    _mpds_numeric_cache[cache_key] = out
    return out


def inspect_mpds_episode(
    path: str | Path,
    head_camera: str = "front_head",
    feature_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Inspect an MPDS episode for preparation: detect layout, valid anchors, states, actions."""
    from mpds.dataset import MPDataset
    from mpds.device import mp_use_device

    path_str = str(Path(path).resolve(strict=True))
    with mp_use_device(num_threads=1):
        with MPDataset.open(path_str) as ds:
            meta = ds.metadata
            schema = resolve_mpds_schema(meta, head_camera=head_camera, feature_map=feature_map)
            head_key = schema[head_camera]
            head_tb = _fraction_from_meta(meta["features"][head_key])
            head_ts = list(ds.select([head_key]).timeline)
            head_ts_f64 = np.asarray([float(t) for t in head_ts], dtype=np.float64)
            num_frames = len(head_ts)
            if num_frames == 0:
                raise ValueError(f"Empty MPDS episode: {path_str}")

            # Read first sample of state & action to detect packed vs single_frame
            if "state" in schema:
                st_ts, st_vals = _read_stream_all(ds, schema["state"])
                _, _, state_packed = _parse_state_sample(None, None, st_vals[0], None)
            else:
                arm_ts, arm_vals = _read_stream_all(ds, schema["arm_state"])
                hand_ts, hand_vals = _read_stream_all(ds, schema["hand_state"])
                _, _, state_packed = _parse_state_sample(arm_vals[0], hand_vals[0], None, None)
                st_ts = arm_ts

            if "actions" in schema:
                act_ts, act_vals = _read_stream_all(ds, schema["actions"])
                _, action_packed = _parse_action_sample(None, None, act_vals[0])
            else:
                a_ts, a_vals = _read_stream_all(ds, schema["arm_actions"])
                h_ts, h_vals = _read_stream_all(ds, schema["hand_actions"])
                _, action_packed = _parse_action_sample(a_vals[0], h_vals[0], None)
                act_ts = a_ts

            # Optional validity flags
            action_valid_arr = None
            if "action_valid" in schema:
                _, av_vals = _read_stream_all(ds, schema["action_valid"])
                action_valid_arr = np.asarray([bool(np.asarray(v).ravel()[0]) for v in av_vals], dtype=bool)
            state_valid_raw = None
            if "state_valid" in schema:
                _, sv_vals = _read_stream_all(ds, schema["state_valid"])
                state_valid_raw = sv_vals

            prompt_text = None
            if "prompt" in schema:
                for _, item in ds.select([schema["prompt"]]).enumerate():
                    prompt_text = _extract_prompt(item[schema["prompt"]])
                    if prompt_text:
                        break

            # Build per-anchor state (current 47-dim) & valid_rows & action windows for statistics
            layout = "packed" if (state_packed and action_packed) else "single_frame"

            # Prepare arrays for statistics
            if state_packed:
                cur_states = []
                cur_state_valid = []
                for i in range(len(st_ts)):
                    sv_i = state_valid_raw[i] if state_valid_raw is not None else None
                    if "state" in schema:
                        s_mat, sv_arr, _ = _parse_state_sample(None, None, st_vals[i], sv_i)
                    else:
                        s_mat, sv_arr, _ = _parse_state_sample(arm_vals[i], hand_vals[i], None, sv_i)
                    cur_states.append(s_mat[-1])
                    cur_state_valid.append(bool(sv_arr[-1]))
                cur_states_arr = np.stack(cur_states, axis=0)
                cur_state_valid_arr = np.asarray(cur_state_valid, dtype=bool)
            else:
                if "state" in schema:
                    raw_s = np.stack([np.asarray(v, dtype=np.float64).reshape(47) for v in st_vals], axis=0)
                else:
                    arm_a = np.stack([np.asarray(v, dtype=np.float64).reshape(35) for v in arm_vals], axis=0)
                    hand_a = np.stack([np.asarray(v, dtype=np.float64).reshape(12) for v in hand_vals], axis=0)
                    if len(arm_ts) == len(hand_ts) and np.allclose(arm_ts, hand_ts, atol=1e-6):
                        raw_s = np.concatenate((arm_a, hand_a), axis=-1)
                    else:
                        hi = np.clip(np.searchsorted(hand_ts, arm_ts + 1e-6, side="right") - 1, 0, len(hand_ts) - 1)
                        raw_s = np.concatenate((arm_a, hand_a[hi]), axis=-1)
                # Align to head_ts_f64
                si = np.clip(np.searchsorted(st_ts, head_ts_f64 + 1e-6, side="right") - 1, 0, len(st_ts) - 1)
                cur_states_arr = raw_s[si]
                if state_valid_raw is not None:
                    sv_b = np.asarray([bool(np.asarray(v).ravel()[0]) for v in state_valid_raw], dtype=bool)
                    cur_state_valid_arr = sv_b[si]
                else:
                    cur_state_valid_arr = np.ones(num_frames, dtype=bool)

            if action_packed:
                if "actions" in schema:
                    packed_acts = np.stack([np.asarray(v, dtype=np.float64).reshape(ACTION_STEPS, 114) for v in act_vals], axis=0)
                else:
                    aa = np.stack([np.asarray(v, dtype=np.float64).reshape(ACTION_STEPS, 102) for v in a_vals], axis=0)
                    ha = np.stack([np.asarray(v, dtype=np.float64).reshape(ACTION_STEPS, 12) for v in h_vals], axis=0)
                    packed_acts = np.concatenate((aa, ha), axis=-1)
                if len(packed_acts) != num_frames:
                    ai = np.clip(np.searchsorted(act_ts, head_ts_f64 + 1e-6, side="right") - 1, 0, len(act_ts) - 1)
                    packed_acts = packed_acts[ai]
                    if action_valid_arr is not None:
                        action_valid_arr = action_valid_arr[ai]
                valid_mask = action_valid_arr if action_valid_arr is not None else np.ones(num_frames, dtype=bool)
                valid_rows = np.flatnonzero(valid_mask).tolist()
                valid_actions = packed_acts[valid_rows]
            else:
                if "actions" in schema:
                    raw_a = np.stack([np.asarray(v, dtype=np.float64).reshape(114) for v in act_vals], axis=0)
                else:
                    aa = np.stack([np.asarray(v, dtype=np.float64).reshape(102) for v in a_vals], axis=0)
                    ha = np.stack([np.asarray(v, dtype=np.float64).reshape(12) for v in h_vals], axis=0)
                    if len(a_ts) == len(h_ts) and np.allclose(a_ts, h_ts, atol=1e-6):
                        raw_a = np.concatenate((aa, ha), axis=-1)
                    else:
                        hi = np.clip(np.searchsorted(h_ts, a_ts + 1e-6, side="right") - 1, 0, len(h_ts) - 1)
                        raw_a = np.concatenate((aa, ha[hi]), axis=-1)
                # Anchor row r is valid iff there are ACTION_STEPS future action samples after head_ts[r]
                valid_rows = []
                action_windows = []
                for r in range(num_frames):
                    if action_valid_arr is not None and r < len(action_valid_arr) and not action_valid_arr[r]:
                        continue
                    pos = int(np.searchsorted(act_ts, head_ts_f64[r] + 1e-6, side="right"))
                    if pos + ACTION_STEPS <= len(raw_a):
                        valid_rows.append(r)
                        action_windows.append(raw_a[pos : pos + ACTION_STEPS])
                valid_actions = np.stack(action_windows, axis=0) if action_windows else np.zeros((0, ACTION_STEPS, 114), dtype=np.float64)

            if not np.isfinite(cur_states_arr[cur_state_valid_arr]).all():
                raise ValueError(f"Nonfinite state values in MPDS episode: {path_str}")
            if len(valid_actions) and not np.isfinite(valid_actions).all():
                raise ValueError(f"Nonfinite action values in MPDS episode: {path_str}")

            return {
                "path": path_str,
                "schema": schema,
                "layout": layout,
                "state_packed": state_packed,
                "action_packed": action_packed,
                "head_time_base": str(head_tb),
                "num_frames": num_frames,
                "valid_rows": valid_rows,
                "row_timestamps": [str(t) for t in head_ts],
                "current_states": cur_states_arr,
                "current_state_valid": cur_state_valid_arr,
                "valid_actions": valid_actions,
                "prompt": prompt_text,
            }


def mocap_138_to_arm_actions_102(mocap_138: np.ndarray) -> np.ndarray:
    """Convert (N, 138) previous-root-yaw 6D mocap into (N, 102) WLA arm actions.

    Exact vectorized equivalent of ``_single_action_to_vector`` in
    ``acc_convert_g1_data_with_video_with_hands_ensemble_v2_long_history.py``:
      input:  [root_delta_xyz(3), flattened 15x9 (xyz(3)+rot6d(6)) (135)]
      output: [root_delta_xyz(3), 11-joint xyz(33), 11-joint rot6d(66)]
    """
    arr = np.asarray(mocap_138, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 138:
        raise ValueError(f"Expected (N, 138) mocap_138 array, got {arr.shape}")
    n = arr.shape[0]
    vel = arr[:, :3]
    rel = arr[:, 3:].reshape(n, 15, 9)[:, SELECT_11_INDICES, :]
    rel_xyz = rel[:, :, :3].reshape(n, 33)
    rel_rot = rel[:, :, 3:].reshape(n, 66)
    return np.concatenate((vel, rel_xyz, rel_rot), axis=-1)


def _parse_camera_ref(ref: Any, cam_role: str, path: Path) -> tuple[str | None, int | None]:
    if not isinstance(ref, str) or not ref:
        raise ValueError(f"Missing camera reference for {cam_role!r} in {path}")
    if "#" not in ref:
        return None, None
    stream_name, idx_str = ref.rsplit("#", 1)
    if idx_str.isdigit():
        return stream_name, int(idx_str)
    return stream_name, None


def _load_delta_yaw_cache(cache_path: str) -> dict[str, Any]:
    """Load and LRU-cache a prepared delta_yaw_v2 episode numeric .npz file."""
    cached = _mpds_delta_yaw_cache.get(cache_path)
    if cached is not None:
        _mpds_delta_yaw_cache.move_to_end(cache_path)
        return cached
    if len(_mpds_delta_yaw_cache) >= _DELTA_YAW_CACHE_SIZE:
        _mpds_delta_yaw_cache.popitem(last=False)
    with np.load(cache_path, allow_pickle=False) as z:
        data = {
            "state47": np.asarray(z["state47"], dtype=np.float64),
            "action114": np.asarray(z["action114"], dtype=np.float64),
            "body_timestamps": np.asarray(z["body_timestamps"], dtype=np.float64),
            "frozen": np.asarray(z["frozen"], dtype=bool),
            "centers": np.asarray(z["centers"], dtype=np.int64),
            "cam_frame_indices": np.asarray(z["cam_frame_indices"], dtype=np.int64),
            "cam_ts_num": np.asarray(z["cam_ts_num"], dtype=np.int64),
            "cam_ts_den": np.asarray(z["cam_ts_den"], dtype=np.int64),
            "cam_keys": [str(x) for x in z["cam_keys"].tolist()],
            "anchor_tasks": [str(x) for x in z["anchor_tasks"].tolist()],
        }
        if "T_root_from_rgb" in z.files:
            data["T_root_from_rgb"] = np.asarray(z["T_root_from_rgb"], dtype=np.float32)
            data["geometry_valid"] = np.asarray(z["geometry_valid"], dtype=bool)
            data["geometry_calibration_id"] = str(z["geometry_calibration_id"].item()) if "geometry_calibration_id" in z.files else ""
            data["geometry_calibration_sha256"] = str(z["geometry_calibration_sha256"].item()) if "geometry_calibration_sha256" in z.files else ""
            data["geometry_source_sha256"] = str(z["geometry_source_sha256"].item()) if "geometry_source_sha256" in z.files else ""
            data["geometry_root_sn"] = str(z["geometry_root_sn"].item()) if "geometry_root_sn" in z.files else ""
            data["geometry_head_camera_key"] = str(z["geometry_head_camera_key"].item()) if "geometry_head_camera_key" in z.files else ""
    _mpds_delta_yaw_cache[cache_path] = data
    return data


def _write_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez(tmp_path, **arrays)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def inspect_delta_yaw_mpds_episode(
    mpds_path: str | Path,
    delta_yaw_json_path: str | Path,
    *,
    head_camera: str = "front_head",
    camera_roles: tuple[str, ...] | list[str] | None = None,
    time_anchor_camera: str | None = None,
    feature_map: dict[str, str] | None = None,
    cache_npz_path: str | Path | None = None,
    v2_extrinsics_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect a paired (MPDS video container, data_root_relative_prev_yaw_6D_v2.json) episode.

    Implements the exact Freeze-V2 anchor filtering, 11-keypoint 102-dim action extraction,
    47-dim state assembly, and 10 Hz timestamp-grid semantics of
    ``wr/.agents/skills/mpds_to_delta_yaw`` + V2 long-history LeRobot conversion, while
    keeping videos untouched inside the original MPDS container (zero decode / zero copy).
    """
    mpds_p = Path(mpds_path).resolve()
    json_p = Path(delta_yaw_json_path).resolve()
    raw_records = json.loads(json_p.read_text(encoding="utf-8"))
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError(f"Expected non-empty JSON record list: {json_p}")

    records = [row for row in raw_records if row.get("submode", "COLLECTING") == "COLLECTING"]
    n_body = len(records)
    if n_body <= ACTION_STEPS:
        return {
            "path": str(mpds_p),
            "delta_yaw_json": str(json_p),
            "layout": "delta_yaw_v2",
            "num_frames": 0,
            "head_video_frames": 0,
            "valid_rows": [],
            "head_frame_indices": [],
            "current_states": np.zeros((0, 47), dtype=np.float64),
            "current_state_valid": np.zeros((0,), dtype=bool),
            "valid_actions": np.zeros((0, ACTION_STEPS, 114), dtype=np.float64),
            "prompt": None,
            "body_cache": None,
            "filter_stats": {"candidates": 0, "action_rejected": 0, "retained": 0},
        }

    # 1. Validate & stack 50 Hz body arrays
    body_timestamps = np.asarray([float(r["timestamp"]) for r in records], dtype=np.float64)
    if not np.isfinite(body_timestamps).all() or not np.all(np.diff(body_timestamps) > 0):
        raise ValueError(f"Non-finite or non-increasing body timestamps in {json_p}")

    body_joint = np.asarray([r["body_joint"] for r in records], dtype=np.float64)
    imu_6d = np.asarray([r["imu"] for r in records], dtype=np.float64)
    hand_state = np.asarray([r["hand_state"] for r in records], dtype=np.float64)
    hand_cmd = np.asarray([r["hand_cmd"] for r in records], dtype=np.float64)
    mocap_138 = np.asarray([r["mocap"] for r in records], dtype=np.float64)
    if body_joint.shape != (n_body, 29):
        raise ValueError(f"Expected body_joint ({n_body}, 29), got {body_joint.shape} in {json_p}")
    if imu_6d.shape != (n_body, 6):
        raise ValueError(f"Expected imu ({n_body}, 6), got {imu_6d.shape} in {json_p}")
    if hand_state.shape != (n_body, 12):
        raise ValueError(f"Expected hand_state ({n_body}, 12), got {hand_state.shape} in {json_p}")
    if hand_cmd.shape != (n_body, 12):
        raise ValueError(f"Expected hand_cmd ({n_body}, 12), got {hand_cmd.shape} in {json_p}")
    if mocap_138.shape != (n_body, 138):
        raise ValueError(f"Expected mocap ({n_body}, 138), got {mocap_138.shape} in {json_p}")
    for name, arr in (
        ("body_joint", body_joint),
        ("imu", imu_6d),
        ("hand_state", hand_state),
        ("hand_cmd", hand_cmd),
        ("mocap", mocap_138),
    ):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in {name} in {json_p}")

    state47 = np.concatenate((body_joint, imu_6d, hand_state), axis=-1)  # (N, 47)
    arm_actions_102 = mocap_138_to_arm_actions_102(mocap_138)            # (N, 102)
    action114 = np.concatenate((arm_actions_102, hand_cmd), axis=-1)     # (N, 114)
    frozen = np.asarray([r.get(DELTA_YAW_MARKER_FIELD) is True for r in records], dtype=bool)

    # 2. Candidate 20 Hz image anchors (first occurrence of each unique head camera ref)
    #    with consecutive-grouping validation matching split_front_and_body + candidate_centers.
    cam_roles = resolve_camera_roles(head_camera, camera_roles)
    anchor_cam = time_anchor_camera or cam_roles[0]
    if anchor_cam not in cam_roles:
        raise ValueError(f"time_anchor_camera={anchor_cam!r} not in camera_roles={cam_roles!r}")

    seen_head: set[str] = set()
    candidate_list: list[int] = []
    prev_head_ref: str | None = None
    for idx, row in enumerate(records):
        head_ref = row.get(anchor_cam) if anchor_cam != "front_head" else row.get("front_head", row.get("front"))
        if not isinstance(head_ref, str) or not head_ref:
            raise ValueError(f"Record {idx} lacks {anchor_cam!r} reference in {json_p}")
        if head_ref != prev_head_ref:
            if head_ref in seen_head:
                raise ValueError(f"Non-contiguous duplicate {anchor_cam!r} reference {head_ref!r} in {json_p}")
            seen_head.add(head_ref)
            if idx + ACTION_STEPS < n_body:
                candidate_list.append(idx)
            prev_head_ref = head_ref

    # Freeze V2 future-action filter: reject anchor if any of [center+1 .. center+50] is frozen
    prefix = np.r_[0, np.cumsum(frozen, dtype=np.int64)]
    retained_centers = [c for c in candidate_list if prefix[c + ACTION_STEPS + 1] == prefix[c + 1]]
    n_retained = len(retained_centers)
    filter_stats = {
        "candidates": len(candidate_list),
        "action_rejected": len(candidate_list) - n_retained,
        "retained": n_retained,
    }

    # 3. Resolve exact MPDS camera streams & Fraction timestamps without decoding video pixels
    from mpds.dataset import MPDataset
    from mpds.device import mp_use_device

    with mp_use_device(num_threads=1):
        with MPDataset.open(str(mpds_p)) as ds:
            meta = ds.metadata
            features = meta.get("features", {})
            fallback_schema = resolve_mpds_schema(
                meta,
                head_camera=head_camera,
                feature_map=feature_map,
                camera_roles=cam_roles,
                require_state_action=False,
            )

            # Prefer explicit stream names embedded in JSON refs (e.g. "camera.front_head.rgb#000012")
            cam_keys: list[str] = []
            sample_row = records[retained_centers[0]] if retained_centers else records[0]
            for role in cam_roles:
                ref_val = sample_row.get(role) if role != "front_head" else sample_row.get("front_head", sample_row.get("front"))
                ref_stream, _ = _parse_camera_ref(ref_val, role, json_p)
                if feature_map and role in feature_map and feature_map[role]:
                    cam_key = feature_map[role]
                elif ref_stream and ref_stream in features:
                    cam_key = ref_stream
                else:
                    cam_key = fallback_schema[role]
                cam_keys.append(cam_key)
            if len(set(cam_keys)) != len(cam_keys):
                raise ValueError(
                    f"Real multi-view episode {mpds_p} must have independent camera streams, got {cam_keys!r}"
                )

            cam_timelines = [list(ds.select([k]).timeline) for k in cam_keys]

    head_video_frames = len(cam_timelines[0])
    n_cams = len(cam_roles)
    cam_frame_indices = np.zeros((n_retained, n_cams), dtype=np.int64)
    cam_ts_num = np.zeros((n_retained, n_cams), dtype=np.int64)
    cam_ts_den = np.ones((n_retained, n_cams), dtype=np.int64)
    anchor_tasks: list[str] = []

    for out_i, center in enumerate(retained_centers):
        row = records[center]
        task_val = _extract_prompt(row.get("task")) or ""
        anchor_tasks.append(task_val)
        for ci, role in enumerate(cam_roles):
            ref_val = row.get(role) if role != "front_head" else row.get("front_head", row.get("front"))
            _, parsed_idx = _parse_camera_ref(ref_val, role, json_p)
            idx_key = f"{role}_frame_index"
            if idx_key in row and row[idx_key] is not None:
                cidx = int(row[idx_key])
                if parsed_idx is not None and cidx != parsed_idx:
                    raise ValueError(
                        f"Mismatched {role} frame index ({cidx} vs ref {ref_val!r}) at center {center} in {json_p}"
                    )
            elif parsed_idx is not None:
                cidx = parsed_idx
            else:
                raise ValueError(f"Missing {idx_key} for {role!r} at center {center} in {json_p}")

            tl = cam_timelines[ci]
            if not (0 <= cidx < len(tl)):
                raise IndexError(
                    f"Camera {role!r} frame index {cidx} out of range [0, {len(tl)}) for {mpds_p}"
                )
            t_frac = tl[cidx]
            ts_key = f"{role}_timestamp"
            if ts_key in row and row[ts_key] is not None:
                if abs(float(t_frac) - float(row[ts_key])) > 1e-2:
                    raise ValueError(
                        f"Timestamp mismatch for {role!r} frame {cidx}: "
                        f"MPDS={float(t_frac):.6f}s vs JSON={float(row[ts_key]):.6f}s ({mpds_p} vs {json_p})"
                    )
            cam_frame_indices[out_i, ci] = cidx
            cam_ts_num[out_i, ci] = t_frac.numerator
            cam_ts_den[out_i, ci] = t_frac.denominator

    centers_arr = np.asarray(retained_centers, dtype=np.int64)
    if n_retained > 0:
        cur_states = state47[centers_arr]
        cur_state_valid = ~frozen[centers_arr]
        valid_actions = np.stack(
            [action114[c + 1 : c + ACTION_STEPS + 1] for c in retained_centers],
            axis=0,
        )
    else:
        cur_states = np.zeros((0, 47), dtype=np.float64)
        cur_state_valid = np.zeros((0,), dtype=bool)
        valid_actions = np.zeros((0, ACTION_STEPS, 114), dtype=np.float64)

    geo_arrays: dict[str, Any] = {}
    geo_summary: dict[str, Any] | None = None
    if v2_extrinsics_path is not None:
        v2_p = Path(v2_extrinsics_path).resolve(strict=True)
        v2_bytes = v2_p.read_bytes()
        geometry = json.loads(v2_bytes.decode("utf-8"))
        if int(geometry.get("schema_version", -1)) != 2:
            raise ValueError(f"Expected schema_version=2 in {v2_p}, got {geometry.get('schema_version')!r}")
        geo_head_key = str(geometry["camera"])
        if geo_head_key not in cam_keys:
            raise ValueError(f"Geometry camera {geo_head_key!r} not in MPDS cam_keys {cam_keys!r} ({v2_p})")
        head_column = cam_keys.index(geo_head_key)
        row_to_frame = geometry["row_to_front_head_frame_index"]
        geo_frames = geometry["frames"]
        if len(row_to_frame) != n_body:
            raise ValueError(
                f"Geometry row_to_front_head_frame_index length ({len(row_to_frame)}) != COLLECTING rows ({n_body}) in {v2_p}"
            )
        T_root_from_rgb = np.broadcast_to(np.eye(3, 4, dtype=np.float32), (n_retained, 3, 4)).copy()
        geometry_valid = np.zeros((n_retained,), dtype=bool)
        for r in range(n_retained):
            center = int(centers_arr[r])
            frame = int(cam_frame_indices[r, head_column])
            if frame != int(row_to_frame[center]):
                raise ValueError(
                    f"Head frame index mismatch at cache row {r} (center {center}): "
                    f"cache={frame} vs geometry={row_to_frame[center]} ({v2_p})"
                )
            f_entry = geo_frames[frame]
            if int(f_entry["front_head_frame_index"]) != frame:
                raise ValueError(f"Non-contiguous frames[{frame}] index in {v2_p}")
            ts = float(cam_ts_num[r, head_column]) / float(cam_ts_den[r, head_column])
            if abs(ts - float(f_entry["front_head_timestamp"])) > 2e-6:
                raise ValueError(
                    f"Head timestamp mismatch at cache row {r} frame {frame}: "
                    f"cache={ts:.9f} vs geometry={f_entry['front_head_timestamp']:.9f} ({v2_p})"
                )
            if f_entry["valid"]:
                T_full = np.asarray(f_entry["T_root_from_rgb"], dtype=np.float64)
                if T_full.shape != (4, 4) or not np.isfinite(T_full).all():
                    raise ValueError(f"Invalid finite 4x4 T_root_from_rgb at frame {frame} in {v2_p}")
                if not np.allclose(T_full[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
                    raise ValueError(f"Non-SE3 bottom row at frame {frame} in {v2_p}")
                T_root_from_rgb[r] = T_full[:3, :4].astype(np.float32)
                geometry_valid[r] = True
            else:
                T_root_from_rgb[r] = np.eye(3, 4, dtype=np.float32)
                geometry_valid[r] = False

        import hashlib as _hashlib
        v2_sha = _hashlib.sha256(v2_bytes).hexdigest()
        cal_id = str(geometry.get("calibration_id", "legacy-rgb-root-v2"))
        cal_sha = str(geometry.get("calibration_sha256", ""))
        root_sn = str(geometry.get("root_sn", ""))
        geo_arrays = {
            "T_root_from_rgb": T_root_from_rgb,
            "geometry_valid": geometry_valid,
            "geometry_calibration_id": np.asarray(cal_id),
            "geometry_calibration_sha256": np.asarray(cal_sha),
            "geometry_source_sha256": np.asarray(v2_sha),
            "geometry_root_sn": np.asarray(root_sn),
            "geometry_head_camera_key": np.asarray(geo_head_key),
        }
        geo_summary = {
            "v2_extrinsics_path": str(v2_p),
            "v2_extrinsics_sha256": v2_sha,
            "calibration_id": cal_id,
            "calibration_sha256": cal_sha,
            "root_sn": root_sn,
            "head_column": head_column,
            "head_camera_key": geo_head_key,
            "valid_anchors": int(geometry_valid.sum()),
            "invalid_anchors": int((~geometry_valid).sum()),
        }

    cache_out_str: str | None = None
    if cache_npz_path is not None and n_retained > 0:
        cache_p = Path(cache_npz_path).resolve()
        _write_npz_atomic(
            cache_p,
            state47=state47.astype(np.float32),
            action114=action114.astype(np.float32),
            body_timestamps=body_timestamps,
            frozen=frozen,
            centers=centers_arr.astype(np.int32),
            cam_frame_indices=cam_frame_indices.astype(np.int32),
            cam_ts_num=cam_ts_num,
            cam_ts_den=cam_ts_den,
            cam_keys=np.asarray(cam_keys),
            anchor_tasks=np.asarray(anchor_tasks),
            **geo_arrays,
        )
        cache_out_str = str(cache_p)

    first_prompt = next((t for t in anchor_tasks if t), None)
    return {
        "path": str(mpds_p),
        "delta_yaw_json": str(json_p),
        "layout": "delta_yaw_v2",
        "num_frames": n_retained,
        "head_video_frames": head_video_frames,
        "valid_rows": list(range(n_retained)),
        "head_frame_indices": cam_frame_indices[:, 0].tolist(),
        "current_states": cur_states,
        "current_state_valid": cur_state_valid,
        "valid_actions": valid_actions,
        "prompt": first_prompt,
        "body_cache": cache_out_str,
        "filter_stats": filter_stats,
        "geometry_summary": geo_summary,
    }


def read_mpds_sample(
    path: str,
    row: int,
    *,
    head_camera: str = "front_head",
    camera_roles: tuple[str, ...] | list[str] | None = None,
    time_anchor_camera: str | None = None,
    history_frames: int = 0,
    feature_map: dict[str, str] | None = None,
    row_timestamps: list[str] | None = None,
    layout: str | None = None,
    body_cache: str | None = None,
    return_geometry: bool = False,
):
    """Read one training sample from an MPDS episode.

    Returns:
      (images_pil_rgb_list, raw_state47, state_is_valid, action_50x114,
       history_raw_50x47_or_None, history_valid_50_or_None, prompt_or_None)
    """
    if layout == "delta_yaw_v2":
        if not body_cache:
            raise ValueError(f"delta_yaw_v2 MPDS entry requires mpds_body_cache: {path}")
        cache = _load_delta_yaw_cache(body_cache)
        roles = resolve_camera_roles(head_camera, camera_roles)
        ds, _schema, time_bases = _open_mpds(
            path,
            head_camera=head_camera,
            feature_map=feature_map,
            camera_roles=roles,
            require_state_action=False,
        )
        images: list[Image.Image] = []
        cam_keys = cache["cam_keys"]
        if len(cam_keys) != len(roles):
            raise ValueError(
                f"Cached cam_keys count ({len(cam_keys)}) does not match camera_roles ({len(roles)}) in {path}"
            )
        if len(set(cam_keys)) != len(cam_keys):
            raise ValueError(f"Duplicate camera stream keys in cache for {path}: {cam_keys!r}")
        ts_num = cache["cam_ts_num"][row]
        ts_den = cache["cam_ts_den"][row]
        for ci in range(len(cam_keys)):
            cam_key = cam_keys[ci]
            t_cam = Fraction(int(ts_num[ci]), int(ts_den[ci]))
            cam_tb = time_bases[cam_key]
            raw_img = _read_single_frame_at_time(ds, cam_key, t_cam, cam_tb)
            arr = np.asarray(raw_img, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"Expected HxWx3 RGB image from {cam_key}, got {arr.shape}")
            images.append(Image.fromarray(arr, mode="RGB"))

        c = int(cache["centers"][row])
        state47 = cache["state47"]
        frozen = cache["frozen"]
        raw_state = state47[c]
        state_ok = not bool(frozen[c])
        action = cache["action114"][c + 1 : c + ACTION_STEPS + 1]

        hist_raw = hist_valid = None
        if history_frames:
            assert history_frames == HISTORY_FRAMES, f"Expected history_frames=50, got {history_frames}"
            body_ts = cache["body_timestamps"]
            # Exact match to V2 long-history 10 Hz timestamp grid + PARQUET_HISTORY_SLOTS[100] = [-5.0..-0.1]
            offsets = np.arange(-HISTORY_FRAMES, 0, dtype=np.float64) * HISTORY_STEP_SEC
            targets = body_ts[c] + offsets
            pos = np.searchsorted(body_ts, targets, side="right") - 1
            safe = np.maximum(pos, 0)
            hist_valid = (pos >= 0) & (~frozen[safe])
            hist_raw = state47[safe].copy()
            hist_raw[~hist_valid] = 0.0

        anchor_tasks = cache["anchor_tasks"]
        prompt = anchor_tasks[row] if (row < len(anchor_tasks) and anchor_tasks[row]) else None
        if return_geometry:
            if "T_root_from_rgb" not in cache or "geometry_valid" not in cache:
                raise KeyError(
                    f"Body cache {body_cache} lacks required root-ray geometry fields "
                    f"(T_root_from_rgb / geometry_valid) for {path}"
                )
            T_pose = np.asarray(cache["T_root_from_rgb"][row], dtype=np.float32).copy()
            g_valid = bool(cache["geometry_valid"][row])
            if T_pose.shape != (3, 4) or not np.isfinite(T_pose).all():
                raise ValueError(f"Non-finite or malformed T_root_from_rgb at row {row} in {body_cache}")
            head_key_g = cache.get("geometry_head_camera_key") or cam_keys[0]
            head_col = cam_keys.index(head_key_g) if head_key_g in cam_keys else 0
            geo = {
                "T_root_from_rgb": T_pose,
                "geometry_valid": g_valid,
                "calibration_id": cache.get("geometry_calibration_id", ""),
                "calibration_sha256": cache.get("geometry_calibration_sha256", ""),
                "root_sn": cache.get("geometry_root_sn", ""),
                "head_frame_index": int(cache["cam_frame_indices"][row, head_col]),
                "head_camera_key": head_key_g,
            }
            return images, raw_state, state_ok, action, hist_raw, hist_valid, prompt, geo
        return images, raw_state, state_ok, action, hist_raw, hist_valid, prompt

    roles = resolve_camera_roles(head_camera, camera_roles)
    anchor_cam = time_anchor_camera or roles[0]
    ds, schema, time_bases = _open_mpds(
        path, head_camera=head_camera, feature_map=feature_map, camera_roles=roles
    )
    head_key = schema[anchor_cam]
    head_tb = time_bases[head_key]

    if row_timestamps is not None:
        t = Fraction(row_timestamps[row])
    else:
        t = head_tb * int(row)
    t_f64 = float(t)

    # 1. Decode configured camera frames at anchor timestamp t
    images = []
    for cam_role in roles:
        cam_key = schema[cam_role]
        cam_tb = time_bases[cam_key]
        raw_img = _read_single_frame_at_time(ds, cam_key, t, cam_tb)
        arr = np.asarray(raw_img, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB image from {cam_key}, got {arr.shape}")
        images.append(Image.fromarray(arr, mode="RGB"))

    # 2. Fast single-row read for pre-packed MPDS episodes
    if layout == "packed":
        st_key = schema.get("state") or schema["arm_state"]
        st_tb = time_bases[st_key]
        if "state" in schema:
            st_val = _read_single_frame_at_time(ds, schema["state"], t, st_tb)
            arm_val = hand_val = None
        else:
            st_val = None
            arm_val = _read_single_frame_at_time(ds, schema["arm_state"], t, time_bases[schema["arm_state"]])
            hand_val = _read_single_frame_at_time(ds, schema["hand_state"], t, time_bases[schema["hand_state"]])
        sv_val = (
            _read_single_frame_at_time(ds, schema["state_valid"], t, time_bases[schema["state_valid"]])
            if "state_valid" in schema else None
        )
        row_states, row_sv, is_packed_s = _parse_state_sample(arm_val, hand_val, st_val, sv_val)
        assert is_packed_s and row_sv is not None

        if "actions" in schema:
            act_val = _read_single_frame_at_time(ds, schema["actions"], t, time_bases[schema["actions"]])
            action, is_packed_a = _parse_action_sample(None, None, act_val)
        else:
            aa_val = _read_single_frame_at_time(ds, schema["arm_actions"], t, time_bases[schema["arm_actions"]])
            ha_val = _read_single_frame_at_time(ds, schema["hand_actions"], t, time_bases[schema["hand_actions"]])
            action, is_packed_a = _parse_action_sample(aa_val, ha_val, None)
        assert is_packed_a

        if "action_valid" in schema:
            av_val = _read_single_frame_at_time(ds, schema["action_valid"], t, time_bases[schema["action_valid"]])
            if not bool(np.asarray(av_val).ravel()[0]):
                raise ValueError(f"Manifest selected invalid action row {row} in {path}")

        prompt = None
        if "prompt" in schema:
            p_val = _read_single_frame_at_time(ds, schema["prompt"], t, time_bases[schema["prompt"]])
            prompt = _extract_prompt(p_val)

        raw_state = row_states[-1]
        state_ok = bool(row_sv[-1])
        hist_raw = hist_valid = None
        if history_frames:
            slots = PARQUET_HISTORY_SLOTS[row_states.shape[0]]
            hist_raw = row_states[slots]
            hist_valid = row_sv[slots]
        return images, raw_state, state_ok, action, hist_raw, hist_valid, prompt

    # 3. Cached numeric streams path for single-frame / async multi-rate MPDS episodes
    num = load_mpds_numeric_streams(path, head_camera=head_camera, feature_map=feature_map)
    if num["state_packed"] and num["action_packed"]:
        # Redirect to packed fast path when layout wasn't pre-specified in manifest
        return read_mpds_sample(
            path, row, head_camera=head_camera, history_frames=history_frames,
            feature_map=feature_map, row_timestamps=row_timestamps, layout="packed",
        )

    st_ts = num["state_ts"]
    st_arr = num["state_arr"]
    cur_idx = int(np.clip(np.searchsorted(st_ts, t_f64 + 1e-6, side="right") - 1, 0, len(st_ts) - 1))
    raw_state = st_arr[cur_idx]
    if "state_valid" in num:
        state_ok = bool(num["state_valid"][cur_idx])
    else:
        state_ok = True

    hist_raw = hist_valid = None
    if history_frames:
        assert history_frames == HISTORY_FRAMES, f"Expected history_frames=50, got {history_frames}"
        # Target 10 Hz timestamps: t - 5.0, t - 4.9, ..., t - 0.1
        offsets = np.arange(-HISTORY_FRAMES, 0, dtype=np.float64) * HISTORY_STEP_SEC
        target_ts = t_f64 + offsets
        first_ts = float(st_ts[0])
        h_idx = np.searchsorted(st_ts, target_ts + 1e-6, side="right") - 1
        h_valid = (h_idx >= 0) & (target_ts >= first_ts - 1e-4)
        safe_idx = np.clip(h_idx, 0, len(st_ts) - 1)
        hist_raw = st_arr[safe_idx].copy()
        if "state_valid" in num:
            h_valid = h_valid & num["state_valid"][safe_idx]
        hist_raw[~h_valid] = 0.0
        hist_valid = h_valid

    act_ts = num["action_ts"]
    act_arr = num["action_arr"]
    if num["action_packed"]:
        a_idx = int(np.clip(np.searchsorted(act_ts, t_f64 + 1e-6, side="right") - 1, 0, len(act_ts) - 1))
        action = act_arr[a_idx]
    else:
        pos = int(np.searchsorted(act_ts, t_f64 + 1e-6, side="right"))
        if pos + ACTION_STEPS > len(act_arr):
            raise IndexError(f"Insufficient future actions ({len(act_arr) - pos} < {ACTION_STEPS}) at row {row} in {path}")
        action = act_arr[pos : pos + ACTION_STEPS]

    prompt = None
    if "prompt_vals" in num and num["prompt_vals"]:
        p_idx = int(np.clip(np.searchsorted(num["prompt_ts"], t_f64 + 1e-6, side="right") - 1, 0, len(num["prompt_vals"]) - 1))
        prompt = num["prompt_vals"][p_idx]

    return images, raw_state, state_ok, action, hist_raw, hist_valid, prompt
