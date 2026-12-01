"""Unit & integration tests for the MPDS data pipeline (packed & single_frame async)."""

from __future__ import annotations

import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from unifolm_wla.dataloader import build_dataloader
from unifolm_wla.dataloader.full_pipeline import FullPipelineDataset, pack_state
from unifolm_wla.dataloader.mpds_backend import clear_mpds_caches, resolve_mpds_schema


def _create_synthetic_mpds(path: Path, *, layout: str, num_frames: int = 80, async_state_fps: int | None = None) -> dict:
    from mpds.dataset import MPDataset
    from mpds.device import mp_use_device

    rng = np.random.default_rng(123 if layout == "packed" else 456)
    arm_states_20hz = rng.standard_normal((num_frames, 35)).astype(np.float32) * 0.2
    hand_states_20hz = rng.standard_normal((num_frames, 12)).astype(np.float32) * 0.1
    arm_actions_20hz = rng.standard_normal((num_frames + 55, 102)).astype(np.float32) * 0.1
    hand_actions_20hz = rng.standard_normal((num_frames + 55, 12)).astype(np.float32) * 0.1

    video_tb = Fraction(1, 20)
    state_fps = async_state_fps if (layout == "single_frame" and async_state_fps) else 20
    state_tb = Fraction(1, state_fps)

    # Use WLA-style keys for packed and openpi-style keys for single_frame to verify both!
    cam_keys = ("camera/front/rgb", "camera/left/rgb", "camera/right/rgb")
    if layout == "packed":
        st_arm_k, st_hand_k = "robot/g1/arm_state", "robot/g1/hand_state"
        act_arm_k, act_hand_k = "robot/g1/arm_actions", "robot/g1/hand_actions"
    else:
        st_arm_k, st_hand_k = "robot/g1/state", "robot/g1/hand_state"
        act_arm_k, act_hand_k = "robot/g1/action", "robot/g1/hand_action"

    features = {
        cam_keys[0]: {"type": "video/h264", "time_base": str(video_tb)},
        cam_keys[1]: {"type": "video/h264", "time_base": str(video_tb)},
        cam_keys[2]: {"type": "video/h264", "time_base": str(video_tb)},
        st_arm_k: {"type": "application/vnd.mpds.arraycodec", "time_base": str(state_tb)},
        st_hand_k: {"type": "application/vnd.mpds.arraycodec", "time_base": str(state_tb)},
        act_arm_k: {"type": "application/vnd.mpds.arraycodec", "time_base": str(video_tb)},
        act_hand_k: {"type": "application/vnd.mpds.arraycodec", "time_base": str(video_tb)},
        "prompt/texts": {"type": "application/json", "time_base": str(video_tb)},
    }
    if layout == "packed":
        features["robot/g1/state_valid"] = {"type": "application/vnd.mpds.arraycodec", "time_base": str(video_tb)}
        features["robot/g1/action_valid"] = {"type": "application/vnd.mpds.arraycodec", "time_base": str(video_tb)}

    path.parent.mkdir(parents=True, exist_ok=True)
    with mp_use_device(num_threads=1):
        with MPDataset.create(str(path), metadata={"features": features}) as ds:
            for r in range(num_frames):
                t = video_tb * r
                frame = np.full((64, 96, 3), fill_value=(r * 3) % 250, dtype=np.uint8)
                data = {
                    cam_keys[0]: frame,
                    cam_keys[1]: frame,
                    cam_keys[2]: frame,
                    "prompt/texts": ["Fold the short jeans neatly."],
                }
                if layout == "packed":
                    a100 = np.zeros((100, 35), dtype=np.float32)
                    h100 = np.zeros((100, 12), dtype=np.float32)
                    sv = np.zeros((100,), dtype=bool)
                    for s in range(100):
                        back = (99 - s) * 2
                        if r - back >= 0:
                            a100[s] = arm_states_20hz[r - back]
                            h100[s] = hand_states_20hz[r - back]
                            sv[s] = True
                    data[st_arm_k] = a100
                    data[st_hand_k] = h100
                    data["robot/g1/state_valid"] = sv
                    data[act_arm_k] = arm_actions_20hz[r + 1 : r + 51]
                    data[act_hand_k] = hand_actions_20hz[r + 1 : r + 51]
                    data["robot/g1/action_valid"] = np.array([True], dtype=bool)
                else:
                    data[act_arm_k] = arm_actions_20hz[r]
                    data[act_hand_k] = hand_actions_20hz[r]
                    step_ratio = 20 // state_fps
                    if r % step_ratio == 0:
                        data[st_arm_k] = arm_states_20hz[r]
                        data[st_hand_k] = hand_states_20hz[r]
                ds.append(time=t, data=data)

            if layout == "single_frame":
                # Extra future actions so all num_frames anchors have full 50 future actions
                for r in range(num_frames, num_frames + 55):
                    t = video_tb * r
                    ds.append(
                        time=t,
                        data={
                            act_arm_k: arm_actions_20hz[r],
                            act_hand_k: hand_actions_20hz[r],
                        },
                    )

    return {
        "arm_states_20hz": arm_states_20hz,
        "hand_states_20hz": hand_states_20hz,
        "arm_actions_20hz": arm_actions_20hz,
        "hand_actions_20hz": hand_actions_20hz,
    }


def _make_cfg(manifest_path: Path, stats_path: Path, num_workers: int = 2) -> OmegaConf:
    cfg = OmegaConf.load(REPO / "unifolm_wla/config/training/fold_shorts_base_mpds.yaml")
    cfg.datasets.vla_data.manifest_path = str(manifest_path)
    cfg.datasets.vla_data.statistics_path = str(stats_path)
    cfg.datasets.vla_data.per_device_batch_size = 4
    cfg.datasets.vla_data.num_workers = num_workers
    cfg.datasets.vla_data.background_recolor = False
    return cfg


def test_packed_and_single_frame_end_to_end(tmp_path: Path):
    from scripts.prepare_mpds import prepare_mpds, write_json

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)

        # 1. Packed layout
        packed_root = tmp_path / "packed_raw" / "synth_ds"
        ref_packed = _create_synthetic_mpds(packed_root / "episode_000000.mpds", layout="packed", num_frames=80)
        manifest_p, stats_p, acc_p, _ = prepare_mpds(tmp_path / "packed_raw", prompt=None, workers=1)
        assert acc_p["status"] == "PASS" and acc_p["valid_anchors"] == 80
        prep_p = tmp_path / "packed_prep"
        prep_p.mkdir()
        write_json(prep_p / "manifest.json", manifest_p)
        write_json(prep_p / "dataset_statistics.json", stats_p)

        ds_p = FullPipelineDataset(prep_p / "manifest.json", prep_p / "dataset_statistics.json", history_frames=50, prompt_mode="full_only")
        assert len(ds_p) == 80
        ex = ds_p[60]
        assert ex["state"].shape == (60,)
        assert ex["state_history"].shape == (50, 60)
        assert ex["action"].shape == (50, 114)
        assert ex["lang"] == "Fold the short jeans neatly."
        assert len(ex["image"]) == 3 and all(im.size == (448, 320) for im in ex["image"])
        expected_act = np.concatenate((ref_packed["arm_actions_20hz"][61:111], ref_packed["hand_actions_20hz"][61:111]), axis=-1)
        got_act = ex["action"] * ds_p.asc + ds_p.ao
        assert np.max(np.abs(got_act - expected_act)) < 1e-5

        loader_p = build_dataloader(_make_cfg(prep_p / "manifest.json", prep_p / "dataset_statistics.json", num_workers=2), dataset_py="mpds")
        batch_p = next(iter(loader_p))
        assert len(batch_p) == 4

        # 2. Single-frame async 10Hz state + 20Hz video/action layout (openpi G1 schema)
        sf_root = tmp_path / "sf_raw" / "synth_ds"
        ref_sf = _create_synthetic_mpds(sf_root / "episode_000000.mpds", layout="single_frame", num_frames=80, async_state_fps=10)
        manifest_s, stats_s, acc_s, _ = prepare_mpds(tmp_path / "sf_raw", prompt=None, workers=1)
        assert acc_s["status"] == "PASS" and acc_s["valid_anchors"] == 80
        prep_s = tmp_path / "sf_prep"
        prep_s.mkdir()
        write_json(prep_s / "manifest.json", manifest_s)
        write_json(prep_s / "dataset_statistics.json", stats_s)

        ds_s = FullPipelineDataset(prep_s / "manifest.json", prep_s / "dataset_statistics.json", history_frames=50, prompt_mode="full_only")
        ex_s = ds_s[60]  # t = 3.0s => 30 valid 10Hz history slots (-3.0s .. -0.1s)
        assert ex_s["state_history_mask"].any(axis=1).sum() == 30
        # Slot 49 is t - 0.1s = 2.9s => 20Hz frame index 58
        raw_58 = np.concatenate((ref_sf["arm_states_20hz"][58], ref_sf["hand_states_20hz"][58]))
        packed_58, _ = pack_state((raw_58 - ds_s.so) / ds_s.ss)
        assert np.max(np.abs(ex_s["state_history"][49] - packed_58)) < 1e-5

        loader_s = build_dataloader(_make_cfg(prep_s / "manifest.json", prep_s / "dataset_statistics.json", num_workers=2), dataset_py="mpds")
        batch_s = next(iter(loader_s))
        assert len(batch_s) == 4

        clear_mpds_caches()
        mpds_warnings = [w for w in caught if "mpds" in str(w.message).lower() or "MPDataset" in str(w.message)]
        assert not mpds_warnings, [str(w.message) for w in mpds_warnings]


def test_custom_feature_map_resolution():
    meta = {
        "features": {
            "cam/main": {},
            "cam/l": {},
            "cam/r": {},
            "obs/state47": {},
            "act/chunk114": {},
        }
    }
    schema = resolve_mpds_schema(
        meta,
        head_camera="front_head",
        feature_map={
            "front_head": "cam/main",
            "left_hand": "cam/l",
            "right_hand": "cam/r",
            "state": "obs/state47",
            "actions": "act/chunk114",
        },
    )
    assert schema["front_head"] == "cam/main"
    assert schema["state"] == "obs/state47"
    assert schema["actions"] == "act/chunk114"

    wr1_meta = {
        "features": {
            "camera.front_head.rgb": {},
            "camera.left_hand.rgb": {},
            "camera.right_hand.rgb": {},
            "task_description": {},
        }
    }
    wr1_schema = resolve_mpds_schema(wr1_meta, head_camera="front_head", require_state_action=False)
    assert wr1_schema["front_head"] == "camera.front_head.rgb"
    assert wr1_schema["left_hand"] == "camera.left_hand.rgb"
    assert wr1_schema["right_hand"] == "camera.right_hand.rgb"
    assert wr1_schema["prompt"] == "task_description"


def test_delta_yaw_v2_wr1_two_stage_end_to_end(tmp_path: Path):
    """Test Scheme B: WR1 v1 .mpds.mp4 + mpds_to_delta_yaw 6D JSON -> WLA prepare_mpds & DataLoader."""
    import json
    from mpds.dataset import MPDataset
    from mpds.device import mp_use_device
    from scripts.prepare_mpds import prepare_mpds, write_json
    from unifolm_wla.dataloader.mpds_backend import (
        DELTA_YAW_JSON_FILENAME,
        DELTA_YAW_MARKER_FIELD,
        SELECT_11_INDICES,
        mocap_138_to_arm_actions_102,
    )

    ds_dir = tmp_path / "wr1_v1" / "20261201-fold_jeans"
    ds_dir.mkdir(parents=True)
    ep0_mpds = ds_dir / "episode_0.mpds.mp4"
    ep1_mpds = ds_dir / "episode_1.mpds.mp4"  # intentionally no JSON (simulates skipped invalid episode)

    # Create 20 Hz video container (100 video frames = 5.0 s, distinct per-frame pixel values)
    num_vid = 100
    video_tb = Fraction(1, 20)
    features = {
        "camera.front_head.rgb": {"type": "video/h264", "time_base": str(video_tb)},
        "camera.left_hand.rgb": {"type": "video/h264", "time_base": str(video_tb)},
        "camera.right_hand.rgb": {"type": "video/h264", "time_base": str(video_tb)},
        "task_description": {"type": "application/json", "time_base": str(video_tb)},
    }
    with mp_use_device(num_threads=1):
        for p in (ep0_mpds, ep1_mpds):
            with MPDataset.create(str(p), metadata={"features": features}) as ds:
                for r in range(num_vid):
                    t = video_tb * r
                    val = (r * 2 + 10) % 240
                    img = np.full((64, 96, 3), fill_value=val, dtype=np.uint8)
                    ds.append(
                        time=t,
                        data={
                            "camera.front_head.rgb": img,
                            "camera.left_hand.rgb": np.full((64, 96, 3), (val + 30) % 240, dtype=np.uint8),
                            "camera.right_hand.rgb": np.full((64, 96, 3), (val + 60) % 240, dtype=np.uint8),
                            "task_description": ["fold the short jeans"],
                        },
                    )

    # Build 50 Hz Freeze-V2 previous-root-yaw 6D JSON (250 body frames = 5.0 s)
    rng = np.random.default_rng(789)
    n_body = 250
    body_ts = np.arange(n_body, dtype=np.float64) * 0.02
    body_joint = rng.standard_normal((n_body, 29)).astype(np.float64) * 0.2
    imu_6d = rng.standard_normal((n_body, 6)).astype(np.float64) * 0.3
    hand_state = rng.standard_normal((n_body, 12)).astype(np.float64) * 0.1
    hand_cmd = rng.standard_normal((n_body, 12)).astype(np.float64) * 0.1
    mocap_138 = rng.standard_normal((n_body, 138)).astype(np.float64) * 0.15

    # Mark body indices 60, 61, 62 as frozen (simulates repeat run + transition marker).
    # Anchors whose future [c+1 .. c+50] intersects {60, 61, 62} must be rejected;
    # later anchors whose 10 Hz history hits {60, 61, 62} must stay valid with state_valid=False at those slots!
    frozen_set = {60, 61, 62}
    records = []
    for i in range(n_body):
        cam_idx = min(int(np.floor(body_ts[i] * 20.0 + 1e-9)), num_vid - 1)
        cam_ts = float(video_tb * cam_idx)
        rec = {
            "timestamp": float(body_ts[i]),
            "submode": "COLLECTING",
            "task": "fold the short jeans",
            "subtask": "",
            "body_joint": body_joint[i].tolist(),
            "imu": imu_6d[i].tolist(),
            "hand_state": hand_state[i].tolist(),
            "hand_cmd": hand_cmd[i].tolist(),
            "mocap": mocap_138[i].tolist(),
            "front_head": f"camera.front_head.rgb#{cam_idx:06d}",
            "front_head_frame_index": cam_idx,
            "front_head_timestamp": cam_ts,
            "left_hand": f"camera.left_hand.rgb#{cam_idx:06d}",
            "left_hand_frame_index": cam_idx,
            "left_hand_timestamp": cam_ts,
            "right_hand": f"camera.right_hand.rgb#{cam_idx:06d}",
            "right_hand_frame_index": cam_idx,
            "right_hand_timestamp": cam_ts,
        }
        if i in frozen_set:
            rec[DELTA_YAW_MARKER_FIELD] = True
        records.append(rec)

    ep0_json = ds_dir / "episode_0" / DELTA_YAW_JSON_FILENAME
    ep0_json.parent.mkdir(parents=True, exist_ok=True)
    ep0_json.write_text(json.dumps(records), encoding="utf-8")

    # Compute reference expectations matching acc_convert...v2_long_history.py
    seen = set()
    ref_candidates = []
    for i, r in enumerate(records):
        if r["front_head"] not in seen:
            seen.add(r["front_head"])
            if i + 50 < n_body:
                ref_candidates.append(i)
    ref_retained = [c for c in ref_candidates if not any((c + 1 + k) in frozen_set for k in range(50))]
    assert len(ref_candidates) > len(ref_retained) > 20

    prep_dir = tmp_path / "wr1_prep"
    prep_dir.mkdir()
    manifest, stats, acc, _ = prepare_mpds(
        tmp_path / "wr1_v1",
        prompt=None,
        workers=1,
        cache_dir=prep_dir / "body",
    )
    assert manifest["mpds_mode"] == "delta_yaw_v2"
    assert acc["status"] == "PASS"
    assert acc["skipped_without_delta_yaw_json"] == 1
    assert acc["freeze_v2_candidates"] == len(ref_candidates)
    assert acc["freeze_v2_action_rejected"] == len(ref_candidates) - len(ref_retained)
    assert acc["valid_anchors"] == len(ref_retained)

    write_json(prep_dir / "manifest.json", manifest)
    write_json(prep_dir / "dataset_statistics.json", stats)

    ds = FullPipelineDataset(
        prep_dir / "manifest.json",
        prep_dir / "dataset_statistics.json",
        history_frames=50,
        prompt_mode="full_only",
    )
    assert len(ds) == len(ref_retained)

    # Check anchor where center == 62 (frozen current state, valid future [63..112])!
    # Also check a later anchor where history hits frozen_set {60, 61, 62} and pre-start padding!
    ref_arm_102 = mocap_138_to_arm_actions_102(mocap_138)
    for k, c in enumerate(ref_retained):
        if c not in (ref_retained[0], ref_retained[-1]) and not (c in frozen_set) and k != len(ref_retained) // 2:
            continue
        ex = ds[k]
        assert ex["lang"] == "fold the short jeans"
        assert ex["action"].shape == (50, 114)
        # Verify exact 102-dim arm_action ordering: [vel(3), 11*xyz(33), 11*rot6d(66)] + hand_cmd(12)
        ref_act = np.concatenate((ref_arm_102[c + 1 : c + 51], hand_cmd[c + 1 : c + 51]), axis=-1)
        got_act = ex["action"] * ds.asc + ds.ao
        assert np.max(np.abs(got_act - ref_act)) < 1e-4

        # Verify current state validity
        if c in frozen_set:
            assert not ex["state_mask"].any()
        else:
            raw_cur = np.concatenate((body_joint[c], imu_6d[c], hand_state[c]))
            exp_s, exp_m = pack_state((raw_cur - ds.so) / ds.ss)
            assert np.array_equal(ex["state_mask"], exp_m)
            assert np.max(np.abs(ex["state"] - exp_s)) < 1e-4

        # Verify 10 Hz history mask matches V2 timestamp grid + freeze exclusion
        targets = body_ts[c] + np.arange(-50, 0, dtype=np.float64) * 0.1
        pos = np.searchsorted(body_ts, targets, side="right") - 1
        exp_hvalid = np.array([(p >= 0) and (int(p) not in frozen_set) for p in pos], dtype=bool)
        got_hvalid = ex["state_history_mask"].any(axis=1)
        assert np.array_equal(got_hvalid, exp_hvalid), (c, got_hvalid, exp_hvalid)

    # Verify a later anchor specifically masks out frozen history slot(s)
    hit_frozen_hist = False
    for k, c in enumerate(ref_retained):
        if c <= 65:
            continue
        targets = body_ts[c] + np.arange(-50, 0, dtype=np.float64) * 0.1
        pos = np.searchsorted(body_ts, targets, side="right") - 1
        if any(p >= 0 and int(p) in frozen_set for p in pos):
            ex = ds[k]
            got_hvalid = ex["state_history_mask"].any(axis=1)
            for s_idx, p in enumerate(pos):
                if p >= 0 and int(p) in frozen_set:
                    assert not got_hvalid[s_idx]
                    hit_frozen_hist = True
            break
    assert hit_frozen_hist, "Expected at least one anchor whose 10 Hz history hits frozen_set"

    # Verify multi-worker PyTorch DataLoader
    loader = build_dataloader(_make_cfg(prep_dir / "manifest.json", prep_dir / "dataset_statistics.json", num_workers=2), dataset_py="mpds")
    batch = next(iter(loader))
    assert len(batch) == 4
    clear_mpds_caches()


def test_lerobot_manifest_rejected_on_main(tmp_dir: Path):
    """Verify branch 'main' strictly rejects LeRobot manifests and non-MPDS dataset_py."""
    import json
    from unifolm_wla.dataloader.full_pipeline import build_full_pipeline_dataloader

    lerobot_dir = tmp_dir / "fake_lerobot"
    lerobot_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = lerobot_dir / "manifest.json"
    stats_p = lerobot_dir / "dataset_statistics.json"
    manifest_p.write_text(json.dumps({
        "prompt": "Fold the clothes",
        "head_camera": "front_head",
        "episodes": [{
            "dataset": "fake_lerobot",
            "episode_index": 0,
            "valid_rows": [0, 1],
            "videos": {"front_head": "/tmp/fake.mp4"},
            "state_valid_parquet": "/tmp/fake.parquet",
        }],
    }), encoding="utf-8")
    stats_p.write_text(json.dumps({
        "full_pipeline": {
            "state": {"offset": [0.0] * 47, "scale": [1.0] * 47},
            "action": {"offset": [0.0] * 114, "scale": [1.0] * 114},
        }
    }), encoding="utf-8")

    # 1. FullPipelineDataset must reject non-MPDS manifest
    try:
        FullPipelineDataset(manifest_p, stats_p, history_frames=50)
        raise AssertionError("Expected ValueError for LeRobot manifest")
    except ValueError as exc:
        assert "MPDS" in str(exc)

    # 2. build_dataloader must reject full_pipeline / single_source_datasets / multi_source_datasets
    cfg = _make_cfg(manifest_p, stats_p, num_workers=0)
    for bad_py in ("full_pipeline", "single_source_datasets", "multi_source_datasets"):
        try:
            build_dataloader(cfg, dataset_py=bad_py)
            raise AssertionError(f"Expected ValueError for dataset_py={bad_py}")
        except ValueError as exc:
            assert "MPDS" in str(exc)

    # 3. build_full_pipeline_dataloader must reject dataset_py="full_pipeline" in cfg
    cfg.datasets.vla_data.dataset_py = "full_pipeline"
    try:
        build_full_pipeline_dataloader(cfg)
        raise AssertionError("Expected ValueError for cfg dataset_py='full_pipeline'")
    except ValueError as exc:
        assert "MPDS" in str(exc)


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_custom_feature_map_resolution()
        test_packed_and_single_frame_end_to_end(Path(td))
        test_delta_yaw_v2_wr1_two_stage_end_to_end(Path(td))
        test_lerobot_manifest_rejected_on_main(Path(td))
    print("ALL_MPDS_UNIT_TESTS_PASSED")
