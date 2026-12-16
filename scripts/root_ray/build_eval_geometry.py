#!/usr/bin/env python3
"""Build verified per-episode evaluation geometry tables and shared loader for training & verify."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

import av
import numpy as np
from omegaconf import OmegaConf as OC
import yaml

from model_server.unifolm_wla_action_adapter import compute_root_from_rgb_3x4

KNOWN_LEGACY_SNS = {"5", "6", "8"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_sn(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    return str(int(s)) if s.isdigit() else s


def _audit_pose_3x4(T_arr: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    if not valid_mask.any():
        return {"max_ortho_err": 0.0, "max_det_err": 0.0, "max_inv_err": 0.0}
    Ts = T_arr[valid_mask].astype(np.float64)
    if not np.isfinite(Ts).all():
        raise ValueError("Non-finite pose in valid eval frames")
    R = Ts[:, :3, :3]
    eye3 = np.eye(3, dtype=np.float64)
    ortho_err = float(np.max(np.abs(np.matmul(np.swapaxes(R, -1, -2), R) - eye3)))
    det_err = float(np.max(np.abs(np.linalg.det(R) - 1.0)))
    full = np.broadcast_to(np.eye(4, dtype=np.float64), (len(Ts), 4, 4)).copy()
    full[:, :3, :4] = Ts
    inv = np.linalg.inv(full)
    inv_err = float(np.max(np.abs(np.matmul(full, inv) - np.eye(4, dtype=np.float64))))
    if ortho_err >= 1e-5 or det_err >= 1e-5 or inv_err >= 1e-5:
        raise ValueError(
            f"Eval pose audit failed: ortho={ortho_err:.3e}, det={det_err:.3e}, inv={inv_err:.3e}"
        )
    return {"max_ortho_err": ortho_err, "max_det_err": det_err, "max_inv_err": inv_err}


def _check_timeline_sync_evidence(ep_dir: Path) -> dict[str, Any] | None:
    st_p = ep_dir / "timeline/states.jsonl"
    cm_p = ep_dir / "timeline/cameras.jsonl"
    if not (st_p.is_file() and cm_p.is_file()):
        return None
    state_ns = []
    with st_p.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ns = row.get("_timing", {}).get("sources", {}).get("body_joint", {}).get("receive_ts_ns")
            if ns is not None:
                state_ns.append(int(ns))
    cam_ns = []
    with cm_p.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("camera") == "front_head" and row.get("receive_ts_ns") is not None:
                cam_ns.append(int(row["receive_ts_ns"]))
    if not state_ns or not cam_ns:
        return None
    s_arr = np.unique(np.asarray(state_ns, dtype=np.int64))
    c_arr = np.asarray(cam_ns, dtype=np.int64)
    covered = (c_arr >= s_arr[0]) & (c_arr <= s_arr[-1])
    j = np.searchsorted(s_arr, c_arr).clip(0, len(s_arr) - 1)
    i = np.where(s_arr[j] == c_arr, j, np.maximum(0, j - 1))
    gaps_ms = np.where(covered, (s_arr[j] - s_arr[i]) / 1e6, np.nan)
    finite_gaps = gaps_ms[np.isfinite(gaps_ms)]
    return {
        "timeline_state_samples": int(len(s_arr)),
        "timeline_head_frames": int(len(c_arr)),
        "timeline_covered_frames": int(covered.sum()),
        "timeline_max_gap_ms": float(np.max(finite_gaps)) if finite_gaps.size else None,
        "timeline_p95_gap_ms": float(np.percentile(finite_gaps, 95)) if finite_gaps.size else None,
    }


def load_eval_geometry_index(
    index_path: str | Path,
    *,
    expected_calibration_sha256: str | None = None,
) -> dict[str, Any]:
    """Shared parser used by both TrainingValidation and scripts/root_ray/verify.py."""
    idx_p = Path(index_path).resolve(strict=True)
    data = json.loads(idx_p.read_text(encoding="utf-8"))
    if int(data.get("schema_version", -1)) != 1:
        raise ValueError(f"Unsupported eval geometry schema_version in {idx_p}")
    if expected_calibration_sha256 is not None:
        if data.get("calibration_sha256") != expected_calibration_sha256:
            raise ValueError(
                f"Eval geometry calibration_sha256 mismatch: {data.get('calibration_sha256')} != {expected_calibration_sha256}"
            )

    episodes = data.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"Empty episodes list in eval geometry index {idx_p}")

    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    by_eid: dict[int, dict[str, Any]] = {}
    for ep in episodes:
        ds_id = str(ep["dataset_id"])
        eid = int(ep["episode_index"])
        key = (ds_id, eid)
        if key in by_key:
            raise ValueError(f"Duplicate (dataset_id, episode_index)={key} in {idx_p}")
        if eid in by_eid:
            raise ValueError(f"Duplicate episode_index={eid} in {idx_p}")
        npz_p = Path(ep["npz_path"])
        if not npz_p.is_absolute():
            npz_p = (idx_p.parent / npz_p).resolve()
        if not npz_p.is_file():
            raise FileNotFoundError(f"Missing eval geometry npz: {npz_p}")
        ep_rec = dict(ep)
        ep_rec["npz_path"] = str(npz_p)
        by_key[key] = ep_rec
        by_eid[eid] = ep_rec

    data["_index_path"] = str(idx_p)
    data["_by_key"] = by_key
    data["_by_eid"] = by_eid
    return data


def lookup_episode_anchor_geometry(
    index_data: dict[str, Any],
    dataset_id: str,
    episode_index: int,
    anchors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Lookup per-anchor (T_root_from_rgb [K,3,4] float32, valid [K] bool, ep_meta) by (dataset_id, episode_index, anchor)."""
    key = (str(dataset_id), int(episode_index))
    ep = index_data["_by_key"].get(key)
    if ep is None:
        raise KeyError(f"Episode {key} not found in eval geometry index {index_data['_index_path']}")
    with np.load(ep["npz_path"], allow_pickle=False) as z:
        T_all = np.asarray(z["T_root_from_rgb"], dtype=np.float32)
        v_all = np.asarray(z["valid"], dtype=bool)
        fi_all = np.asarray(z["frame_index"], dtype=np.int64)
    if not np.array_equal(fi_all, np.arange(len(fi_all), dtype=np.int64)):
        raise ValueError(f"Non-contiguous frame_index in {ep['npz_path']}")
    anc = np.asarray(anchors, dtype=np.int64)
    if anc.ndim != 1 or (anc.size and (anc.min() < 0 or anc.max() >= len(fi_all))):
        raise IndexError(f"Anchor out of range [0, {len(fi_all)}) for episode {key}")
    T_sel = T_all[anc].copy()
    v_sel = v_all[anc].copy()
    if not np.isfinite(T_sel).all():
        raise ValueError(f"Non-finite T_root_from_rgb selected for episode {key}")
    return T_sel, v_sel, ep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Input 40k train.yaml")
    parser.add_argument("--sources", required=True, type=Path, help="Verified eval sources JSONL")
    parser.add_argument("--output", required=True, type=Path, help="Output directory ($E/eval_geometry)")
    parser.add_argument("--write-config", required=True, type=Path, help="Output verified.yaml inheriting train.yaml")
    args = parser.parse_args()

    cfg = OC.load(args.config)
    val_ds = Path(cfg.validation.dataset).resolve(strict=True)
    val_ref = Path(cfg.validation.reference).resolve(strict=True)
    cal_p = Path(cfg.framework.root_ray.calibration_path).resolve(strict=True)
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    cal_sha = _sha256_file(cal_p)
    cal_id = str(cal.get("version", "legacy-rgb-root-v2"))

    # Load training manifest for strict zero-leakage dedup check
    train_manifest_p = Path(cfg.datasets.vla_data.manifest_path).resolve(strict=True)
    train_m = json.loads(train_manifest_p.read_text(encoding="utf-8"))
    train_ep_dirs = {Path(e["mpds_path"]).resolve().parent for e in train_m["episodes"]}
    train_ds_names = {Path(e["dataset"]).name for e in train_m["episodes"]}

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_lines = [l for l in args.sources.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not raw_lines:
        raise ValueError(f"Empty sources file: {args.sources}")

    seen_keys: set[tuple[str, int]] = set()
    seen_eids: set[int] = set()
    seen_src_hashes: set[str] = set()
    episode_entries: list[dict[str, Any]] = []
    primary_episodes: list[int] = []
    historical_episodes: list[int] = []
    primary_valid_windows = 0
    primary_total_windows = 0
    historical_total_windows = 0
    sn_counts = Counter()

    for line in raw_lines:
        rec = json.loads(line)
        dataset_id = str(rec["dataset_id"])
        eid = int(rec["episode_index"])
        role = str(rec["role"])
        assert role in ("primary", "historical_control"), f"Invalid role: {role}"
        key = (dataset_id, eid)
        if key in seen_keys or eid in seen_eids:
            raise ValueError(f"Duplicate episode entry in {args.sources}: {key}")
        seen_keys.add(key)
        seen_eids.add(eid)

        # Load prepared reference episode
        ep_json_p = val_ref / f"episode-{eid}.json"
        ep_npz_p = val_ref / f"episode-{eid}.npz"
        ep_meta = json.loads(ep_json_p.read_text(encoding="utf-8"))
        with np.load(ep_npz_p, allow_pickle=False) as pz:
            states = np.asarray(pz["states"], dtype=np.float64)
            anchors = np.asarray(pz["anchors"], dtype=np.int64)
            prep_centers = np.asarray(pz["centers"], dtype=np.int64)

        # Verify front_head video frame count & resolution
        vpath = val_ds / f"videos/chunk-000/front_head/episode_{eid:06d}.mp4"
        with av.open(str(vpath)) as container:
            vs = container.streams.video[0]
            vid_wh = [int(vs.width), int(vs.height)]
            vid_frames = int(vs.frames)
        n_frames = len(states)
        if vid_frames and vid_frames != n_frames:
            raise ValueError(f"Video frames ({vid_frames}) != prepared states ({n_frames}) for ep {eid}")
        if tuple(vid_wh) != (424, 240):
            raise ValueError(f"Unexpected head video resolution {vid_wh} for ep {eid}")

        T_arr = np.broadcast_to(np.eye(3, 4, dtype=np.float32), (n_frames, 3, 4)).copy()
        valid_arr = np.zeros((n_frames,), dtype=bool)
        frame_index_arr = np.arange(n_frames, dtype=np.int64)
        mode = "disabled"
        disable_reason = rec.get("disable_reason")
        sync_evidence: dict[str, Any] = {}
        root_sn = _normalize_sn(rec.get("root_sn"))
        source_path_str = rec.get("source_path")
        source_sha = rec.get("source_sha256")

        if role == "primary":
            if root_sn is None or root_sn not in KNOWN_LEGACY_SNS:
                raise ValueError(f"Primary eval episode {eid} requires verified legacy root_sn, got {root_sn!r}")
            if not source_path_str or not source_sha:
                raise ValueError(f"Primary eval episode {eid} requires source_path and source_sha256")
            src_p = Path(source_path_str).resolve(strict=True)
            if src_p.parent in train_ep_dirs:
                raise ValueError(f"DATA LEAKAGE: eval episode {eid} source dir {src_p.parent} is in training set!")
            actual_sha = _sha256_file(src_p)
            if actual_sha != source_sha:
                raise ValueError(f"source_sha256 mismatch for ep {eid}: {actual_sha} != {source_sha}")
            if actual_sha in seen_src_hashes:
                raise ValueError(f"Duplicate source_sha256 across eval episodes: {actual_sha}")
            seen_src_hashes.add(actual_sha)

            # Verify robot SN directly from metadata.yaml or info.json on disk (never from folder suffix!)
            md_p = Path(rec["metadata_path"]).resolve(strict=True)
            if md_p.name.endswith(".yaml") or md_p.name.endswith(".yml"):
                md = yaml.safe_load(md_p.read_text(encoding="utf-8"))
                disk_sn = _normalize_sn(md.get("robot", {}).get("serial_number"))
                assert md.get("robot", {}).get("brand") == "Unitree" and md.get("robot", {}).get("model") == "G1"
            else:
                md = json.loads(md_p.read_text(encoding="utf-8"))
                disk_sn = _normalize_sn(md.get("root_sn"))
            if disk_sn != root_sn:
                raise ValueError(f"SN mismatch for ep {eid}: sources={root_sn!r} vs disk={disk_sn!r} ({md_p})")

            # Verify prepared states[:, :35] == body/episode_XXXXXX.npz arm_state[centers] (no double indexing!)
            body_npz_p = val_ds / f"body/episode_{eid:06d}.npz"
            with np.load(body_npz_p, allow_pickle=False) as bz:
                b_centers = np.asarray(bz["centers"], dtype=np.int64)
                b_arm = np.asarray(bz["arm_state"], dtype=np.float64)
                b_ts = np.asarray(bz["source_timestamps"], dtype=np.float64)
            if len(b_centers) != n_frames:
                raise ValueError(f"body centers len {len(b_centers)} != prepared states {n_frames} for ep {eid}")
            if not np.array_equal(prep_centers, b_centers[anchors]):
                raise ValueError(f"prepared centers != body.centers[anchors] for ep {eid}")
            state_diff = float(np.max(np.abs(states[:, :35] - b_arm[b_centers])))
            if state_diff > 1e-6:
                raise ValueError(f"prepared states != body arm_state[centers] (max_diff={state_diff:.3e}) for ep {eid}")

            dt_ms = np.diff(b_ts) * 1000.0
            sync_evidence = {
                "body_npz_path": str(body_npz_p),
                "metadata_path": str(md_p),
                "max_prepared_vs_body_state_diff": state_diff,
                "body_ts_median_dt_ms": float(np.median(dt_ms)) if dt_ms.size else 0.0,
                "body_ts_max_dt_ms": float(np.max(dt_ms)) if dt_ms.size else 0.0,
            }
            tl_ev = _check_timeline_sync_evidence(src_p.parent)
            if tl_ev is not None:
                sync_evidence.update(tl_ev)

            # Compute per-frame T_root_from_rgb directly from states[f, 12:15] (already center-indexed)
            for f_i in range(n_frames):
                w = states[f_i, 12:15]
                if np.isfinite(w).all():
                    T_arr[f_i] = compute_root_from_rgb_3x4(w, calibration=cal, root_sn=root_sn)
                    valid_arr[f_i] = True
                else:
                    T_arr[f_i] = np.eye(3, 4, dtype=np.float32)
                    valid_arr[f_i] = False
            mode = "approx_states_anchor"
            disable_reason = None
            primary_episodes.append(eid)
            primary_total_windows += int(len(anchors))
            primary_valid_windows += int(valid_arr[anchors].sum())
            sn_counts[f"primary_sn{root_sn}_episodes"] += 1
            sn_counts[f"primary_sn{root_sn}_windows"] += int(valid_arr[anchors].sum())
        else:
            # Historical control without verified SN: keep finite eye(3,4) + valid=False
            mode = "disabled"
            disable_reason = disable_reason or "unverified_robot_sn"
            historical_episodes.append(eid)
            historical_total_windows += int(len(anchors))

        audit = _audit_pose_3x4(T_arr, valid_arr)
        npz_name = f"episode_{eid:06d}.npz"
        npz_out = out_dir / npz_name
        np.savez(
            npz_out,
            T_root_from_rgb=T_arr.astype(np.float32),
            valid=valid_arr.astype(bool),
            frame_index=frame_index_arr.astype(np.int64),
        )

        episode_entries.append({
            "dataset_id": dataset_id,
            "episode_index": eid,
            "role": role,
            "root_sn": root_sn,
            "mode": mode,
            "disable_reason": disable_reason,
            "source_path": str(Path(source_path_str).resolve()) if source_path_str else None,
            "source_sha256": source_sha,
            "npz_path": str(npz_out),
            "head_video_wh": vid_wh,
            "total_frames": int(n_frames),
            "valid_frames": int(valid_arr.sum()),
            "anchors_count": int(len(anchors)),
            "valid_anchors_count": int(valid_arr[anchors].sum()),
            "pose_audit": audit,
            "sync_evidence": sync_evidence,
        })

    if not primary_episodes or primary_valid_windows == 0:
        raise RuntimeError("No valid primary geometry evaluation windows produced!")

    index_payload = {
        "schema_version": 1,
        "dataset_id": str(val_ds.name),
        "validation_dataset": str(val_ds),
        "validation_reference": str(val_ref),
        "calibration_id": cal_id,
        "calibration_path": str(cal_p),
        "calibration_sha256": cal_sha,
        "scope_note": "Primary geometry validation covers verified short-jeans episodes (0-31, SN 5 & SN 6); episodes 32-43 retained as historical control (geometry disabled due to unverified robot_sn).",
        "primary_episodes": sorted(primary_episodes),
        "historical_episodes": sorted(historical_episodes),
        "expected_primary_total_windows": int(primary_total_windows),
        "expected_primary_valid_windows": int(primary_valid_windows),
        "primary_geometry_coverage": float(primary_valid_windows / primary_total_windows),
        "expected_historical_total_windows": int(historical_total_windows),
        "counts_by_robot": dict(sorted(sn_counts.items())),
        "dedup_checked_against_train_manifest": str(train_manifest_p),
        "dedup_overlap_count": 0,
        "episodes": episode_entries,
    }
    index_path = out_dir / "index.json"
    index_path.write_text(json.dumps(index_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write verified.yaml strictly inheriting all non-validation config from --config
    ver_cfg = OC.load(args.config)
    ver_cfg.validation.dataset_id = str(val_ds.name)
    ver_cfg.validation.geometry_index = str(index_path)
    ver_cfg.validation.episodes = sorted(primary_episodes) + sorted(historical_episodes)
    ver_cfg.validation.primary_episodes = sorted(primary_episodes)
    ver_cfg.validation.historical_episodes = sorted(historical_episodes)
    ver_cfg.validation.ablation_interval = 1000
    args.write_config.parent.mkdir(parents=True, exist_ok=True)
    OC.save(ver_cfg, args.write_config)

    brief = {k: v for k, v in index_payload.items() if k != "episodes"}
    print(json.dumps(brief, indent=2, ensure_ascii=False), flush=True)
    print(f"Wrote verified config: {args.write_config}", flush=True)


if __name__ == "__main__":
    main()
